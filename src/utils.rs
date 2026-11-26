//! What the expressions share: keyword arguments, input validation, broadcasting, null handling and
//! the loop over the contracts.

use polars::prelude::*;
use pyo3_polars::export::polars_arrow::bitmap::Bitmap;
use pyo3_polars::export::polars_arrow::compute::utils::combine_validities_and_many;
use pyo3_polars::export::polars_core::runtime::RAYON as POOL;
use pyo3_polars::export::polars_core::utils::rayon::prelude::*;
use serde::Deserialize;

use crate::models::PricingModel;

/// Keyword arguments of the expressions whose pricing model is fixed.
#[derive(Deserialize)]
pub struct ParallelKwargs {
    #[serde(default)]
    pub parallel: bool,
}

/// Keyword arguments of the expressions that take the pricing model as an argument.
#[derive(Deserialize)]
pub struct ModelKwargs {
    pub model: PricingModel,
    #[serde(default)]
    pub parallel: bool,
}

/// The fields of one contract, in the order of the inputs of the expression. The dividend yield is
/// 0 for the models that do not take one.
pub type Row = [f64; Contracts::WIDTH];

/// One input of an expression: a column, or a scalar that is repeated for every contract.
enum Values<'a> {
    Broadcast(f64),
    Column(&'a [f64]),
}

impl Values<'_> {
    #[inline]
    fn at(&self, index: usize) -> f64 {
        match self {
            Values::Broadcast(value) => *value,
            Values::Column(values) => values[index],
        }
    }
}

/// Call and put flags as the signs +1 and -1 that the kernels take.
struct Flag;

impl Flag {
    fn unsupported(flag: String) -> PolarsError {
        polars_err!(
            ComputeError:
            "unsupported flag {}: use 'c' or 'call' for a call option and 'p' or 'put' for a put option \
             (in any letter case), or 1 and -1",
            flag
        )
    }

    fn sign(text: &str) -> PolarsResult<f64> {
        match text {
            "c" => return Ok(1.0),
            "p" => return Ok(-1.0),
            _ => {},
        }
        let spelling = text.trim();
        if ["c", "call", "1"]
            .iter()
            .any(|call| spelling.eq_ignore_ascii_case(call))
        {
            Ok(1.0)
        } else if ["p", "put", "-1"].iter().any(|put| spelling.eq_ignore_ascii_case(put)) {
            Ok(-1.0)
        } else {
            Err(Self::unsupported(format!("{text:?}")))
        }
    }

    /// The signs of categorical flags, from the spelling of each category that the column holds.
    fn category_signs(flags: &Series) -> PolarsResult<Float64Chunked> {
        let present = flags.unique()?;
        let signs: Float64Chunked = present
            .cast(&DataType::String)?
            .str()?
            .try_apply_nonnull_values_generic(Self::sign)?;
        let codes = present.to_physical_repr().cast(&DataType::UInt32)?;
        let mut sign_of_code: Vec<(u32, f64)> = codes
            .u32()?
            .iter()
            .zip(signs.iter())
            .filter_map(|(code, sign)| Some((code?, sign?)))
            .collect();
        sign_of_code.sort_unstable_by_key(|(code, _)| *code);
        let codes = flags.to_physical_repr().cast(&DataType::UInt32)?;
        codes.u32()?.try_apply_nonnull_values_generic(|code| {
            sign_of_code
                .binary_search_by_key(&code, |(present, _)| *present)
                .map(|position| sign_of_code[position].1)
                .map_err(|_| polars_err!(ComputeError: "the flags `{}` hold a category that is not one of their unique values", flags.name()))
        })
    }

    fn signs(flags: &Series) -> PolarsResult<Float64Chunked> {
        match flags.dtype() {
            DataType::String => flags.str()?.try_apply_nonnull_values_generic(Self::sign),
            DataType::Categorical(_, _) | DataType::Enum(_, _) => Self::category_signs(flags),
            dtype if Contracts::is_numeric(dtype) => {
                let signs = flags.cast(&DataType::Float64)?.f64()?.clone();
                let unsupported = signs.iter().flatten().find(|sign| *sign != 1.0 && *sign != -1.0);
                match unsupported {
                    Some(sign) => Err(Self::unsupported(sign.to_string())),
                    None => Ok(signs),
                }
            },
            dtype => polars_bail!(
                ComputeError:
                "the flags `{}` must be strings, categoricals, enums or the numbers 1 and -1, got {}",
                flags.name(),
                dtype
            ),
        }
    }
}

/// The inputs of one call of an expression, as Float64 columns that are either scalars or of the
/// length of the output.
pub struct Contracts {
    name: PlSmallStr,
    columns: Vec<Float64Chunked>,
    length: usize,
    parallel: bool,
}

impl Contracts {
    pub const WIDTH: usize = 7;
    const ROWS_PER_TASK: usize = 1024;

    /// Validates and converts the inputs of an expression. The flags are at `flag_position`.
    /// With `parallel`, the contracts are split over the thread pool of Polars.
    pub fn new(inputs: &[Series], model: PricingModel, flag_position: usize, parallel: bool) -> PolarsResult<Self> {
        polars_ensure!(
            inputs.len() == model.input_count(),
            ComputeError: "the {} model takes {} inputs, got {}", model.name(), model.input_count(), inputs.len()
        );
        let mut length = 1;
        for input in inputs {
            if input.len() != 1 {
                polars_ensure!(
                    length == 1 || length == input.len(),
                    ShapeMismatch:
                    "the inputs must have the same length or be scalars, got lengths {} and {}", length, input.len()
                );
                length = input.len();
            }
        }
        let columns = inputs
            .iter()
            .enumerate()
            .map(|(position, input)| {
                let column = if position == flag_position {
                    Flag::signs(input)?
                } else {
                    Self::floats(input)?
                };
                Ok(column.rechunk().into_owned())
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        Ok(Self {
            name: inputs[0].name().clone(),
            columns,
            length,
            parallel,
        })
    }

    fn is_numeric(dtype: &DataType) -> bool {
        dtype.is_primitive_numeric() || dtype.is_decimal() || dtype.is_null()
    }

    fn floats(input: &Series) -> PolarsResult<Float64Chunked> {
        polars_ensure!(
            Self::is_numeric(input.dtype()),
            ComputeError: "the input `{}` must be numeric, got {}", input.name(), input.dtype()
        );
        Ok(input.cast(&DataType::Float64)?.f64()?.clone())
    }

    /// The rows for which every input has a value, or `None` when that is every row.
    fn validity(&self) -> Option<Bitmap> {
        let has_null_scalar = self
            .columns
            .iter()
            .any(|column| column.len() == 1 && column.null_count() == 1);
        if has_null_scalar {
            return Some(Bitmap::new_zeroed(self.length));
        }
        let masks: Vec<Option<&Bitmap>> = self
            .columns
            .iter()
            .filter(|column| column.len() != 1)
            .map(|column| column.downcast_iter().next().and_then(|chunk| chunk.validity()))
            .collect();
        combine_validities_and_many(&masks)
    }

    fn values(&self, position: usize) -> Values<'_> {
        let values = self
            .columns
            .get(position)
            .and_then(|column| column.downcast_iter().next())
            .map(|chunk| chunk.values().as_slice());
        match values {
            None => Values::Broadcast(0.0),
            Some([value]) => Values::Broadcast(*value),
            Some(values) => Values::Column(values),
        }
    }

    /// Applies `kernel` to every contract that has a value for every input, and returns one column
    /// per value of `kernel`.
    fn columns<const N: usize>(&self, kernel: impl Fn(&Row) -> [f64; N] + Sync) -> ([Vec<f64>; N], Option<Bitmap>) {
        let validity = self.validity();
        let values: [Values; Self::WIDTH] = std::array::from_fn(|position| self.values(position));
        let fill = |(first, mut outputs): (usize, [&mut [f64]; N])| {
            for offset in 0..outputs[0].len() {
                let index = first + offset;
                if validity.as_ref().is_some_and(|mask| !mask.get_bit(index)) {
                    continue;
                }
                let results = kernel(&std::array::from_fn(|position| values[position].at(index)));
                for (output, result) in outputs.iter_mut().zip(results) {
                    output[offset] = result;
                }
            }
        };
        let mut columns: [Vec<f64>; N] = std::array::from_fn(|_| vec![0.0; self.length]);
        if self.parallel && self.length > Self::ROWS_PER_TASK {
            let mut chunks = columns.each_mut().map(|column| column.chunks_mut(Self::ROWS_PER_TASK));
            let tasks: Vec<(usize, [&mut [f64]; N])> = (0..self.length)
                .step_by(Self::ROWS_PER_TASK)
                .map(|first| (first, chunks.each_mut().map(|chunk| chunk.next().unwrap_or_default())))
                .collect();
            POOL.install(|| tasks.into_par_iter().for_each(fill));
        } else {
            fill((0, columns.each_mut().map(|column| column.as_mut_slice())));
        }
        (columns, validity)
    }

    /// A Float64 column with one value of `kernel` per contract, null where an input is null.
    pub fn float_series(&self, kernel: impl Fn(&Row) -> f64 + Sync) -> Series {
        let ([values], validity) = self.columns(|row| [kernel(row)]);
        Float64Chunked::from_vec_validity(self.name.clone(), values, validity).into_series()
    }

    /// A Struct column with one Float64 field per value of `kernel`, null where an input is null.
    pub fn struct_series<const N: usize>(
        &self,
        fields: [&str; N],
        kernel: impl Fn(&Row) -> [f64; N] + Sync,
    ) -> PolarsResult<Series> {
        let (columns, validity) = self.columns(kernel);
        let columns: Vec<Series> = fields
            .iter()
            .zip(columns)
            .map(|(field, values)| {
                Float64Chunked::from_vec_validity((*field).into(), values, validity.clone()).into_series()
            })
            .collect();
        let structs = StructChunked::from_series(self.name.clone(), self.length, columns.iter())?;
        Ok(structs.with_outer_validity(validity).into_series())
    }
}
