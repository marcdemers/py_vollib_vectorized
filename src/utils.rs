//! What the expressions share: keyword arguments, input validation, broadcasting, null handling and
//! the loop over the contracts.

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ops::Range;

use polars::prelude::*;
use pyo3_polars::export::polars_arrow::array::{Array, PrimitiveArray, StructArray, Utf8ViewArray};
use pyo3_polars::export::polars_arrow::bitmap::{Bitmap, OptBitmapBuilder};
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

    /// The sign of a flag that is spelled out.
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

    /// The sign of a flag that is a number, which must be 1 or -1.
    fn checked(sign: f64) -> PolarsResult<f64> {
        if sign == 1.0 || sign == -1.0 {
            Ok(sign)
        } else {
            Err(Self::unsupported(sign.to_string()))
        }
    }
}

/// An input that is a column, cut into the chunks of the call. The tasks read them as Float64
/// values, the rows of one task at a time, so that no input is converted as a whole.
enum Chunks {
    /// Float64 values, which are read where they are.
    Floats(Vec<PrimitiveArray<f64>>),
    /// Numbers of another type.
    Numbers(Vec<Series>),
    /// Flags as numbers, which must be 1 and -1.
    Signs(Vec<Series>),
    /// Flags as strings.
    Strings(Vec<Utf8ViewArray>),
    /// Flags as the codes of their categories, with the names of the categories.
    Categories(Vec<Series>, Arc<CategoricalMapping>),
}

impl Chunks {
    fn is_numeric(dtype: &DataType) -> bool {
        dtype.is_primitive_numeric() || dtype.is_decimal()
    }

    /// `input` as one series of one chunk for each of the chunks of the call, whose lengths are
    /// `chunk_lengths`. An input that has other chunks is copied into one chunk and cut again.
    fn pieces(input: &Series, chunk_lengths: &[usize]) -> Vec<Series> {
        if input.chunk_lengths().eq(chunk_lengths.iter().copied()) {
            return (0..input.n_chunks()).map(|chunk| input.select_chunk(chunk)).collect();
        }
        let whole = input.rechunk();
        let mut offset = 0;
        chunk_lengths
            .iter()
            .map(|&length| {
                let piece = whole.slice(offset, length);
                offset += length as i64;
                piece
            })
            .collect()
    }

    /// The numbers of `input`, which is not a column of flags.
    fn of_numbers(input: &Series, chunk_lengths: &[usize]) -> PolarsResult<Self> {
        polars_ensure!(
            Self::is_numeric(input.dtype()),
            ComputeError: "the input `{}` must be numeric, got {}", input.name(), input.dtype()
        );
        let pieces = Self::pieces(input, chunk_lengths);
        Ok(match input.dtype() {
            DataType::Float64 => Self::Floats(
                pieces
                    .iter()
                    .map(|piece| Ok(piece.f64()?.downcast_as_array().clone()))
                    .collect::<PolarsResult<_>>()?,
            ),
            _ => Self::Numbers(pieces),
        })
    }

    fn of_flags(input: &Series, chunk_lengths: &[usize]) -> PolarsResult<Self> {
        let pieces = || Self::pieces(input, chunk_lengths);
        Ok(match input.dtype() {
            DataType::String => Self::Strings(
                pieces()
                    .iter()
                    .map(|piece| Ok(piece.str()?.downcast_as_array().clone()))
                    .collect::<PolarsResult<_>>()?,
            ),
            DataType::Categorical(_, mapping) | DataType::Enum(_, mapping) => {
                Self::Categories(Self::pieces(&input.to_physical_repr(), chunk_lengths), mapping.clone())
            },
            dtype if Self::is_numeric(dtype) => Self::Signs(pieces()),
            dtype => polars_bail!(
                ComputeError:
                "the flags `{}` must be strings, categoricals, enums or the numbers 1 and -1, got {}",
                input.name(),
                dtype
            ),
        })
    }

    /// The rows of the chunk `chunk` that are not null, or `None` when that is every row.
    fn validity(&self, chunk: usize) -> Option<&Bitmap> {
        match self {
            Self::Floats(chunks) => chunks[chunk].validity(),
            Self::Strings(chunks) => chunks[chunk].validity(),
            Self::Numbers(chunks) | Self::Signs(chunks) | Self::Categories(chunks, _) => {
                chunks[chunk].chunks().first()?.validity()
            },
        }
    }

    fn floats(series: &Series) -> PolarsResult<Vec<f64>> {
        let floats = series.f64()?;
        let mut values = Vec::with_capacity(floats.len());
        for chunk in floats.downcast_iter() {
            values.extend_from_slice(chunk.values());
        }
        Ok(values)
    }

    /// The rows `rows` of the chunk `chunk` as Float64 values. The value of a null is unspecified,
    /// and a flag that is not null and has no sign is an error.
    fn values(&self, chunk: usize, rows: Range<usize>) -> PolarsResult<Cow<'_, [f64]>> {
        let cast = |chunks: &[Series], dtype| chunks[chunk].slice(rows.start as i64, rows.len()).cast(dtype);
        Ok(match self {
            Self::Floats(chunks) => Cow::Borrowed(&chunks[chunk].values()[rows]),
            Self::Numbers(chunks) => Cow::Owned(Self::floats(&cast(chunks, &DataType::Float64)?)?),
            Self::Signs(chunks) => {
                let signs = cast(chunks, &DataType::Float64)?;
                for sign in signs.f64()?.iter().flatten() {
                    Flag::checked(sign)?;
                }
                Cow::Owned(Self::floats(&signs)?)
            },
            Self::Strings(chunks) => {
                let flags = &chunks[chunk];
                Cow::Owned(
                    rows.map(|row| flags.get(row).map_or(Ok(0.0), Flag::sign))
                        .collect::<PolarsResult<_>>()?,
                )
            },
            Self::Categories(chunks, mapping) => {
                let codes = cast(chunks, &DataType::UInt32)?;
                let sign = |code: Option<u32>| match code.map(|code| mapping.cat_to_str(code)) {
                    None => Ok(0.0),
                    Some(Some(category)) => Flag::sign(category),
                    Some(None) => Err(polars_err!(ComputeError: "the flags hold a category that has no name")),
                };
                Cow::Owned(codes.u32()?.iter().map(sign).collect::<PolarsResult<_>>()?)
            },
        })
    }

    /// The value of the first row, or `None` when it is null.
    fn first(&self) -> PolarsResult<Option<f64>> {
        let value = self.values(0, 0..1)?[0];
        Ok(self.validity(0).is_none_or(|mask| mask.get_bit(0)).then_some(value))
    }
}

/// One input of an expression.
enum Input {
    /// One value for every contract, or none when the input is null: a null scalar, or a column of
    /// the Null type.
    Scalar(Option<f64>),
    Column(Chunks),
}

impl Input {
    /// The input `input` of a call whose chunks have the lengths `chunk_lengths`.
    fn new(input: &Series, is_flag: bool, chunk_lengths: &[usize]) -> PolarsResult<Self> {
        if input.dtype().is_null() {
            return Ok(Self::Scalar(None));
        }
        let is_scalar = input.len() == 1;
        let chunk_lengths = if is_scalar { &[1] } else { chunk_lengths };
        let chunks = if is_flag {
            Chunks::of_flags(input, chunk_lengths)?
        } else {
            Chunks::of_numbers(input, chunk_lengths)?
        };
        Ok(if is_scalar {
            Self::Scalar(chunks.first()?)
        } else {
            Self::Column(chunks)
        })
    }
}

/// The values of one input for the rows of one task.
enum Values<'a> {
    Broadcast(f64),
    Column(&'a [f64]),
}

impl Values<'_> {
    #[inline]
    fn at(&self, offset: usize) -> f64 {
        match self {
            Values::Broadcast(value) => *value,
            Values::Column(values) => values[offset],
        }
    }
}

/// What a kernel returns for one contract: its `N` values, or nothing for a contract that has none.
trait Outcome<const N: usize> {
    /// Whether the kernel has values for every contract. Its rows are then null where an input is
    /// null and nowhere else, and no bit is kept for them.
    const ALWAYS: bool;

    fn values(self) -> Option<[f64; N]>;
}

impl<const N: usize> Outcome<N> for [f64; N] {
    const ALWAYS: bool = true;

    #[inline]
    fn values(self) -> Option<[f64; N]> {
        Some(self)
    }
}

impl<const N: usize> Outcome<N> for Option<[f64; N]> {
    const ALWAYS: bool = false;

    #[inline]
    fn values(self) -> Option<[f64; N]> {
        self
    }
}

/// A run of rows of one chunk, from the row `first` on, with the place of their results: one slice
/// per value of the kernel and, for a kernel that does not always have values, one bit per row
/// that is set for the rows that have a result. `validity` holds the rows of the chunk for which
/// every input has a value, or `None` when that is every row.
struct Task<'a, const N: usize> {
    chunk: usize,
    first: usize,
    validity: Option<&'a Bitmap>,
    outputs: [&'a mut [MaybeUninit<f64>]; N],
    has_result: &'a mut [u8],
}

/// The inputs of one call of an expression.
pub struct Contracts {
    name: PlSmallStr,
    inputs: Vec<Input>,
    /// The lengths of the chunks of the call, in which the inputs are read: those that most of the
    /// inputs that are columns have, so that only the other inputs are copied.
    chunk_lengths: Vec<usize>,
    parallel: bool,
}

impl Contracts {
    pub const WIDTH: usize = 7;
    /// A multiple of 8, so that no two tasks write to the same byte of the bits of their rows.
    const ROWS_PER_TASK: usize = 1024;
    const STREAMING_THREADS: &'static str = "async-executor";

    /// Validates the inputs of an expression. The flags are at `flag_position`.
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
        let chunk_lengths = Self::common_chunk_lengths(inputs).unwrap_or_else(|| vec![length]);
        let name = inputs[0].name().clone();
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(position, input)| Input::new(input, position == flag_position, &chunk_lengths))
            .collect::<PolarsResult<Vec<_>>>()?;
        Ok(Self {
            name,
            inputs,
            chunk_lengths,
            parallel,
        })
    }

    /// The lengths of the chunks that most of the inputs that are columns have, and those of the
    /// first of them when several are as common. `None` without a column that has a chunk.
    fn common_chunk_lengths(inputs: &[Series]) -> Option<Vec<usize>> {
        let layouts: Vec<Vec<usize>> = inputs
            .iter()
            .filter(|input| input.len() != 1)
            .map(|input| input.chunk_lengths().collect())
            .collect();
        let count = |layout: &Vec<usize>| layouts.iter().filter(|other| *other == layout).count();
        let common = layouts.iter().rev().max_by_key(|layout| count(layout))?;
        (!common.is_empty()).then(|| common.clone())
    }

    /// The rows of the chunk `chunk` for which every input has a value, or `None` when that is
    /// every row.
    fn validity(&self, chunk: usize) -> Option<Bitmap> {
        let mut masks = Vec::with_capacity(self.inputs.len());
        for input in &self.inputs {
            match input {
                Input::Scalar(None) => return Some(Bitmap::new_zeroed(self.chunk_lengths[chunk])),
                Input::Scalar(Some(_)) => {},
                Input::Column(chunks) => masks.push(chunks.validity(chunk)),
            }
        }
        combine_validities_and_many(&masks)
    }

    /// Whether the call has the rows of two tasks or more, so that the thread pool saves the time of
    /// one task at least. Handing work over to the pool has a cost, which a call that is a little
    /// longer than one task does not earn back.
    fn pays_for_the_pool(&self) -> bool {
        self.chunk_lengths.iter().sum::<usize>() >= 2 * Self::ROWS_PER_TASK
    }

    /// Whether this thread belongs to the streaming engine of Polars. The engine calls an
    /// expression on all its threads at once, each with one batch of rows, and its own functions
    /// do not hand work to the thread pool from these threads: they compute on them.
    ///
    /// The threads of the engine are known by their name. Polars starts them, so the standard
    /// library of this plugin has no name for them: the name is the one that Linux keeps. On
    /// other systems no thread is recognised, and the tasks go to the thread pool.
    fn on_streaming_engine() -> bool {
        thread_local! {
            static ON_STREAMING_ENGINE: bool = std::fs::read_to_string("/proc/thread-self/comm")
                .is_ok_and(|name| name.starts_with(Contracts::STREAMING_THREADS));
        }
        ON_STREAMING_ENGINE.with(|on_streaming_engine| *on_streaming_engine)
    }

    /// Writes the values of `kernel` for the rows of `task`, and 0 for the rows that are null: those
    /// without a value for every input, and those for which `kernel` has no values. A kernel that
    /// does not always have values also has the bits of the rows with a result set.
    fn fill<const N: usize, R: Outcome<N>>(
        &self,
        task: Task<'_, N>,
        kernel: &(impl Fn(&Row) -> R + Sync),
    ) -> PolarsResult<()> {
        let Task {
            chunk,
            first,
            validity,
            mut outputs,
            has_result,
        } = task;
        let rows = first..first + outputs[0].len();
        let mut columns: [Option<Cow<[f64]>>; Self::WIDTH] = Default::default();
        for (column, input) in columns.iter_mut().zip(&self.inputs) {
            if let Input::Column(chunks) = input {
                *column = Some(chunks.values(chunk, rows.clone())?);
            }
        }
        let values: [Values; Self::WIDTH] =
            std::array::from_fn(|position| match (&columns[position], self.inputs.get(position)) {
                (Some(column), _) => Values::Column(column),
                (None, Some(Input::Scalar(Some(value)))) => Values::Broadcast(*value),
                _ => Values::Broadcast(0.0),
            });
        for (offset, row) in rows.enumerate() {
            let results = match validity {
                Some(mask) if !mask.get_bit(row) => None,
                _ => kernel(&std::array::from_fn(|position| values[position].at(offset))).values(),
            };
            if !R::ALWAYS && results.is_some() {
                has_result[offset / 8] |= 1 << (offset % 8);
            }
            for (output, result) in outputs.iter_mut().zip(results.unwrap_or([0.0; N])) {
                output[offset].write(result);
            }
        }
        Ok(())
    }

    /// The rows of each chunk for which every input has a value, or `None` when that is every row.
    fn validities(&self) -> Vec<Option<Bitmap>> {
        (0..self.chunk_lengths.len())
            .map(|chunk| self.validity(chunk))
            .collect()
    }

    /// The tasks for the rows of the chunk `chunk`. `columns` has the place of one result per row
    /// of the chunk, and `has_result` one bit per row for a kernel that does not always have values.
    fn tasks<'a, const N: usize>(
        chunk: usize,
        validity: Option<&'a Bitmap>,
        columns: [&'a mut [MaybeUninit<f64>]; N],
        has_result: &'a mut [u8],
    ) -> impl Iterator<Item = Task<'a, N>> {
        let length = columns[0].len();
        let mut blocks = columns.map(|column| column.chunks_mut(Self::ROWS_PER_TASK));
        let mut bits = has_result.chunks_mut(Self::ROWS_PER_TASK / 8);
        (0..length).step_by(Self::ROWS_PER_TASK).map(move |first| Task {
            chunk,
            first,
            validity,
            outputs: blocks.each_mut().map(|block| block.next().unwrap_or_default()),
            has_result: bits.next().unwrap_or_default(),
        })
    }

    /// Applies `kernel` to the rows of `tasks`, on the thread pool of Polars when that saves time.
    /// With several errors, the error is the one of the first row that has one.
    fn run<const N: usize, R: Outcome<N>>(
        &self,
        tasks: Vec<Task<'_, N>>,
        kernel: &(impl Fn(&Row) -> R + Sync),
    ) -> PolarsResult<()> {
        let fill = |task: Task<'_, N>| self.fill(task, kernel).err();
        let error = if self.parallel && self.pays_for_the_pool() && !Self::on_streaming_engine() {
            POOL.install(|| tasks.into_par_iter().find_map_first(fill))
        } else {
            tasks.into_iter().find_map(fill)
        };
        error.map_or(Ok(()), Err)
    }

    /// A Float64 column of the values of `kernel`, which returns one value per contract or none. A
    /// contract for which `kernel` has no value is null, like one that has a null input. The column
    /// has the chunks of the call, so that it lines up with the inputs.
    fn float_column<R: Outcome<1>>(&self, kernel: impl Fn(&Row) -> R + Sync) -> PolarsResult<Series> {
        let validities = self.validities();
        let allocate = |&length: &usize| {
            let bytes = if R::ALWAYS { 0 } else { length.div_ceil(8) };
            (Vec::with_capacity(length), vec![0u8; bytes])
        };
        let mut results: Vec<(Vec<f64>, Vec<u8>)> = self.chunk_lengths.iter().map(allocate).collect();
        let mut tasks = Vec::new();
        for (chunk, ((values, has_result), &length)) in results.iter_mut().zip(&self.chunk_lengths).enumerate() {
            let places = [&mut values.spare_capacity_mut()[..length]];
            tasks.extend(Self::tasks(chunk, validities[chunk].as_ref(), places, has_result));
        }
        self.run(tasks, &kernel)?;
        let chunks = results.into_iter().zip(validities).zip(&self.chunk_lengths);
        let arrays = chunks.map(|(((mut values, has_result), validity), &length)| {
            // SAFETY: the tasks cover the first `length` values of each chunk, and a task that returns
            // no error, as all of them did, has written every value it covers.
            unsafe { values.set_len(length) };
            let validity = if R::ALWAYS {
                validity
            } else {
                let has_result = Bitmap::from_u8_vec(has_result, length);
                (has_result.unset_bits() > 0).then_some(has_result)
            };
            PrimitiveArray::from_vec(values).with_validity(validity)
        });
        Ok(Float64Chunked::from_chunk_iter(self.name.clone(), arrays).into_series())
    }

    /// A Float64 column with one value of `kernel` per contract, null where an input is null.
    pub fn float_series(&self, kernel: impl Fn(&Row) -> f64 + Sync) -> PolarsResult<Series> {
        self.float_column(|row| [kernel(row)])
    }

    /// A Float64 column with the value of `kernel` for each contract, null where an input is null
    /// and where `kernel` has no value.
    pub fn optional_float_series(&self, kernel: impl Fn(&Row) -> Option<f64> + Sync) -> PolarsResult<Series> {
        self.float_column(|row| kernel(row).map(|value| [value]))
    }

    /// A Struct column with one Float64 field per value of `kernel`, null where an input is null.
    ///
    /// The column has one chunk, whichever chunks the call has: of a struct in several chunks that
    /// an expression returns, Polars 1.2 to 1.9 keep the first chunk only.
    pub fn struct_series<const N: usize>(
        &self,
        fields: [&str; N],
        kernel: impl Fn(&Row) -> [f64; N] + Sync,
    ) -> PolarsResult<Series> {
        let dtype = ArrowDataType::Struct(
            fields
                .iter()
                .map(|field| ArrowField::new((*field).into(), ArrowDataType::Float64, true))
                .collect(),
        );
        let length = self.chunk_lengths.iter().sum();
        let validities = self.validities();
        let mut columns: [Vec<f64>; N] = std::array::from_fn(|_| Vec::with_capacity(length));
        let mut rest = columns
            .each_mut()
            .map(|column| &mut column.spare_capacity_mut()[..length]);
        let mut tasks = Vec::new();
        for (chunk, &rows) in self.chunk_lengths.iter().enumerate() {
            let places = rest
                .each_mut()
                .map(|rest| rest.split_off_mut(..rows).unwrap_or_default());
            tasks.extend(Self::tasks(chunk, validities[chunk].as_ref(), places, &mut []));
        }
        self.run(tasks, &kernel)?;
        for column in &mut columns {
            // SAFETY: the tasks cover the first `length` values of each column, and a task that returns
            // no error, as all of them did, has written every value it covers.
            unsafe { column.set_len(length) };
        }
        let validity = self.validity_in_one_chunk(validities);
        let values = columns
            .into_iter()
            .map(|values| PrimitiveArray::from_vec(values).with_validity(validity.clone()).boxed())
            .collect();
        let array = StructArray::new(dtype, length, values, validity);
        Ok(StructChunked::from_chunk_iter(self.name.clone(), [array]).into_series())
    }

    /// The rows of all the chunks, one chunk after the other, for which every input has a value, or
    /// `None` when that is every row. `validities` holds these rows for each chunk.
    fn validity_in_one_chunk(&self, mut validities: Vec<Option<Bitmap>>) -> Option<Bitmap> {
        if validities.len() == 1 {
            return validities.pop().flatten();
        }
        let mut rows = OptBitmapBuilder::default();
        for (validity, &length) in validities.iter().zip(&self.chunk_lengths) {
            rows.subslice_extend_from_opt_validity(validity.as_ref(), 0, length);
        }
        rows.into_opt_validity()
    }
}
