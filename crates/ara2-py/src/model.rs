// SPDX-License-Identifier: Apache-2.0
// Copyright © 2025 Au-Zone Technologies. All Rights Reserved.

use crate::error::{self, to_py_err};
use crate::types::{
    InferenceStats, InputPreprocess, InputQuantization, InputTensorInfo, ModelType,
    OutputQuantization, OutputTensorInfo,
};
use edgefirst_tensor::{TensorMapTrait as _, TensorMemory, TensorTrait as _};
use numpy::IntoPyArray as _;
use numpy::ndarray::{ArrayD, IxDyn};
use pyo3::prelude::*;
use std::os::fd::IntoRawFd as _;

/// Converts a timeout in seconds to the whole milliseconds DVAPI takes.
fn timeout_ms(seconds: f64) -> PyResult<i32> {
    let ms = (seconds * 1000.0).ceil();
    if seconds < 0.0 || !(0.0..=f64::from(i32::MAX)).contains(&ms) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "timeout must be between 0 and {} seconds, got {seconds}",
            i32::MAX / 1000
        )));
    }
    Ok(ms as i32)
}

/// Convert a tensor error to a Python TensorError exception.
fn tensor_err(e: impl std::fmt::Display) -> PyErr {
    error::TensorError::new_err(e.to_string())
}

/// Neural network model loaded on an endpoint.
///
/// The Model class provides methods to run inference on a loaded neural network.
/// Input and output tensors are accessed via zero-based indices.
///
/// Supports the context manager protocol. The model is unloaded from the
/// NPU when the last Python reference is garbage-collected (via Rust Drop).
/// Using ``with`` ensures references are released promptly on scope exit.
///
/// Typical workflow::
///
///     with endpoint.load_model("model.dvm") as model:
///         model.allocate_tensors("dma")
///         model.set_input_tensor(0, input_data)
///         timing = model.run()
///         output = model.get_output_tensor(0)
#[pyclass(module = "edgefirst_ara2", unsendable)]
pub struct Model {
    inner: Option<ara2::Model>,
    tensors_allocated: bool,
}

impl Model {
    pub fn new(inner: ara2::Model) -> Self {
        Model {
            inner: Some(inner),
            tensors_allocated: false,
        }
    }

    fn inner_ref(&self) -> PyResult<&ara2::Model> {
        self.inner
            .as_ref()
            .ok_or_else(|| error::Ara2Error::new_err("model is closed"))
    }

    fn inner_mut(&mut self) -> PyResult<&mut ara2::Model> {
        self.inner
            .as_mut()
            .ok_or_else(|| error::Ara2Error::new_err("model is closed"))
    }

    fn check_allocated(&self) -> PyResult<()> {
        if !self.tensors_allocated {
            return Err(error::TensorError::new_err(
                "tensors not allocated: call allocate_tensors() first",
            ));
        }
        Ok(())
    }

    fn check_input_index(&self, index: usize) -> PyResult<()> {
        let m = self.inner_ref()?;
        if index >= m.n_inputs() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "input index {index} out of range (model has {} inputs)",
                m.n_inputs()
            )));
        }
        Ok(())
    }

    fn check_output_index(&self, index: usize) -> PyResult<()> {
        let m = self.inner_ref()?;
        if index >= m.n_outputs() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "output index {index} out of range (model has {} outputs)",
                m.n_outputs()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl Model {
    // ========================================================================
    // Lifecycle
    // ========================================================================

    /// Allocate input and output tensors for this model.
    ///
    /// Must be called before ``run()``, ``set_input_tensor()``, or any
    /// tensor accessor method.
    ///
    /// Args:
    ///     memory: Memory type for tensor allocation. ``"dma"`` (or
    ///             ``"shm"``) for zero-copy inference and zero-copy
    ///             workflows with edgefirst-image; ``"mem"`` or ``None``
    ///             for heap, which is copied through the proxy socket on
    ///             every inference. ``"dma"`` and ``"shm"`` need a session
    ///             that can pass file descriptors.
    #[pyo3(signature = (memory=None))]
    fn allocate_tensors(&mut self, memory: Option<&str>) -> PyResult<()> {
        let mem = match memory {
            Some("dma") => Some(TensorMemory::DmaBuf),
            Some("shm") => Some(TensorMemory::Shm),
            Some("mem") => Some(TensorMemory::Mem),
            None => None,
            Some(other) => {
                return Err(error::Ara2Error::new_err(format!(
                    "unknown memory type '{other}': expected 'dma', 'shm', 'mem', or None"
                )));
            }
        };
        self.inner_mut()?.allocate_tensors(mem).map_err(to_py_err)?;
        self.tensors_allocated = true;
        Ok(())
    }

    /// Set the inference timeout used by ``run()``.
    ///
    /// Args:
    ///     timeout: Timeout in seconds (default: 1.0), rounded up to whole
    ///         milliseconds
    ///
    /// Raises:
    ///     ValueError: If ``timeout`` is negative, not finite, or too large
    fn set_timeout(&mut self, timeout: f64) -> PyResult<()> {
        let ms = timeout_ms(timeout)?;
        self.inner_mut()?.set_timeout_ms(ms);
        Ok(())
    }

    /// Run inference on the model.
    ///
    /// Tensors must be allocated via ``allocate_tensors()`` before calling
    /// this method.
    ///
    /// Returns:
    ///     InferenceStats: Timing, clocks, cycle counts and timestamps for
    ///         the inference run
    ///
    /// Raises:
    ///     TensorError: If tensors have not been allocated
    fn run(&mut self) -> PyResult<InferenceStats> {
        self.check_allocated()?;
        let stats = self.inner_mut()?.run().map_err(to_py_err)?;
        Ok(stats.into())
    }

    // ========================================================================
    // Tensor I/O (numpy)
    // ========================================================================

    /// Copy numpy array data into an input tensor.
    ///
    /// Args:
    ///     index: Input tensor index (0-based)
    ///     data: numpy array whose total byte count matches the tensor
    ///           size. Any dtype (uint8, int8, uint16, int16, float32,
    ///           etc.) is accepted; the underlying buffer is copied
    ///           verbatim into the tensor, so the dtype must already
    ///           match what the model expects.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated or sizes don't match
    fn set_input_tensor(&mut self, index: usize, data: &Bound<'_, pyo3::PyAny>) -> PyResult<()> {
        self.check_allocated()?;
        self.check_input_index(index)?;

        // Accept any numpy array by calling its ``tobytes()`` method. This
        // materializes a fresh C-contiguous bytes object — NumPy always
        // allocates a new buffer, even when the source is already
        // contiguous — so this path costs one extra copy beyond the
        // ``copy_from_slice`` into the tensor below. We accept that cost
        // here for simplicity and dtype-uniformity: a zero-copy buffer
        // protocol path would need to handle every possible element
        // format (uint8, int8, uint16, int16, float32, …) and
        // stride/alignment combination, whereas ``tobytes()`` collapses
        // all of that into a single well-defined byte stream.
        let bytes_obj = data.call_method0("tobytes")?;
        let bytes: &[u8] = bytes_obj.cast::<pyo3::types::PyBytes>()?.as_bytes();

        let m = self.inner_mut()?;
        let tensor = m.input_tensor(index);
        let mut map = tensor.map().map_err(tensor_err)?;
        let dest = map.as_mut_slice();

        if bytes.len() != dest.len() {
            return Err(error::TensorError::new_err(format!(
                "input data size {} bytes does not match tensor size {} bytes",
                bytes.len(),
                dest.len()
            )));
        }

        dest.copy_from_slice(bytes);
        Ok(())
    }

    /// Get output tensor data as a typed numpy array.
    ///
    /// The dtype is derived from the tensor's quantization metadata:
    ///
    /// - ``bpp == 1`` and ``is_signed`` → ``int8``
    /// - ``bpp == 1`` and not signed → ``uint8``
    /// - ``bpp == 2`` and ``is_signed`` → ``int16``
    /// - ``bpp == 2`` and not signed → ``uint16``
    /// - ``bpp == 4`` → ``float32``
    ///
    /// The returned array is reshaped to the tensor's declared shape
    /// ``(channels, height, width)``; callers that need the legacy flat
    /// layout can call ``.ravel()``.
    ///
    /// Args:
    ///     index: Output tensor index (0-based)
    ///
    /// Returns:
    ///     numpy.ndarray: Shaped, typed view of the output tensor data
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated or have an unsupported bpp
    fn get_output_tensor<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_allocated()?;
        self.check_output_index(index)?;

        let m = self.inner_ref()?;
        let tensor = m.output_tensor(index);
        let map = tensor.map().map_err(tensor_err)?;
        let bytes = map.as_slice();

        let quant = m.output_quants(index).map_err(to_py_err)?;
        let bpp = m.output_bpp(index);
        let [c, h, w] = m.output_shape(index);
        let shape = IxDyn(&[c, h, w]);

        let obj: Bound<'py, PyAny> = match (bpp, quant.is_signed) {
            (1, false) => {
                let data: Vec<u8> = bytes.to_vec();
                ArrayD::<u8>::from_shape_vec(shape, data)
                    .map_err(tensor_err)?
                    .into_pyarray(py)
                    .into_any()
            }
            (1, true) => {
                let data: Vec<i8> = bytes.iter().map(|&b| b as i8).collect();
                ArrayD::<i8>::from_shape_vec(shape, data)
                    .map_err(tensor_err)?
                    .into_pyarray(py)
                    .into_any()
            }
            (2, false) => {
                let data: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
                    .collect();
                ArrayD::<u16>::from_shape_vec(shape, data)
                    .map_err(tensor_err)?
                    .into_pyarray(py)
                    .into_any()
            }
            (2, true) => {
                let data: Vec<i16> = bytes
                    .chunks_exact(2)
                    .map(|ch| i16::from_le_bytes([ch[0], ch[1]]))
                    .collect();
                ArrayD::<i16>::from_shape_vec(shape, data)
                    .map_err(tensor_err)?
                    .into_pyarray(py)
                    .into_any()
            }
            (4, _) => {
                let data: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                ArrayD::<f32>::from_shape_vec(shape, data)
                    .map_err(tensor_err)?
                    .into_pyarray(py)
                    .into_any()
            }
            (other, _) => {
                return Err(error::TensorError::new_err(format!(
                    "unsupported output bpp={other} for index {index}"
                )));
            }
        };

        Ok(obj)
    }

    /// Dequantize an output tensor to ``float32``.
    ///
    /// Uses the model's quantization mode (read from input 0) and the
    /// output tensor's ``(qn, offset)`` pair. Currently only qmode 9
    /// (asymmetric) is supported; other modes raise ``Ara2Error``.
    /// The returned array has the tensor's declared ``(C, H, W)`` shape.
    ///
    /// Args:
    ///     index: Output tensor index (0-based)
    ///
    /// Returns:
    ///     numpy.ndarray: ``float32`` array reshaped to ``(C, H, W)``
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated
    ///     Ara2Error: If the model uses an unsupported qmode
    fn dequantize<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        self.check_allocated()?;
        self.check_output_index(index)?;

        let m = self.inner_ref()?;
        let quant = m.output_quants(index).map_err(to_py_err)?;
        let qmode = m.input_quants(0).qmode;
        let (scale, offset) = quant.effective(qmode).map_err(to_py_err)?;

        let output = m.output_tensor(index);
        let map = output.map().map_err(tensor_err)?;
        let bytes = map.as_slice();

        let bpp = m.output_bpp(index);
        let [c, h, w] = m.output_shape(index);
        let shape = IxDyn(&[c, h, w]);

        let data: Vec<f32> = match (bpp, quant.is_signed) {
            (1, false) => bytes
                .iter()
                .map(|&b| (b as i32 - offset) as f32 * scale)
                .collect(),
            (1, true) => bytes
                .iter()
                .map(|&b| (b as i8 as i32 - offset) as f32 * scale)
                .collect(),
            (2, false) => bytes
                .chunks_exact(2)
                .map(|ch| {
                    let v = u16::from_le_bytes([ch[0], ch[1]]) as i32;
                    (v - offset) as f32 * scale
                })
                .collect(),
            (2, true) => bytes
                .chunks_exact(2)
                .map(|ch| {
                    let v = i16::from_le_bytes([ch[0], ch[1]]) as i32;
                    (v - offset) as f32 * scale
                })
                .collect(),
            (other, _) => {
                return Err(error::TensorError::new_err(format!(
                    "unsupported output bpp={other} for dequantize on index {index}"
                )));
            }
        };

        let arr = ArrayD::<f32>::from_shape_vec(shape, data).map_err(tensor_err)?;
        Ok(arr.into_pyarray(py).into_any())
    }

    // ========================================================================
    // DMA-BUF Zero-Copy Access
    // ========================================================================

    /// Get a cloned DMA-BUF file descriptor for an input tensor.
    ///
    /// The returned FD is owned by the caller. Pass it to
    /// ``edgefirst.image.ImageProcessor.import_image()`` for zero-copy GPU
    /// preprocessing. That call duplicates the FD internally, so close the
    /// returned FD with ``os.close()`` when done.
    ///
    /// Args:
    ///     index: Input tensor index (0-based)
    ///
    /// Returns:
    ///     int: File descriptor for the input tensor's DMA-BUF
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated or use system memory
    fn input_tensor_fd(&mut self, index: usize) -> PyResult<i32> {
        self.check_allocated()?;
        self.check_input_index(index)?;

        let m = self.inner_mut()?;
        let tensor = m.input_tensor(index);
        let fd = tensor.clone_fd().map_err(tensor_err)?;
        Ok(fd.into_raw_fd())
    }

    /// Get a cloned DMA-BUF file descriptor for an output tensor.
    ///
    /// The returned FD is owned by the caller. Pass it to
    /// ``edgefirst.tensor.Tensor.from_fd()`` to decode the raw NPU output
    /// without a copy. ``from_fd`` takes ownership of the FD — do not close
    /// it yourself in that case.
    ///
    /// Args:
    ///     index: Output tensor index (0-based)
    ///
    /// Returns:
    ///     int: File descriptor for the output tensor's DMA-BUF
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated or use system memory
    fn output_tensor_fd(&self, index: usize) -> PyResult<i32> {
        self.check_allocated()?;
        self.check_output_index(index)?;

        let m = self.inner_ref()?;
        let tensor = m.output_tensor(index);
        let fd = tensor.clone_fd().map_err(tensor_err)?;
        Ok(fd.into_raw_fd())
    }

    /// Get the memory type of an input tensor.
    ///
    /// Args:
    ///     index: Input tensor index (0-based)
    ///
    /// Returns:
    ///     str: ``"dma"``, ``"shm"``, or ``"mem"``
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated
    fn input_tensor_memory(&mut self, index: usize) -> PyResult<&str> {
        self.check_allocated()?;
        self.check_input_index(index)?;
        let m = self.inner_mut()?;
        Ok(memory_type_str(m.input_tensor(index).memory()))
    }

    /// Get the memory type of an output tensor.
    ///
    /// Args:
    ///     index: Output tensor index (0-based)
    ///
    /// Returns:
    ///     str: ``"dma"``, ``"shm"``, or ``"mem"``
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    ///     TensorError: If tensors are not allocated
    fn output_tensor_memory(&self, index: usize) -> PyResult<&str> {
        self.check_allocated()?;
        self.check_output_index(index)?;
        let m = self.inner_ref()?;
        Ok(memory_type_str(m.output_tensor(index).memory()))
    }

    // ========================================================================
    // Introspection
    // ========================================================================

    /// The model format version the model was compiled to, as
    /// "major.minor.patch.patch_minor": 2.0.0.0 for DVAPI 1.x runtimes,
    /// 3.0.0.0 for 3.x. Its major is what read_model_format() returns.
    #[getter]
    fn version(&self) -> PyResult<String> {
        Ok(self.inner_ref()?.version().to_string())
    }

    /// The name given when the model was loaded, or ``None``.
    #[getter]
    fn name(&self) -> PyResult<Option<String>> {
        Ok(self.inner_ref()?.name())
    }

    /// The kind of model the runtime reports.
    #[getter]
    fn model_type(&self) -> PyResult<ModelType> {
        Ok(self.inner_ref()?.model_type().into())
    }

    /// Number of input tensors.
    #[getter]
    fn n_inputs(&self) -> PyResult<usize> {
        Ok(self.inner_ref()?.n_inputs())
    }

    /// Number of output tensors.
    #[getter]
    fn n_outputs(&self) -> PyResult<usize> {
        Ok(self.inner_ref()?.n_outputs())
    }

    /// Get the shape of an input tensor as (channels, height, width).
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_shape(&self, index: usize) -> PyResult<(usize, usize, usize)> {
        self.check_input_index(index)?;
        let s = self.inner_ref()?.input_shape(index);
        Ok((s[0], s[1], s[2]))
    }

    /// Get the shape of an output tensor as (channels, height, width).
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn output_shape(&self, index: usize) -> PyResult<(usize, usize, usize)> {
        self.check_output_index(index)?;
        let s = self.inner_ref()?.output_shape(index);
        Ok((s[0], s[1], s[2]))
    }

    /// Get the size in bytes of an input tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_size(&self, index: usize) -> PyResult<usize> {
        self.check_input_index(index)?;
        Ok(self.inner_ref()?.input_size(index))
    }

    /// Get the size in bytes of an output tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn output_size(&self, index: usize) -> PyResult<usize> {
        self.check_output_index(index)?;
        Ok(self.inner_ref()?.output_size(index))
    }

    /// Get the bytes per element for an input tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_bpp(&self, index: usize) -> PyResult<usize> {
        self.check_input_index(index)?;
        Ok(self.inner_ref()?.input_bpp(index))
    }

    /// Get the bytes per element for an output tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn output_bpp(&self, index: usize) -> PyResult<usize> {
        self.check_output_index(index)?;
        Ok(self.inner_ref()?.output_bpp(index))
    }

    /// Get detailed information about an input tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_info(&self, index: usize) -> PyResult<InputTensorInfo> {
        self.check_input_index(index)?;
        Ok(InputTensorInfo::from(self.inner_ref()?.input_info(index)))
    }

    /// Get detailed information about an output tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn output_info(&self, index: usize) -> PyResult<OutputTensorInfo> {
        self.check_output_index(index)?;
        let info = self.inner_ref()?.output_info(index).map_err(to_py_err)?;
        Ok(OutputTensorInfo::from(info))
    }

    /// Get quantization parameters for an input tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_quants(&self, index: usize) -> PyResult<InputQuantization> {
        self.check_input_index(index)?;
        Ok(InputQuantization::from(
            self.inner_ref()?.input_quants(index),
        ))
    }

    /// Get preprocessing parameters for an input tensor.
    ///
    /// Returns the per-channel ``mean`` and ``scale`` used to normalize
    /// float input data before quantization, plus layout-affecting flags
    /// (``bgr_to_rgb``, ``aspect_resize``, ``mirror``, ``center_crop``).
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn input_preprocess(&self, index: usize) -> PyResult<InputPreprocess> {
        self.check_input_index(index)?;
        Ok(InputPreprocess::from(
            self.inner_ref()?.input_preprocess(index),
        ))
    }

    /// Get quantization parameters for an output tensor.
    ///
    /// Raises:
    ///     IndexError: If index is out of range
    fn output_quants(&self, index: usize) -> PyResult<OutputQuantization> {
        self.check_output_index(index)?;
        let q = self.inner_ref()?.output_quants(index).map_err(to_py_err)?;
        Ok(OutputQuantization::from(q))
    }

    /// Submit inference asynchronously.
    ///
    /// Returns an :class:`InferRequest` handle immediately. Call
    /// :meth:`InferRequest.wait` to block until the result is ready.
    ///
    /// The model's tensors must not be reallocated (via
    /// ``allocate_tensors()``) while the request is pending.
    ///
    /// Returns:
    ///     InferRequest: Handle for the pending inference
    ///
    /// Raises:
    ///     TensorError: If tensors have not been allocated
    fn submit(slf: &Bound<'_, Self>) -> PyResult<InferRequest> {
        let mut this = slf.borrow_mut();
        this.check_allocated()?;
        let req = this.inner_mut()?.submit().map_err(to_py_err)?;
        Ok(InferRequest {
            inner: Some(req),
            _model: slf.clone().unbind(),
        })
    }

    /// Unload the model and release its resources.
    ///
    /// After calling ``close()``, any further method call raises
    /// ``Ara2Error``. Safe to call multiple times.
    fn close(&mut self) {
        self.inner = None;
        self.tensors_allocated = false;
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(m) => format!(
                "Model(n_inputs={}, n_outputs={})",
                m.n_inputs(),
                m.n_outputs()
            ),
            None => "Model(closed)".to_string(),
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[allow(unused_variables)]
    fn __exit__(
        &mut self,
        exc_type: Option<&Bound<'_, pyo3::PyAny>>,
        exc_val: Option<&Bound<'_, pyo3::PyAny>>,
        exc_tb: Option<&Bound<'_, pyo3::PyAny>>,
    ) -> bool {
        self.close();
        false
    }
}

fn memory_type_str(memory: TensorMemory) -> &'static str {
    match memory {
        TensorMemory::DmaBuf => "dma",
        TensorMemory::Shm => "shm",
        // Pbo (OpenGL pixel buffer) is a GPU-backed fallback for system memory;
        // expose it as "mem" since Python users only care about DMA-BUF capability.
        TensorMemory::Mem | TensorMemory::Pbo => "mem",
        // `TensorMemory` is `#[non_exhaustive]` upstream: backings are added
        // without a major bump. Report an unmodelled one by its upstream wire
        // name rather than mislabelling it as one of the three above.
        other => other.as_str(),
    }
}

/// A pending asynchronous inference request.
///
/// Created by :meth:`Model.submit`. Call :meth:`wait` to block until the
/// NPU finishes and retrieve its statistics. The GIL is released
/// during ``wait()`` so other Python threads can run.
///
/// The underlying request is freed automatically when the object is
/// garbage-collected or when ``wait()`` returns.
///
/// Example::
///
///     request = model.submit()
///     # ... pre-process next frame while NPU is busy ...
///     stats = request.wait()
#[pyclass(module = "edgefirst_ara2", unsendable)]
pub struct InferRequest {
    inner: Option<ara2::InferRequest>,
    /// Prevent the originating Model from being garbage-collected while
    /// the request is pending — the NPU references the model's tensor
    /// buffers asynchronously.
    _model: Py<Model>,
}

#[pymethods]
impl InferRequest {
    /// Block until the inference completes and return its statistics.
    ///
    /// The GIL is released during the wait so other Python threads can
    /// proceed concurrently.
    ///
    /// Args:
    ///     timeout: Maximum wait time in seconds (default: 1.0), rounded up
    ///         to whole milliseconds
    ///
    /// Returns:
    ///     InferenceStats: Timing, clocks, cycle counts and timestamps for
    ///         the completed inference
    ///
    /// Raises:
    ///     ValueError: If ``timeout`` is negative, not finite, or too large
    ///     Ara2Error: If the request has already been consumed, or
    ///                inference failed on the NPU
    #[pyo3(signature = (*, timeout=1.0))]
    fn wait(&mut self, py: Python<'_>, timeout: f64) -> PyResult<InferenceStats> {
        let timeout_ms = timeout_ms(timeout)?;
        let req = self
            .inner
            .take()
            .ok_or_else(|| error::Ara2Error::new_err("inference request already consumed"))?;
        let stats = py.detach(|| req.wait(timeout_ms).map_err(to_py_err))?;
        Ok(stats.into())
    }

    /// Get the proxy-assigned request ID for log correlation.
    ///
    /// Returns:
    ///     int: The unique request ID assigned by the proxy
    ///
    /// Raises:
    ///     Ara2Error: If the request has already been consumed
    #[getter]
    fn request_id(&self) -> PyResult<u64> {
        let req = self
            .inner
            .as_ref()
            .ok_or_else(|| error::Ara2Error::new_err("inference request already consumed"))?;
        req.request_id().map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(_) => "InferRequest(pending)".to_string(),
            None => "InferRequest(consumed)".to_string(),
        }
    }
}

impl Drop for InferRequest {
    fn drop(&mut self) {
        // Dropping a pending request waits for it to finish; do that
        // without the GIL so other Python threads keep running.
        if let Some(req) = self.inner.take() {
            Python::attach(|py| py.detach(|| drop(req)));
        }
    }
}
