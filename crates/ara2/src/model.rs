use crate::{
    Error, InferenceStats,
    session::{SessionInner, VersionLib, status_result},
};
use ara2_sys::{
    DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_COMPLETED,
    DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_FAILED, DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_QUEUED,
    DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_RUNNING, DV_LAYER_OUTPUT_TYPE, dv_blob, dv_endpoint,
    dv_infer_request, dv_model, dv_shm_descriptor,
};
use edgefirst_tensor::{HostView, Tensor, TensorMapTrait as _, TensorMemory, TensorTrait};
use log::debug;
use ndarray::parallel::prelude::{
    IndexedParallelIterator as _, IntoParallelRefMutIterator as _, ParallelIterator as _,
};
use std::{ops::Add, os::fd::AsRawFd, sync::Arc, time::Duration};

/// Timing statistics from a model inference run.
#[derive(Clone, Copy, Debug)]
pub struct ModelTiming {
    /// Time the NPU spent executing the model.
    pub run_time: Duration,
    /// Time spent transferring inputs to the device.
    pub input_time: Duration,
    /// Time spent transferring outputs back from the device.
    pub output_time: Duration,
}

impl Default for ModelTiming {
    fn default() -> Self {
        ModelTiming {
            run_time: Duration::ZERO,
            input_time: Duration::ZERO,
            output_time: Duration::ZERO,
        }
    }
}

impl Add for ModelTiming {
    type Output = Self;

    fn add(self, other: Self) -> Self::Output {
        ModelTiming {
            run_time: self.run_time + other.run_time,
            input_time: self.input_time + other.input_time,
            output_time: self.output_time + other.output_time,
        }
    }
}

/// Default inference timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: i32 = 1000;

/// The kind of model, as the runtime reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelType {
    /// An ARA-1 convolutional network.
    Ara1Cnn,
    /// An ARA-2 convolutional network.
    Ara2Cnn,
    /// An ARA-2 language model.
    Ara2Llm,
    /// An ARA-2 language model with dynamic shapes (v2).
    Ara2LlmDynV2,
    /// Reported by DVAPI 3.0 only.
    McsLlm,
    /// A value this crate does not know for the loaded version.
    Other(u32),
}

impl ModelType {
    pub(crate) fn from_raw(value: u32, abi: crate::Abi) -> Self {
        use ara2_sys::{
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA1_CNN, DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_CNN,
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_LLM, DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_LLM_DYN_V2,
        };
        match value {
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA1_CNN => return Self::Ara1Cnn,
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_CNN => return Self::Ara2Cnn,
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_LLM => return Self::Ara2Llm,
            DV_MODEL_TYPE_DV_MODEL_TYPE_ARA2_LLM_DYN_V2 => return Self::Ara2LlmDynV2,
            _ => {}
        }
        match abi {
            crate::Abi::V3_0
                if value == ara2_sys::v3_0::dv_model_type_3_0_DV_MODEL_TYPE_MCS_LLM =>
            {
                Self::McsLlm
            }
            crate::Abi::V1_1 | crate::Abi::V1_3 | crate::Abi::V3_0 => Self::Other(value),
        }
    }
}

/// A neural network model loaded on an ARA-2 endpoint.
///
/// Models own their loaded resources and are NOT cloneable. When dropped,
/// the model is automatically unloaded from the NPU.
///
/// The model keeps the session alive through reference counting, so it's
/// safe to drop the original `Session` and `Endpoint` handles after loading.
///
/// # Inference Modes
///
/// Two inference modes are available:
///
/// - **Synchronous** — [`run()`](Self::run) blocks until the NPU finishes
///   and returns statistics. Simplest path for single-inference workloads.
/// - **Asynchronous** — [`submit()`](Self::submit) returns an
///   [`InferRequest`] handle immediately, allowing the CPU to do other work
///   (e.g., preprocessing the next frame) while the NPU executes. Call
///   [`InferRequest::wait()`] to retrieve the result.
///
/// # Example
///
/// ```no_run
/// use ara2::{Session, DEFAULT_TIMEOUT_MS};
/// use edgefirst_tensor::TensorMemory;
///
/// let session = Session::connect()?;
/// let endpoints = session.list_endpoints()?;
/// let mut model = endpoints[0].load_model_from_file("model.dvm".as_ref())?;
/// model.allocate_tensors(Some(TensorMemory::DmaBuf))?;
///
/// // Synchronous inference
/// let stats = model.run()?;
///
/// // Asynchronous inference — overlap CPU work with NPU execution
/// let request = model.submit()?;
/// // ... do CPU work here while the NPU is busy ...
/// let stats = request.wait(DEFAULT_TIMEOUT_MS)?;
/// # Ok::<(), ara2::Error>(())
/// ```
pub struct Model {
    session: Arc<SessionInner>,
    endpoint_ptr: *mut dv_endpoint,
    ptr: *mut dv_model,
    inputs: Vec<BoundTensor>,
    outputs: Vec<BoundTensor>,
    timeout_ms: i32,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("n_inputs", &self.n_inputs())
            .field("n_outputs", &self.n_outputs())
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

// Safety: Model contains Arc (Send+Sync) and raw pointers used only for FFI.
// The FFI calls go through the session's library handle.
// Model should be Send to allow moving between threads, but not Sync
// as inference operations are not thread-safe.
unsafe impl Send for Model {}

/// One shared-memory registration with the proxy, released on drop.
///
/// The proxy maps the buffer from its own copy of the file descriptor and
/// holds it until unregistered. Held through an `Arc` so a pending
/// [`InferRequest`] can keep it alive after the tensor set that created it
/// is dropped.
pub(crate) struct ShmRegistration {
    session: Arc<SessionInner>,
    desc: std::ptr::NonNull<dv_shm_descriptor>,
}

// Safety: the descriptor is only passed back to the library through the
// session's handle, which is internally synchronized.
unsafe impl Send for ShmRegistration {}
unsafe impl Sync for ShmRegistration {}

impl ShmRegistration {
    fn as_ptr(&self) -> *mut dv_shm_descriptor {
        self.desc.as_ptr()
    }
}

impl Drop for ShmRegistration {
    fn drop(&mut self) {
        // SAFETY: `desc` is a live descriptor from dv_shmfd_register.
        let (fd, size) = unsafe {
            let desc = self.desc.as_ref();
            (desc.fd, desc.size)
        };
        // SAFETY: `desc` came from dv_shmfd_register on this session and is
        // unregistered exactly once, here.
        let err = unsafe { self.session.lib.dv_shmfd_unregister(self.desc.as_ptr()) };
        if err != 0 {
            log::warn!(
                "dv_shmfd_unregister of fd {fd} ({size} bytes) failed with {} ({err})",
                self.session.status_name(err)
            );
        }
    }
}

/// A tensor and, for shared-memory or DMA-BUF memory, its registration.
///
/// When this is the last reference, `shm` drops first so the proxy unmaps
/// the buffer before it is freed. A pending [`InferRequest`] may hold the
/// registration longer, which is safe because the proxy keeps its own
/// reference to the file descriptor.
pub(crate) struct BoundTensor {
    shm: Option<Arc<ShmRegistration>>,
    tensor: Tensor<u8>,
}

impl BoundTensor {
    fn desc_ptr(&self) -> *mut dv_shm_descriptor {
        self.shm
            .as_ref()
            .map_or(std::ptr::null_mut(), |r| r.as_ptr())
    }
}

/// Registrations of every bound tensor that has one.
fn shm_guards<'a>(tensors: impl Iterator<Item = &'a BoundTensor>) -> Vec<Arc<ShmRegistration>> {
    tensors.filter_map(|t| t.shm.clone()).collect()
}

/// Blob descriptors paired with map guards that keep memory mappings alive.
type BlobsWithGuards = (Vec<dv_blob>, Vec<dv_blob>, Vec<HostView<'static, u8>>);

impl Model {
    /// Submits `dv_infer_async`, through the detailed-status variant where
    /// the loaded version has one.
    ///
    /// # Safety
    ///
    /// The blobs must describe buffers that stay valid until the request
    /// completes.
    unsafe fn infer_async(
        &self,
        inputs: &mut [dv_blob],
        outputs: &mut [dv_blob],
        request: &mut *mut dv_infer_request,
    ) -> Result<(), Error> {
        let session = &*self.session;
        let (ip, op) = (inputs.as_mut_ptr(), outputs.as_mut_ptr());
        let (ep, model) = (self.endpoint_ptr, self.ptr);
        unsafe {
            match &session.vlib {
                VersionLib::V1_3(v) if v.dv_infer_async_s.is_ok() => status_result(
                    session,
                    v.dv_infer_async_s(session.ptr, ep, model, ip, op, true, request)
                        .into(),
                ),
                VersionLib::V3_0(v) if v.dv_infer_async_e.is_ok() => status_result(
                    session,
                    v.dv_infer_async_e(session.ptr, ep, model, ip, op, true, request)
                        .into(),
                ),
                // A forced ARA2_ABI can load a library lacking the detailed symbols.
                _ => session.check(session.lib.dv_infer_async(
                    session.ptr,
                    ep,
                    model,
                    ip,
                    op,
                    true,
                    request,
                )),
            }
        }
    }
}

impl Model {
    /// Create a new Model instance.
    pub(crate) fn new(
        session: Arc<SessionInner>,
        endpoint_ptr: *mut dv_endpoint,
        ptr: *mut dv_model,
    ) -> Self {
        Model {
            session,
            endpoint_ptr,
            ptr,
            inputs: vec![],
            outputs: vec![],
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }

    /// Set the inference timeout in milliseconds.
    ///
    /// The default is [`DEFAULT_TIMEOUT_MS`] (1000ms). Increase this for
    /// large models that take longer to execute.
    pub fn set_timeout_ms(&mut self, timeout_ms: i32) {
        self.timeout_ms = timeout_ms;
    }

    /// Build blob descriptors from the pre-allocated tensor buffers.
    ///
    /// Returns `(input_blobs, output_blobs, map_guards)`. For SHM/DMA
    /// tensors the blob references the registered descriptor; for plain
    /// memory it references the mapped pointer directly. The returned
    /// `map_guards` vector keeps the memory mappings alive — callers must
    /// hold it until the FFI call using the blobs has completed.
    fn build_blobs(&self) -> Result<BlobsWithGuards, Error> {
        let mut map_guards: Vec<HostView<'static, u8>> = Vec::new();

        let input_blobs = self
            .inputs
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };

                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let output_blobs = self
            .outputs
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };

                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        Ok((input_blobs, output_blobs, map_guards))
    }

    /// Run inference synchronously on the model using the pre-allocated
    /// tensors.
    ///
    /// Blocks until the NPU finishes and returns inference statistics. For
    /// workloads where you want to overlap CPU preprocessing with NPU
    /// execution, use [`submit()`](Self::submit) instead.
    ///
    /// Call [`allocate_tensors`](Self::allocate_tensors) before calling
    /// this method to set up input and output buffers.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ara2::Session;
    /// # let session = Session::connect()?;
    /// # let endpoints = session.list_endpoints()?;
    /// # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
    /// # model.allocate_tensors(None)?;
    /// let stats = model.run()?;
    /// println!("NPU: {:?}, DMA in: {:?}, DMA out: {:?}",
    ///     stats.timing.run_time, stats.timing.input_time, stats.timing.output_time);
    /// # Ok::<(), ara2::Error>(())
    /// ```
    pub fn run(&mut self) -> Result<InferenceStats, Error> {
        // `_map_guards` keeps memory mappings alive through the FFI call.
        let (mut input_blobs, mut output_blobs, _map_guards) = self.build_blobs()?;

        let mut request: *mut dv_infer_request = std::ptr::null_mut();

        let err = unsafe {
            self.session.lib.dv_infer_sync(
                self.session.ptr,
                self.endpoint_ptr,
                self.ptr,
                input_blobs.as_mut_ptr(),
                output_blobs.as_mut_ptr(),
                self.timeout_ms,
                true,
                &mut request,
            )
        };

        if err != 0 {
            return Err(self.session.status_error(err));
        }

        let stats = extract_stats(request, self.session.abi);

        // Always free the request, even if extract_stats failed.
        let free_err = unsafe { self.session.lib.dv_infer_free(request) };

        // Return the statistics error first (more informative), then check free.
        let stats = stats?;

        if free_err != 0 {
            return Err(self.session.status_error(free_err));
        }

        Ok(stats)
    }

    /// Submit inference asynchronously.
    ///
    /// Returns an [`InferRequest`] handle immediately without waiting for
    /// the NPU to finish. Call [`InferRequest::wait`] to block until the
    /// result is ready. This enables overlapping CPU preprocessing with
    /// NPU execution — the key building block for pipeline parallelism.
    ///
    /// # Safety contract
    ///
    /// The caller **must not** drop or reallocate this model's tensors
    /// (via [`allocate_tensors`](Self::allocate_tensors)) while the
    /// returned `InferRequest` is still pending. The NPU reads from and
    /// writes to the tensor buffers asynchronously.
    ///
    /// Call [`allocate_tensors`](Self::allocate_tensors) before calling
    /// this method to set up input and output buffers.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ara2::{Session, DEFAULT_TIMEOUT_MS};
    /// # let session = Session::connect()?;
    /// # let endpoints = session.list_endpoints()?;
    /// # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
    /// # model.allocate_tensors(None)?;
    /// // Submit inference — returns immediately
    /// let request = model.submit()?;
    ///
    /// // CPU is free to do other work while the NPU executes
    /// println!("Request #{} submitted", request.request_id()?);
    ///
    /// // Block until the NPU finishes (up to 1000ms)
    /// let stats = request.wait(DEFAULT_TIMEOUT_MS)?;
    /// println!("NPU inference: {:?}", stats.timing.run_time);
    /// # Ok::<(), ara2::Error>(())
    /// ```
    pub fn submit(&mut self) -> Result<InferRequest, Error> {
        // Map guards keep raw-pointer memory mappings alive. For
        // RAW_POINTER blobs the NPU references the mapped pointers
        // throughout execution, so guards are stored in InferRequest
        // and dropped only after wait() or the request's drop.
        let (mut input_blobs, mut output_blobs, map_guards) = self.build_blobs()?;

        let mut request: *mut dv_infer_request = std::ptr::null_mut();

        // SAFETY: the guards for these buffers move into the returned
        // InferRequest, which keeps them valid until it completes.
        unsafe { self.infer_async(&mut input_blobs, &mut output_blobs, &mut request)? };

        if request.is_null() {
            return Err(Error::NullPointer(
                "dv_infer_async returned null request pointer".to_owned(),
            ));
        }

        Ok(InferRequest {
            session: Arc::clone(&self.session),
            ptr: request,
            _shm_guards: shm_guards(self.inputs.iter().chain(self.outputs.iter())),
            _map_guards: map_guards,
        })
    }

    /// Allocate a standalone output buffer set for rebindable inference.
    ///
    /// Returns an [`OutputSet`] whose output tensors match this model's output
    /// sizes and memory type. Pass it to [`Self::submit_with_output_set`] to write
    /// inference outputs into that set instead of the model's own
    /// [`Self::allocate_tensors`]-allocated outputs, decoupling the output buffer
    /// from the model slot.
    ///
    /// `memory` is chosen as in [`Self::allocate_tensors`]: pass
    /// `Some(TensorMemory::DmaBuf)` for zero-copy; `None` allocates heap
    /// (`TensorMemory::Mem`), which has no fd and must be accessed through
    /// `map()`.
    ///
    /// Allocate more sets than pipeline slots so a decoder can hold some sets
    /// while the model keeps inferring into others.
    pub fn allocate_output_set(&self, memory: Option<TensorMemory>) -> Result<OutputSet, Error> {
        let memory = self.resolve_memory(memory)?;
        let tensors = (0..self.n_outputs())
            .map(|i| {
                let size = self.output_size(i);
                let tensor = Tensor::<u8>::new(&[size], Some(memory), None)?;
                let shm = match tensor.memory() {
                    TensorMemory::Shm | TensorMemory::DmaBuf => {
                        Some(Arc::new(self.shmfd_register(&tensor)?))
                    }
                    _ => None,
                };
                Ok(BoundTensor { shm, tensor })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(OutputSet {
            session: Arc::clone(&self.session),
            tensors,
        })
    }

    /// Allocate a pool input tensor set for the rebindable inference path.
    ///
    /// Returns an [`InputSet`] whose input tensors match this model's input
    /// sizes and memory type. Pass it to [`Self::submit_with_io_set`] to read from
    /// an arbitrary pool tensor instead of the model's own input, decoupling
    /// the input DMA-BUF from the model slot.
    ///
    /// `memory` is chosen as in [`Self::allocate_tensors`]: pass
    /// `Some(TensorMemory::DmaBuf)` for zero-copy; `None` allocates heap
    /// (`TensorMemory::Mem`), which has no fd and must be accessed through
    /// `map()`.
    pub fn allocate_input_set(&self, memory: Option<TensorMemory>) -> Result<InputSet, Error> {
        let memory = self.resolve_memory(memory)?;
        let tensors = (0..self.n_inputs())
            .map(|i| {
                // Use CHW shape so the tensor is compatible with HAL's TensorImageRef,
                // matching the layout that allocate_tensors produces for model inputs.
                let shape = self.input_shape(i);
                let tensor = Tensor::<u8>::new(&shape, Some(memory), None)?;
                let shm = match tensor.memory() {
                    TensorMemory::Shm | TensorMemory::DmaBuf => {
                        Some(Arc::new(self.shmfd_register(&tensor)?))
                    }
                    _ => None,
                };
                Ok(BoundTensor { shm, tensor })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(InputSet {
            session: Arc::clone(&self.session),
            tensors,
        })
    }

    /// Submit inference asynchronously, writing outputs into `output_set`.
    ///
    /// Identical to [`Self::submit`] but passes `output_set`'s pre-registered
    /// DMA/SHM descriptors as the output blobs instead of the model's own
    /// [`Self::allocate_tensors`]-allocated outputs. This decouples the output
    /// buffer from the model slot: the caller can cycle a pool of output sets
    /// through a decoder while the model keeps inferring at full concurrency.
    ///
    /// # Safety contract
    ///
    /// The `output_set` must remain alive (and unmodified by another inference)
    /// until the returned [`InferRequest`] is waited or dropped.
    pub fn submit_with_output_set(
        &mut self,
        output_set: &OutputSet,
    ) -> Result<InferRequest, Error> {
        if !Arc::ptr_eq(&self.session, &output_set.session) {
            return Err(Error::UnsupportedLayout(
                "OutputSet was allocated from a different session".to_owned(),
            ));
        }
        let n_out = self.n_outputs();
        if output_set.tensors.len() != n_out {
            return Err(Error::UnsupportedLayout(format!(
                "OutputSet has {} tensors but model expects {n_out}",
                output_set.tensors.len(),
            )));
        }
        for i in 0..n_out {
            let expected = self.output_size(i);
            let got = output_set.tensors[i].tensor.size();
            if got != expected {
                return Err(Error::TensorSizeMismatch { expected, got });
            }
        }
        let mut map_guards: Vec<HostView<'static, u8>> = Vec::new();

        let mut input_blobs = self
            .inputs
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };
                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let mut output_blobs = output_set
            .tensors
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };
                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let mut request: *mut dv_infer_request = std::ptr::null_mut();

        // SAFETY: the guards for these buffers move into the returned
        // InferRequest, which keeps them valid until it completes.
        unsafe { self.infer_async(&mut input_blobs, &mut output_blobs, &mut request)? };

        if request.is_null() {
            return Err(Error::NullPointer(
                "dv_infer_async (with_output_set) returned null request pointer".to_owned(),
            ));
        }

        Ok(InferRequest {
            session: Arc::clone(&self.session),
            ptr: request,
            _shm_guards: shm_guards(self.inputs.iter().chain(output_set.tensors.iter())),
            _map_guards: map_guards,
        })
    }

    /// Submit inference asynchronously using pool-allocated input and output sets.
    ///
    /// Reads from `input_set`'s pre-registered DMA/SHM descriptors and writes
    /// into `output_set`'s, bypassing the model's own `allocate_tensors`-allocated
    /// buffers for both. This fully decouples both I/O buffers from the model slot:
    /// any pool `(input_set, output_set)` pair can be submitted on any slot,
    /// enabling independent input and output DMA-BUF pools sized larger than
    /// the slot count for continuous full-pipeline saturation.
    ///
    /// # Safety contract
    ///
    /// Both `input_set` and `output_set` must remain alive and unmodified by
    /// another thread until the returned [`InferRequest`] is waited or dropped.
    pub fn submit_with_io_set(
        &mut self,
        input_set: &InputSet,
        output_set: &OutputSet,
    ) -> Result<InferRequest, Error> {
        if !Arc::ptr_eq(&self.session, &input_set.session) {
            return Err(Error::UnsupportedLayout(
                "InputSet was allocated from a different session".to_owned(),
            ));
        }
        if !Arc::ptr_eq(&self.session, &output_set.session) {
            return Err(Error::UnsupportedLayout(
                "OutputSet was allocated from a different session".to_owned(),
            ));
        }
        let n_in = self.n_inputs();
        let n_out = self.n_outputs();
        if input_set.tensors.len() != n_in {
            return Err(Error::UnsupportedLayout(format!(
                "InputSet has {} tensors but model expects {n_in}",
                input_set.tensors.len(),
            )));
        }
        if output_set.tensors.len() != n_out {
            return Err(Error::UnsupportedLayout(format!(
                "OutputSet has {} tensors but model expects {n_out}",
                output_set.tensors.len(),
            )));
        }
        for i in 0..n_in {
            let expected = self.input_size(i);
            let got = input_set.tensors[i].tensor.size();
            if got != expected {
                return Err(Error::TensorSizeMismatch { expected, got });
            }
        }
        for i in 0..n_out {
            let expected = self.output_size(i);
            let got = output_set.tensors[i].tensor.size();
            if got != expected {
                return Err(Error::TensorSizeMismatch { expected, got });
            }
        }
        let mut map_guards: Vec<HostView<'static, u8>> = Vec::new();

        let mut input_blobs = input_set
            .tensors
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };
                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let mut output_blobs = output_set
            .tensors
            .iter()
            .map(|tensor| {
                let blob = if tensor.shm.is_none() {
                    let map = tensor.tensor.map()?;
                    let ptr = map.as_ptr() as *mut std::ffi::c_void;
                    map_guards.push(map);
                    (ptr, ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_RAW_POINTER)
                } else {
                    (
                        tensor.desc_ptr() as *mut std::ffi::c_void,
                        ara2_sys::DV_BLOB_TYPE_DV_BLOB_TYPE_SHM_DESCRIPTOR,
                    )
                };
                Ok(dv_blob {
                    handle: blob.0,
                    offset: 0,
                    size: tensor.tensor.size() as u64,
                    blob_type: blob.1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let mut request: *mut dv_infer_request = std::ptr::null_mut();

        // SAFETY: the guards for these buffers move into the returned
        // InferRequest, which keeps them valid until it completes.
        unsafe { self.infer_async(&mut input_blobs, &mut output_blobs, &mut request)? };

        if request.is_null() {
            return Err(Error::NullPointer(
                "dv_infer_async (with_io_set) returned null request pointer".to_owned(),
            ));
        }

        Ok(InferRequest {
            session: Arc::clone(&self.session),
            ptr: request,
            _shm_guards: shm_guards(input_set.tensors.iter().chain(output_set.tensors.iter())),
            _map_guards: map_guards,
        })
    }

    /// Get a mutable reference to an input tensor.
    ///
    /// On a TCP session this is a heap tensor without an fd; use `map()`
    /// rather than `clone_fd()` (see [`Self::allocate_tensors`]).
    pub fn input_tensor(&mut self, idx: usize) -> &mut Tensor<u8> {
        &mut self.inputs[idx].tensor
    }

    /// Get a reference to an output tensor.
    ///
    /// On a TCP session this is a heap tensor without an fd; use `map()`
    /// rather than `clone_fd()` (see [`Self::allocate_tensors`]).
    pub fn output_tensor(&self, idx: usize) -> &Tensor<u8> {
        &self.outputs[idx].tensor
    }

    /// Allocate input and output tensors for this model.
    ///
    /// # Arguments
    /// * `memory` - The memory type to use for tensors. Pass
    ///   `Some(TensorMemory::DmaBuf)` (or `Some(TensorMemory::Shm)`) for
    ///   zero-copy inference: the tensors are registered with the proxy and
    ///   the NPU reads and writes them in place. `None` allocates heap
    ///   (`TensorMemory::Mem`), which is copied through the proxy socket on
    ///   every inference. On a TCP session, which cannot pass file
    ///   descriptors, an explicit `Shm` or `DmaBuf` fails with
    ///   [`Error::FdPassingUnavailable`].
    ///
    /// Input tensors are allocated with CHW shape `[channels, height, width]`
    /// to enable zero-copy preprocessing with HAL's `TensorImageRef`.
    /// Output tensors use flat shape since they may have padding or
    /// different element sizes.
    ///
    /// # Tensors on TCP sessions
    ///
    /// Tensors allocated by this client on a session without fd passing
    /// (`Session::supports_fd_passing()` is false, i.e. TCP) are heap memory,
    /// not DMA-BUF. They have no file descriptor, so `clone_fd()` on them
    /// fails and they cannot be handed to the HAL by fd (zero-copy
    /// preprocessing, `TensorDyn::from_fd`). Check `tensor.memory()`, and read
    /// and write such tensors through `map()`. Zero-copy fd sharing needs a
    /// UNIX-socket session.
    pub fn allocate_tensors(&mut self, memory: Option<TensorMemory>) -> Result<(), Error> {
        let memory = self.resolve_memory(memory)?;
        self.inputs = (0..self.n_inputs())
            .map(|i| {
                // Allocate with CHW shape for compatibility with HAL TensorImageRef
                let shape = self.input_shape(i);
                let tensor = Tensor::<u8>::new(&shape, Some(memory), None)?;
                let shm = match tensor.memory() {
                    TensorMemory::Shm | TensorMemory::DmaBuf => {
                        Some(Arc::new(self.shmfd_register(&tensor)?))
                    }
                    _ => None,
                };
                Ok(BoundTensor { shm, tensor })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.outputs = (0..self.n_outputs())
            .map(|i| {
                // Use the actual size from the model, not computed from shape
                let size = self.output_size(i);
                let tensor = Tensor::<u8>::new(&[size], Some(memory), None)?;
                let shm = match tensor.memory() {
                    TensorMemory::Shm | TensorMemory::DmaBuf => {
                        Some(Arc::new(self.shmfd_register(&tensor)?))
                    }
                    _ => None,
                };
                Ok(BoundTensor { shm, tensor })
            })
            .collect::<Result<Vec<_>, Error>>()?;

        Ok(())
    }

    fn resolve_memory(&self, memory: Option<TensorMemory>) -> Result<TensorMemory, Error> {
        resolve_memory_for(self.session.supports_fd_passing(), memory)
    }

    /// Register a tensor's file descriptor with the proxy for zero-copy
    /// transfers.
    fn shmfd_register(&self, tensor: &Tensor<u8>) -> Result<ShmRegistration, Error> {
        if !self.session.supports_fd_passing() {
            return Err(Error::FdPassingUnavailable);
        }
        let mut desc: *mut dv_shm_descriptor = std::ptr::null_mut();
        match tensor.memory() {
            TensorMemory::Shm | TensorMemory::DmaBuf => {}
            other => {
                return Err(Error::UnsupportedLayout(format!(
                    "shmfd_register only supports Shm or DmaBuf memory, got {other:?}"
                )));
            }
        }
        let fd = tensor
            .clone_fd()
            .map_err(|e| Error::UnsupportedLayout(format!("clone_fd failed: {e}")))?;

        let result = unsafe {
            self.session.lib.dv_shmfd_register(
                self.session.ptr,
                fd.as_raw_fd(),
                tensor.size() as u32,
                0,
                0,
                &mut desc,
            )
        };

        if result != 0 {
            return Err(self.session.status_error(result));
        }

        let desc = std::ptr::NonNull::new(desc)
            .ok_or_else(|| Error::NullPointer("shmfd_register returned null".to_string()))?;

        debug!(
            "shmfd_register {:?} fd {:?} => {:?}",
            tensor.memory(),
            fd,
            unsafe { *desc.as_ptr() }
        );

        Ok(ShmRegistration {
            session: Arc::clone(&self.session),
            desc,
        })
    }

    fn fields(&self) -> crate::raw::ModelFields {
        // SAFETY: `self.ptr` is a live model handle from `self.session`'s library.
        unsafe { crate::raw::model_fields(self.session.abi, self.ptr) }
    }

    /// The model format version the model was compiled to: 2.0.0.0 for
    /// DVAPI 1.x runtimes, 3.0.0.0 for 3.x. Its major is what
    /// [`crate::read_model_format`] reads from the file.
    pub fn version(&self) -> crate::Version {
        crate::version::from_raw(self.fields().version)
    }

    /// The name given when the model was loaded, if any.
    pub fn name(&self) -> Option<String> {
        crate::telemetry::c_string(self.fields().name)
    }

    /// The kind of model the runtime reports.
    pub fn model_type(&self) -> ModelType {
        ModelType::from_raw(self.fields().model_type, self.session.abi)
    }

    /// Get the number of input tensors for this model.
    pub fn n_inputs(&self) -> usize {
        self.fields().num_inputs
    }

    /// Get the shape of an input tensor.
    pub fn input_shape(&self, idx: usize) -> [usize; 3] {
        let input = unsafe { self.fields().input_param.add(idx) };
        unsafe {
            [
                (*input).nch as usize,
                (*input).height as usize,
                (*input).width as usize,
            ]
        }
    }

    /// Get the quantization parameters for an input tensor.
    pub fn input_quants(&self, idx: usize) -> InputQuantization {
        self.input_info(idx).quant
    }

    /// Get the preprocessing parameters for an input tensor.
    pub fn input_preprocess(&self, idx: usize) -> InputPreprocess {
        self.input_info(idx).preprocess
    }

    /// Get detailed information about an input tensor.
    pub fn input_info(&self, idx: usize) -> InputTensor {
        let input = unsafe { self.fields().input_param.add(idx) };

        let params = unsafe { (*input).preprocess_param };

        // Safe per-channel mean/scale arrays: the C FFI exposes these as
        // pointers that may be null when nch > 3. Compute once under a
        // single null guard and reuse for both the debug log and the
        // struct construction so the log cannot UB on a null pointer.
        let (mean_arr, scale_arr) = unsafe {
            if (*input).nch as usize <= 3 && !(*params).mean.is_null() && !(*params).scale.is_null()
            {
                let m = std::slice::from_raw_parts((*params).mean, 3);
                let s = std::slice::from_raw_parts((*params).scale, 3);
                ([m[0], m[1], m[2]], [s[0], s[1], s[2]])
            } else {
                ([0.0; 3], [1.0; 3])
            }
        };

        unsafe {
            debug!(
                "input_{} qn: {:?} scale: {:?} mean: {:?} is_signed: {:?}",
                idx,
                (*params).qn,
                scale_arr,
                mean_arr,
                (*params).is_signed
            )
        };

        unsafe {
            InputTensor {
                layer_id: (*input).layer_id,
                blob_id: (*input).blob_id,
                layer_name: std::ffi::CStr::from_ptr((*input).layer_name)
                    .to_string_lossy()
                    .into_owned(),
                blob_name: std::ffi::CStr::from_ptr((*input).blob_name)
                    .to_string_lossy()
                    .into_owned(),
                layer_type: std::ffi::CStr::from_ptr((*input).layer_type)
                    .to_string_lossy()
                    .into_owned(),
                layout: std::ffi::CStr::from_ptr((*input).layout)
                    .to_string_lossy()
                    .into_owned(),
                size: (*input).size as usize,
                width: (*input).width as usize,
                height: (*input).height as usize,
                nch: (*input).nch as usize,
                bpp: (*input).bpp as usize,
                batch_size: (*input).batch_size as usize,
                quant: InputQuantization {
                    qn: (*params).qn,
                    offset: (*params).offset,
                    is_signed: (*params).is_signed,
                    qmode: (*params).qmode,
                },
                preprocess: InputPreprocess {
                    mean: mean_arr,
                    scale: scale_arr,
                    bgr_to_rgb: (*params).bgr_to_rgb,
                    aspect_resize: (*params).aspect_resize,
                    mirror: (*params).mirror,
                    center_crop: (*params).center_crop,
                },
            }
        }
    }

    /// Get the number of output tensors for this model.
    pub fn n_outputs(&self) -> usize {
        self.fields().num_outputs
    }

    /// The fields of output parameter `idx`, read at the loaded library's
    /// layout.
    fn output_param(&self, idx: usize) -> crate::raw::OutputFields {
        // SAFETY: `self.ptr` is a live model handle, and callers index
        // within `num_outputs`, which the library sized the array to.
        unsafe { crate::raw::output_fields(self.session.abi, self.ptr, idx) }
    }

    /// Get the shape of an output tensor.
    pub fn output_shape(&self, idx: usize) -> [usize; 3] {
        let output = self.output_param(idx);
        [
            output.nch as usize,
            output.height as usize,
            output.width as usize,
        ]
    }

    /// Get the size in bytes of an output tensor (as specified by the model).
    pub fn output_size(&self, idx: usize) -> usize {
        let output = self.output_param(idx);
        output.size as usize
    }

    /// Get the size in bytes of an input tensor (as specified by the model).
    pub fn input_size(&self, idx: usize) -> usize {
        let input = unsafe { self.fields().input_param.add(idx) };
        unsafe { (*input).size as usize }
    }

    /// Get the bytes per pixel (element size) for an output tensor.
    /// Returns 1 for int8/uint8, 2 for int16/uint16, 4 for float32, etc.
    pub fn output_bpp(&self, idx: usize) -> usize {
        let output = self.output_param(idx);
        output.bpp as usize
    }

    /// Get the bytes per pixel (element size) for an input tensor.
    pub fn input_bpp(&self, idx: usize) -> usize {
        let input = unsafe { self.fields().input_param.add(idx) };
        unsafe { (*input).bpp as usize }
    }

    /// Dequantize an output tensor to f32.
    ///
    /// Reads the quantized output at `idx` and writes dequantized f32 values
    /// into `tensor`. The tensor must be pre-allocated with `C * H * W`
    /// f32 elements.
    ///
    /// Supported tensor element sizes: 1 byte (uint8/int8) and 2 bytes
    /// (uint16/int16). Other bpp values return
    /// [`Error::UnsupportedTypeSize`].
    ///
    /// The dequantization formula is `(raw - offset) * scale`, where the
    /// effective scale and offset are derived from the model's `qmode` via
    /// [`OutputQuantization::effective`]. Currently only qmode 9 is
    /// supported; other modes return [`Error::UnsupportedQmode`].
    pub fn dequantize(&self, idx: usize, tensor: &Tensor<f32>) -> Result<(), Error> {
        let output = self.output_tensor(idx);
        let quant = self.output_quants(idx)?;
        let qmode = self.input_quants(0).qmode;
        let (scale, offset) = quant.effective(qmode)?;
        let bpp = self.output_bpp(idx);

        let mut tensor_map = tensor.map()?;
        let output_map = output.map()?;
        let src = output_map.as_slice();
        let dst = tensor_map.as_mut_slice();

        // Reject unsupported element sizes early so the length check below
        // has a well-defined expected byte count. Only 1- and 2-byte
        // elements are implemented.
        if !matches!(bpp, 1 | 2) {
            return Err(Error::UnsupportedTypeSize(bpp));
        }

        // Up-front length check: every branch below assumes
        // src.len() == dst.len() * bpp. Without this check a mismatch
        // would panic inside the parallel loop on out-of-bounds indexing.
        let expected = dst
            .len()
            .checked_mul(bpp)
            .ok_or(Error::TensorSizeMismatch {
                expected: usize::MAX,
                got: src.len(),
            })?;
        if src.len() != expected {
            return Err(Error::TensorSizeMismatch {
                expected,
                got: src.len(),
            });
        }

        match (bpp, quant.is_signed) {
            (1, false) => {
                dst.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = dequant_u8(src[i], offset, scale);
                });
            }
            (1, true) => {
                dst.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = dequant_i8(src[i], offset, scale);
                });
            }
            (2, false) => {
                dst.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = dequant_u16_le(src[2 * i], src[2 * i + 1], offset, scale);
                });
            }
            (2, true) => {
                dst.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = dequant_i16_le(src[2 * i], src[2 * i + 1], offset, scale);
                });
            }
            // bpp already validated above.
            _ => unreachable!(),
        }

        Ok(())
    }

    /// Get the quantization parameters for an output tensor.
    pub fn output_quants(&self, idx: usize) -> Result<OutputQuantization, Error> {
        Ok(self.output_info(idx)?.quant)
    }

    /// Get detailed information about an output tensor.
    pub fn output_info(&self, idx: usize) -> Result<OutputTensor, Error> {
        let output = self.output_param(idx);

        let params = output.postprocess_param;
        unsafe {
            debug!(
                "output_{} qn: {:?} scale: {:?} offset: {:?} is_signed: {:?}",
                idx,
                (*params).qn,
                (*params).output_scale,
                (*params).offset,
                (*params).is_signed
            )
        };

        unsafe {
            Ok(OutputTensor {
                layer_id: output.layer_id,
                blob_id: output.blob_id,
                fused_parent_id: output.fused_parent_id,
                layer_name: std::ffi::CStr::from_ptr(output.layer_name)
                    .to_string_lossy()
                    .into_owned(),
                blob_name: std::ffi::CStr::from_ptr(output.blob_name)
                    .to_string_lossy()
                    .into_owned(),
                layer_fused_parent_name: std::ffi::CStr::from_ptr(output.layer_fused_parent_name)
                    .to_string_lossy()
                    .into_owned(),
                layer_type: std::ffi::CStr::from_ptr(output.layer_type)
                    .to_string_lossy()
                    .into_owned(),
                layout: std::ffi::CStr::from_ptr(output.layout)
                    .to_string_lossy()
                    .into_owned(),
                size: output.size as usize,
                width: output.width as usize,
                height: output.height as usize,
                nch: output.nch as usize,
                bpp: output.bpp as usize,
                num_classes: output.num_classes as usize,
                layer_output_type: output.layer_output_type.try_into()?,
                max_dynamic_id: output.max_dynamic_id,
                quant: OutputQuantization {
                    qn: (*params).qn,
                    offset: (*params).offset,
                    is_signed: (*params).is_signed,
                },
            })
        }
    }
}

/// The memory to allocate for `memory` on a session that can (or cannot)
/// pass file descriptors. `None` is heap on every transport. Without fd
/// passing, an explicit `Shm` or `DmaBuf` is refused before anything is
/// allocated.
fn resolve_memory_for(
    fd_passing: bool,
    memory: Option<TensorMemory>,
) -> Result<TensorMemory, Error> {
    match memory {
        None => Ok(TensorMemory::Mem),
        Some(TensorMemory::Shm | TensorMemory::DmaBuf) if !fd_passing => {
            Err(Error::FdPassingUnavailable)
        }
        Some(memory) => Ok(memory),
    }
}

/// Extract [`InferenceStats`] from a completed inference request.
///
/// # Safety
///
/// The `request` pointer must be non-null and point to a valid, completed
/// `dv_infer_request`.
///
/// # Errors
///
/// Returns [`Error::NullPointer`] if the `stats` field is null, which
/// indicates the C library did not populate statistics (e.g., statistics
/// were not enabled).
fn extract_stats(request: *mut dv_infer_request, abi: crate::Abi) -> Result<InferenceStats, Error> {
    // SAFETY: `request` is a completed request from the library.
    let stats = unsafe { (*request).stats };
    if stats.is_null() {
        return Err(Error::NullPointer(
            "dv_infer_request.stats is null — inference statistics unavailable".to_owned(),
        ));
    }
    // SAFETY: `stats` is non-null and owned by the request.
    Ok(crate::telemetry::inference_stats(unsafe { &*stats }, abi))
}

/// A pending asynchronous inference request.
///
/// Created by [`Model::submit`]. Call [`wait`](Self::wait) to block until
/// the NPU finishes and retrieve inference statistics.
///
/// The underlying C request is freed automatically on drop via
/// `dv_infer_free`. A request still pending when it is dropped is waited
/// for first, for up to `MAX_DROP_WAITS` waits of [`DEFAULT_TIMEOUT_MS`]
/// each (about 4 s), and then freed; freeing an in-flight request leaves
/// the model unable to accept the next submit. If it is still pending after
/// that, its shared-memory and DMA-BUF registrations are leaked rather than
/// released.
///
/// # Thread safety
///
/// `InferRequest` is [`Send`] — it can be moved to another thread and
/// waited on there. This enables patterns like submitting from a
/// preprocessing thread and waiting from a postprocessing thread.
///
/// # Ownership
///
/// The `InferRequest` borrows the model's tensor buffers. The caller must
/// keep the originating [`Model`] alive (and must not call
/// [`allocate_tensors`](Model::allocate_tensors)) until this request is
/// consumed by [`wait`](Self::wait) or dropped. Shared-memory and DMA-BUF
/// registrations are kept alive by the request itself.
///
/// # Example
///
/// ```no_run
/// # use ara2::{Session, DEFAULT_TIMEOUT_MS};
/// # let session = Session::connect()?;
/// # let endpoints = session.list_endpoints()?;
/// # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
/// # model.allocate_tensors(None)?;
/// let request = model.submit()?;
/// let id = request.request_id()?;
///
/// // Do preprocessing for the next frame while NPU is busy...
///
/// let stats = request.wait(DEFAULT_TIMEOUT_MS)?;
/// println!("Request {id}: NPU={:?}", stats.timing.run_time);
/// # Ok::<(), ara2::Error>(())
/// ```
pub struct InferRequest {
    session: Arc<SessionInner>,
    ptr: *mut dv_infer_request,
    /// Registrations of every tensor this request reads or writes; held so
    /// dropping their owners cannot unregister them mid-inference.
    _shm_guards: Vec<Arc<ShmRegistration>>,
    /// Keeps raw-pointer memory mappings alive until the request completes.
    /// For `RAW_POINTER` blobs the NPU references the mapped pointers
    /// throughout execution, so these guards must not be dropped until
    /// after `wait()` or the request's drop.
    _map_guards: Vec<HostView<'static, u8>>,
}

// Safety: The C library is internally synchronized for inference
// request operations. InferRequest is Send (movable between threads)
// but not Sync (not shared). The pointer is only used through the
// library handle. See `request_id()` docs for thread-safety notes
// on `dv_infer_get_req_id`.
unsafe impl Send for InferRequest {}

impl InferRequest {
    /// Block until this inference request completes and return statistics.
    ///
    /// Consumes the request handle — the underlying C object is freed
    /// after extracting statistics. Calling `wait` a second time
    /// is not possible since `self` is moved.
    ///
    /// # On error
    ///
    /// Because `wait` takes `self` by value, any error (including timeout)
    /// drops the `InferRequest`. The drop blocks for up to about 4 s more
    /// while it waits for the in-flight request to finish, then frees it.
    /// If you need longer wait times, increase
    /// `timeout_ms` rather than retrying — the timeout applies per poll
    /// iteration, not cumulatively.
    ///
    /// # Arguments
    ///
    /// * `timeout_ms` - Maximum time in milliseconds to wait per poll
    ///   iteration. Use [`DEFAULT_TIMEOUT_MS`] for the default (1000 ms).
    ///   Increase for large models that take longer to execute.
    ///
    /// # Errors
    ///
    /// - [`Error::Ara2`] — the wait call itself failed (e.g., timeout
    ///   expired). Dropping the request then waits up to about 4 s for it
    ///   to finish before freeing it.
    /// - [`Error::InferenceFailed`] — the NPU reported a failure
    /// - [`Error::InferenceNotCompleted`] — the request reached an
    ///   unexpected terminal state (e.g., UNKNOWN)
    /// - [`Error::NullPointer`] — the C API returned a null pointer
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ara2::{Session, DEFAULT_TIMEOUT_MS};
    /// # let session = Session::connect()?;
    /// # let endpoints = session.list_endpoints()?;
    /// # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
    /// # model.allocate_tensors(None)?;
    /// let request = model.submit()?;
    /// let stats = request.wait(DEFAULT_TIMEOUT_MS)?;
    /// println!("Inference took {:?}", stats.timing.run_time);
    /// # Ok::<(), ara2::Error>(())
    /// ```
    pub fn wait(self, timeout_ms: i32) -> Result<InferenceStats, Error> {
        let mut completed: *mut dv_infer_request = std::ptr::null_mut();
        let mut list = [self.ptr];

        // Loop until the request reaches a terminal state (COMPLETED,
        // FAILED, or UNKNOWN). The C API's `dv_infer_wait_for_completion`
        // returns whenever a request's status changes, which may be an
        // intermediate transition (e.g., QUEUED → RUNNING). We re-call
        // with the same timeout each iteration — the proxy tracks
        // elapsed time internally.
        loop {
            let session = &*self.session;
            let (sp, lp) = (session.ptr, list.as_mut_ptr());
            // SAFETY: `ptr` is valid until dv_infer_free in drop and `list`
            // holds only that request.
            unsafe {
                match &session.vlib {
                    VersionLib::V1_3(v) if v.dv_infer_wait_for_completion_s.is_ok() => {
                        status_result(
                            session,
                            v.dv_infer_wait_for_completion_s(sp, lp, 1, timeout_ms, &mut completed)
                                .into(),
                        )?
                    }
                    VersionLib::V3_0(v) if v.dv_infer_wait_for_completion_e.is_ok() => {
                        status_result(
                            session,
                            v.dv_infer_wait_for_completion_e(sp, lp, 1, timeout_ms, &mut completed)
                                .into(),
                        )?
                    }
                    // A forced ARA2_ABI can load a library lacking the detailed symbols.
                    _ => session.check(session.lib.dv_infer_wait_for_completion(
                        sp,
                        lp,
                        1,
                        timeout_ms,
                        &mut completed,
                    ))?,
                }
            }

            // Use the `completed` out-parameter to read status — this is
            // the request whose state actually changed, as documented by
            // the C API.
            if completed.is_null() {
                return Err(Error::NullPointer(
                    "dv_infer_wait_for_completion returned null completed pointer".to_owned(),
                ));
            }

            let status = unsafe { (*completed).status };
            match status {
                DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_COMPLETED => {
                    return extract_stats(completed, self.session.abi);
                    // Drop runs here, calling dv_infer_free
                }
                DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_FAILED => {
                    return Err(Error::InferenceFailed);
                }
                DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_QUEUED
                | DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_RUNNING => {
                    // Intermediate status — loop and wait for terminal state.
                }
                _ => {
                    // UNKNOWN or any unexpected status — treat as terminal error
                    // to avoid infinite loops.
                    return Err(Error::InferenceNotCompleted(status));
                }
            }
        }
    }

    /// Get the proxy-assigned request ID for log correlation.
    ///
    /// Each submitted inference request is assigned a unique ID by the
    /// proxy service. This can be used to correlate client-side events
    /// with proxy-side logs (e.g., `journalctl -u ara2`).
    ///
    /// # Thread safety
    ///
    /// The underlying C function `dv_infer_get_req_id` is documented as
    /// not thread-safe. Although `InferRequest` is [`Send`], it is not
    /// [`Sync`], so a single request cannot be shared across threads.
    /// Calling `request_id()` on *different* `InferRequest` handles from
    /// different threads is safe in practice (the C function reads from
    /// per-request state, not global state).
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ara2::Session;
    /// # let session = Session::connect()?;
    /// # let endpoints = session.list_endpoints()?;
    /// # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
    /// # model.allocate_tensors(None)?;
    /// let request = model.submit()?;
    /// println!("Submitted request #{}", request.request_id()?);
    /// # Ok::<(), ara2::Error>(())
    /// ```
    pub fn request_id(&self) -> Result<u64, Error> {
        let mut req_id: u64 = 0;
        let err = unsafe { self.session.lib.dv_infer_get_req_id(self.ptr, &mut req_id) };
        if err != 0 {
            return Err(self.session.status_error(err));
        }
        Ok(req_id)
    }
}

/// Upper bound on `dv_infer_wait_for_completion` calls when a request that
/// is still pending is dropped.
const MAX_DROP_WAITS: usize = 4;

impl InferRequest {
    fn is_pending(&self) -> bool {
        // SAFETY: `ptr` stays valid until dv_infer_free in `drop`; this is
        // the same status read `wait()` performs.
        let status = unsafe { (*self.ptr).status };
        status == DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_QUEUED
            || status == DV_INFERENCE_STATUS_DV_INFERENCE_STATUS_RUNNING
    }
}

impl Drop for InferRequest {
    fn drop(&mut self) {
        // The proxy may still be using the registered buffers of a request
        // that has not finished, and unregistering them mid-flight crashes
        // the proxy. A request with heap buffers must finish too: freeing
        // it while queued leaves the model busy for the next submit. Give
        // the request a bounded chance to finish; if it does not, leak any
        // registrations rather than release them. The heap `_map_guards`
        // drop with the request after dv_infer_free.
        let mut list = [self.ptr];
        let mut completed: *mut dv_infer_request = std::ptr::null_mut();
        for _ in 0..MAX_DROP_WAITS {
            if !self.is_pending() {
                break;
            }
            // SAFETY: `ptr` is valid until dv_infer_free below and `list`
            // holds only that request.
            let err = unsafe {
                self.session.lib.dv_infer_wait_for_completion(
                    self.session.ptr,
                    list.as_mut_ptr(),
                    1,
                    DEFAULT_TIMEOUT_MS,
                    &mut completed,
                )
            };
            if err != 0 {
                break;
            }
        }
        if !self._shm_guards.is_empty() && self.is_pending() {
            let guards = std::mem::take(&mut self._shm_guards);
            log::warn!(
                "request did not finish within the drop timeout; leaking {} \
                 shared-memory registrations so the proxy is not left using \
                 unmapped buffers",
                guards.len()
            );
            std::mem::forget(guards);
        }
        // SAFETY: `ptr` came from dv_infer_async and is freed exactly once.
        unsafe {
            self.session.lib.dv_infer_free(self.ptr);
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe {
            self.session.lib.dv_model_unload(self.ptr);
        }
    }
}

/// A pre-allocated set of output tensors for rebindable zero-copy inference.
///
/// Created by [`Model::allocate_output_set`] and passed to
/// [`Model::submit_with_output_set`] to write outputs into a buffer decoupled
/// from the model slot. Allocate more sets than pipeline slots so a decoder can
/// hold some sets while the model keeps inferring into others.
pub struct OutputSet {
    session: Arc<SessionInner>,
    tensors: Vec<BoundTensor>,
}

impl OutputSet {
    /// Reference to the output tensor at `idx`.
    ///
    /// A heap tensor without an fd when the set came from a TCP session; see
    /// [`Model::allocate_tensors`].
    pub fn output_tensor(&self, idx: usize) -> &Tensor<u8> {
        &self.tensors[idx].tensor
    }

    /// Number of output tensors in this set.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if this set contains no output tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// A pre-allocated, pre-registered set of input tensors for the rebindable
/// inference path.
///
/// Analogous to [`OutputSet`]: allocate a pool of these (more than
/// pipeline slots) with [`Model::allocate_input_set`] and pass one per
/// submission to [`Model::submit_with_io_set`]. This decouples the input
/// DMA-BUF from the model slot so any slot can read from any pool tensor,
/// enabling full GPU zero-copy preprocessing alongside output rebinding.
pub struct InputSet {
    session: Arc<SessionInner>,
    tensors: Vec<BoundTensor>,
}

impl InputSet {
    /// Reference to the input tensor at `idx`.
    ///
    /// A heap tensor without an fd when the set came from a TCP session; see
    /// [`Model::allocate_tensors`].
    pub fn input_tensor(&self, idx: usize) -> &Tensor<u8> {
        &self.tensors[idx].tensor
    }

    /// Number of input tensors in this set.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if this set contains no input tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Detailed information about an input tensor from the model.
#[derive(Debug)]
pub struct InputTensor {
    /// Layer identifier within the model graph.
    pub layer_id: i32,
    /// Blob identifier within the layer.
    pub blob_id: i32,
    /// Layer name from the model.
    pub layer_name: String,
    /// Blob name from the model.
    pub blob_name: String,
    /// Layer type (e.g., "Input").
    pub layer_type: String,
    /// Data layout string (e.g., "NCHW", "NHWC").
    pub layout: String,
    /// Total size in bytes.
    pub size: usize,
    /// Width in pixels/elements.
    pub width: usize,
    /// Height in pixels/elements.
    pub height: usize,
    /// Number of channels.
    pub nch: usize,
    /// Bytes per pixel/element.
    pub bpp: usize,
    /// Batch size.
    pub batch_size: usize,
    /// Quantization parameters.
    pub quant: InputQuantization,
    /// Image preprocessing parameters.
    pub preprocess: InputPreprocess,
}

/// Detailed information about an output tensor from the model.
#[derive(Debug)]
pub struct OutputTensor {
    /// Layer identifier within the model graph.
    pub layer_id: i32,
    /// Blob identifier within the layer.
    pub blob_id: i32,
    /// Fused parent layer identifier.
    pub fused_parent_id: i32,
    /// Layer name from the model.
    pub layer_name: String,
    /// Blob name from the model.
    pub blob_name: String,
    /// Fused parent layer name.
    pub layer_fused_parent_name: String,
    /// Layer type (e.g., "Convolution", "Pooling").
    pub layer_type: String,
    /// Data layout string (e.g., "NCHW", "NHWC").
    pub layout: String,
    /// Total size in bytes.
    pub size: usize,
    /// Width in elements.
    pub width: usize,
    /// Height in elements.
    pub height: usize,
    /// Number of channels.
    pub nch: usize,
    /// Bytes per element (1 for int8/uint8, 2 for int16, 4 for float32).
    pub bpp: usize,
    /// Number of classification classes (if applicable).
    pub num_classes: usize,
    /// The type of output produced by this layer.
    pub layer_output_type: ModelOutputType,
    /// Maximum dynamic identifier.
    pub max_dynamic_id: i32,
    /// Quantization parameters.
    pub quant: OutputQuantization,
}

/// Input tensor quantization parameters.
///
/// For all supported models today (qmode 9, asymmetric), `qn` is the
/// per-tensor scale factor and `offset` is the integer zero-point.
/// Per-channel preprocessing (mean/std normalization, BGR-to-RGB) lives
/// on [`InputPreprocess`], queried separately.
#[derive(Debug, Copy, Clone)]
pub struct InputQuantization {
    /// Per-tensor quantization scale (qmode 9: direct scale; other qmodes: 1/scale).
    pub qn: f32,
    /// Integer zero-point (asymmetric quantization).
    pub offset: i32,
    /// Whether the tensor uses signed storage (`i8`/`i16` vs `u8`/`u16`).
    pub is_signed: bool,
    /// Kinara quantization mode. `9` = asymmetric (the only production-tested mode).
    pub qmode: i32,
}

/// Image preprocessing parameters for an input tensor.
///
/// These describe how the compiler expects float image data to be
/// normalized before quantization: `(pixel - mean[c]) * scale[c]`. They
/// are independent of the quantization parameters on [`InputQuantization`].
#[derive(Debug, Copy, Clone)]
pub struct InputPreprocess {
    /// Per-channel normalization mean (RGB ordering after any BGR→RGB swap).
    pub mean: [f32; 3],
    /// Per-channel normalization scale.
    pub scale: [f32; 3],
    /// Whether the compiler inserted a BGR→RGB swap before normalization.
    pub bgr_to_rgb: bool,
    /// Whether aspect-ratio preserving resize is applied.
    pub aspect_resize: bool,
    /// Whether horizontal mirroring is applied.
    pub mirror: bool,
    /// Whether center-cropping is applied.
    pub center_crop: bool,
}

/// Output tensor quantization parameters (qmode 9 semantics).
#[derive(Debug, Clone, Copy)]
pub struct OutputQuantization {
    /// Per-tensor quantization scale.
    pub qn: f32,
    /// Integer zero-point.
    pub offset: i32,
    /// Whether the tensor uses signed storage.
    pub is_signed: bool,
}

impl OutputQuantization {
    /// Return the normalized `(scale, offset)` pair for dequantization.
    ///
    /// The Kinara DVM format documents different dequantization formulas
    /// per quantization mode (see `dv_model_input_preprocess_param` docs
    /// in the C header). This helper normalizes them:
    ///
    /// - **qmode 9** (asymmetric, production default): returns `(qn, offset)`
    ///   directly. Dequantized value = `(raw - offset) * scale`.
    /// - **Other qmodes**: returns [`Error::UnsupportedQmode`]. Support
    ///   will be added only when a testable model using that qmode is
    ///   available.
    pub fn effective(&self, qmode: i32) -> Result<(f32, i32), Error> {
        match qmode {
            9 => Ok((self.qn, self.offset)),
            other => Err(Error::UnsupportedQmode(other)),
        }
    }
}

/// Dequantize a single unsigned-byte quantized value.
#[inline]
fn dequant_u8(raw: u8, offset: i32, scale: f32) -> f32 {
    (raw as i32 - offset) as f32 * scale
}

/// Dequantize a single signed-byte quantized value.
///
/// The raw buffer is `&[u8]` at the C FFI boundary; for signed outputs
/// we reinterpret each byte as `i8` before the offset subtraction.
#[inline]
fn dequant_i8(raw: u8, offset: i32, scale: f32) -> f32 {
    (raw as i8 as i32 - offset) as f32 * scale
}

/// Dequantize a single unsigned-16-bit quantized value from two
/// little-endian bytes.
#[inline]
fn dequant_u16_le(lo: u8, hi: u8, offset: i32, scale: f32) -> f32 {
    (u16::from_le_bytes([lo, hi]) as i32 - offset) as f32 * scale
}

/// Dequantize a single signed-16-bit quantized value from two
/// little-endian bytes.
#[inline]
fn dequant_i16_le(lo: u8, hi: u8, offset: i32, scale: f32) -> f32 {
    (i16::from_le_bytes([lo, hi]) as i32 - offset) as f32 * scale
}

/// The type of output produced by a model layer.
#[derive(Debug)]
pub enum ModelOutputType {
    /// Per-class scores over the whole input.
    Classification = 0,
    /// Boxes, scores and classes.
    Detection = 1,
    /// Per-pixel class map.
    SemanticSegmentation = 2,
    /// An output the model does not label further; interpret it from the
    /// shape and the `.dvm` metadata.
    Raw = 3,
}

impl TryFrom<DV_LAYER_OUTPUT_TYPE> for ModelOutputType {
    type Error = Error;

    fn try_from(value: DV_LAYER_OUTPUT_TYPE) -> Result<Self, Error> {
        match value {
            ara2_sys::DV_LAYER_OUTPUT_TYPE_DV_LAYER_OUTPUT_TYPE_CLASSIFICATION => {
                Ok(ModelOutputType::Classification)
            }
            ara2_sys::DV_LAYER_OUTPUT_TYPE_DV_LAYER_OUTPUT_TYPE_DETECTION => {
                Ok(ModelOutputType::Detection)
            }
            ara2_sys::DV_LAYER_OUTPUT_TYPE_DV_LAYER_OUTPUT_TYPE_SEMANTIC_SEGMENTATION => {
                Ok(ModelOutputType::SemanticSegmentation)
            }
            ara2_sys::DV_LAYER_OUTPUT_TYPE_DV_LAYER_OUTPUT_TYPE_RAW => Ok(ModelOutputType::Raw),
            _ => Err(Error::UnknownLayerOutputType(value)),
        }
    }
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<OutputSet>;
    let _ = assert_send_sync::<InputSet>;
};

#[cfg(test)]
mod tests {
    use super::{DEFAULT_TIMEOUT_MS, Model, ModelType};
    use crate::{Abi, Error};
    use edgefirst_tensor::{TensorMapTrait as _, TensorMemory, TensorTrait as _};

    /// The fd-registration tests below need a session that can pass file
    /// descriptors. On any other session they check the refusal instead.
    fn fd_passing_or_refused(session: &crate::Session, model: &mut Model) -> bool {
        if session.supports_fd_passing() {
            return true;
        }
        assert!(matches!(
            model.allocate_tensors(Some(TensorMemory::DmaBuf)),
            Err(Error::FdPassingUnavailable)
        ));
        eprintln!("session cannot pass file descriptors; checked the refusal only");
        false
    }

    /// Number of file descriptors the running proxy holds. The proxy keeps
    /// one per registered buffer, so a leak shows up here.
    fn proxy_fd_count() -> usize {
        let proxy = crate::discover()
            .expect("discover")
            .into_iter()
            .next()
            .expect("a running proxy");
        std::fs::read_dir(format!("/proc/{}/fd", proxy.pid))
            .expect("reading the proxy's fds needs root")
            .count()
    }

    #[test]
    fn shm_registrations_are_released() {
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        if !fd_passing_or_refused(&session, &mut model) {
            return;
        }
        model.allocate_tensors(Some(TensorMemory::DmaBuf)).unwrap();
        model.run().unwrap();
        let before = proxy_fd_count();

        for _ in 0..50 {
            model.allocate_tensors(Some(TensorMemory::DmaBuf)).unwrap();
            model.run().unwrap();
            drop(
                model
                    .allocate_output_set(Some(TensorMemory::DmaBuf))
                    .unwrap(),
            );
            drop(model.allocate_input_set(Some(TensorMemory::Shm)).unwrap());
        }
        let after = proxy_fd_count();
        eprintln!("proxy fds: before={before} after={after}");
        assert!(
            after <= before + 4,
            "proxy fds grew from {before} to {after}"
        );

        // Heap tensors register nothing.
        model.allocate_tensors(None).unwrap();
        model.run().unwrap();
        assert!(proxy_fd_count() <= after);
    }

    #[test]
    fn dmabuf_request_dropped_before_completion_is_safe() {
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        if !fd_passing_or_refused(&session, &mut model) {
            return;
        }
        let proxy_pid = crate::discover().unwrap().remove(0).pid;
        model.allocate_tensors(Some(TensorMemory::DmaBuf)).unwrap();
        model.run().unwrap();
        let before = proxy_fd_count();

        drop(model.submit().unwrap());
        model.allocate_tensors(Some(TensorMemory::DmaBuf)).unwrap();
        for _ in 0..10 {
            model.run().unwrap();
        }
        let after = proxy_fd_count();
        eprintln!("proxy fds: before={before} after={after}");
        assert!(
            after <= before + 4,
            "proxy fds grew from {before} to {after}"
        );
        assert!(
            std::path::Path::new(&format!("/proc/{proxy_pid}")).exists(),
            "proxy exited"
        );
    }

    #[test]
    fn registration_outlives_dropped_set_while_pending() {
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        if !fd_passing_or_refused(&session, &mut model) {
            return;
        }
        model.allocate_tensors(Some(TensorMemory::DmaBuf)).unwrap();
        let outputs = model
            .allocate_output_set(Some(TensorMemory::DmaBuf))
            .unwrap();
        let request = model.submit_with_output_set(&outputs).unwrap();
        drop(outputs);
        request
            .wait(DEFAULT_TIMEOUT_MS)
            .expect("inference completes after its output set is dropped");
    }

    #[test]
    fn model_type_decodes_per_version() {
        assert_eq!(ModelType::from_raw(1, Abi::V1_3), ModelType::Ara2Cnn);
        assert_eq!(ModelType::from_raw(4, Abi::V3_0), ModelType::McsLlm);
        assert_eq!(ModelType::from_raw(4, Abi::V1_3), ModelType::Other(4));
    }

    #[test]
    fn model_information() {
        let session = crate::tests::test_session();
        let model = session.list_endpoints().unwrap()[0]
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        eprintln!(
            "{:?} {:?} {:?}",
            model.version(),
            model.name(),
            model.model_type()
        );
        assert_eq!(model.model_type(), ModelType::Ara2Cnn);
        assert!(model.name().is_some());
    }

    #[test]
    fn test_load_model_from_file() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let model_path = crate::tests::test_model_path();

        let model = endpoint
            .load_model_from_file(&model_path)
            .expect("should load model from file");

        assert!(model.n_inputs() > 0, "model should have at least one input");
        assert!(
            model.n_outputs() > 0,
            "model should have at least one output"
        );
    }

    #[test]
    fn test_model_tensor_shapes() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let model_path = crate::tests::test_model_path();

        let model = endpoint.load_model_from_file(&model_path).unwrap();

        for i in 0..model.n_inputs() {
            let shape = model.input_shape(i);
            assert!(
                shape.iter().all(|&d| d > 0),
                "input {i} shape dimensions should all be > 0: {shape:?}"
            );
            assert!(model.input_size(i) > 0, "input {i} size should be > 0");
        }

        for i in 0..model.n_outputs() {
            let shape = model.output_shape(i);
            assert!(
                shape.iter().all(|&d| d > 0),
                "output {i} shape dimensions should all be > 0: {shape:?}"
            );
            assert!(model.output_size(i) > 0, "output {i} size should be > 0");
        }
    }

    #[test]
    fn test_model_allocate_and_run() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let model_path = crate::tests::test_model_path();

        let mut model = endpoint.load_model_from_file(&model_path).unwrap();
        model
            .allocate_tensors(None)
            .expect("should allocate tensors");

        let stats = model.run().expect("inference should succeed");
        assert!(
            stats.timing.run_time.as_micros() > 0,
            "run_time should be > 0"
        );
    }

    #[test]
    fn test_model_submit_and_wait() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let model_path = crate::tests::test_model_path();

        let mut model = endpoint.load_model_from_file(&model_path).unwrap();
        model
            .allocate_tensors(None)
            .expect("should allocate tensors");

        // Submit async inference
        let request = model.submit().expect("submit should succeed");
        // Just verify request_id() succeeds — IDs are proxy-assigned and
        // may start at 0.
        let _req_id = request.request_id().expect("should get request id");

        // Wait for completion
        let stats = request
            .wait(super::DEFAULT_TIMEOUT_MS)
            .expect("wait should succeed");
        assert!(
            stats.timing.run_time.as_micros() > 0,
            "run_time should be > 0"
        );

        // No in-flight requests after wait
        let count = session.inflight_count().expect("should get inflight count");
        assert_eq!(count, 0, "inflight count should be 0 after wait");
    }

    #[test]
    fn test_model_submit_drop_without_wait() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let model_path = crate::tests::test_model_path();

        let mut model = endpoint.load_model_from_file(&model_path).unwrap();
        model.allocate_tensors(None).unwrap();

        // Submit and drop without waiting — should not panic or leak
        let request = model.submit().expect("submit should succeed");
        drop(request);

        // Verify we can still run inference after dropping a request
        let stats = model.run().expect("inference should succeed after drop");
        assert!(stats.timing.run_time.as_micros() > 0);
    }

    /// A wrong struct layout reads garbage rather than failing a call, so
    /// check every model field we rely on for internal consistency, and
    /// against the .dvm metadata where the file carries it.
    #[test]
    fn model_layout_reads_are_sane() {
        let session = crate::tests::test_session();
        let path = crate::tests::test_model_path();
        let model = session.list_endpoints().unwrap()[0]
            .load_model_from_file(&path)
            .unwrap();

        let (n_in, n_out) = (model.n_inputs(), model.n_outputs());
        assert!((1..=16).contains(&n_in), "n_inputs = {n_in}");
        assert!((1..=64).contains(&n_out), "n_outputs = {n_out}");
        for i in 0..n_in {
            let [c, h, w] = model.input_shape(i);
            assert!(
                c >= 1 && h >= 1 && w >= 1 && c <= 4096 && h <= 8192 && w <= 8192,
                "input {i}: {c}x{h}x{w}"
            );
            assert!(
                model.input_size(i) >= c * h * w,
                "input {i} size {} < {c}*{h}*{w}",
                model.input_size(i)
            );
        }
        for i in 0..n_out {
            let [c, h, w] = model.output_shape(i);
            assert!(c * h * w >= 1, "output {i}: {c}x{h}x{w}");
            assert!(
                model.output_size(i) >= c * h * w * model.output_bpp(i).max(1) / 2,
                "output {i} size"
            );
            let info = model.output_info(i).expect("output info");
            assert!(!format!("{info:?}").is_empty());
        }

        // Metadata `size` is "WIDTHxHEIGHT"; input_shape is [C, H, W].
        if let Ok(Some(meta)) = crate::read_metadata_from_file(&path) {
            if let Some((w, h)) = meta.input.as_ref().and_then(|i| i.dimensions()) {
                let [_, mh, mw] = model.input_shape(0);
                assert_eq!(
                    (mw, mh),
                    (w as usize, h as usize),
                    "input 0 vs .dvm metadata"
                );
            }
            if let Some(c) = meta.input.as_ref().and_then(|i| i.input_channels) {
                assert_eq!(
                    model.input_shape(0)[0],
                    c as usize,
                    "input 0 channels vs .dvm metadata"
                );
            }
        }
    }

    fn fd_memories() -> [TensorMemory; 2] {
        [TensorMemory::DmaBuf, TensorMemory::Shm]
    }

    /// Over TCP every allocation path must refuse fd-backed tensors before
    /// reaching the library; over UNIX they must work and match heap output.
    #[test]
    fn fd_tensors_follow_the_transport() {
        let session = crate::tests::test_session();
        let path = crate::tests::test_model_path();
        let endpoint = session.list_endpoints().unwrap().remove(0);

        if !session.supports_fd_passing() {
            eprintln!("fd_tensors_follow_the_transport: TCP branch");
            for memory in fd_memories() {
                let mut model = endpoint.load_model_from_file(&path).unwrap();
                assert!(matches!(
                    model.allocate_tensors(Some(memory)),
                    Err(Error::FdPassingUnavailable)
                ));
                assert!(matches!(
                    model.allocate_input_set(Some(memory)),
                    Err(Error::FdPassingUnavailable)
                ));
                assert!(matches!(
                    model.allocate_output_set(Some(memory)),
                    Err(Error::FdPassingUnavailable)
                ));
            }
            let mut model = endpoint.load_model_from_file(&path).unwrap();
            model.allocate_tensors(None).unwrap();
            model.run().expect("heap inference over TCP");
            return;
        }

        eprintln!("fd_tensors_follow_the_transport: UNIX branch");
        let mut heap = endpoint.load_model_from_file(&path).unwrap();
        heap.allocate_tensors(None).unwrap();
        fill_input_pattern(&mut heap);
        heap.run().unwrap();
        for memory in fd_memories() {
            let mut model = endpoint.load_model_from_file(&path).unwrap();
            model
                .allocate_tensors(Some(memory))
                .unwrap_or_else(|e| panic!("{memory:?}: {e}"));
            fill_input_pattern(&mut model);
            model
                .run()
                .unwrap_or_else(|e| panic!("{memory:?} inference: {e}"));
            for i in 0..model.n_outputs() {
                assert_eq!(
                    output_bytes(&model, i),
                    output_bytes(&heap, i),
                    "{memory:?} output {i}"
                );
            }
            eprintln!("{memory:?}: {} outputs equal heap", model.n_outputs());
        }
    }

    /// `None` allocates unregistered heap tensors on every allocation path,
    /// and inference runs on them.
    #[test]
    fn default_memory_is_heap() {
        let session = crate::tests::test_session();
        let path = crate::tests::test_model_path();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint.load_model_from_file(&path).unwrap();
        model.allocate_tensors(None).unwrap();
        let inputs = model.allocate_input_set(None).unwrap();
        let outputs = model.allocate_output_set(None).unwrap();
        let bound = model
            .inputs
            .iter()
            .chain(&model.outputs)
            .chain(&inputs.tensors)
            .chain(&outputs.tensors);
        for (i, b) in bound.enumerate() {
            assert_eq!(b.tensor.memory(), TensorMemory::Mem, "tensor {i}");
            assert!(b.shm.is_none(), "heap tensor {i} is registered");
        }
        fill_input_pattern(&mut model);
        model.run().expect("inference with heap tensors");
    }

    /// An explicit `DmaBuf` allocates DMA-BUF tensors registered with the
    /// proxy on every allocation path, and inference runs on them.
    #[test]
    fn dma_memory_is_registered() {
        let session = crate::tests::test_session();
        let path = crate::tests::test_model_path();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint.load_model_from_file(&path).unwrap();
        if !fd_passing_or_refused(&session, &mut model) {
            return;
        }
        if !edgefirst_tensor::is_dma_available() {
            eprintln!("WARNING: SKIPPED: no DMA heap");
            return;
        }
        let dma = Some(TensorMemory::DmaBuf);
        model.allocate_tensors(dma).unwrap();
        let inputs = model.allocate_input_set(dma).unwrap();
        let outputs = model.allocate_output_set(dma).unwrap();
        let bound = model
            .inputs
            .iter()
            .chain(&model.outputs)
            .chain(&inputs.tensors)
            .chain(&outputs.tensors);
        for (i, b) in bound.enumerate() {
            assert_eq!(b.tensor.memory(), TensorMemory::DmaBuf, "tensor {i}");
            assert!(b.shm.is_some(), "DMA-BUF tensor {i} is not registered");
        }
        fill_input_pattern(&mut model);
        model.run().expect("inference with DMA-BUF tensors");
    }

    fn fill_input_pattern(model: &mut Model) {
        for i in 0..model.n_inputs() {
            let tensor = model.input_tensor(i);
            let mut map = tensor.map().unwrap();
            for (j, b) in map.as_mut_slice().iter_mut().enumerate() {
                *b = (j % 251) as u8;
            }
        }
    }

    fn output_bytes(model: &Model, i: usize) -> Vec<u8> {
        model.output_tensor(i).map().unwrap().as_slice().to_vec()
    }

    #[test]
    fn inference_stats_are_populated_on_the_host_monotonic_clock() {
        let session = crate::tests::test_session();
        let mut model = session.list_endpoints().unwrap()[0]
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        model.allocate_tensors(None).unwrap();
        let before = crate::monotonic_now();
        let stats = model.run().unwrap();
        let after = crate::monotonic_now();
        eprintln!("{} {stats:?}", session.abi());
        assert!(stats.timing.run_time > std::time::Duration::ZERO);
        assert!(stats.clocks.sys_mhz > 0 && stats.clocks.dram_mhz > 0);
        assert!(stats.hw_cycles > 0, "hardware cycle count missing");
        let stamps = [
            ("input", stats.input_start),
            ("inference", stats.inference_start),
            ("output", stats.output_start),
        ];
        if session.abi() != crate::Abi::V3_0 {
            assert!(stamps.iter().all(|(_, t)| t.is_none()));
            return;
        }
        for (name, t) in stamps {
            let t = t.unwrap_or_else(|| panic!("{name} stamp missing"));
            assert!(
                before <= t && t <= after,
                "{name} stamp {t:?} outside [{before:?}, {after:?}]"
            );
        }
    }
}

#[cfg(test)]
mod offline_quant_tests {
    use super::*;

    #[test]
    fn input_quant_exposes_qmode_and_offset() {
        let q = InputQuantization {
            qn: 0.0039,
            offset: 128,
            is_signed: false,
            qmode: 9,
        };
        assert_eq!(q.qmode, 9);
        assert_eq!(q.offset, 128);
    }

    #[test]
    fn input_preprocess_exposes_per_channel_arrays() {
        let p = InputPreprocess {
            mean: [127.5, 127.5, 127.5],
            scale: [0.00784, 0.00784, 0.00784],
            bgr_to_rgb: false,
            aspect_resize: true,
            mirror: false,
            center_crop: false,
        };
        assert_eq!(p.mean[0], 127.5);
        assert_eq!(p.scale.len(), 3);
    }

    #[test]
    fn effective_qmode9_returns_direct_scale_and_offset() {
        let q = OutputQuantization {
            qn: 0.0039,
            offset: 128,
            is_signed: false,
        };
        let (scale, offset) = q.effective(9).unwrap();
        assert!((scale - 0.0039).abs() < 1e-9);
        assert_eq!(offset, 128);
    }

    #[test]
    fn effective_rejects_unsupported_qmode() {
        let q = OutputQuantization {
            qn: 256.0,
            offset: 0,
            is_signed: false,
        };
        let err = q.effective(0).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("qmode"));
        assert!(msg.contains("9"));
    }

    #[test]
    fn dequantize_formula_on_qmode9_sample_values() {
        // (raw - offset) * scale
        // raw=255, offset=128, scale=0.0039 → (127)*0.0039 ≈ 0.4953
        let q = OutputQuantization {
            qn: 0.0039,
            offset: 128,
            is_signed: false,
        };
        let (scale, offset) = q.effective(9).unwrap();
        let dequant = |raw: u8| -> f32 { (raw as i32 - offset) as f32 * scale };
        assert!((dequant(255) - 0.4953).abs() < 1e-3);
        assert!((dequant(128) - 0.0).abs() < 1e-6);
        assert!((dequant(0) - (-0.4992)).abs() < 1e-3);
    }

    #[test]
    fn dequant_u8_formula() {
        // (raw - offset) * scale with offset=128, scale=0.0039
        assert!((dequant_u8(255, 128, 0.0039) - 0.4953).abs() < 1e-3);
        assert!((dequant_u8(128, 128, 0.0039) - 0.0).abs() < 1e-6);
        assert!((dequant_u8(0, 128, 0.0039) - (-0.4992)).abs() < 1e-3);
    }

    #[test]
    fn dequant_i8_formula() {
        // raw bytes are interpreted as i8 first
        // 0xFF → -1, 0x00 → 0, 0x7F → 127, 0x80 → -128
        assert!((dequant_i8(0xFF, 0, 0.0039) - (-0.0039)).abs() < 1e-6);
        assert!((dequant_i8(0x00, 0, 0.0039) - 0.0).abs() < 1e-6);
        assert!((dequant_i8(0x7F, 0, 0.0039) - (127.0 * 0.0039)).abs() < 1e-6);
        assert!((dequant_i8(0x80, 0, 0.0039) - (-128.0 * 0.0039)).abs() < 1e-6);
    }

    #[test]
    fn dequant_u16_le_formula() {
        // 0x0100 little-endian = 256; (256 - 0) * 1.0 = 256.0
        assert!((dequant_u16_le(0x00, 0x01, 0, 1.0) - 256.0).abs() < 1e-6);
        // 0xFFFF = 65535
        assert!((dequant_u16_le(0xFF, 0xFF, 0, 0.0001) - 6.5535).abs() < 1e-3);
        // with offset
        assert!((dequant_u16_le(0x0A, 0x00, 5, 1.0) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn dequant_i16_le_formula() {
        // 0xFFFF LE = -1 as i16
        assert!((dequant_i16_le(0xFF, 0xFF, 0, 1.0) - (-1.0)).abs() < 1e-6);
        // 0x8000 LE = -32768
        assert!((dequant_i16_le(0x00, 0x80, 0, 1.0) - (-32768.0)).abs() < 1e-3);
        // 0x7F7F LE = 32639
        assert!((dequant_i16_le(0x7F, 0x7F, 0, 1.0) - 32639.0).abs() < 1e-3);
    }

    #[test]
    fn tensor_size_mismatch_error_displays_byte_counts() {
        let err = Error::TensorSizeMismatch {
            expected: 1024,
            got: 512,
        };
        let msg = format!("{err}");
        assert!(msg.contains("1024"));
        assert!(msg.contains("512"));
        assert!(msg.contains("mismatch"));
    }
}

#[cfg(test)]
mod offline_tests {
    use super::resolve_memory_for;
    use crate::Error;
    use edgefirst_tensor::TensorMemory;

    #[test]
    fn default_memory_is_heap_on_every_transport() {
        for fd_passing in [true, false] {
            assert_eq!(
                resolve_memory_for(fd_passing, None).unwrap(),
                TensorMemory::Mem
            );
        }
    }

    #[test]
    fn explicit_memory_with_fd_passing_is_unchanged() {
        for memory in [TensorMemory::Mem, TensorMemory::Shm, TensorMemory::DmaBuf] {
            assert_eq!(resolve_memory_for(true, Some(memory)).unwrap(), memory);
        }
    }

    #[test]
    fn fd_memory_without_fd_passing_is_refused() {
        assert_eq!(
            resolve_memory_for(false, Some(TensorMemory::Mem)).unwrap(),
            TensorMemory::Mem
        );
        for memory in [TensorMemory::Shm, TensorMemory::DmaBuf] {
            assert!(matches!(
                resolve_memory_for(false, Some(memory)),
                Err(Error::FdPassingUnavailable)
            ));
        }
    }
}
