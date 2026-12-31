use std::{
    ffi::{CString, c_char},
    path::Path,
    sync::Arc,
};

use ara2_sys::{
    DV_ENDPOINT_STATE, DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_ACTIVE as ACTIVE,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_ACTIVE_SLOW as ACTIVE_SLOW,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_FAULT as FAULT,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_IDLE as IDLE,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_INACTIVE as INACTIVE,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_INIT as INIT,
    DV_ENDPOINT_STATE_DV_ENDPOINT_STATE_THERMAL_UNKNOWN as THERMAL_UNKNOWN,
    DV_MODEL_PRIORITY_LEVEL_DV_MODEL_PRIORITY_LEVEL_DEFAULT, dv_endpoint,
    dv_endpoint_dram_statistics, dv_endpoint_statistics, dv_model,
    v1_1::{
        dv_endpoint_state_1_1_DV_ENDPOINT_STATE_ACTIVE_BOOSTED as V11_ACTIVE_BOOSTED,
        dv_endpoint_state_1_1_DV_ENDPOINT_STATE_THERMAL_INACTIVE as V11_THERMAL_INACTIVE,
    },
    v1_3::{
        dv_endpoint_state_1_3_DV_ENDPOINT_STATE_FAIL_SAFE as V13_FAIL_SAFE,
        dv_endpoint_state_1_3_DV_ENDPOINT_STATE_THERMAL_ACTIVE_SLOW as V13_THERMAL_ACTIVE_SLOW,
    },
    v3_0::{
        dv_endpoint_state_3_0_DV_ENDPOINT_STATE_FAIL_SAFE as V30_FAIL_SAFE,
        dv_endpoint_state_3_0_DV_ENDPOINT_STATE_THERMAL_ACTIVE_SLOW as V30_THERMAL_ACTIVE_SLOW,
    },
};

use crate::{
    Abi, Clocks, EndpointInfo, Model, ModelCompatibility,
    error::Error,
    session::{EndpointList, SessionInner, VersionLib, status_result},
    status::StatusComponent,
    telemetry::{endpoint_info, mhz},
};

/// `dv_status_code_t` for a model the client library could not parse.
const DV_MODEL_LOAD_FAILURE: i32 = ara2_sys::dv_status_code_DV_MODEL_LOAD_FAILURE as i32;

/// Status and sub-code runtime 3.0.1's client library gives a model it cannot
/// parse.
const PARSE_FAILURE_3_0_1: (i32, u32) = (903, 53);

/// Whether a model load failed because the client library could not parse the
/// file.
fn is_parse_failure(err: &Error) -> bool {
    match err {
        Error::Ara2 { code, .. } if *code == DV_MODEL_LOAD_FAILURE => true,
        Error::Ara2 {
            code,
            detail: Some(detail),
            ..
        } => {
            detail.component == StatusComponent::ClientLib
                && (*code, detail.sub_code) == PARSE_FAILURE_3_0_1
        }
        _ => false,
    }
}

/// The operational state of an NPU endpoint.
///
/// The variant set is the union of all three DVAPI generations, because 1.3
/// and 3.0 reuse values 4 and 5 for names 1.1 does not have. Decoding therefore
/// takes the [`Abi`] of the library that produced the value, and a variant
/// documented as belonging to one generation is only ever produced under
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum State {
    /// Initializing; not yet ready to load models.
    Init,
    /// Ready to load models or run inference.
    Idle,
    /// Running inference at the nominal clock.
    Active,
    /// Running inference at a reduced clock to save power.
    ActiveSlow,
    /// DVAPI 1.1 value 4. Upstream documents it as "operating at reduced
    /// frequency", which its name contradicts; 1.3 renamed the same value
    /// [`State::ThermalActiveSlow`] and kept the documentation, so the
    /// reduced-clock reading is the likely one.
    ActiveBoosted,
    /// DVAPI 1.1 value 5, documented as thermally inactive. 1.3 renamed it
    /// [`State::FailSafe`] without updating that documentation, so whether
    /// the rename corrected the name or changed the meaning is unsettled.
    ThermalInactive,
    /// Running inference at a reduced clock because of thermal limits.
    /// DVAPI 1.3 value 4.
    ThermalActiveSlow,
    /// Operating in a restricted fail-safe mode. DVAPI 1.3 value 5.
    FailSafe,
    /// Thermal state cannot be determined.
    ThermalUnknown,
    /// Powered down or otherwise unavailable.
    Inactive,
    /// Unrecoverable hardware fault.
    Fault,
    /// A value neither generation defines, carried with the [`Abi`] it was
    /// read under. The number alone does not identify it, since the
    /// generations disagree about what some numbers mean.
    Unknown(DV_ENDPOINT_STATE, Abi),
}

impl State {
    /// Decodes a raw `dv_endpoint_state_t` against the DVAPI generation of
    /// the library that produced it.
    ///
    /// Matches each generation's own generated constants rather than bare
    /// integers. Upstream reuses these values, so a literal match compiles
    /// and runs unchanged while reporting the wrong state; going through
    /// the constants makes a future reassignment a build error.
    pub fn from_raw(value: DV_ENDPOINT_STATE, abi: Abi) -> Self {
        match (value, abi) {
            (INIT, _) => State::Init,
            (IDLE, _) => State::Idle,
            (ACTIVE, _) => State::Active,
            (ACTIVE_SLOW, _) => State::ActiveSlow,
            (THERMAL_UNKNOWN, _) => State::ThermalUnknown,
            (INACTIVE, _) => State::Inactive,
            (FAULT, _) => State::Fault,
            (V11_ACTIVE_BOOSTED, Abi::V1_1) => State::ActiveBoosted,
            (V11_THERMAL_INACTIVE, Abi::V1_1) => State::ThermalInactive,
            (V13_THERMAL_ACTIVE_SLOW, Abi::V1_3) => State::ThermalActiveSlow,
            (V13_FAIL_SAFE, Abi::V1_3) => State::FailSafe,
            (V30_THERMAL_ACTIVE_SLOW, Abi::V3_0) => State::ThermalActiveSlow,
            (V30_FAIL_SAFE, Abi::V3_0) => State::FailSafe,
            _ => State::Unknown(value, abi),
        }
    }
}

/// DRAM usage statistics for an endpoint.
///
/// All sizes are in bytes.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DramStatistics {
    /// Total DRAM capacity in bytes.
    pub dram_size: u64,
    /// Total occupied DRAM in bytes.
    pub dram_occupancy_size: u64,
    /// Free DRAM available in bytes.
    pub free_size: u64,
    /// DRAM reserved by the system in bytes.
    pub reserved_occupancy_size: u64,
    /// DRAM occupied by loaded models in bytes.
    pub model_occupancy_size: u64,
    /// DRAM occupied by tensor buffers in bytes.
    pub tensor_occupancy_size: u64,
    /// Largest contiguous free block in bytes. `None` before DVAPI 3.0.
    pub largest_contiguous_free: Option<u64>,
}

/// Live operational statistics for an endpoint.
///
/// Sourced from `dv_endpoint_get_statistics`. Note the Ara SDK exposes no
/// power-in-watts reading for the dNPU; temperature, core voltage and the
/// clocks are the available power-related telemetry.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct EndpointStatistics {
    /// Current operational state of the endpoint.
    pub state: State,
    /// Endpoint clocks. NNP and SBP are `None` on DVAPI 1.1.
    pub clocks: Clocks,
    /// Average core voltage across the hardware measurement points, in volts.
    /// DVAPI 1.3 and later; the DVAPI 1.1 runtime (Kinara runtime 1.2.1)
    /// does not measure it and reports 0.0.
    pub core_voltage_v: f32,
    /// Average endpoint temperature across the measurement points, in °C.
    pub temp_c: f32,
    /// Soft resets the endpoint has performed.
    pub soft_reset_count: u32,
    /// DRAM usage statistics for the endpoint.
    pub dram: DramStatistics,
}

fn dram_from_fields(d: &crate::raw::DramFields) -> DramStatistics {
    DramStatistics {
        dram_size: d.total,
        dram_occupancy_size: d.occupied,
        free_size: d.free,
        reserved_occupancy_size: d.reserved,
        model_occupancy_size: d.models,
        tensor_occupancy_size: d.tensors,
        largest_contiguous_free: d.largest_free,
    }
}

/// Builds the public statistics from the version-normalised fields.
pub(crate) fn assemble_statistics(
    raw: &crate::raw::EndpointStatsFields,
    abi: Abi,
) -> EndpointStatistics {
    EndpointStatistics {
        state: State::from_raw(raw.state, abi),
        clocks: Clocks {
            sys_mhz: raw.sys_clk_mhz,
            dram_mhz: raw.dram_clk_mhz,
            nnp_mhz: raw.nnp_clk_mhz.and_then(mhz),
            sbp_mhz: raw.sbp_clk_mhz.and_then(mhz),
        },
        core_voltage_v: raw.core_voltage_v,
        temp_c: raw.temp_c,
        soft_reset_count: raw.soft_reset_count,
        dram: dram_from_fields(&raw.dram),
    }
}

/// An ARA-2 NPU accelerator endpoint.
///
/// Endpoints are cheaply cloneable and keep the session alive through
/// reference counting. The underlying C endpoint list buffer is
/// automatically freed when all endpoints from the same list are dropped.
#[derive(Clone)]
pub struct Endpoint {
    pub(crate) session: Arc<SessionInner>,
    /// Shared ownership of the C-allocated endpoint list buffer.
    pub(crate) _list: Arc<EndpointList>,
    pub(crate) ptr: *mut dv_endpoint,
}

impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint").field("ptr", &self.ptr).finish()
    }
}

// Safety: Endpoint only contains an Arc (Send+Sync) and a raw pointer.
// The pointer is only used for FFI calls which go through the session's
// library handle, which is internally synchronized.
unsafe impl Send for Endpoint {}
unsafe impl Sync for Endpoint {}

impl Endpoint {
    /// Static information about this endpoint's hardware.
    pub fn info(&self) -> Result<EndpointInfo, Error> {
        // SAFETY: `self.ptr` points into the endpoint list `self._list`
        // keeps alive; the info array and its entries are owned by it.
        unsafe {
            let ep = &*self.ptr;
            if ep.num_ep < 1 || ep.ep_info_list.is_null() {
                return Err(Error::NullPointer("endpoint has no info".to_owned()));
            }
            let info = (*ep.ep_info_list)
                .as_ref()
                .ok_or_else(|| Error::NullPointer("endpoint has no info".to_owned()))?;
            Ok(endpoint_info(info))
        }
    }

    /// Whether an inference is running or queued on the endpoint right now.
    /// A point-in-time snapshot; the runtime advises against polling it in a
    /// tight loop.
    pub fn is_busy(&self) -> Result<bool, Error> {
        let mut busy = false;
        let s = &self.session;
        // SAFETY: the session and endpoint handles are live and the
        // out-pointers are locals.
        let code = match &s.vlib {
            VersionLib::V1_1(v) if v.dv_get_endpoint_busyness.is_ok() => unsafe {
                v.dv_get_endpoint_busyness(s.ptr, self.ptr, &mut busy)
            },
            VersionLib::V1_3(v) if v.dv_get_endpoint_busyness.is_ok() => unsafe {
                v.dv_get_endpoint_busyness(s.ptr, self.ptr, &mut busy)
            },
            VersionLib::V3_0(v) if v.dv_get_endpoint_busyness.is_ok() => {
                // DVAPI 3.0 also reports an active load, which is not exposed.
                let mut load = 0.0f64;
                unsafe { v.dv_get_endpoint_busyness(s.ptr, self.ptr, &mut busy, &mut load) }
            }
            VersionLib::V1_1(_) | VersionLib::V1_3(_) | VersionLib::V3_0(_) => {
                return Err(Error::Unsupported {
                    feature: "endpoint busyness",
                    abi: s.abi,
                });
            }
        };
        if code != 0 {
            return Err(s.status_error(code));
        }
        Ok(busy)
    }

    /// Check the current operational state of this endpoint.
    pub fn check_status(&self) -> Result<State, Error> {
        let mut state: DV_ENDPOINT_STATE = 0;
        let err = unsafe {
            self.session
                .lib
                .dv_endpoint_check_status(self.session.ptr, self.ptr, &mut state)
        };

        if err != 0 {
            return Err(self.session.status_error(err));
        }

        Ok(State::from_raw(state, self.session.abi))
    }

    /// Get DRAM usage statistics for this endpoint.
    pub fn dram_statistics(&self) -> Result<DramStatistics, Error> {
        let mut ep_count = 1;
        let mut dram_stats: *mut dv_endpoint_dram_statistics = std::ptr::null_mut();
        let err = unsafe {
            self.session.lib.dv_endpoint_get_dram_statistics(
                self.session.ptr,
                self.ptr,
                &mut dram_stats,
                &mut ep_count,
            )
        };

        if err != 0 {
            return Err(self.session.status_error(err));
        }

        if !dram_stats.is_null() && ep_count <= 0 {
            // Hand the buffer back with the count the library reported.
            unsafe {
                self.session
                    .lib
                    .dv_endpoint_free_dram_statistics(dram_stats, ep_count);
            }
        }
        if dram_stats.is_null() || ep_count <= 0 {
            return Err(Error::NullPointer(
                "dv_endpoint_get_dram_statistics returned success with a null or empty buffer"
                    .to_owned(),
            ));
        }

        // SAFETY: checked above that `dram_stats` is non-null and `ep_count`
        // >= 1, and the call succeeded, so it points at the library's
        // statistics for this endpoint.
        let d = unsafe { crate::raw::dram_fields(self.session.abi, dram_stats) };
        let stats = dram_from_fields(&d);

        unsafe {
            self.session
                .lib
                .dv_endpoint_free_dram_statistics(dram_stats, ep_count);
        }

        Ok(stats)
    }

    /// Read live operational statistics for this endpoint: clocks, core
    /// voltage, temperature, operational state, and DRAM usage.
    ///
    /// This is the dNPU's power-and-thermal telemetry. The Ara SDK does
    /// not expose a power-in-watts reading, so [`crate::EndpointStatistics`]
    /// surfaces the temperature and core voltage instead.
    pub fn statistics(&self) -> Result<EndpointStatistics, Error> {
        let mut ep_count = 1;
        let mut stats: *mut dv_endpoint_statistics = std::ptr::null_mut();
        let err = unsafe {
            self.session.lib.dv_endpoint_get_statistics(
                self.session.ptr,
                self.ptr,
                &mut stats,
                &mut ep_count,
            )
        };

        if err != 0 {
            return Err(self.session.status_error(err));
        }

        if !stats.is_null() && ep_count <= 0 {
            // Hand the buffer back with the count the library reported.
            unsafe {
                self.session
                    .lib
                    .dv_endpoint_free_statistics(stats, ep_count);
            }
        }
        if stats.is_null() || ep_count <= 0 {
            return Err(Error::NullPointer(
                "dv_endpoint_get_statistics returned success with a null or empty buffer"
                    .to_owned(),
            ));
        }

        // Copy out the primitive fields before freeing the SDK buffer, so
        // a fallible `State` conversion can never leak the allocation.
        // SAFETY: checked above that `stats` is non-null and `ep_count` >= 1.
        let raw = unsafe { crate::raw::endpoint_stats_fields(self.session.abi, stats) };

        unsafe {
            self.session
                .lib
                .dv_endpoint_free_statistics(stats, ep_count);
        }

        Ok(assemble_statistics(&raw, self.session.abi))
    }

    /// Load a model from a file onto this endpoint.
    ///
    /// # Arguments
    /// * `path` - Path to the compiled model file (`.dvm`)
    ///
    /// # Returns
    /// A `Model` that can be used for inference. The model keeps the endpoint
    /// (and session) alive through reference counting.
    ///
    /// # Errors
    /// When the client library cannot parse the file (`DV_MODEL_LOAD_FAILURE`,
    /// or status 903 on runtime 3.0.1), the result is [`Error::ModelLoadFailed`],
    /// which carries the library's status and says whether the model's
    /// format was built for this runtime generation. The model format is
    /// read before loading, and a model built for the other generation is
    /// also logged as a warning.
    pub fn load_model_from_file(&self, path: &Path) -> Result<Model, Error> {
        let session = &*self.session;
        let format = crate::read_model_format_from_file(path);
        let compatibility = match &format {
            Ok(format) => ModelCompatibility::new(*format, session.abi),
            Err(_) => ModelCompatibility::Unknown { model_format: None },
        };
        if let ModelCompatibility::Mismatch {
            model_format,
            runtime,
        } = compatibility
        {
            log::warn!(
                "{} is model format {model_format}, which is not built for this DVAPI {runtime} \
                 runtime; reconvert it with a converter built on the DVAPI {}.x SDK",
                path.display(),
                runtime.major()
            );
        }
        let model_name = match path.file_stem() {
            Some(name) => name.to_string_lossy().to_string(),
            None => "model".to_string(),
        };
        let path_str = path.to_string_lossy().to_string();
        let path_cstr = CString::new(path_str)
            .map_err(|_| Error::NullPointer("Invalid model path".to_owned()))?;
        let name_cstr = CString::new(model_name)
            .map_err(|_| Error::NullPointer("Invalid model name".to_owned()))?;

        let mut model: *mut dv_model = std::ptr::null_mut();
        let path_ptr = path_cstr.as_ptr() as *const c_char;
        let name_ptr = name_cstr.as_ptr() as *const c_char;
        let priority = DV_MODEL_PRIORITY_LEVEL_DV_MODEL_PRIORITY_LEVEL_DEFAULT;
        // SAFETY: the session and endpoint handles are live, the strings
        // outlive the call, and `model` is a local out-pointer.
        let result = match &session.vlib {
            VersionLib::V1_3(v) if v.dv_model_load_from_file_s.is_ok() => status_result(
                session,
                unsafe {
                    v.dv_model_load_from_file_s(
                        session.ptr,
                        self.ptr,
                        path_ptr,
                        name_ptr,
                        priority,
                        &mut model,
                    )
                }
                .into(),
            ),
            VersionLib::V3_0(v) if v.dv_model_load_from_file_e.is_ok() => status_result(
                session,
                unsafe {
                    v.dv_model_load_from_file_e(
                        session.ptr,
                        self.ptr,
                        path_ptr,
                        name_ptr,
                        priority,
                        &mut model,
                    )
                }
                .into(),
            ),
            // A forced ARA2_ABI can load a library lacking the detailed symbols.
            _ => session.check(unsafe {
                session.lib.dv_model_load_from_file(
                    session.ptr,
                    self.ptr,
                    path_ptr,
                    name_ptr,
                    priority,
                    &mut model,
                )
            }),
        };

        if let Err(err) = result {
            log::error!("dv_model_load_from_file of {}: {err}", path.display());
            // A file that could not be opened here is not a parse failure,
            // so its status is returned as it came.
            if format.is_ok() && is_parse_failure(&err) {
                let ara2 = crate::dvm_metadata::read_ara2_info_from_file(path);
                let (converter_version, sdk_version) = ara2
                    .map(|a| (a.converter_version, a.sdk_version))
                    .unwrap_or_default();
                return Err(Error::ModelLoadFailed {
                    status: Box::new(err),
                    path: path.to_path_buf(),
                    runtime: session.abi,
                    compatibility,
                    converter_version,
                    sdk_version,
                });
            }
            return Err(err);
        }

        Ok(Model::new(Arc::clone(&self.session), self.ptr, model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_and_is_busy() {
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let info = endpoint.info().unwrap();
        eprintln!("{info:?}");
        assert_eq!(info.vendor_id, 0x1e58);
        let chip = info.chip.expect("chip info");
        let id = chip.id.expect("chip id");
        assert!(id.starts_with("ARA"), "{id}");
        assert!(chip.neural_processors > 0);
        if let Some(dram) = info.dram {
            assert!(dram.vendor_name.is_some());
        }
        match endpoint.is_busy() {
            Ok(busy) => eprintln!("{} busy: {busy}", session.abi()),
            Err(Error::Unsupported { .. }) => {
                assert_eq!(
                    session.abi(),
                    Abi::V1_1,
                    "dv_get_endpoint_busyness missing from a DVAPI 1.3+ library"
                );
            }
            Err(e) => panic!("is_busy: {e}"),
        }
    }

    #[test]
    fn model_format_matches_loaded_version() {
        let path = crate::tests::test_model_path();
        let format = crate::read_model_format_from_file(&path).unwrap();
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let model = endpoint.load_model_from_file(&path).unwrap();
        assert_eq!(format, Some(model.version().major), "{}", path.display());
        assert!(matches!(
            ModelCompatibility::new(format, session.abi()),
            ModelCompatibility::Matching { .. }
        ));
    }

    /// `ARA2_TEST_FOREIGN_MODEL` names a model built for the other runtime
    /// generation than the one under test.
    #[test]
    fn foreign_model_load_explains_mismatch() {
        let Ok(path) = std::env::var("ARA2_TEST_FOREIGN_MODEL") else {
            eprintln!("ARA2_TEST_FOREIGN_MODEL not set; skipping");
            return;
        };
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let err = endpoint
            .load_model_from_file(path.as_ref())
            .expect_err("a model of the other generation must not load");
        eprintln!("{err}");
        match &err {
            Error::ModelLoadFailed {
                status,
                compatibility: ModelCompatibility::Mismatch { runtime, .. },
                ..
            } => {
                assert!(is_parse_failure(status), "{status:?}");
                assert_eq!(*runtime, session.abi());
                assert!(err.to_string().contains("reconvert"), "{err}");
            }
            other => panic!("expected ModelLoadFailed with a mismatch, got {other:?}"),
        }
    }

    #[test]
    fn test_list_endpoints_nonempty() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().expect("should list endpoints");
        assert!(!endpoints.is_empty(), "should have at least one endpoint");
    }

    #[test]
    fn test_endpoint_status_valid_state() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let state = endpoint.check_status().expect("should get endpoint status");

        // Decoding is infallible, so the check that carries weight is that
        // the value resolved to a named state rather than falling through
        // to Unknown -- which would mean the endpoint reported something
        // neither DVAPI generation defines.
        assert!(
            !matches!(state, State::Unknown(..)),
            "endpoint reported {state:?} under {}",
            session.abi()
        );
    }

    #[test]
    fn test_dram_statistics_nonzero() {
        let session = crate::tests::test_session();
        let endpoints = session.list_endpoints().unwrap();
        let endpoint = &endpoints[0];
        let stats = endpoint
            .dram_statistics()
            .expect("should get DRAM statistics");
        assert!(stats.dram_size > 0, "DRAM size should be non-zero");
    }

    #[test]
    fn statistics_report_clocks_and_dram() {
        let session = crate::tests::test_session();
        let endpoint = session.list_endpoints().unwrap().remove(0);
        let mut model = endpoint
            .load_model_from_file(&crate::tests::test_model_path())
            .unwrap();
        model.allocate_tensors(None).unwrap();
        model.run().unwrap();
        let stats = endpoint.statistics().unwrap();
        eprintln!("{} {stats:?}", session.abi());
        assert!(stats.clocks.sys_mhz > 0 && stats.clocks.dram_mhz > 0);
        assert!(stats.temp_c.is_finite() && stats.core_voltage_v.is_finite());
        assert!(stats.dram.dram_size > 0);
        assert_eq!(stats.clocks.nnp_mhz.is_some(), session.abi() != Abi::V1_1);
        eprintln!("soft resets: {}", stats.soft_reset_count);
        match session.abi() {
            Abi::V3_0 => {
                let largest = stats
                    .dram
                    .largest_contiguous_free
                    .expect("largest_contiguous_free on DVAPI 3.0");
                assert!(
                    largest > 0 && largest <= stats.dram.free_size,
                    "largest contiguous free {largest} of {} free",
                    stats.dram.free_size
                );
            }
            Abi::V1_1 | Abi::V1_3 => assert_eq!(stats.dram.largest_contiguous_free, None),
        }
    }
}

#[cfg(test)]
mod offline_tests {
    use super::*;
    use crate::raw::{DramFields, EndpointStatsFields};
    use crate::status::{Severity, StatusDetail};

    fn fields() -> EndpointStatsFields {
        EndpointStatsFields {
            state: 1,
            sys_clk_mhz: 1100,
            dram_clk_mhz: 1066,
            core_voltage_v: 0.8,
            temp_c: 40.0,
            dram: DramFields {
                total: 10,
                occupied: 4,
                free: 6,
                reserved: 1,
                models: 2,
                tensors: 1,
                largest_free: Some(5),
            },
            soft_reset_count: 2,
            sbp_clk_mhz: Some(355),
            nnp_clk_mhz: Some(0),
        }
    }

    #[test]
    fn clocks_map_and_unpopulated_ones_are_none() {
        let s = assemble_statistics(&fields(), Abi::V1_3);
        assert_eq!(
            s.clocks,
            Clocks {
                sys_mhz: 1100,
                dram_mhz: 1066,
                nnp_mhz: None,
                sbp_mhz: Some(355)
            }
        );
        assert_eq!(s.soft_reset_count, 2);
        assert_eq!(s.dram.largest_contiguous_free, Some(5));
    }

    /// The two values DVAPI 1.3 reuses. A single mapping cannot serve both
    /// generations, and getting it wrong is silent: the integers are the
    /// same, so only the reported name differs.
    #[test]
    fn state_4_and_5_decode_per_generation() {
        assert_eq!(State::from_raw(4, Abi::V1_1), State::ActiveBoosted);
        assert_eq!(State::from_raw(5, Abi::V1_1), State::ThermalInactive);
        assert_eq!(State::from_raw(4, Abi::V1_3), State::ThermalActiveSlow);
        assert_eq!(State::from_raw(5, Abi::V1_3), State::FailSafe);
    }

    #[test]
    fn state_4_and_5_decode_like_1_3_under_3_0() {
        assert_eq!(State::from_raw(4, Abi::V3_0), State::ThermalActiveSlow);
        assert_eq!(State::from_raw(5, Abi::V3_0), State::FailSafe);
    }

    #[test]
    fn state_shared_values_decode_alike() {
        for (raw, expected) in [
            (0, State::Init),
            (1, State::Idle),
            (2, State::Active),
            (3, State::ActiveSlow),
            (6, State::ThermalUnknown),
            (7, State::Inactive),
            (8, State::Fault),
        ] {
            assert_eq!(State::from_raw(raw, Abi::V1_1), expected);
            assert_eq!(State::from_raw(raw, Abi::V1_3), expected);
            assert_eq!(State::from_raw(raw, Abi::V3_0), expected);
        }
    }

    #[test]
    fn state_unknown_keeps_raw_value_and_generation() {
        assert_eq!(
            State::from_raw(1007, Abi::V1_3),
            State::Unknown(1007, Abi::V1_3)
        );
        assert_eq!(
            State::from_raw(1007, Abi::V1_1),
            State::Unknown(1007, Abi::V1_1)
        );
    }

    fn status(code: i32, sub_code: u32, component: StatusComponent) -> Error {
        Error::Ara2 {
            code,
            name: String::new(),
            detail: Some(StatusDetail {
                sub_code,
                component,
                severity: Severity::Retryable,
            }),
        }
    }

    #[test]
    fn parse_failures_are_recognised() {
        assert!(is_parse_failure(&Error::Ara2 {
            code: 520,
            name: String::new(),
            detail: None,
        }));
        assert!(is_parse_failure(&status(
            903,
            53,
            StatusComponent::ClientLib
        )));
    }

    #[test]
    fn other_unknown_statuses_are_not_parse_failures() {
        assert!(!is_parse_failure(&status(
            903,
            1,
            StatusComponent::ClientLib
        )));
        assert!(!is_parse_failure(&status(903, 53, StatusComponent::Proxy)));
        assert!(!is_parse_failure(&Error::Ara2 {
            code: 903,
            name: String::new(),
            detail: None,
        }));
    }
}
