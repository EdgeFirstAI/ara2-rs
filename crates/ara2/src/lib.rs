#![warn(missing_docs)]
//! Rust client library for the [Kinara](https://kinara.ai) ARA-2 neural
//! network accelerator.
//!
//! Provides session management, endpoint enumeration, model loading, and
//! inference (both synchronous and asynchronous) on NXP i.MX platforms
//! equipped with ARA-2 PCIe hardware.
//!
//! # Quick Start
//!
//! ```no_run
//! use ara2::{Session, DEFAULT_TIMEOUT_MS};
//! use edgefirst_tensor::{TensorMemory, TensorTrait as _};
//!
//! // Connect to the ARA-2 proxy service. Honors the `ARA2_SOCKET`
//! // environment variable, then the known socket paths, then running
//! // proxies.
//! let session = Session::connect()?;
//! let endpoints = session.list_endpoints()?;
//!
//! // Load model and allocate tensors: DMA-BUF for zero-copy inference on a
//! // session that can pass file descriptors, heap (`None`) otherwise.
//! let mut model = endpoints[0].load_model_from_file("model.dvm".as_ref())?;
//! let memory = session
//!     .supports_fd_passing()
//!     .then_some(TensorMemory::DmaBuf);
//! model.allocate_tensors(memory)?;
//!
//! // Synchronous inference
//! let stats = model.run()?;
//! println!("NPU inference: {:?}", stats.timing.run_time);
//! # Ok::<(), ara2::Error>(())
//! ```
//!
//! # Async Inference
//!
//! The [`Model::submit`] / [`InferRequest::wait`] API enables overlapping
//! CPU work with NPU execution — the building block for pipeline
//! parallelism:
//!
//! ```no_run
//! # use ara2::{Session, DEFAULT_TIMEOUT_MS};
//! # let session = Session::connect()?;
//! # let endpoints = session.list_endpoints()?;
//! # let mut model = endpoints[0].load_model_from_file("m.dvm".as_ref())?;
//! # model.allocate_tensors(None)?;
//! // Submit — returns immediately while NPU works
//! let request = model.submit()?;
//!
//! // CPU is free: preprocess next frame, run postprocessing, etc.
//!
//! // Wait for result
//! let stats = request.wait(DEFAULT_TIMEOUT_MS)?;
//! # Ok::<(), ara2::Error>(())
//! ```
//!
//! See [`InferRequest`] for details on ownership, thread safety, and
//! error handling.
//!
//! # Tensor memory
//!
//! [`Model::allocate_tensors`], [`Model::allocate_input_set`] and
//! [`Model::allocate_output_set`] take the memory to allocate:
//!
//! | `memory` | Tensors | Transfer to the NPU |
//! |----------|---------|---------------------|
//! | `Some(TensorMemory::DmaBuf)` | DMA-BUF, registered with the proxy | Zero-copy |
//! | `Some(TensorMemory::Shm)` | POSIX shared memory, registered with the proxy | Zero-copy |
//! | `None` or `Some(TensorMemory::Mem)` | Heap | Copied through the proxy socket on every inference |
//!
//! DMA-BUF is requested explicitly; `None` is always heap. DMA-BUF tensors
//! can also be shared with the HAL by fd for zero-copy preprocessing and
//! decoding (`clone_fd()`, `ImageProcessor::import_image`). DMA-BUF and
//! shared memory need a session that can pass file descriptors
//! ([`Session::supports_fd_passing`], a UNIX-socket session); over TCP they
//! fail with [`Error::FdPassingUnavailable`].
//!
//! # Finding the proxy
//!
//! [`Session::connect`] covers the usual case. When the socket path is
//! not known ahead of time -- the two packagings in circulation configure
//! different ones -- there are two other ways in:
//!
//! ```no_run
//! use ara2::{Session, discover};
//!
//! // Ask the running proxies where they listen.
//! for proxy in discover()? {
//!     println!("pid {} at {:?}", proxy.pid, proxy.endpoints);
//! }
//!
//! // Or read it out of a proxy configuration file.
//! let session = Session::from_config("/etc/ara2.yaml".as_ref())?;
//! # Ok::<(), ara2::Error>(())
//! ```
//!
//! # DVAPI generations
//!
//! `libaraclient` ships in three interface generations (DVAPI 1.1, 1.3 and
//! 3.0) whose struct layouts differ, and all are supported. 3.0 moves
//! fields within `dv_model`, so layouts are selected per version.
//! [`open_library`](crate) probes the loaded library with
//! `dv_get_client_lib_version` and records the result as an [`Abi`], which
//! [`Session::abi`] reports. This matters to callers mainly through
//! [`State`]: DVAPI 1.3 and 3.0 reuse two endpoint state values for
//! different names than 1.1, so which of them can be reported depends on
//! the library loaded.
//!
//! Models are tied to a generation too: model format 2 loads on DVAPI 1.x
//! runtimes and format 3 on DVAPI 3.x. [`read_model_format_from_file`]
//! reads a model's format without loading it, and
//! [`Endpoint::load_model_from_file`] reports a model the library cannot
//! parse as [`Error::ModelLoadFailed`], saying whether its format suits the
//! runtime.

use ara2_sys::{araclient, dv_version};

mod raw;

mod connect;
mod discover;
mod dvm_format;
pub mod dvm_metadata;
mod endpoint;
mod error;
mod model;
mod session;
mod status;
mod telemetry;
mod version;

pub use connect::proxy_endpoint;
pub use discover::{PROXY_COMM, Proxy, ProxyConfig, ProxyEndpoint, discover};
pub use dvm_format::{ModelCompatibility, read_model_format, read_model_format_from_file};
pub use dvm_metadata::{
    Ara2Info, CompilationInfo, DatasetInfo, DeploymentInfo, DvmMetadata, InputSpec, ModelInfo,
    OutputSpec, PpaMetrics, has_metadata, read_labels, read_labels_from_file, read_metadata,
    read_metadata_from_file,
};
pub use endpoint::{DramStatistics, Endpoint, EndpointStatistics, State};
pub use error::Error;
pub use model::{
    DEFAULT_TIMEOUT_MS, InferRequest, InputPreprocess, InputQuantization, InputSet, InputTensor,
    Model, ModelOutputType, ModelTiming, ModelType, OutputQuantization, OutputSet, OutputTensor,
};
pub use session::{Session, SocketType};
pub use status::{Severity, StatusComponent, StatusDetail};
pub use telemetry::{
    ChipInfo, Clocks, DramInfo, EndpointInfo, InferenceStats, Interface, InterfaceKind, LogLevel,
    MonotonicTime, Retries, monotonic_now,
};
pub use version::{Component, ComponentVersion};

/// Default socket path for the ARA-2 proxy service.
///
/// This matches `interface_socket_file` in NXP's rt-sdk-ara2
/// `proxy_config.yaml`, and is the first entry in [`SOCKET_PATHS`].
/// Override at runtime with the `ARA2_SOCKET` environment variable -- see
/// [`Session::connect`] -- or call [`Session::create_via_unix_socket`]
/// directly with an explicit path.
pub const DEFAULT_SOCKET: &str = "/var/run/proxy.sock";

/// Proxy socket paths tried, in order, when no `ARA2_SOCKET` is set.
///
/// The socket path is a packaging decision, like the library name in
/// [`LIBRARY_NAMES`], and the two packagings in circulation disagree:
/// NXP's rt-sdk-ara2 configures `/var/run/proxy.sock`, and the Kinara
/// runtime that [meta-kinara](https://github.com/EdgeFirstAI/meta-kinara)
/// packages configures `/var/run/ara2.sock`. Trying each lets one binary
/// serve both without a deployment having to supply the path.
pub const SOCKET_PATHS: &[&str] = &[DEFAULT_SOCKET, "/var/run/ara2.sock"];

/// The `ARA2_SOCKET` environment variable, which pins the proxy endpoint
/// instead of searching. Accepts a UNIX socket path, `unix:/path`, or
/// `tcp:IPV4:PORT`.
pub const SOCKET_OVERRIDE_ENV: &str = "ARA2_SOCKET";

/// The architecture-suffixed `libaraclient` name NXP's `imx-nxp-ara2`
/// package ships for this target, tried first in [`LIBRARY_NAMES`].
///
/// NXP's rt-sdk-ara2 packaging has no stable soname: a drop for i.MX
/// 95/8M Plus installs `libaraclient_aarch64.so`, and past drops have used
/// `libaraclient_x86_64.so` on x86_64 hosts and a soname-versioned
/// `libaraclient.so.1` elsewhere.
#[cfg(target_arch = "aarch64")]
const ARCH_LIBRARY_NAME: &str = "libaraclient_aarch64.so";
#[cfg(target_arch = "x86_64")]
const ARCH_LIBRARY_NAME: &str = "libaraclient_x86_64.so";

/// `libaraclient` names tried, in order, when opening the client library.
///
/// NXP has shipped this library under a different name in every SDK drop
/// so far (`libaraclient.so.1`, `libaraclient_aarch64.so`, ...), so a
/// single hardcoded name breaks the moment the packaging changes again.
/// Trying each candidate covers every scheme seen to date with one build.
///
/// On `aarch64` and `x86_64` the architecture-suffixed name NXP ships
/// comes first. Other targets get the unsuffixed names only, so the
/// crate still builds for platforms NXP has not published this scheme
/// for.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub const LIBRARY_NAMES: &[&str] = &[ARCH_LIBRARY_NAME, "libaraclient.so", "libaraclient.so.1"];
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub const LIBRARY_NAMES: &[&str] = &["libaraclient.so", "libaraclient.so.1"];

/// A four-part `major.minor.patch.patch_minor` version, as the runtime
/// reports it for the client library ([`Session::dvapi_version`]), each
/// running component ([`ComponentVersion`]) and a loaded model's format
/// ([`Model::version`]).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Version {
    /// Major version.
    pub major: u8,
    /// Minor version.
    pub minor: u8,
    /// Patch version.
    pub patch: u8,
    /// Sub-patch version.
    pub patch_minor: u8,
}

/// Former name of [`Version`].
#[deprecated(note = "renamed to `Version`")]
pub type DvapiVersion = Version;

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}.{}.{}.{}",
            self.major, self.minor, self.patch, self.patch_minor
        )
    }
}

/// The `dvapi.h` generation a loaded `libaraclient` implements.
///
/// Structs whose layout differs between generations are read through the
/// loaded generation's own declarations. Endpoint states 4 and 5 also
/// differ: 1.3 and 3.0 reuse them for different names than 1.1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Abi {
    /// DVAPI 1.1.x, shipped by the Kinara ARA-2 runtime that
    /// [meta-kinara](https://github.com/EdgeFirstAI/meta-kinara) packages.
    V1_1,
    /// DVAPI 1.3.x, shipped by NXP's rt-sdk-ara2 as `imx-nxp-ara2`.
    V1_3,
    /// DVAPI 3.0.x, shipped by the arart r3.0 runtime.
    V3_0,
}

impl std::fmt::Display for Abi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Abi::V1_1 => f.write_str("1.1"),
            Abi::V1_3 => f.write_str("1.3"),
            Abi::V3_0 => f.write_str("3.0"),
        }
    }
}

impl Abi {
    /// The DVAPI major version this ABI belongs to.
    pub const fn major(self) -> u8 {
        match self {
            Abi::V1_1 | Abi::V1_3 => 1,
            Abi::V3_0 => 3,
        }
    }

    /// Keyed on major and minor only. The one layout change seen so far
    /// landed on a minor bump, and a patch release that moved a field would
    /// be a packaging fault rather than something to accommodate here.
    fn from_version(version: Version) -> Option<Self> {
        match (version.major, version.minor) {
            (1, 1) => Some(Abi::V1_1),
            (1, 3) => Some(Abi::V1_3),
            (3, 0) => Some(Abi::V3_0),
            _ => None,
        }
    }
}

/// Environment variable that forces an [`Abi`] rather than probing for one.
///
/// Accepts `1.1`, `1.3` or `3.0`. It exists so a target carrying a DVAPI
/// version this build does not recognise can still be brought up without
/// waiting on a new release.
///
/// An override that contradicts a library that loaded is reported as
/// [`Error::AbiOverrideRejected`] rather than skipped: the search for another
/// candidate library stops there.
pub const ABI_OVERRIDE_ENV: &str = "ARA2_ABI";

fn abi_override() -> Result<Option<Abi>, error::Error> {
    let Ok(raw) = std::env::var(ABI_OVERRIDE_ENV) else {
        return Ok(None);
    };
    match raw.trim() {
        "1.1" => Ok(Some(Abi::V1_1)),
        "1.3" => Ok(Some(Abi::V1_3)),
        "3.0" => Ok(Some(Abi::V3_0)),
        other => Err(error::Error::AbiOverrideInvalid(other.to_owned())),
    }
}

/// Reads the DVAPI version out of an opened library.
///
/// `dv_get_client_lib_version` takes no session, so this runs before
/// anything else the library can be asked to do -- which is the point, as
/// the answer decides how its structs may be read.
fn probe_version(lib: &araclient) -> Option<Version> {
    let probe = lib.dv_get_client_lib_version.as_ref().ok()?;
    let mut raw = dv_version {
        major: 0,
        minor: 0,
        patch: 0,
        patch_minor: 0,
    };
    // SAFETY: `probe` was resolved from the loaded library, and `raw` is a
    // live, fully initialised `dv_version` for it to write through.
    if unsafe { probe(&mut raw) } != 0 {
        return None;
    }
    Some(Version {
        major: raw.major,
        minor: raw.minor,
        patch: raw.patch,
        patch_minor: raw.patch_minor,
    })
}

/// Decides the ABI from an `ARA2_ABI` override and the probed version.
///
/// `Ok(None)` means the library is unsupported. An override is only
/// honoured where it cannot contradict the library: when the probe failed,
/// or when the reported version is unrecognised but shares the forced
/// ABI's major version. Forcing another layout over a recognised version is
/// an error, since every read through it would be at the wrong offsets.
pub(crate) fn resolve_abi(
    forced: Option<Abi>,
    probed: Option<Version>,
) -> Result<Option<Abi>, error::Error> {
    let known = probed.and_then(Abi::from_version);
    match (forced, probed, known) {
        (None, _, known) => Ok(known),
        (Some(f), _, Some(k)) if f == k => Ok(Some(f)),
        (Some(f), Some(reported), Some(_)) => Err(error::Error::AbiOverrideRejected {
            forced: f,
            reported,
        }),
        (Some(f), None, None) => Ok(Some(f)),
        (Some(f), Some(reported), None) if reported.major == f.major() => Ok(Some(f)),
        (Some(f), Some(reported), None) => Err(error::Error::AbiOverrideRejected {
            forced: f,
            reported,
        }),
        (Some(_), None, Some(_)) => unreachable!("a known ABI needs a probed version"),
    }
}

/// Opens the first usable candidate in [`LIBRARY_NAMES`], returning its
/// common function table, ABI, reported version and the name it loaded
/// under.
pub(crate) fn open_library() -> Result<(araclient, Abi, Option<Version>, &'static str), error::Error>
{
    let forced = abi_override()?;
    let mut last_err = None;
    let mut rejected: Option<error::Error> = None;

    for name in LIBRARY_NAMES {
        let lib = match unsafe { araclient::new(*name) } {
            Ok(lib) => lib,
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };

        let version = probe_version(&lib);
        let resolved = resolve_abi(forced, version)
            .and_then(|abi| abi.ok_or(error::Error::UnsupportedDvapi { name, version }));
        match resolved {
            Ok(abi) => return Ok((lib, abi, version, *name)),
            // Keep going rather than failing here: an image can carry more
            // than one libaraclient, and a later candidate may be a
            // generation this build knows, or the one ARA2_ABI names.
            Err(e) => {
                rejected.get_or_insert(e);
            }
        }
    }

    // A library that loaded but reported an unusable version is a different
    // problem from none of them being installed, and has a different fix,
    // so say which happened.
    if let Some(e) = rejected {
        return Err(e);
    }

    // Report every candidate, not just the last failure: the last name
    // tried is the least likely one to be the library the target actually
    // ships, so on its own it points diagnostics at the wrong file.
    Err(error::Error::LibraryNotFound {
        tried: LIBRARY_NAMES,
        source: last_err.expect("LIBRARY_NAMES is non-empty"),
    })
}

#[cfg(test)]
mod offline_tests {
    use super::*;

    fn v(major: u8, minor: u8) -> Option<Version> {
        Some(Version {
            major,
            minor,
            patch: 0,
            patch_minor: 0,
        })
    }

    #[test]
    fn probed_versions_map_to_their_abi() {
        assert_eq!(resolve_abi(None, v(1, 1)).unwrap(), Some(Abi::V1_1));
        assert_eq!(resolve_abi(None, v(1, 3)).unwrap(), Some(Abi::V1_3));
        assert_eq!(resolve_abi(None, v(3, 0)).unwrap(), Some(Abi::V3_0));
        assert_eq!(resolve_abi(None, v(3, 1)).unwrap(), None);
        assert_eq!(resolve_abi(None, None).unwrap(), None);
    }

    #[test]
    fn forcing_a_different_layout_over_a_known_version_is_rejected() {
        assert!(matches!(
            resolve_abi(Some(Abi::V1_3), v(3, 0)),
            Err(Error::AbiOverrideRejected {
                forced: Abi::V1_3,
                ..
            })
        ));
        assert!(matches!(
            resolve_abi(Some(Abi::V1_1), v(1, 3)),
            Err(Error::AbiOverrideRejected { .. })
        ));
        assert_eq!(
            resolve_abi(Some(Abi::V3_0), v(3, 0)).unwrap(),
            Some(Abi::V3_0)
        );
    }

    #[test]
    fn forcing_within_the_same_major_brings_up_an_unknown_minor() {
        assert_eq!(
            resolve_abi(Some(Abi::V3_0), v(3, 1)).unwrap(),
            Some(Abi::V3_0)
        );
        assert!(matches!(
            resolve_abi(Some(Abi::V1_3), v(3, 1)),
            Err(Error::AbiOverrideRejected { .. })
        ));
    }

    #[test]
    fn forcing_applies_when_the_probe_failed() {
        assert_eq!(resolve_abi(Some(Abi::V1_1), None).unwrap(), Some(Abi::V1_1));
    }

    #[test]
    fn unsupported_dvapi_hints_abi_only_for_known_majors() {
        let message = |major, minor| {
            error::Error::UnsupportedDvapi {
                name: "libaraclient.so",
                version: Some(Version {
                    major,
                    minor,
                    patch: 0,
                    patch_minor: 0,
                }),
            }
            .to_string()
        };
        let m = message(3, 1);
        assert!(
            m.contains("dvapi_v3_1.h") && m.contains("update.sh --verify"),
            "{m}"
        );
        assert!(m.contains("ARA2_ABI") && m.contains("(3.0)"), "{m}");
        assert!(message(1, 4).contains("(1.1 or 1.3)"));
        assert!(!message(4, 0).contains("ARA2_ABI"));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::Session;

    /// Create a test session connected to the local ARA-2 proxy.
    ///
    /// Panics if the proxy is not running or the socket is not available.
    pub fn test_session() -> Session {
        Session::connect()
            .expect("Failed to connect to the ARA-2 proxy. Is rt-sdk-ara2.service running?")
    }

    /// Get the test model path from the ARA2_TEST_MODEL environment variable.
    ///
    /// Panics if the variable is not set.
    pub fn test_model_path() -> std::path::PathBuf {
        std::env::var("ARA2_TEST_MODEL")
            .expect("ARA2_TEST_MODEL env var must be set to a .dvm file path")
            .into()
    }
}
