//! Guard an incompatible Apple Silicon build before any quantized prefill.
//! A globally forced +i8mm makes is_aarch64_feature_detected!("i8mm")
//! constant true. Ask the kernel independently instead.
use std::io;

fn check_i8mm(required: bool, supported: Option<bool>) -> io::Result<()> {
    if required && supported != Some(true) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this hanzo-engine build requires ARM I8MM but the host does not advertise it. Use a baseline arm64 binary or rebuild on this host with RUSTFLAGS='-C target-cpu=native'. Check parent Cargo config files for a forced +i8mm",
        ));
    }
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn kernel_i8mm() -> Option<bool> {
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of_val(&value);
    // SAFETY: the name is NUL terminated and oldp points at a writable int
    // of the advertised size. No value is written to the kernel.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.optional.arm.FEAT_I8MM".as_ptr(),
            std::ptr::addr_of_mut!(value).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of_val(&value)).then_some(value == 1)
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(super) fn check() -> io::Result<()> {
    if cfg!(target_feature = "i8mm") {
        check_i8mm(true, kernel_i8mm())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_binary_needs_no_optional_extension() {
        for answer in [Some(false), Some(true), None] {
            check_i8mm(false, answer).unwrap();
        }
    }

    #[test]
    fn i8mm_required_build_needs_positive_kernel_support() {
        check_i8mm(true, Some(true)).unwrap();
        for answer in [Some(false), None] {
            let err = check_i8mm(true, answer).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::Unsupported);
            assert!(err.to_string().contains("I8MM"));
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn kernel_query_agrees_with_system_utility() {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.optional.arm.FEAT_I8MM"])
            .output()
            .unwrap();
        let answer = out.status.success().then(|| out.stdout.starts_with(b"1"));
        assert_eq!(kernel_i8mm(), answer);
        assert_eq!(
            check().is_ok(),
            !cfg!(target_feature = "i8mm") || answer == Some(true)
        );
    }
}
