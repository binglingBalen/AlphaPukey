//! Dynamic Windows Intel MKL (`mkl_rt.2.dll`) CBLAS bridge for row-major FP32 `A @ B^T` GEMM.
//! Loads `cblas_sgemm` lazily at runtime and pins MKL to 1 thread so Rayon workers never oversubscribe.
//! Falls back cleanly to `crate::fallback::sgemm_nt_beta` if MKL is disabled or unavailable.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::OnceLock;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

type SgemmFn = unsafe extern "C" fn(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: *const f32,
    lda: c_int,
    b: *const f32,
    ldb: c_int,
    beta: f32,
    c: *mut f32,
    ldc: c_int,
);

type SetThreadsFn = unsafe extern "C" fn(nt: c_int);

#[allow(unsafe_code)]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

struct MklApi {
    sgemm: SgemmFn,
}

#[allow(unsafe_code)]
unsafe impl Send for MklApi {}
#[allow(unsafe_code)]
unsafe impl Sync for MklApi {}

static MKL: OnceLock<Option<MklApi>> = OnceLock::new();

#[allow(unsafe_code)]
fn load_mkl() -> Option<MklApi> {
    if std::env::var_os("PUKEY_DISABLE_MKL").is_some_and(|v| v != "0" && !v.is_empty()) {
        return None;
    }

    let mut candidates: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("PUKEY_MKL_DLL")
        && !p.is_empty()
    {
        candidates.push(p);
    }
    candidates.push("mkl_rt.2.dll".to_string());

    for path in candidates {
        let Ok(c_path) = CString::new(path) else {
            continue;
        };
        let handle = unsafe { LoadLibraryA(c_path.as_ptr()) };
        if handle.is_null() {
            continue;
        }
        let sgemm_ptr = unsafe { GetProcAddress(handle, c"cblas_sgemm".as_ptr()) };
        if sgemm_ptr.is_null() {
            continue;
        }
        let set_nt_ptr = unsafe { GetProcAddress(handle, c"MKL_Set_Num_Threads".as_ptr()) };
        if !set_nt_ptr.is_null() {
            let set_nt: SetThreadsFn = unsafe { std::mem::transmute(set_nt_ptr) };
            unsafe { set_nt(1) };
        }
        let sgemm: SgemmFn = unsafe { std::mem::transmute(sgemm_ptr) };
        return Some(MklApi { sgemm });
    }
    None
}

#[inline]
pub fn is_active() -> bool {
    MKL.get_or_init(load_mkl).is_some()
}

#[inline]
pub fn sgemm_nt_beta(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    let Some(api) = MKL.get_or_init(load_mkl).as_ref() else {
        crate::fallback::sgemm_nt_beta(m, n, k, a, b, beta, c);
        return;
    };
    assert!(a.len() >= m.checked_mul(k).expect("a size overflow"));
    assert!(b.len() >= n.checked_mul(k).expect("b size overflow"));
    assert!(c.len() >= m.checked_mul(n).expect("c size overflow"));
    let m_i = i32::try_from(m).expect("m > i32::MAX");
    let n_i = i32::try_from(n).expect("n > i32::MAX");
    let k_i = i32::try_from(k).expect("k > i32::MAX");

    #[allow(unsafe_code)]
    unsafe {
        (api.sgemm)(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m_i,
            n_i,
            k_i,
            1.0,
            a.as_ptr(),
            k_i.max(1),
            b.as_ptr(),
            k_i.max(1),
            beta,
            c.as_mut_ptr(),
            n_i.max(1),
        );
    }
}
