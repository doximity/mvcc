//! Metal / MPSGraph-backed cuBLAS v2 and cuBLASLt implementation (`include/cublas_v2.h`, `include/cublasLt.h`).
//! `libcublas.dylib` and `libcublasLt.dylib` symlink to `libcudart.dylib`.
#![allow(non_snake_case, dead_code, clippy::missing_safety_doc)]
use crate::api::{rt, sid};
use crate::error::SUCCESS;
use crate::memory::Loc;
use crate::metal::{CmdBuf, Device};
use crate::runtime::Runtime;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

pub type CublasStatus = c_int;
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub const CUBLAS_STATUS_NOT_INITIALIZED: CublasStatus = 1;
pub const CUBLAS_STATUS_ALLOC_FAILED: CublasStatus = 3;
pub const CUBLAS_STATUS_INVALID_VALUE: CublasStatus = 7;
pub const CUBLAS_STATUS_EXECUTION_FAILED: CublasStatus = 13;
pub const CUBLAS_STATUS_INTERNAL_ERROR: CublasStatus = 14;
pub const CUBLAS_STATUS_NOT_SUPPORTED: CublasStatus = 15;

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLAS_OP_C: c_int = 2;

const CUBLAS_POINTER_MODE_HOST: c_int = 0;
const CUBLAS_POINTER_MODE_DEVICE: c_int = 1;

const CUBLAS_COMPUTE_16F: c_int = 64;
const CUBLAS_COMPUTE_16F_PEDANTIC: c_int = 65;
const CUBLAS_COMPUTE_64F: c_int = 70;
const CUBLAS_COMPUTE_64F_PEDANTIC: c_int = 71;

const CUDA_R_32F: c_int = 0;
const CUDA_R_64F: c_int = 1;
const CUDA_R_16F: c_int = 2;
const CUDA_R_16BF: c_int = 14;
const CUDA_R_8F_E4M3: c_int = 28;
const CUDA_R_8F_E5M2: c_int = 29;

const CUBLASLT_ORDER_COL: c_int = 0;
const CUBLASLT_ORDER_ROW: c_int = 1;

const CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: c_int = 0;
const CUBLASLT_MATMUL_DESC_SCALE_TYPE: c_int = 1;
const CUBLASLT_MATMUL_DESC_POINTER_MODE: c_int = 2;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: c_int = 19;
const CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: c_int = 21;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 23;

const CUBLASLT_MATRIX_LAYOUT_TYPE: c_int = 0;
const CUBLASLT_MATRIX_LAYOUT_ORDER: c_int = 1;
const CUBLASLT_MATRIX_LAYOUT_ROWS: c_int = 2;
const CUBLASLT_MATRIX_LAYOUT_COLS: c_int = 3;
const CUBLASLT_MATRIX_LAYOUT_LD: c_int = 4;
const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 5;
const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;

const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

const CUBLASLT_ALGO_CONFIG_ID: c_int = 0;
const CUBLASLT_ALGO_CONFIG_TILE_ID: c_int = 1;
const CUBLASLT_ALGO_CONFIG_SPLITK_NUM: c_int = 2;
const CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME: c_int = 3;

const CUBLAS_VERSION: c_int = 12804;

#[repr(C)]
pub struct MvccGemmDesc {
    pub transa: i32,
    pub transb: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub lda: i32,
    pub ldb: i32,
    pub ldc: i32,
    pub ldd: i32,
    pub a_type: i32,
    pub b_type: i32,
    pub c_type: i32,
    pub d_type: i32,
    pub alpha: f32,
    pub beta: f32,
    pub a_buf: *mut c_void,
    pub a_off: u64,
    pub b_buf: *mut c_void,
    pub b_off: u64,
    pub c_buf: *mut c_void,
    pub c_off: u64,
    pub d_buf: *mut c_void,
    pub d_off: u64,
    pub sa_buf: *mut c_void,
    pub sa_off: u64,
    pub sb_buf: *mut c_void,
    pub sb_off: u64,
}

extern "C" {
    fn mvcc_cublas_run_batch(
        dev: *mut c_void,
        queue: *mut c_void,
        fence: *mut c_void,
        wait_val: u64,
        signal_val: u64,
        descs: *const MvccGemmDesc,
        count: usize,
        out_err: *mut c_int,
    ) -> *mut c_void;
}

/// Captured or immediately-executed single GEMM operation (safe to store in `runtime::Op` for CUDA graphs).
#[derive(Clone)]
pub struct CublasGemmOp {
    pub transa: i32,
    pub transb: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub lda: i32,
    pub ldb: i32,
    pub ldc: i32,
    pub ldd: i32,
    pub a_type: i32,
    pub b_type: i32,
    pub c_type: i32,
    pub d_type: i32,
    pub alpha: f32,
    pub beta: f32,
    pub a: Option<Loc>,
    pub b: Option<Loc>,
    pub c: Option<Loc>,
    pub d: Loc,
    pub sa: Option<Loc>,
    pub sb: Option<Loc>,
}

// `Loc` carries `cpu: *mut u8` alongside `Arc<Buffer>`; it is only dereferenced under the Runtime mutex.
unsafe impl Send for CublasGemmOp {}
unsafe impl Sync for CublasGemmOp {}

impl CublasGemmOp {
    pub fn to_desc(&self) -> MvccGemmDesc {
        MvccGemmDesc {
            transa: self.transa,
            transb: self.transb,
            m: self.m,
            n: self.n,
            k: self.k,
            lda: self.lda,
            ldb: self.ldb,
            ldc: self.ldc,
            ldd: self.ldd,
            a_type: self.a_type,
            b_type: self.b_type,
            c_type: self.c_type,
            d_type: self.d_type,
            alpha: self.alpha,
            beta: self.beta,
            a_buf: self.a.as_ref().map(|l| l.buf.0).unwrap_or(std::ptr::null_mut()),
            a_off: self.a.as_ref().map(|l| l.offset).unwrap_or(0),
            b_buf: self.b.as_ref().map(|l| l.buf.0).unwrap_or(std::ptr::null_mut()),
            b_off: self.b.as_ref().map(|l| l.offset).unwrap_or(0),
            c_buf: self.c.as_ref().map(|l| l.buf.0).unwrap_or(std::ptr::null_mut()),
            c_off: self.c.as_ref().map(|l| l.offset).unwrap_or(0),
            d_buf: self.d.buf.0,
            d_off: self.d.offset,
            sa_buf: self.sa.as_ref().map(|l| l.buf.0).unwrap_or(std::ptr::null_mut()),
            sa_off: self.sa.as_ref().map(|l| l.offset).unwrap_or(0),
            sb_buf: self.sb.as_ref().map(|l| l.buf.0).unwrap_or(std::ptr::null_mut()),
            sb_off: self.sb.as_ref().map(|l| l.offset).unwrap_or(0),
        }
    }

    pub fn push_keepalive(&self, out: &mut Vec<std::sync::Arc<crate::metal::Buffer>>) {
        if let Some(l) = &self.a { out.push(l.buf.clone()); }
        if let Some(l) = &self.b { out.push(l.buf.clone()); }
        if let Some(l) = &self.c { out.push(l.buf.clone()); }
        out.push(self.d.buf.clone());
        if let Some(l) = &self.sa { out.push(l.buf.clone()); }
        if let Some(l) = &self.sb { out.push(l.buf.clone()); }
    }
}

pub fn run_batch_on_stream(
    dev: &Device,
    queue: &crate::metal::Queue,
    fence: &crate::metal::SharedEvent,
    wait_val: u64,
    signal_val: u64,
    ops: &[CublasGemmOp],
) -> Result<CmdBuf, c_int> {
    let descs: Vec<MvccGemmDesc> = ops.iter().map(|op| op.to_desc()).collect();
    let mut err: c_int = 0;
    let raw = unsafe {
        mvcc_cublas_run_batch(
            dev.0,
            queue.0,
            fence.0,
            wait_val,
            signal_val,
            descs.as_ptr(),
            descs.len(),
            &mut err,
        )
    };
    if raw.is_null() || err != 0 {
        Err(if err != 0 { err } else { -1 })
    } else {
        Ok(CmdBuf(raw))
    }
}

#[derive(Clone)]
pub struct GroupedGroupDesc {
    pub transa: i32,
    pub transb: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub lda: i32,
    pub ldb: i32,
    pub ldc: i32,
    pub alpha: f32,
    pub beta: f32,
    pub count: usize,
}

#[derive(Clone)]
pub enum PtrArraySource {
    Device(Loc),
    HostSnapshot(Vec<u64>),
}

#[derive(Clone)]
pub struct CublasGroupedGemmOp {
    pub a_type: i32,
    pub b_type: i32,
    pub c_type: i32,
    pub groups: Vec<GroupedGroupDesc>,
    pub a_ptrs: PtrArraySource,
    pub b_ptrs: PtrArraySource,
    pub c_ptrs: PtrArraySource,
}

unsafe impl Send for CublasGroupedGemmOp {}
unsafe impl Sync for CublasGroupedGemmOp {}

// ------------------------------------------------------------------ handles & descriptors

struct CublasCtx {
    stream: usize,
    pointer_mode: c_int,
    math_mode: c_int,
}

#[derive(Clone)]
struct LtMatmulDesc {
    compute_type: c_int,
    scale_type: c_int,
    pointer_mode: c_int,
    transa: c_int,
    transb: c_int,
    epilogue: c_int,
    fast_accum: u8,
    a_scale_ptr: u64,
    b_scale_ptr: u64,
    c_scale_ptr: u64,
    d_scale_ptr: u64,
}

#[derive(Clone)]
struct LtMatrixLayout {
    data_type: c_int,
    order: c_int,
    rows: u64,
    cols: u64,
    ld: i64,
    batch_count: i32,
    batch_stride: i64,
}

#[derive(Clone)]
struct LtPreference {
    max_workspace_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

struct State {
    next_id: u64,
    handles: HashMap<u64, CublasCtx>,
    lt_handles: HashMap<u64, ()>,
    lt_descs: HashMap<u64, LtMatmulDesc>,
    lt_layouts: HashMap<u64, LtMatrixLayout>,
    lt_prefs: HashMap<u64, LtPreference>,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State {
            next_id: 1,
            handles: HashMap::new(),
            lt_handles: HashMap::new(),
            lt_descs: HashMap::new(),
            lt_layouts: HashMap::new(),
            lt_prefs: HashMap::new(),
        })
    })
}

fn alloc_id(st: &mut State) -> u64 {
    let id = st.next_id;
    st.next_id += 1;
    id
}

fn is_supported_in_dt(dt: c_int) -> bool {
    matches!(dt, CUDA_R_32F | CUDA_R_16F | CUDA_R_16BF | CUDA_R_8F_E4M3 | CUDA_R_8F_E5M2)
}

fn is_supported_out_dt(dt: c_int) -> bool {
    matches!(dt, CUDA_R_32F | CUDA_R_16F | CUDA_R_16BF)
}

fn elem_size(dt: c_int) -> usize {
    match dt {
        CUDA_R_32F => 4,
        CUDA_R_64F => 8,
        CUDA_R_16F | CUDA_R_16BF => 2,
        CUDA_R_8F_E4M3 | CUDA_R_8F_E5M2 => 1,
        _ => 0,
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            s | (ee << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn scale_dt_from_compute(compute_type: c_int) -> c_int {
    match compute_type {
        CUBLAS_COMPUTE_16F | CUBLAS_COMPUTE_16F_PEDANTIC => CUDA_R_16F,
        CUBLAS_COMPUTE_64F | CUBLAS_COMPUTE_64F_PEDANTIC => CUDA_R_64F,
        _ => CUDA_R_32F,
    }
}

unsafe fn read_scalar_at(ptr: *const u8, scale_dt: c_int, idx: usize) -> f32 {
    match scale_dt {
        CUDA_R_16F => {
            let v = std::ptr::read_unaligned((ptr as *const u16).add(idx));
            f16_bits_to_f32(v)
        }
        CUDA_R_64F => std::ptr::read_unaligned((ptr as *const f64).add(idx)) as f32,
        _ => std::ptr::read_unaligned((ptr as *const f32).add(idx)),
    }
}

fn read_scalar(
    r: &mut Runtime,
    stream_id: u64,
    ptr: *const c_void,
    scale_dt: c_int,
    pointer_mode: c_int,
) -> Result<f32, CublasStatus> {
    if ptr.is_null() {
        return Err(CUBLAS_STATUS_INVALID_VALUE);
    }
    if pointer_mode == CUBLAS_POINTER_MODE_DEVICE {
        if let Some(loc) = r.resolve_any(ptr as u64) {
            if r.sync_stream(stream_id) != SUCCESS {
                return Err(CUBLAS_STATUS_EXECUTION_FAILED);
            }
            return Ok(unsafe { read_scalar_at(loc.cpu, scale_dt, 0) });
        }
    }
    Ok(unsafe { read_scalar_at(ptr as *const u8, scale_dt, 0) })
}

fn build_gemm_op(
    r: &Runtime,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    beta: f32,
    a_ptr: u64,
    a_type: c_int,
    lda: c_int,
    b_ptr: u64,
    b_type: c_int,
    ldb: c_int,
    c_ptr: u64,
    c_type: c_int,
    ldc: c_int,
    d_ptr: u64,
    d_type: c_int,
    ldd: c_int,
    sa_ptr: u64,
    sb_ptr: u64,
) -> Result<Option<CublasGemmOp>, CublasStatus> {
    if m < 0 || n < 0 || k < 0 {
        return Err(CUBLAS_STATUS_INVALID_VALUE);
    }
    if !is_supported_in_dt(a_type) || !is_supported_in_dt(b_type) || !is_supported_out_dt(d_type) {
        return Err(CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if beta != 0.0 && !is_supported_out_dt(c_type) {
        return Err(CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }
    let min_lda = if transa == CUBLAS_OP_N { m } else { k };
    let min_ldb = if transb == CUBLAS_OP_N { k } else { n };
    if (k > 0 && (lda < min_lda || ldb < min_ldb)) || ldd < m || (beta != 0.0 && ldc < m) {
        return Err(CUBLAS_STATUS_INVALID_VALUE);
    }
    let d_loc = r.resolve_any(d_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?;
    let (a_loc, b_loc) = if k > 0 {
        (
            Some(r.resolve_any(a_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?),
            Some(r.resolve_any(b_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?),
        )
    } else {
        (None, None)
    };
    let c_loc = if beta != 0.0 {
        Some(r.resolve_any(c_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?)
    } else {
        None
    };
    let sa_loc = if sa_ptr != 0 {
        Some(r.resolve_any(sa_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?)
    } else {
        None
    };
    let sb_loc = if sb_ptr != 0 {
        Some(r.resolve_any(sb_ptr).ok_or(CUBLAS_STATUS_INVALID_VALUE)?)
    } else {
        None
    };
    Ok(Some(CublasGemmOp {
        transa,
        transb,
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        ldd,
        a_type,
        b_type,
        c_type,
        d_type,
        alpha,
        beta,
        a: a_loc,
        b: b_loc,
        c: c_loc,
        d: d_loc,
        sa: sa_loc,
        sb: sb_loc,
    }))
}

// ------------------------------------------------------------------ cuBLAS v2 C ABI

#[no_mangle]
pub extern "C" fn cublasCreate_v2(handle: *mut *mut c_void) -> CublasStatus {
    if handle.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    // Ensure Metal runtime is initialized.
    if rt().is_err() {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let mut st = state().lock().unwrap();
    let id = alloc_id(&mut st);
    st.handles.insert(
        id,
        CublasCtx {
            stream: 0,
            pointer_mode: CUBLAS_POINTER_MODE_HOST,
            math_mode: 0,
        },
    );
    unsafe { *handle = id as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasCreate(handle: *mut *mut c_void) -> CublasStatus {
    cublasCreate_v2(handle)
}

#[no_mangle]
pub extern "C" fn cublasDestroy_v2(handle: *mut c_void) -> CublasStatus {
    if handle.is_null() {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let mut st = state().lock().unwrap();
    if st.handles.remove(&(handle as u64)).is_some() {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_NOT_INITIALIZED
    }
}

#[no_mangle]
pub extern "C" fn cublasDestroy(handle: *mut c_void) -> CublasStatus {
    cublasDestroy_v2(handle)
}

#[no_mangle]
pub extern "C" fn cublasGetVersion_v2(_handle: *mut c_void, version: *mut c_int) -> CublasStatus {
    if version.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe { *version = CUBLAS_VERSION };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasSetStream_v2(handle: *mut c_void, stream: *mut c_void) -> CublasStatus {
    let mut st = state().lock().unwrap();
    let Some(ctx) = st.handles.get_mut(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    ctx.stream = stream as usize;
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasSetStream(handle: *mut c_void, stream: *mut c_void) -> CublasStatus {
    cublasSetStream_v2(handle, stream)
}

#[no_mangle]
pub extern "C" fn cublasGetStream_v2(handle: *mut c_void, stream: *mut *mut c_void) -> CublasStatus {
    if stream.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let st = state().lock().unwrap();
    let Some(ctx) = st.handles.get(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    unsafe { *stream = ctx.stream as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasGetStream(handle: *mut c_void, stream: *mut *mut c_void) -> CublasStatus {
    cublasGetStream_v2(handle, stream)
}

#[no_mangle]
pub extern "C" fn cublasSetWorkspace_v2(
    handle: *mut c_void,
    _workspace: *mut c_void,
    _size: usize,
) -> CublasStatus {
    let st = state().lock().unwrap();
    if st.handles.contains_key(&(handle as u64)) {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_NOT_INITIALIZED
    }
}

#[no_mangle]
pub extern "C" fn cublasSetWorkspace(
    handle: *mut c_void,
    workspace: *mut c_void,
    size: usize,
) -> CublasStatus {
    cublasSetWorkspace_v2(handle, workspace, size)
}

#[no_mangle]
pub extern "C" fn cublasSetPointerMode_v2(handle: *mut c_void, mode: c_int) -> CublasStatus {
    if mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let Some(ctx) = st.handles.get_mut(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    ctx.pointer_mode = mode;
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasGetPointerMode_v2(handle: *mut c_void, mode: *mut c_int) -> CublasStatus {
    if mode.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let st = state().lock().unwrap();
    let Some(ctx) = st.handles.get(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    unsafe { *mode = ctx.pointer_mode };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasSetMathMode(handle: *mut c_void, mode: c_int) -> CublasStatus {
    let mut st = state().lock().unwrap();
    let Some(ctx) = st.handles.get_mut(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    ctx.math_mode = mode;
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasGetMathMode(handle: *mut c_void, mode: *mut c_int) -> CublasStatus {
    if mode.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let st = state().lock().unwrap();
    let Some(ctx) = st.handles.get(&(handle as u64)) else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    unsafe { *mode = ctx.math_mode };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasGetStatusName(status: CublasStatus) -> *const c_char {
    let s: &'static [u8] = match status {
        CUBLAS_STATUS_SUCCESS => b"CUBLAS_STATUS_SUCCESS\0",
        CUBLAS_STATUS_NOT_INITIALIZED => b"CUBLAS_STATUS_NOT_INITIALIZED\0",
        CUBLAS_STATUS_ALLOC_FAILED => b"CUBLAS_STATUS_ALLOC_FAILED\0",
        CUBLAS_STATUS_INVALID_VALUE => b"CUBLAS_STATUS_INVALID_VALUE\0",
        CUBLAS_STATUS_EXECUTION_FAILED => b"CUBLAS_STATUS_EXECUTION_FAILED\0",
        CUBLAS_STATUS_INTERNAL_ERROR => b"CUBLAS_STATUS_INTERNAL_ERROR\0",
        CUBLAS_STATUS_NOT_SUPPORTED => b"CUBLAS_STATUS_NOT_SUPPORTED\0",
        _ => b"CUBLAS_STATUS_UNKNOWN\0",
    };
    s.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn cublasGetStatusString(status: CublasStatus) -> *const c_char {
    cublasGetStatusName(status)
}

#[no_mangle]
pub extern "C" fn cublasSgemm_v2(
    handle: *mut c_void,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    A: *const f32,
    lda: c_int,
    B: *const f32,
    ldb: c_int,
    beta: *const f32,
    C: *mut f32,
    ldc: c_int,
) -> CublasStatus {
    cublasGemmEx(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha as *const c_void,
        A as *const c_void,
        CUDA_R_32F,
        lda,
        B as *const c_void,
        CUDA_R_32F,
        ldb,
        beta as *const c_void,
        C as *mut c_void,
        CUDA_R_32F,
        ldc,
        68, // CUBLAS_COMPUTE_32F
        -1,
    )
}

#[no_mangle]
pub extern "C" fn cublasSgemm(
    handle: *mut c_void,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    A: *const f32,
    lda: c_int,
    B: *const f32,
    ldb: c_int,
    beta: *const f32,
    C: *mut f32,
    ldc: c_int,
) -> CublasStatus {
    cublasSgemm_v2(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
}

#[no_mangle]
pub extern "C" fn cublasGemmEx(
    handle: *mut c_void,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    Atype: c_int,
    lda: c_int,
    B: *const c_void,
    Btype: c_int,
    ldb: c_int,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: c_int,
    ldc: c_int,
    computeType: c_int,
    _algo: c_int,
) -> CublasStatus {
    let (stream_h, ptr_mode) = {
        let st = state().lock().unwrap();
        let Some(ctx) = st.handles.get(&(handle as u64)) else {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (ctx.stream as *const c_void, ctx.pointer_mode)
    };
    let Ok(mut r) = rt() else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    let Ok(s) = sid(&r, stream_h) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    let scale_dt = scale_dt_from_compute(computeType);
    let alpha_v = match read_scalar(&mut r, s, alpha, scale_dt, ptr_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let beta_v = match read_scalar(&mut r, s, beta, scale_dt, ptr_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let op = match build_gemm_op(
        &r,
        transa,
        transb,
        m,
        n,
        k,
        alpha_v,
        beta_v,
        A as u64,
        Atype,
        lda,
        B as u64,
        Btype,
        ldb,
        C as u64,
        Ctype,
        ldc,
        C as u64,
        Ctype,
        ldc,
        0,
        0,
    ) {
        Ok(Some(op)) => op,
        Ok(None) => return CUBLAS_STATUS_SUCCESS,
        Err(e) => return e,
    };
    if r.run_cublas_gemm(s, op) == SUCCESS {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_EXECUTION_FAILED
    }
}

#[no_mangle]
pub extern "C" fn cublasGemmStridedBatchedEx(
    handle: *mut c_void,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    Atype: c_int,
    lda: c_int,
    strideA: i64,
    B: *const c_void,
    Btype: c_int,
    ldb: c_int,
    strideB: i64,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: c_int,
    ldc: c_int,
    strideC: i64,
    batchCount: c_int,
    computeType: c_int,
    _algo: c_int,
) -> CublasStatus {
    if batchCount < 0 {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if batchCount == 0 || m == 0 || n == 0 {
        return CUBLAS_STATUS_SUCCESS;
    }
    let (stream_h, ptr_mode) = {
        let st = state().lock().unwrap();
        let Some(ctx) = st.handles.get(&(handle as u64)) else {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (ctx.stream as *const c_void, ctx.pointer_mode)
    };
    let Ok(mut r) = rt() else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    let Ok(s) = sid(&r, stream_h) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    let scale_dt = scale_dt_from_compute(computeType);
    let alpha_v = match read_scalar(&mut r, s, alpha, scale_dt, ptr_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let beta_v = match read_scalar(&mut r, s, beta, scale_dt, ptr_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let ea = elem_size(Atype) as i64;
    let eb = elem_size(Btype) as i64;
    let ec = elem_size(Ctype) as i64;
    if ea == 0 || eb == 0 || ec == 0 {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    let mut ops = Vec::with_capacity(batchCount as usize);
    for i in 0..(batchCount as i64) {
        let ap = (A as u64).wrapping_add((i * strideA * ea) as u64);
        let bp = (B as u64).wrapping_add((i * strideB * eb) as u64);
        let cp = (C as u64).wrapping_add((i * strideC * ec) as u64);
        match build_gemm_op(
            &r, transa, transb, m, n, k, alpha_v, beta_v, ap, Atype, lda, bp, Btype, ldb, cp,
            Ctype, ldc, cp, Ctype, ldc, 0, 0,
        ) {
            Ok(Some(op)) => ops.push(op),
            Ok(None) => {}
            Err(e) => return e,
        }
    }
    if r.run_cublas_gemm_batch(s, ops) == SUCCESS {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_EXECUTION_FAILED
    }
}

#[no_mangle]
pub extern "C" fn cublasGemmGroupedBatchedEx(
    handle: *mut c_void,
    transa_array: *const c_int,
    transb_array: *const c_int,
    m_array: *const c_int,
    n_array: *const c_int,
    k_array: *const c_int,
    alpha_array: *const c_void,
    Aarray: *const *const c_void,
    Atype: c_int,
    lda_array: *const c_int,
    Barray: *const *const c_void,
    Btype: c_int,
    ldb_array: *const c_int,
    beta_array: *const c_void,
    Carray: *const *mut c_void,
    Ctype: c_int,
    ldc_array: *const c_int,
    group_count: c_int,
    group_size: *const c_int,
    computeType: c_int,
) -> CublasStatus {
    if group_count < 0 {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if group_count == 0 {
        return CUBLAS_STATUS_SUCCESS;
    }
    if transa_array.is_null()
        || transb_array.is_null()
        || m_array.is_null()
        || n_array.is_null()
        || k_array.is_null()
        || alpha_array.is_null()
        || Aarray.is_null()
        || lda_array.is_null()
        || Barray.is_null()
        || ldb_array.is_null()
        || beta_array.is_null()
        || Carray.is_null()
        || ldc_array.is_null()
        || group_size.is_null()
    {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if !is_supported_in_dt(Atype) || !is_supported_in_dt(Btype) || !is_supported_out_dt(Ctype) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    let stream_h = {
        let st = state().lock().unwrap();
        let Some(ctx) = st.handles.get(&(handle as u64)) else {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        };
        ctx.stream as *const c_void
    };
    let Ok(mut r) = rt() else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    let Ok(s) = sid(&r, stream_h) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };

    let scale_dt = scale_dt_from_compute(computeType);
    let mut groups = Vec::with_capacity(group_count as usize);
    let mut total_mats: usize = 0;
    for g in 0..(group_count as usize) {
        let gs = unsafe { *group_size.add(g) };
        if gs < 0 {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        let gd = unsafe {
            GroupedGroupDesc {
                transa: *transa_array.add(g),
                transb: *transb_array.add(g),
                m: *m_array.add(g),
                n: *n_array.add(g),
                k: *k_array.add(g),
                lda: *lda_array.add(g),
                ldb: *ldb_array.add(g),
                ldc: *ldc_array.add(g),
                alpha: read_scalar_at(alpha_array as *const u8, scale_dt, g),
                beta: read_scalar_at(beta_array as *const u8, scale_dt, g),
                count: gs as usize,
            }
        };
        total_mats += gd.count;
        groups.push(gd);
    }
    if total_mats == 0 {
        return CUBLAS_STATUS_SUCCESS;
    }

    let make_src = |r: &Runtime, ptr: *const *const c_void| -> PtrArraySource {
        if let Some(loc) = r.resolve_any(ptr as u64) {
            PtrArraySource::Device(loc)
        } else {
            let mut v = Vec::with_capacity(total_mats);
            for i in 0..total_mats {
                v.push(unsafe { *ptr.add(i) } as u64);
            }
            PtrArraySource::HostSnapshot(v)
        }
    };
    let a_ptrs = make_src(&r, Aarray);
    let b_ptrs = make_src(&r, Barray);
    let c_ptrs = make_src(&r, Carray as *const *const c_void);

    let gop = CublasGroupedGemmOp {
        a_type: Atype,
        b_type: Btype,
        c_type: Ctype,
        groups,
        a_ptrs,
        b_ptrs,
        c_ptrs,
    };
    if r.run_cublas_grouped_gemm(s, gop) == SUCCESS {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_EXECUTION_FAILED
    }
}

/// Expand a `CublasGroupedGemmOp` into concrete `CublasGemmOp`s (after syncing stream if pointer arrays live on device).
pub fn expand_grouped_op(r: &Runtime, gop: &CublasGroupedGemmOp) -> Result<Vec<CublasGemmOp>, CublasStatus> {
    let read_ptr = |src: &PtrArraySource, idx: usize| -> u64 {
        match src {
            PtrArraySource::Device(loc) => unsafe {
                std::ptr::read_unaligned((loc.cpu as *const u64).add(idx))
            },
            PtrArraySource::HostSnapshot(v) => v[idx],
        }
    };
    let mut ops = Vec::new();
    let mut idx = 0usize;
    for g in &gop.groups {
        for _ in 0..g.count {
            let ap = read_ptr(&gop.a_ptrs, idx);
            let bp = read_ptr(&gop.b_ptrs, idx);
            let cp = read_ptr(&gop.c_ptrs, idx);
            idx += 1;
            if let Some(op) = build_gemm_op(
                r,
                g.transa,
                g.transb,
                g.m,
                g.n,
                g.k,
                g.alpha,
                g.beta,
                ap,
                gop.a_type,
                g.lda,
                bp,
                gop.b_type,
                g.ldb,
                cp,
                gop.c_type,
                g.ldc,
                cp,
                gop.c_type,
                g.ldc,
                0,
                0,
            )? {
                ops.push(op);
            }
        }
    }
    Ok(ops)
}

// ------------------------------------------------------------------ cuBLASLt C ABI

#[no_mangle]
pub extern "C" fn cublasLtCreate(lightHandle: *mut *mut c_void) -> CublasStatus {
    if lightHandle.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if rt().is_err() {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let mut st = state().lock().unwrap();
    let id = alloc_id(&mut st);
    st.lt_handles.insert(id, ());
    unsafe { *lightHandle = id as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtDestroy(lightHandle: *mut c_void) -> CublasStatus {
    let mut st = state().lock().unwrap();
    if st.lt_handles.remove(&(lightHandle as u64)).is_some() {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_NOT_INITIALIZED
    }
}

#[no_mangle]
pub extern "C" fn cublasLtGetVersion() -> usize {
    CUBLAS_VERSION as usize
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescCreate(
    matmulDesc: *mut *mut c_void,
    computeType: c_int,
    scaleType: c_int,
) -> CublasStatus {
    if matmulDesc.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let id = alloc_id(&mut st);
    st.lt_descs.insert(
        id,
        LtMatmulDesc {
            compute_type: computeType,
            scale_type: scaleType,
            pointer_mode: CUBLAS_POINTER_MODE_HOST,
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            epilogue: 1,
            fast_accum: 0,
            a_scale_ptr: 0,
            b_scale_ptr: 0,
            c_scale_ptr: 0,
            d_scale_ptr: 0,
        },
    );
    unsafe { *matmulDesc = id as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescDestroy(matmulDesc: *mut c_void) -> CublasStatus {
    let mut st = state().lock().unwrap();
    st.lt_descs.remove(&(matmulDesc as u64));
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescSetAttribute(
    matmulDesc: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatus {
    if buf.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let Some(d) = st.lt_descs.get_mut(&(matmulDesc as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    unsafe {
        match attr {
            CUBLASLT_MATMUL_DESC_COMPUTE_TYPE if sizeInBytes >= 4 => d.compute_type = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_SCALE_TYPE if sizeInBytes >= 4 => d.scale_type = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_POINTER_MODE if sizeInBytes >= 4 => d.pointer_mode = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_TRANSA if sizeInBytes >= 4 => d.transa = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_TRANSB if sizeInBytes >= 4 => d.transb = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_EPILOGUE if sizeInBytes >= 4 => d.epilogue = *(buf as *const c_int),
            CUBLASLT_MATMUL_DESC_FAST_ACCUM if sizeInBytes >= 1 => d.fast_accum = *(buf as *const u8),
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER if sizeInBytes >= 8 => d.a_scale_ptr = *(buf as *const u64),
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER if sizeInBytes >= 8 => d.b_scale_ptr = *(buf as *const u64),
            CUBLASLT_MATMUL_DESC_C_SCALE_POINTER if sizeInBytes >= 8 => d.c_scale_ptr = *(buf as *const u64),
            CUBLASLT_MATMUL_DESC_D_SCALE_POINTER if sizeInBytes >= 8 => d.d_scale_ptr = *(buf as *const u64),
            _ => {}
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescGetAttribute(
    matmulDesc: *mut c_void,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatus {
    let st = state().lock().unwrap();
    let Some(d) = st.lt_descs.get(&(matmulDesc as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    let mut written = 0usize;
    unsafe {
        match attr {
            CUBLASLT_MATMUL_DESC_COMPUTE_TYPE => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.compute_type; } }
            CUBLASLT_MATMUL_DESC_SCALE_TYPE => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.scale_type; } }
            CUBLASLT_MATMUL_DESC_POINTER_MODE => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.pointer_mode; } }
            CUBLASLT_MATMUL_DESC_TRANSA => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.transa; } }
            CUBLASLT_MATMUL_DESC_TRANSB => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.transb; } }
            CUBLASLT_MATMUL_DESC_EPILOGUE => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = d.epilogue; } }
            CUBLASLT_MATMUL_DESC_FAST_ACCUM => { written = 1; if !buf.is_null() && sizeInBytes >= 1 { *(buf as *mut u8) = d.fast_accum; } }
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut u64) = d.a_scale_ptr; } }
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut u64) = d.b_scale_ptr; } }
            _ => return CUBLAS_STATUS_INVALID_VALUE,
        }
        if !sizeWritten.is_null() {
            *sizeWritten = written;
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutCreate(
    matLayout: *mut *mut c_void,
    data_type: c_int,
    rows: u64,
    cols: u64,
    ld: i64,
) -> CublasStatus {
    if matLayout.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let id = alloc_id(&mut st);
    st.lt_layouts.insert(
        id,
        LtMatrixLayout {
            data_type,
            order: CUBLASLT_ORDER_COL,
            rows,
            cols,
            ld,
            batch_count: 1,
            batch_stride: 0,
        },
    );
    unsafe { *matLayout = id as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutDestroy(matLayout: *mut c_void) -> CublasStatus {
    let mut st = state().lock().unwrap();
    st.lt_layouts.remove(&(matLayout as u64));
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutSetAttribute(
    matLayout: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatus {
    if buf.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let Some(l) = st.lt_layouts.get_mut(&(matLayout as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    unsafe {
        match attr {
            CUBLASLT_MATRIX_LAYOUT_TYPE if sizeInBytes >= 4 => l.data_type = *(buf as *const c_int),
            CUBLASLT_MATRIX_LAYOUT_ORDER if sizeInBytes >= 4 => l.order = *(buf as *const c_int),
            CUBLASLT_MATRIX_LAYOUT_ROWS if sizeInBytes >= 8 => l.rows = *(buf as *const u64),
            CUBLASLT_MATRIX_LAYOUT_COLS if sizeInBytes >= 8 => l.cols = *(buf as *const u64),
            CUBLASLT_MATRIX_LAYOUT_LD if sizeInBytes >= 8 => l.ld = *(buf as *const i64),
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT if sizeInBytes >= 4 => l.batch_count = *(buf as *const i32),
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET if sizeInBytes >= 8 => l.batch_stride = *(buf as *const i64),
            _ => {}
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutGetAttribute(
    matLayout: *mut c_void,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatus {
    let st = state().lock().unwrap();
    let Some(l) = st.lt_layouts.get(&(matLayout as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    let mut written = 0usize;
    unsafe {
        match attr {
            CUBLASLT_MATRIX_LAYOUT_TYPE => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = l.data_type; } }
            CUBLASLT_MATRIX_LAYOUT_ORDER => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut c_int) = l.order; } }
            CUBLASLT_MATRIX_LAYOUT_ROWS => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut u64) = l.rows; } }
            CUBLASLT_MATRIX_LAYOUT_COLS => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut u64) = l.cols; } }
            CUBLASLT_MATRIX_LAYOUT_LD => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut i64) = l.ld; } }
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => { written = 4; if !buf.is_null() && sizeInBytes >= 4 { *(buf as *mut i32) = l.batch_count; } }
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => { written = 8; if !buf.is_null() && sizeInBytes >= 8 { *(buf as *mut i64) = l.batch_stride; } }
            _ => return CUBLAS_STATUS_INVALID_VALUE,
        }
        if !sizeWritten.is_null() {
            *sizeWritten = written;
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceCreate(pref: *mut *mut c_void) -> CublasStatus {
    if pref.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let id = alloc_id(&mut st);
    st.lt_prefs.insert(id, LtPreference { max_workspace_bytes: 0 });
    unsafe { *pref = id as *mut c_void };
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceDestroy(pref: *mut c_void) -> CublasStatus {
    let mut st = state().lock().unwrap();
    st.lt_prefs.remove(&(pref as u64));
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceSetAttribute(
    pref: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatus {
    if buf.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut st = state().lock().unwrap();
    let Some(p) = st.lt_prefs.get_mut(&(pref as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    if attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && sizeInBytes >= 8 {
        p.max_workspace_bytes = unsafe { *(buf as *const u64) };
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceGetAttribute(
    pref: *mut c_void,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatus {
    let st = state().lock().unwrap();
    let Some(p) = st.lt_prefs.get(&(pref as u64)) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    if attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES {
        unsafe {
            if !buf.is_null() && sizeInBytes >= 8 {
                *(buf as *mut u64) = p.max_workspace_bytes;
            }
            if !sizeWritten.is_null() {
                *sizeWritten = 8;
            }
        }
        return CUBLAS_STATUS_SUCCESS;
    }
    CUBLAS_STATUS_INVALID_VALUE
}

fn validate_lt_problem(
    d: &LtMatmulDesc,
    a: &LtMatrixLayout,
    b: &LtMatrixLayout,
    c: &LtMatrixLayout,
    out: &LtMatrixLayout,
) -> Result<(c_int, c_int, c_int, c_int, c_int, bool), CublasStatus> {
    if !is_supported_in_dt(a.data_type)
        || !is_supported_in_dt(b.data_type)
        || !is_supported_out_dt(out.data_type)
    {
        return Err(CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if c.data_type != out.data_type && !is_supported_out_dt(c.data_type) {
        return Err(CUBLAS_STATUS_NOT_SUPPORTED);
    }
    // Canonicalize row-major layouts into column-major equivalents.
    let flip = |op: c_int| if op == CUBLAS_OP_N { CUBLAS_OP_T } else { CUBLAS_OP_N };
    let ta = if a.order == CUBLASLT_ORDER_ROW { flip(d.transa) } else { d.transa };
    let tb = if b.order == CUBLASLT_ORDER_ROW { flip(d.transb) } else { d.transb };
    let (a_r, a_c) = if a.order == CUBLASLT_ORDER_ROW { (a.cols, a.rows) } else { (a.rows, a.cols) };
    let (b_r, b_c) = if b.order == CUBLASLT_ORDER_ROW { (b.cols, b.rows) } else { (b.rows, b.cols) };
    let m = if ta == CUBLAS_OP_N { a_r } else { a_c };
    let k_a = if ta == CUBLAS_OP_N { a_c } else { a_r };
    let k_b = if tb == CUBLAS_OP_N { b_r } else { b_c };
    let n = if tb == CUBLAS_OP_N { b_c } else { b_r };
    if k_a != k_b {
        return Err(CUBLAS_STATUS_INVALID_VALUE);
    }
    let out_row_major = out.order == CUBLASLT_ORDER_ROW;
    let (exp_r, exp_c) = (m, n);
    if out.rows != exp_r || out.cols != exp_c {
        return Err(CUBLAS_STATUS_INVALID_VALUE);
    }
    Ok((ta, tb, m as c_int, n as c_int, k_a as c_int, out_row_major))
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: *mut c_void,
    operationDesc: *mut c_void,
    Adesc: *mut c_void,
    Bdesc: *mut c_void,
    Cdesc: *mut c_void,
    Ddesc: *mut c_void,
    _preference: *mut c_void,
    requestedAlgoCount: c_int,
    heuristicResultsArray: *mut CublasLtMatmulHeuristicResult,
    returnAlgoCount: *mut c_int,
) -> CublasStatus {
    if returnAlgoCount.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe { *returnAlgoCount = 0 };
    if requestedAlgoCount <= 0 || heuristicResultsArray.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let st = state().lock().unwrap();
    if !st.lt_handles.contains_key(&(lightHandle as u64)) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let (Some(d), Some(a), Some(b), Some(c), Some(out)) = (
        st.lt_descs.get(&(operationDesc as u64)),
        st.lt_layouts.get(&(Adesc as u64)),
        st.lt_layouts.get(&(Bdesc as u64)),
        st.lt_layouts.get(&(Cdesc as u64)),
        st.lt_layouts.get(&(Ddesc as u64)),
    ) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    if let Err(e) = validate_lt_problem(d, a, b, c, out) {
        return e;
    }
    let mut res = CublasLtMatmulHeuristicResult {
        algo: CublasLtMatmulAlgo { data: [0; 8] },
        workspace_size: 0,
        state: CUBLAS_STATUS_SUCCESS,
        waves_count: 1.0,
        reserved: [0; 4],
    };
    res.algo.data[0] = 1; // MPSGraph default algo id
    res.algo.data[2] = 1; // splitk = 1
    unsafe {
        *heuristicResultsArray = res;
        *returnAlgoCount = 1;
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoCheck(
    lightHandle: *mut c_void,
    operationDesc: *mut c_void,
    Adesc: *mut c_void,
    Bdesc: *mut c_void,
    Cdesc: *mut c_void,
    Ddesc: *mut c_void,
    algo: *const CublasLtMatmulAlgo,
    result: *mut CublasLtMatmulHeuristicResult,
) -> CublasStatus {
    if algo.is_null() || result.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    let st = state().lock().unwrap();
    if !st.lt_handles.contains_key(&(lightHandle as u64)) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let (Some(d), Some(a), Some(b), Some(c), Some(out)) = (
        st.lt_descs.get(&(operationDesc as u64)),
        st.lt_layouts.get(&(Adesc as u64)),
        st.lt_layouts.get(&(Bdesc as u64)),
        st.lt_layouts.get(&(Cdesc as u64)),
        st.lt_layouts.get(&(Ddesc as u64)),
    ) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    if let Err(e) = validate_lt_problem(d, a, b, c, out) {
        return e;
    }
    let alg = unsafe { *algo };
    let splitk = alg.data[2] as i32;
    if splitk > 1 {
        // MPSGraph handles K-partitioning internally; decline explicit split-K variants so autotuners don't waste time.
        unsafe {
            *result = CublasLtMatmulHeuristicResult {
                algo: alg,
                workspace_size: 0,
                state: CUBLAS_STATUS_NOT_SUPPORTED,
                waves_count: 0.0,
                reserved: [0; 4],
            };
        }
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    unsafe {
        *result = CublasLtMatmulHeuristicResult {
            algo: alg,
            workspace_size: 0,
            state: CUBLAS_STATUS_SUCCESS,
            waves_count: 1.0,
            reserved: [0; 4],
        };
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigSetAttribute(
    algo: *mut CublasLtMatmulAlgo,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatus {
    if algo.is_null() || buf.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe {
        let a = &mut *algo;
        match attr {
            CUBLASLT_ALGO_CONFIG_ID if sizeInBytes >= 4 => a.data[0] = *(buf as *const i32) as u64,
            CUBLASLT_ALGO_CONFIG_TILE_ID if sizeInBytes >= 4 => a.data[1] = *(buf as *const i32) as u64,
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM if sizeInBytes >= 4 => a.data[2] = *(buf as *const i32) as u64,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME if sizeInBytes >= 4 => a.data[3] = *(buf as *const i32) as u64,
            _ => {}
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigGetAttribute(
    algo: *const CublasLtMatmulAlgo,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatus {
    if algo.is_null() {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe {
        let a = &*algo;
        let idx = match attr {
            CUBLASLT_ALGO_CONFIG_ID => 0,
            CUBLASLT_ALGO_CONFIG_TILE_ID => 1,
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM => 2,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME => 3,
            _ => return CUBLAS_STATUS_INVALID_VALUE,
        };
        if !buf.is_null() && sizeInBytes >= 4 {
            *(buf as *mut i32) = a.data[idx] as i32;
        }
        if !sizeWritten.is_null() {
            *sizeWritten = 4;
        }
    }
    CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmul(
    lightHandle: *mut c_void,
    computeDesc: *mut c_void,
    alpha: *const c_void,
    A: *const c_void,
    Adesc: *mut c_void,
    B: *const c_void,
    Bdesc: *mut c_void,
    beta: *const c_void,
    C: *const c_void,
    Cdesc: *mut c_void,
    D: *mut c_void,
    Ddesc: *mut c_void,
    _algo: *const CublasLtMatmulAlgo,
    _workspace: *mut c_void,
    _workspaceSizeInBytes: usize,
    stream: *mut c_void,
) -> CublasStatus {
    let (desc, lA, lB, lC, lD) = {
        let st = state().lock().unwrap();
        if !st.lt_handles.contains_key(&(lightHandle as u64)) {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        }
        let (Some(d), Some(a), Some(b), Some(c), Some(out)) = (
            st.lt_descs.get(&(computeDesc as u64)),
            st.lt_layouts.get(&(Adesc as u64)),
            st.lt_layouts.get(&(Bdesc as u64)),
            st.lt_layouts.get(&(Cdesc as u64)),
            st.lt_layouts.get(&(Ddesc as u64)),
        ) else {
            return CUBLAS_STATUS_INVALID_VALUE;
        };
        (d.clone(), a.clone(), b.clone(), c.clone(), out.clone())
    };
    let (ta, tb, m, n, k, out_row_major) = match validate_lt_problem(&desc, &lA, &lB, &lC, &lD) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let Ok(mut r) = rt() else {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    };
    let Ok(s) = sid(&r, stream) else {
        return CUBLAS_STATUS_INVALID_VALUE;
    };
    let alpha_v = match read_scalar(&mut r, s, alpha, desc.scale_type, desc.pointer_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let beta_v = match read_scalar(&mut r, s, beta, desc.scale_type, desc.pointer_mode) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let flip = |op: c_int| if op == CUBLAS_OP_N { CUBLAS_OP_T } else { CUBLAS_OP_N };
    let batch_count = lD.batch_count.max(1);
    let ea = elem_size(lA.data_type) as i64;
    let eb = elem_size(lB.data_type) as i64;
    let ec = elem_size(lC.data_type) as i64;
    let ed = elem_size(lD.data_type) as i64;

    let mut ops = Vec::with_capacity(batch_count as usize);
    for bi in 0..(batch_count as i64) {
        let ap = (A as u64).wrapping_add((bi * lA.batch_stride * ea) as u64);
        let bp = (B as u64).wrapping_add((bi * lB.batch_stride * eb) as u64);
        let cp = (C as u64).wrapping_add((bi * lC.batch_stride * ec) as u64);
        let dp = (D as u64).wrapping_add((bi * lD.batch_stride * ed) as u64);
        let op_res = if !out_row_major {
            build_gemm_op(
                &r,
                ta,
                tb,
                m,
                n,
                k,
                alpha_v,
                beta_v,
                ap,
                lA.data_type,
                lA.ld as c_int,
                bp,
                lB.data_type,
                lB.ld as c_int,
                cp,
                lC.data_type,
                lC.ld as c_int,
                dp,
                lD.data_type,
                lD.ld as c_int,
                desc.a_scale_ptr,
                desc.b_scale_ptr,
            )
        } else {
            // Row-major D[m, n] == col-major D^T[n, m] == op(B)^T @ op(A)^T.
            build_gemm_op(
                &r,
                flip(tb),
                flip(ta),
                n,
                m,
                k,
                alpha_v,
                beta_v,
                bp,
                lB.data_type,
                lB.ld as c_int,
                ap,
                lA.data_type,
                lA.ld as c_int,
                cp,
                lC.data_type,
                lC.ld as c_int,
                dp,
                lD.data_type,
                lD.ld as c_int,
                desc.b_scale_ptr,
                desc.a_scale_ptr,
            )
        };
        match op_res {
            Ok(Some(op)) => ops.push(op),
            Ok(None) => {}
            Err(e) => return e,
        }
    }
    if ops.is_empty() {
        return CUBLAS_STATUS_SUCCESS;
    }
    let rc = if ops.len() == 1 {
        r.run_cublas_gemm(s, ops.pop().unwrap())
    } else {
        r.run_cublas_gemm_batch(s, ops)
    };
    if rc == SUCCESS {
        CUBLAS_STATUS_SUCCESS
    } else {
        CUBLAS_STATUS_EXECUTION_FAILED
    }
}
