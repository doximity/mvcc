// mvcc: Metal + MPSGraph GEMM backend for cuBLAS / cuBLASLt.
//
// Supports F32, F16, BF16, FP8 E4M3FN, and FP8 E5M2 inputs -> F32 / BF16 / F16 outputs,
// arbitrary leading dimensions (ld >= inner dim), unaligned sub-buffer byte offsets,
// in-place beta*C + alpha*sA*sB*op(A)*op(B), and device-resident scalar A/B scale pointers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

// Matches library_types.h cudaDataType_t values.
static constexpr int kDtF32 = 0;
static constexpr int kDtF16 = 2;
static constexpr int kDtBF16 = 14;
static constexpr int kDtE4M3 = 28;
static constexpr int kDtE5M2 = 29;

extern "C" {

typedef struct MvccGemmDesc {
  int32_t transa;   // 0=N, 1=T, 2=C
  int32_t transb;   // 0=N, 1=T, 2=C
  int32_t m;        // col-major rows of op(A) and C/D
  int32_t n;        // col-major cols of op(B) and C/D
  int32_t k;        // shared dimension
  int32_t lda;
  int32_t ldb;
  int32_t ldc;
  int32_t ldd;
  int32_t a_type;
  int32_t b_type;
  int32_t c_type;
  int32_t d_type;
  float alpha;
  float beta;
  void* a_buf;      // id<MTLBuffer>
  uint64_t a_off;
  void* b_buf;      // id<MTLBuffer>
  uint64_t b_off;
  void* c_buf;      // id<MTLBuffer> (may be NULL when beta == 0)
  uint64_t c_off;
  void* d_buf;      // id<MTLBuffer>
  uint64_t d_off;
  void* sa_buf;     // id<MTLBuffer> for device float* A scale (or NULL)
  uint64_t sa_off;
  void* sb_buf;     // id<MTLBuffer> for device float* B scale (or NULL)
  uint64_t sb_off;
} MvccGemmDesc;

} // extern "C"

namespace {

static const char* kHelperMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_float(ushort v) {
  return as_type<float>(uint(v) << 16);
}

inline ushort float_to_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
  uint lsb = (u >> 16) & 1u;
  return ushort((u + 0x7FFFu + lsb) >> 16);
}

inline float e4m3_to_float(uchar v) {
  uint sign = (uint(v) >> 7) & 1u;
  uint exp  = (uint(v) >> 3) & 0xFu;
  uint man  = uint(v) & 0x7u;
  uint fbits;
  if (exp == 0u) {
    if (man == 0u) {
      fbits = sign << 31;
    } else {
      int e = -6;
      uint m = man;
      while ((m & 0x8u) == 0u) { m <<= 1; e -= 1; }
      fbits = (sign << 31) | (uint(e + 127) << 23) | ((m & 0x7u) << 20);
    }
  } else if (exp == 15u && man == 7u) {
    fbits = (sign << 31) | 0x7FC00000u;
  } else {
    fbits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
  }
  return as_type<float>(fbits);
}

inline float e5m2_to_float(uchar v) {
  return float(as_type<half>(ushort(uint(v) << 8)));
}

inline float read_elem(device const uchar* base, ulong off_bytes, ulong idx, int dt) {
  device const uchar* p = base + off_bytes;
  if (dt == 0) {
    uint b0 = p[idx * 4 + 0], b1 = p[idx * 4 + 1], b2 = p[idx * 4 + 2], b3 = p[idx * 4 + 3];
    return as_type<float>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  } else if (dt == 14) {
    ushort u = ushort(p[idx * 2 + 0]) | (ushort(p[idx * 2 + 1]) << 8);
    return bf16_to_float(u);
  } else if (dt == 2) {
    ushort u = ushort(p[idx * 2 + 0]) | (ushort(p[idx * 2 + 1]) << 8);
    return float(as_type<half>(u));
  } else if (dt == 28) {
    return e4m3_to_float(p[idx]);
  } else {
    return e5m2_to_float(p[idx]);
  }
}

inline void write_elem(device uchar* base, ulong off_bytes, ulong idx, int dt, float val) {
  device uchar* p = base + off_bytes;
  if (dt == 0) {
    uint u = as_type<uint>(val);
    p[idx * 4 + 0] = uchar(u & 0xFFu);
    p[idx * 4 + 1] = uchar((u >> 8) & 0xFFu);
    p[idx * 4 + 2] = uchar((u >> 16) & 0xFFu);
    p[idx * 4 + 3] = uchar((u >> 24) & 0xFFu);
  } else if (dt == 14) {
    ushort u = float_to_bf16(val);
    p[idx * 2 + 0] = uchar(u & 0xFFu);
    p[idx * 2 + 1] = uchar((u >> 8) & 0xFFu);
  } else if (dt == 2) {
    ushort u = as_type<ushort>(half(val));
    p[idx * 2 + 0] = uchar(u & 0xFFu);
    p[idx * 2 + 1] = uchar((u >> 8) & 0xFFu);
  }
}

struct PackParams {
  ulong src_off;
  uint rows;
  uint cols;
  uint ld;
  int src_dt;
  int transpose;
};

// Packs (and optionally transposes + dequantizes) a strided matrix into contiguous float32.
kernel void mvcc_pack_f32(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PackParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  ulong total = ulong(p.rows) * ulong(p.cols);
  if (ulong(gid) >= total) return;
  uint r = gid / p.cols;
  uint c = gid - r * p.cols;
  ulong sidx = ulong(r) * ulong(p.ld) + ulong(c);
  float v = read_elem(src, p.src_off, sidx, p.src_dt);
  ulong didx = p.transpose ? (ulong(c) * ulong(p.rows) + ulong(r)) : ulong(gid);
  dst[didx] = v;
}

struct EpilogueParams {
  ulong c_off;
  ulong d_off;
  ulong sa_off;
  ulong sb_off;
  uint rows;      // N (row-major rows of D^T)
  uint cols;      // M (row-major cols of D^T)
  uint ldc;
  uint ldd;
  int c_dt;
  int d_dt;
  int has_prod;
  int has_c;
  int has_sa;
  int has_sb;
  float alpha;
  float beta;
};

kernel void mvcc_epilogue(
    device const float* prod [[buffer(0)]],
    device const uchar* c_buf [[buffer(1)]],
    device uchar* d_buf [[buffer(2)]],
    device const uchar* sa_buf [[buffer(3)]],
    device const uchar* sb_buf [[buffer(4)]],
    constant EpilogueParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  ulong total = ulong(p.rows) * ulong(p.cols);
  if (ulong(gid) >= total) return;
  uint r = gid / p.cols;
  uint c = gid - r * p.cols;
  float acc = 0.0f;
  if (p.has_prod) {
    float scale = p.alpha;
    if (p.has_sa) {
      device const uchar* sp = sa_buf + p.sa_off;
      uint u = uint(sp[0]) | (uint(sp[1]) << 8) | (uint(sp[2]) << 16) | (uint(sp[3]) << 24);
      scale *= as_type<float>(u);
    }
    if (p.has_sb) {
      device const uchar* sp = sb_buf + p.sb_off;
      uint u = uint(sp[0]) | (uint(sp[1]) << 8) | (uint(sp[2]) << 16) | (uint(sp[3]) << 24);
      scale *= as_type<float>(u);
    }
    acc = scale * prod[gid];
  }
  if (p.has_c && p.beta != 0.0f) {
    ulong cidx = ulong(r) * ulong(p.ldc) + ulong(c);
    acc += p.beta * read_elem(c_buf, p.c_off, cidx, p.c_dt);
  }
  ulong didx = ulong(r) * ulong(p.ldd) + ulong(c);
  write_elem(d_buf, p.d_off, didx, p.d_dt, acc);
}

struct SmallF32Params {
  ulong a_off;
  ulong b_off;
  ulong c_off;
  ulong d_off;
  ulong sa_off;
  ulong sb_off;
  uint m;
  uint n;
  uint k;
  uint lda;
  uint ldb;
  uint ldc;
  uint ldd;
  int ta;
  int tb;
  int has_c;
  int has_sa;
  int has_sb;
  float alpha;
  float beta;
};

// Batch-size-invariant small F32 GEMM: every (m_idx, n_idx) reduces k in the
// exact same sequential order regardless of M or N (so n=1 decode and n>1
// prefill/forward produce bitwise identical results).
kernel void mvcc_gemm_small_f32(
    device const uchar* a_buf [[buffer(0)]],
    device const uchar* b_buf [[buffer(1)]],
    device const uchar* c_buf [[buffer(2)]],
    device uchar* d_buf [[buffer(3)]],
    device const uchar* sa_buf [[buffer(4)]],
    device const uchar* sb_buf [[buffer(5)]],
    constant SmallF32Params& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  ulong total = ulong(p.m) * ulong(p.n);
  if (ulong(gid) >= total) return;
  uint n_idx = gid / p.m;
  uint m_idx = gid - n_idx * p.m;
  float acc = 0.0f;
  if (((p.a_off | p.b_off) & 3ul) == 0ul) {
    device const float* ap = (device const float*)(a_buf + p.a_off);
    device const float* bp = (device const float*)(b_buf + p.b_off);
    ulong a_base = p.ta ? (ulong(m_idx) * ulong(p.lda)) : ulong(m_idx);
    ulong a_step = p.ta ? 1ul : ulong(p.lda);
    ulong b_base = p.tb ? ulong(n_idx) : (ulong(n_idx) * ulong(p.ldb));
    ulong b_step = p.tb ? ulong(p.ldb) : 1ul;
    for (uint kk = 0; kk < p.k; ++kk) {
      acc = fma(ap[a_base + ulong(kk) * a_step], bp[b_base + ulong(kk) * b_step], acc);
    }
  } else {
    for (uint kk = 0; kk < p.k; ++kk) {
      ulong aidx = p.ta ? (ulong(m_idx) * ulong(p.lda) + ulong(kk))
                        : (ulong(kk) * ulong(p.lda) + ulong(m_idx));
      ulong bidx = p.tb ? (ulong(kk) * ulong(p.ldb) + ulong(n_idx))
                        : (ulong(n_idx) * ulong(p.ldb) + ulong(kk));
      acc = fma(read_elem(a_buf, p.a_off, aidx, 0),
                read_elem(b_buf, p.b_off, bidx, 0), acc);
    }
  }
  float scale = p.alpha;
  if (p.has_sa) scale *= read_elem(sa_buf, p.sa_off, 0ul, 0);
  if (p.has_sb) scale *= read_elem(sb_buf, p.sb_off, 0ul, 0);
  float out = scale * acc;
  if (p.has_c && p.beta != 0.0f) {
    ulong cidx = ulong(n_idx) * ulong(p.ldc) + ulong(m_idx);
    out += p.beta * read_elem(c_buf, p.c_off, cidx, 0);
  }
  ulong didx = ulong(n_idx) * ulong(p.ldd) + ulong(m_idx);
  write_elem(d_buf, p.d_off, didx, 0, out);
}
)MSL";

struct SmallF32Params {
  uint64_t a_off;
  uint64_t b_off;
  uint64_t c_off;
  uint64_t d_off;
  uint64_t sa_off;
  uint64_t sb_off;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t ldd;
  int32_t ta;
  int32_t tb;
  int32_t has_c;
  int32_t has_sa;
  int32_t has_sb;
  float alpha;
  float beta;
};

struct PackParams {
  uint64_t src_off;
  uint32_t rows;
  uint32_t cols;
  uint32_t ld;
  int32_t src_dt;
  int32_t transpose;
};

struct EpilogueParams {
  uint64_t c_off;
  uint64_t d_off;
  uint64_t sa_off;
  uint64_t sb_off;
  uint32_t rows;
  uint32_t cols;
  uint32_t ldc;
  uint32_t ldd;
  int32_t c_dt;
  int32_t d_dt;
  int32_t has_prod;
  int32_t has_c;
  int32_t has_sa;
  int32_t has_sb;
  float alpha;
  float beta;
};

struct GraphKey {
  uint32_t b_mps;
  uint32_t a_mps;
  uint32_t out_mps;
  uint8_t trans_b;
  uint8_t trans_a;
  uint8_t direct;
  uint8_t has_sa;
  uint8_t has_sb;
  bool operator==(const GraphKey& o) const {
    return b_mps == o.b_mps && a_mps == o.a_mps && out_mps == o.out_mps &&
           trans_b == o.trans_b && trans_a == o.trans_a && direct == o.direct &&
           has_sa == o.has_sa && has_sb == o.has_sb;
  }
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& k) const {
    uint64_t h = k.b_mps;
    h = (h * 1315423911ULL) ^ k.a_mps;
    h = (h * 1315423911ULL) ^ k.out_mps;
    h = (h * 1315423911ULL) ^ ((uint64_t)k.trans_b | ((uint64_t)k.trans_a << 1) |
                                ((uint64_t)k.direct << 2) | ((uint64_t)k.has_sa << 3) |
                                ((uint64_t)k.has_sb << 4));
    return (size_t)h;
  }
};

struct CachedGraph {
  MPSGraph* graph;
  MPSGraphTensor* pB;
  MPSGraphTensor* pA;
  MPSGraphTensor* pAlpha; // non-nil iff direct
  MPSGraphTensor* pSA;    // non-nil iff direct && has_sa
  MPSGraphTensor* pSB;    // non-nil iff direct && has_sb
  MPSGraphTensor* out;
};

struct CublasState {
  std::mutex mu;
  id<MTLDevice> dev = nil;
  MPSGraphDevice* mpsDev = nil;
  id<MTLComputePipelineState> packPSO = nil;
  id<MTLComputePipelineState> epiloguePSO = nil;
  id<MTLComputePipelineState> smallF32PSO = nil;
  id<MTLBuffer> dummyBuf = nil;
  std::unordered_map<GraphKey, CachedGraph, GraphKeyHash> graphs;

  bool ensureInit(id<MTLDevice> d) {
    if (dev == d && packPSO && epiloguePSO && smallF32PSO) return true;
    dev = d;
    mpsDev = [MPSGraphDevice deviceWithMTLDevice:d];
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kHelperMSL];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      NSLog(@"[mvcc-cublas] helper MSL compile failed: %@", err);
      return false;
    }
    id<MTLFunction> fnPack = [lib newFunctionWithName:@"mvcc_pack_f32"];
    id<MTLFunction> fnEpi = [lib newFunctionWithName:@"mvcc_epilogue"];
    id<MTLFunction> fnSmall = [lib newFunctionWithName:@"mvcc_gemm_small_f32"];
    if (!fnPack || !fnEpi || !fnSmall) return false;
    packPSO = [d newComputePipelineStateWithFunction:fnPack error:&err];
    if (!packPSO) return false;
    epiloguePSO = [d newComputePipelineStateWithFunction:fnEpi error:&err];
    if (!epiloguePSO) return false;
    smallF32PSO = [d newComputePipelineStateWithFunction:fnSmall error:&err];
    if (!smallF32PSO) return false;
    dummyBuf = [d newBufferWithLength:16 options:MTLResourceStorageModePrivate];
    return dummyBuf != nil;
  }

  CachedGraph getGraph(const GraphKey& key) {
    auto it = graphs.find(key);
    if (it != graphs.end()) return it->second;

    MPSGraph* g = [[MPSGraph alloc] init];
    MPSGraphTensor* pB = [g placeholderWithShape:@[@(-1), @(-1)]
                                        dataType:(MPSDataType)key.b_mps
                                            name:@"B"];
    MPSGraphTensor* pA = [g placeholderWithShape:@[@(-1), @(-1)]
                                        dataType:(MPSDataType)key.a_mps
                                            name:@"A"];
    MPSGraphTensor* tP = key.trans_b ? [g transposeTensor:pB dimension:0 withDimension:1 name:nil] : pB;
    MPSGraphTensor* tQ = key.trans_a ? [g transposeTensor:pA dimension:0 withDimension:1 name:nil] : pA;
    if (key.b_mps != MPSDataTypeFloat32) tP = [g castTensor:tP toType:MPSDataTypeFloat32 name:nil];
    if (key.a_mps != MPSDataTypeFloat32) tQ = [g castTensor:tQ toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* tOut = [g matrixMultiplicationWithPrimaryTensor:tP secondaryTensor:tQ name:nil];

    MPSGraphTensor* pAlpha = nil;
    MPSGraphTensor* pSA = nil;
    MPSGraphTensor* pSB = nil;
    if (key.direct) {
      pAlpha = [g placeholderWithShape:@[@(1)] dataType:MPSDataTypeFloat32 name:@"alpha"];
      tOut = [g multiplicationWithPrimaryTensor:tOut secondaryTensor:pAlpha name:nil];
      if (key.has_sa) {
        pSA = [g placeholderWithShape:@[@(1)] dataType:MPSDataTypeFloat32 name:@"sa"];
        tOut = [g multiplicationWithPrimaryTensor:tOut secondaryTensor:pSA name:nil];
      }
      if (key.has_sb) {
        pSB = [g placeholderWithShape:@[@(1)] dataType:MPSDataTypeFloat32 name:@"sb"];
        tOut = [g multiplicationWithPrimaryTensor:tOut secondaryTensor:pSB name:nil];
      }
      if (key.out_mps != MPSDataTypeFloat32) {
        tOut = [g castTensor:tOut toType:(MPSDataType)key.out_mps name:nil];
      }
    }

    CachedGraph cg{g, pB, pA, pAlpha, pSA, pSB, tOut};
    graphs.emplace(key, cg);
    return cg;
  }
};

static CublasState& state() {
  static CublasState s;
  return s;
}

static bool cudaDtToMps(int dt, MPSDataType& out, size_t& elemBytes) {
  switch (dt) {
    case kDtF32:  out = MPSDataTypeFloat32;  elemBytes = 4; return true;
    case kDtF16:  out = MPSDataTypeFloat16;  elemBytes = 2; return true;
    case kDtBF16: out = MPSDataTypeBFloat16; elemBytes = 2; return true;
    default: return false;
  }
}

static bool isSupportedInputDt(int dt) {
  return dt == kDtF32 || dt == kDtF16 || dt == kDtBF16 || dt == kDtE4M3 || dt == kDtE5M2;
}

static bool isSupportedOutputDt(int dt) {
  return dt == kDtF32 || dt == kDtF16 || dt == kDtBF16;
}

static MPSGraphTensorData* wrapMatrix0(id<MTLBuffer> buf, uint32_t rows, uint32_t cols, MPSDataType dt) {
  return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                 shape:@[@(rows), @(cols)]
                                              dataType:dt];
}

static MPSGraphTensorData* wrapScalarF32_0(id<MTLBuffer> buf) {
  return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                 shape:@[@(1)]
                                              dataType:MPSDataTypeFloat32];
}

static id<MTLBuffer> packInputToF32(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                                    id<MTLComputePipelineState> packPSO,
                                    id<MTLBuffer> src, uint64_t srcOff,
                                    uint32_t rows, uint32_t cols, uint32_t ld,
                                    int srcDt, bool transpose) {
  uint64_t total = (uint64_t)rows * (uint64_t)cols;
  id<MTLBuffer> dst = [dev newBufferWithLength:(NSUInteger)(total * sizeof(float))
                                       options:MTLResourceStorageModePrivate];
  if (!dst) return nil;
  PackParams p{srcOff, rows, cols, ld, srcDt, transpose ? 1 : 0};
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:packPSO];
  [enc setBuffer:src offset:0 atIndex:0];
  [enc setBuffer:dst offset:0 atIndex:1];
  [enc setBytes:&p length:sizeof(p) atIndex:2];
  NSUInteger tg = 256;
  NSUInteger ng = (NSUInteger)((total + tg - 1) / tg);
  [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  [enc endEncoding];
  return dst;
}

} // namespace

static int encode_one_gemm(id<MTLDevice> dev, MPSCommandBuffer* mpsCB, const MvccGemmDesc* d) {
  if (!d) return -1;
  if (d->m <= 0 || d->n <= 0) return 0;
  if (!isSupportedInputDt(d->a_type) || !isSupportedInputDt(d->b_type) || !isSupportedOutputDt(d->d_type)) {
    return -2;
  }
  if (d->beta != 0.0f && (!d->c_buf || !isSupportedOutputDt(d->c_type))) return -2;
  if (!d->d_buf) return -1;

  auto& st = state();
  id<MTLComputePipelineState> packPSO = nil;
  id<MTLComputePipelineState> epiloguePSO = nil;
  id<MTLComputePipelineState> smallF32PSO = nil;
  id<MTLBuffer> dummyBuf = nil;
  MPSGraphDevice* mpsDev = nil;
  {
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensureInit(dev)) return -3;
    packPSO = st.packPSO;
    epiloguePSO = st.epiloguePSO;
    smallF32PSO = st.smallF32PSO;
    dummyBuf = st.dummyBuf;
    mpsDev = st.mpsDev;
  }

  const uint32_t M = (uint32_t)d->m;
  const uint32_t N = (uint32_t)d->n;
  const uint32_t K = (uint32_t)(d->k > 0 ? d->k : 0);

  // K == 0: D = beta * C (or 0).
  if (K == 0) {
    EpilogueParams ep{};
    ep.c_off = d->c_off;
    ep.d_off = d->d_off;
    ep.rows = N;
    ep.cols = M;
    ep.ldc = (uint32_t)(d->ldc > 0 ? d->ldc : d->m);
    ep.ldd = (uint32_t)(d->ldd > 0 ? d->ldd : d->m);
    ep.c_dt = d->c_type;
    ep.d_dt = d->d_type;
    ep.has_prod = 0;
    ep.has_c = (d->c_buf && d->beta != 0.0f) ? 1 : 0;
    ep.alpha = d->alpha;
    ep.beta = d->beta;
    id<MTLComputeCommandEncoder> enc = [mpsCB.commandBuffer computeCommandEncoder];
    [enc setComputePipelineState:epiloguePSO];
    [enc setBuffer:dummyBuf offset:0 atIndex:0];
    [enc setBuffer:(d->c_buf ? (__bridge id<MTLBuffer>)d->c_buf : dummyBuf) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)d->d_buf offset:0 atIndex:2];
    [enc setBuffer:dummyBuf offset:0 atIndex:3];
    [enc setBuffer:dummyBuf offset:0 atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    uint64_t total = (uint64_t)N * (uint64_t)M;
    NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return 0;
  }

  if (!d->a_buf || !d->b_buf) return -1;
  id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)d->a_buf;
  id<MTLBuffer> bBuf = (__bridge id<MTLBuffer>)d->b_buf;
  id<MTLBuffer> dBuf = (__bridge id<MTLBuffer>)d->d_buf;

  const bool tA = (d->transa != 0);
  const bool tB = (d->transb != 0);
  const uint32_t rowsA = tA ? M : K;
  const uint32_t colsA = tA ? K : M;
  const uint32_t rowsB = tB ? K : N;
  const uint32_t colsB = tB ? N : K;

  MPSDataType aMps = MPSDataTypeFloat32;
  MPSDataType bMps = MPSDataTypeFloat32;
  size_t aElem = 4, bElem = 4;
  bool aNative = cudaDtToMps(d->a_type, aMps, aElem);
  bool bNative = cudaDtToMps(d->b_type, bMps, bElem);

  MPSDataType dMps = MPSDataTypeFloat32;
  size_t dElem = 4;
  if (!cudaDtToMps(d->d_type, dMps, dElem)) return -2;

  const bool hasSA = (d->sa_buf != nullptr);
  const bool hasSB = (d->sb_buf != nullptr);
  auto overlaps = [](void* b1, uint64_t o1, uint64_t n1, void* b2, uint64_t o2, uint64_t n2) {
    return b1 && b1 == b2 && o1 < o2 + n2 && o2 < o1 + n1;
  };
  const uint64_t dBytes = (uint64_t)N * (uint64_t)M * dElem;
  const uint64_t aBytes = (uint64_t)rowsA * (uint64_t)d->lda * (aNative ? aElem : 1);
  const uint64_t bBytes = (uint64_t)rowsB * (uint64_t)d->ldb * (bNative ? bElem : 1);
  const bool aliasInput = overlaps(d->d_buf, d->d_off, dBytes, d->a_buf, d->a_off, aBytes) ||
                          overlaps(d->d_buf, d->d_off, dBytes, d->b_buf, d->b_off, bBytes);

  // Small F32 GEMM fast path: deterministic, batch-size-invariant K reduction
  // (bitwise identical across n=1 decode and n>1 prefill/forward) with zero MPSGraph overhead.
  if (d->a_type == kDtF32 && d->b_type == kDtF32 && d->d_type == kDtF32 &&
      (d->beta == 0.0f || d->c_type == kDtF32) && !aliasInput &&
      (N <= 16 || M <= 16) && (uint64_t)M * (uint64_t)N * (uint64_t)K <= 64ULL * 1024ULL * 1024ULL) {
    SmallF32Params sp{};
    sp.a_off = d->a_off;
    sp.b_off = d->b_off;
    sp.c_off = d->c_off;
    sp.d_off = d->d_off;
    sp.sa_off = d->sa_off;
    sp.sb_off = d->sb_off;
    sp.m = M;
    sp.n = N;
    sp.k = K;
    sp.lda = (uint32_t)d->lda;
    sp.ldb = (uint32_t)d->ldb;
    sp.ldc = (uint32_t)(d->ldc > 0 ? d->ldc : d->m);
    sp.ldd = (uint32_t)(d->ldd > 0 ? d->ldd : d->m);
    sp.ta = tA ? 1 : 0;
    sp.tb = tB ? 1 : 0;
    sp.has_c = (d->c_buf && d->beta != 0.0f) ? 1 : 0;
    sp.has_sa = hasSA ? 1 : 0;
    sp.has_sb = hasSB ? 1 : 0;
    sp.alpha = d->alpha;
    sp.beta = d->beta;
    id<MTLComputeCommandEncoder> enc = [mpsCB.commandBuffer computeCommandEncoder];
    [enc setComputePipelineState:smallF32PSO];
    [enc setBuffer:aBuf offset:0 atIndex:0];
    [enc setBuffer:bBuf offset:0 atIndex:1];
    [enc setBuffer:(d->c_buf ? (__bridge id<MTLBuffer>)d->c_buf : dummyBuf) offset:0 atIndex:2];
    [enc setBuffer:dBuf offset:0 atIndex:3];
    [enc setBuffer:(d->sa_buf ? (__bridge id<MTLBuffer>)d->sa_buf : dummyBuf) offset:0 atIndex:4];
    [enc setBuffer:(d->sb_buf ? (__bridge id<MTLBuffer>)d->sb_buf : dummyBuf) offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    uint64_t total = (uint64_t)M * (uint64_t)N;
    NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return 0;
  }

  MPSGraphTensorData* tdB = nil;
  uint8_t graphTransB = 0;
  if (bNative && (uint32_t)d->ldb == colsB && d->b_off == 0) {
    tdB = wrapMatrix0(bBuf, rowsB, colsB, bMps);
    graphTransB = tB ? 1 : 0;
  } else {
    id<MTLBuffer> packed = packInputToF32(dev, mpsCB.commandBuffer, packPSO, bBuf, d->b_off,
                                          rowsB, colsB, (uint32_t)d->ldb, d->b_type, tB);
    if (!packed) return -4;
    bMps = MPSDataTypeFloat32;
    tdB = wrapMatrix0(packed, N, K, MPSDataTypeFloat32);
    graphTransB = 0;
  }

  MPSGraphTensorData* tdA = nil;
  uint8_t graphTransA = 0;
  if (aNative && (uint32_t)d->lda == colsA && d->a_off == 0) {
    tdA = wrapMatrix0(aBuf, rowsA, colsA, aMps);
    graphTransA = tA ? 1 : 0;
  } else {
    id<MTLBuffer> packed = packInputToF32(dev, mpsCB.commandBuffer, packPSO, aBuf, d->a_off,
                                          rowsA, colsA, (uint32_t)d->lda, d->a_type, tA);
    if (!packed) return -4;
    aMps = MPSDataTypeFloat32;
    tdA = wrapMatrix0(packed, K, M, MPSDataTypeFloat32);
    graphTransA = 0;
  }

  const bool saZero = !hasSA || (d->sa_off == 0);
  const bool sbZero = !hasSB || (d->sb_off == 0);
  const bool canDirect = (d->beta == 0.0f) &&
                         ((uint32_t)d->ldd == M) &&
                         (d->d_off == 0) &&
                         saZero && sbZero &&
                         !aliasInput;

  GraphKey key{
    (uint32_t)bMps,
    (uint32_t)aMps,
    (uint32_t)(canDirect ? dMps : MPSDataTypeFloat32),
    graphTransB,
    graphTransA,
    (uint8_t)(canDirect ? 1 : 0),
    (uint8_t)((canDirect && hasSA) ? 1 : 0),
    (uint8_t)((canDirect && hasSB) ? 1 : 0),
  };

  CachedGraph cg;
  {
    std::lock_guard<std::mutex> lk(st.mu);
    cg = st.getGraph(key);
  }

  NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds =
      [NSMutableDictionary dictionaryWithCapacity:5];
  feeds[cg.pB] = tdB;
  feeds[cg.pA] = tdA;

  id<MTLBuffer> prodBuf = nil;
  MPSGraphTensorData* tdOut = nil;
  if (canDirect) {
    float alphaVal = d->alpha;
    NSData* alphaData = [NSData dataWithBytes:&alphaVal length:sizeof(float)];
    feeds[cg.pAlpha] = [[MPSGraphTensorData alloc] initWithDevice:mpsDev
                                                             data:alphaData
                                                            shape:@[@(1)]
                                                         dataType:MPSDataTypeFloat32];
    if (hasSA) feeds[cg.pSA] = wrapScalarF32_0((__bridge id<MTLBuffer>)d->sa_buf);
    if (hasSB) feeds[cg.pSB] = wrapScalarF32_0((__bridge id<MTLBuffer>)d->sb_buf);
    tdOut = wrapMatrix0(dBuf, N, M, dMps);
  } else {
    uint64_t prodBytes = (uint64_t)N * (uint64_t)M * sizeof(float);
    prodBuf = [dev newBufferWithLength:(NSUInteger)prodBytes
                               options:MTLResourceStorageModePrivate];
    if (!prodBuf) return -4;
    tdOut = wrapMatrix0(prodBuf, N, M, MPSDataTypeFloat32);
  }

  NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* results = @{ cg.out : tdOut };
  [cg.graph encodeToCommandBuffer:mpsCB
                            feeds:feeds
                 targetOperations:nil
                resultsDictionary:results
              executionDescriptor:nil];

  if (!canDirect) {
    EpilogueParams ep{};
    ep.c_off = d->c_off;
    ep.d_off = d->d_off;
    ep.sa_off = d->sa_off;
    ep.sb_off = d->sb_off;
    ep.rows = N;
    ep.cols = M;
    ep.ldc = (uint32_t)d->ldc;
    ep.ldd = (uint32_t)d->ldd;
    ep.c_dt = d->c_type;
    ep.d_dt = d->d_type;
    ep.has_prod = 1;
    ep.has_c = (d->c_buf && d->beta != 0.0f) ? 1 : 0;
    ep.has_sa = hasSA ? 1 : 0;
    ep.has_sb = hasSB ? 1 : 0;
    ep.alpha = d->alpha;
    ep.beta = d->beta;
    id<MTLComputeCommandEncoder> enc = [mpsCB.commandBuffer computeCommandEncoder];
    [enc setComputePipelineState:epiloguePSO];
    [enc setBuffer:prodBuf offset:0 atIndex:0];
    [enc setBuffer:(d->c_buf ? (__bridge id<MTLBuffer>)d->c_buf : dummyBuf) offset:0 atIndex:1];
    [enc setBuffer:dBuf offset:0 atIndex:2];
    [enc setBuffer:(d->sa_buf ? (__bridge id<MTLBuffer>)d->sa_buf : dummyBuf) offset:0 atIndex:3];
    [enc setBuffer:(d->sb_buf ? (__bridge id<MTLBuffer>)d->sb_buf : dummyBuf) offset:0 atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    uint64_t total = (uint64_t)N * (uint64_t)M;
    NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
  }
  return 0;
}

extern "C" void* mvcc_cublas_run_batch(void* dev_ptr, void* queue_ptr, void* fence_ptr,
                                       uint64_t wait_val, uint64_t signal_val,
                                       const MvccGemmDesc* descs, size_t count, int* out_err) {
  if (out_err) *out_err = 0;
  if (!dev_ptr || !queue_ptr || !fence_ptr || (!descs && count > 0)) {
    if (out_err) *out_err = -1;
    return nullptr;
  }
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)dev_ptr;
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
    id<MTLSharedEvent> fence = (__bridge id<MTLSharedEvent>)fence_ptr;

    MTLCommandBufferDescriptor* cbd = [MTLCommandBufferDescriptor new];
    cbd.retainedReferences = YES;
    cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    id<MTLCommandBuffer> rawCB = [queue commandBufferWithDescriptor:cbd];
    if (!rawCB) {
      if (out_err) *out_err = -5;
      return nullptr;
    }
    if (wait_val > 0) [rawCB encodeWaitForEvent:fence value:wait_val];

    MPSCommandBuffer* mpsCB = [[MPSCommandBuffer alloc] initWithCommandBuffer:rawCB];
    for (size_t i = 0; i < count; ++i) {
      int rc = encode_one_gemm(dev, mpsCB, &descs[i]);
      if (rc != 0) {
        if (out_err) *out_err = rc;
        [mpsCB commit];
        return nullptr;
      }
    }
    id<MTLCommandBuffer> finalCB = mpsCB.commandBuffer;
    [finalCB encodeSignalEvent:fence value:signal_val];
    [mpsCB commit];
    return (__bridge_retained void*)finalCB;
  }
}
