// Device intrinsics and header semantics against CPU references:
// warp shuffles / votes, integer intrinsics, fp16/bf16 conversions (exhaustive over the 16-bit domain plus
// rounding ties), atomics under contention, libm-style math with ULP bounds, shared memory + barriers.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } \
  } while (0)

static int failures = 0;
static void report(const char* name, int bad, int total) {
  printf("  %-38s %s (%d/%d mismatches)\n", name, bad ? "FAIL" : "ok", bad, total);
  if (bad) ++failures;
}

// ------------------------------------------------------------------ warp ops
// out[lane*16 + i]: assorted shuffle / vote / integer intrinsic results for one warp.
__global__ void warp_kernel(uint32_t* out) {
  const int lane = threadIdx.x & 31;
  const uint32_t v = 0x9e3779b9u * (lane + 1);
  uint32_t* o = out + lane * 16;
  o[0] = __shfl_sync(0xffffffffu, v, (lane * 7) & 31);
  o[1] = __shfl_xor_sync(0xffffffffu, v, 5);
  o[2] = __shfl_up_sync(0xffffffffu, v, 3);
  o[3] = __shfl_down_sync(0xffffffffu, v, 3);
  o[4] = __shfl_sync(0xffffffffu, v, lane + 1, 16);      // width 16: wraps inside each half
  o[5] = __shfl_up_sync(0xffffffffu, v, 1, 8);           // width 8: lane 0 of each octet keeps its value
  o[6] = __ballot_sync(0xffffffffu, (lane & 3) == 1);
  o[7] = __any_sync(0xffffffffu, lane == 17) | (__all_sync(0xffffffffu, lane < 32) << 1) | (__all_sync(0xffffffffu, lane < 31) << 2);
  o[8] = __popc(v) | (__clz(v >> (lane & 7)) << 8) | (__ffs(v << (lane & 7)) << 16);
  o[9] = __brev(v);
  o[10] = __byte_perm(v, ~v, 0x3271 + lane);
  o[11] = __funnelshift_l(v, ~v, lane) ^ __funnelshift_r(~v, v, lane);
  o[12] = __umulhi(v, 0xdeadbeefu) + __mulhi((int)v, -12345);
  o[13] = (uint32_t)(__umul64hi((uint64_t)v << 20, 0x123456789abcdefull) & 0xffffffffu);
  o[14] = __usad(v, 0x12345678u, lane) ^ (uint32_t)__dp4a((int)v, (int)~v, lane) ^ __dp4a(v, ~v, 7u) ^ (uint32_t)__dp2a_lo((int)v, (int)~v, 1) ^ (uint32_t)__dp2a_hi((int)v, (int)~v, 2);
  o[15] = (uint32_t)__shfl_sync(0xffffffffu, (float)lane * 1.5f, 31 - lane);
}
static uint32_t brev32(uint32_t x) { uint32_t r = 0; for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1u) << (31 - i); return r; }
static uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s) {
  uint8_t bytes[8]; memcpy(bytes, &a, 4); memcpy(bytes + 4, &b, 4);
  uint32_t r = 0; for (int i = 0; i < 4; ++i) r |= (uint32_t)bytes[(s >> (4 * i)) & 7] << (8 * i); return r;
}
static void test_warp() {
  uint32_t* d; CK(cudaMalloc(&d, 32 * 16 * 4));
  warp_kernel<<<1, 32>>>(d);
  std::vector<uint32_t> got(32 * 16); CK(cudaMemcpy(got.data(), d, got.size() * 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  auto vof = [](int l) { return 0x9e3779b9u * (l + 1); };
  for (int lane = 0; lane < 32; ++lane) {
    const uint32_t v = vof(lane);
    uint32_t e[16];
    e[0] = vof((lane * 7) & 31);
    e[1] = vof(lane ^ 5);
    e[2] = lane >= 3 ? vof(lane - 3) : v;
    e[3] = lane + 3 < 32 ? vof(lane + 3) : v;
    e[4] = vof((lane & ~15) | ((lane + 1) & 15));
    e[5] = (lane & 7) >= 1 ? vof(lane - 1) : v;
    uint32_t ballot = 0; for (int l = 0; l < 32; ++l) if ((l & 3) == 1) ballot |= 1u << l;
    e[6] = ballot;
    e[7] = 1u | (1u << 1) | (0u << 2);
    e[8] = (uint32_t)__builtin_popcount(v) | ((uint32_t)__builtin_clz(v >> (lane & 7)) << 8) | ((uint32_t)__builtin_ffs((int)(v << (lane & 7))) << 16);
    e[9] = brev32(v);
    e[10] = byte_perm(v, ~v, 0x3271 + lane);
    { uint64_t hl = ((uint64_t)(~v) << 32) | v; uint32_t fl = (uint32_t)(hl >> (32 - (lane & 31))); if ((lane & 31) == 0) fl = ~v;  // funnelshift_l(lo=v, hi=~v, s) = (hi:lo) >> (32 - s) low word
      uint64_t hr = ((uint64_t)v << 32) | (~v); uint32_t fr = (uint32_t)(hr >> (lane & 31)); e[11] = fl ^ fr; }
    e[12] = (uint32_t)(((uint64_t)v * 0xdeadbeefu) >> 32) + (uint32_t)(((int64_t)(int)v * (int64_t)-12345) >> 32);
    e[13] = (uint32_t)(((unsigned __int128)((uint64_t)v << 20) * (unsigned __int128)0x123456789abcdefull) >> 64);
    { int32_t s4 = lane; uint32_t u4 = 7; for (int b = 0; b < 4; ++b) { s4 += (int)(int8_t)(v >> (8 * b)) * (int)(int8_t)((~v) >> (8 * b)); u4 += ((v >> (8 * b)) & 0xff) * (((~v) >> (8 * b)) & 0xff); }
      int32_t lo = 1 + (int)(int16_t)v * (int)(int8_t)(~v) + (int)(int16_t)(v >> 16) * (int)(int8_t)((~v) >> 8);
      int32_t hi = 2 + (int)(int16_t)v * (int)(int8_t)((~v) >> 16) + (int)(int16_t)(v >> 16) * (int)(int8_t)((~v) >> 24);
      e[14] = ((v > 0x12345678u ? v - 0x12345678u : 0x12345678u - v) + lane) ^ (uint32_t)s4 ^ u4 ^ (uint32_t)lo ^ (uint32_t)hi; }
    { float f = (float)(31 - lane) * 1.5f; e[15] = (uint32_t)f; }
    for (int i = 0; i < 16; ++i)
      if (got[lane * 16 + i] != e[i]) { if (bad < 5) fprintf(stderr, "    lane %d slot %d: got %08x want %08x\n", lane, i, got[lane * 16 + i], e[i]); ++bad; }
  }
  report("warp shuffles / votes / int intrinsics", bad, 32 * 16);
  CK(cudaFree(d));
}

// ------------------------------------------------------------------ conversions
// For each 16-bit pattern p: bf16(p)->float->bits, half(p)->float->bits, and float->bf16/half RNE for a
// float built from p as the high half with three low-half patterns (0, tie 0x8000, above-tie 0x8001).
__global__ void cvt_kernel(uint32_t* out) {
  const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= 65536) return;
  uint32_t* o = out + p * 8;
  o[0] = __float_as_uint(__bfloat162float(__ushort_as_bfloat16((unsigned short)p)));
  o[1] = __float_as_uint(__half2float(__ushort_as_half((unsigned short)p)));
  const float f0 = __uint_as_float(p << 16), f1 = __uint_as_float((p << 16) | 0x8000u), f2 = __uint_as_float((p << 16) | 0x8001u);
  o[2] = __bfloat16_as_ushort(__float2bfloat16(f0));
  o[3] = __bfloat16_as_ushort(__float2bfloat16(f1));
  o[4] = __bfloat16_as_ushort(__float2bfloat16(f2));
  o[5] = __half_as_ushort(__float2half(__uint_as_float(p << 16)));                 // f32 -> f16 RNE (overflow, subnormals, NaN)
  o[6] = __half_as_ushort(__float2half_rz(__uint_as_float((p << 16) | 0x1234u)));  // truncation
  o[7] = __bfloat16_as_ushort(__float2bfloat16_rz(f2));
}
static uint32_t bf2f_bits(uint16_t b) { return (uint32_t)b << 16; }
static uint32_t h2f_bits(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); float f = (float)x; uint32_t u; memcpy(&u, &f, 4); return u; }
static uint16_t f2bf_rne(uint32_t u) {
  if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x7fffffu) ? 0x40 : 0));  // inf stays, NaN quiet
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f2h_rne(uint32_t u) { float f; memcpy(&f, &u, 4); _Float16 h = (_Float16)f; uint16_t r; memcpy(&r, &h, 2); return r; }
static uint16_t f2h_rz(uint32_t u) {
  float f; memcpy(&f, &u, 4);
  const uint32_t sign = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xff, man = u & 0x7fffffu;
  if (ex == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u | (man >> 13) : 0));
  const int e = (int)ex - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7bffu);  // rz: largest finite
  if (e <= 0) {  // subnormal or zero: shift with truncation
    if (e < -10) return (uint16_t)sign;
    const uint32_t m = (man | 0x800000u) >> (1 - e);
    return (uint16_t)(sign | (m >> 13));
  }
  return (uint16_t)(sign | ((uint32_t)e << 10) | (man >> 13));
}
// NaN results compare equal to any NaN: PTX cvt produces the canonical NaN, so sign and payload are not preserved
static bool same_or_both_nan_h(uint16_t a, uint16_t b) { return a == b || (((a & 0x7c00) == 0x7c00 && (a & 0x3ff)) && ((b & 0x7c00) == 0x7c00 && (b & 0x3ff))); }
static bool same_or_both_nan_bf(uint16_t a, uint16_t b) { return a == b || (((a & 0x7f80) == 0x7f80 && (a & 0x7f)) && ((b & 0x7f80) == 0x7f80 && (b & 0x7f))); }
static bool same_or_both_nan_f(uint32_t a, uint32_t b) { return a == b || (((a & 0x7f800000u) == 0x7f800000u && (a & 0x7fffffu)) && ((b & 0x7f800000u) == 0x7f800000u && (b & 0x7fffffu))); }
static void test_cvt() {
  uint32_t* d; CK(cudaMalloc(&d, 65536 * 8 * 4));
  cvt_kernel<<<256, 256>>>(d);
  std::vector<uint32_t> got(65536 * 8); CK(cudaMemcpy(got.data(), d, got.size() * 4, cudaMemcpyDeviceToHost));
  int bad[8] = {0};
  for (uint32_t p = 0; p < 65536; ++p) {
    const uint32_t* g = got.data() + p * 8;
    const uint32_t hi = p << 16;
    // fp32 denormal inputs (exponent field 0, nonzero mantissa) are flushed to zero by the GPU (FTZ, see
    // README.md); bf16 keeps fp32's exponent range so only these patterns differ from CUDA.
    const bool denorm_in = ((p >> 7) & 0xff) == 0;  // with a nonzero low half every such float is denormal
    if (!same_or_both_nan_f(g[0], bf2f_bits((uint16_t)p))) ++bad[0];
    if (!same_or_both_nan_f(g[1], h2f_bits((uint16_t)p))) ++bad[1];
    if (denorm_in) continue;  // (exact zero is covered by the RZ / f16 rows and by tests elsewhere)
    if (!same_or_both_nan_bf(g[2], f2bf_rne(hi))) { if (bad[2] < 3) fprintf(stderr, "    f2bf %08x: got %04x want %04x\n", hi, g[2], f2bf_rne(hi)); ++bad[2]; }
    if (!same_or_both_nan_bf(g[3], f2bf_rne(hi | 0x8000u))) { if (bad[3] < 3) fprintf(stderr, "    f2bf %08x: got %04x want %04x\n", hi | 0x8000u, g[3], f2bf_rne(hi | 0x8000u)); ++bad[3]; }
    if (!same_or_both_nan_bf(g[4], f2bf_rne(hi | 0x8001u))) { if (bad[4] < 3) fprintf(stderr, "    f2bf %08x: got %04x want %04x\n", hi | 0x8001u, g[4], f2bf_rne(hi | 0x8001u)); ++bad[4]; }
    if (!same_or_both_nan_h(g[5], f2h_rne(hi))) { if (bad[5] < 3) fprintf(stderr, "    f2h %08x: got %04x want %04x\n", hi, g[5], f2h_rne(hi)); ++bad[5]; }
    if (!same_or_both_nan_h(g[6], f2h_rz(hi | 0x1234u))) { if (bad[6] < 3) fprintf(stderr, "    f2h_rz %08x: got %04x want %04x\n", hi | 0x1234u, g[6], f2h_rz(hi | 0x1234u)); ++bad[6]; }
    { uint32_t u = hi | 0x8001u; uint16_t want = ((u & 0x7f800000u) == 0x7f800000u) ? f2bf_rne(u) : (uint16_t)(u >> 16);
      if (!same_or_both_nan_bf(g[7], want)) ++bad[7]; }
  }
  report("bf16 -> f32 (exhaustive)", bad[0], 65536);
  report("f16 -> f32 (exhaustive)", bad[1], 65536);
  report("f32 -> bf16 RNE (exact / tie / above tie)", bad[2] + bad[3] + bad[4], 3 * 65536);
  report("f32 -> f16 RNE (exhaustive high half)", bad[5], 65536);
  report("f32 -> f16 RZ", bad[6], 65536);
  report("f32 -> bf16 RZ", bad[7], 65536);
  CK(cudaFree(d));
}

// ------------------------------------------------------------------ atomics
__global__ void atomic_kernel(int* icnt, unsigned* ucnt, float* fsum, int* imax, int* imin, unsigned* bits, int* cas, float* fmax_) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(icnt, 1);
  atomicAdd(ucnt + (gid & 7), 2u);
  atomicAdd(fsum, 0.5f);
  atomicMax(imax, gid * 3 - 1000);
  atomicMin(imin, 5000 - gid);
  atomicOr(bits, 1u << (gid & 31));
  atomicAnd(bits + 1, ~(1u << (gid & 31)));
  atomicXor(bits + 2, 1u << (gid & 31));  // each bit flipped (N/32) times
  if (gid == 777) atomicExch(bits + 3, 0xabcdefu);
  // CAS-based increment (classic pattern)
  int old = *cas, assumed;
  do { assumed = old; old = atomicCAS(cas, assumed, assumed + 2); } while (assumed != old);
  { float v = (float)gid * 0.25f - 100.f;
    int* as_int = (int*)fmax_; int o = *as_int, a;
    do { a = o; if (__int_as_float(a) >= v) break; o = atomicCAS(as_int, a, __float_as_int(v)); } while (a != o); }
}
static void test_atomics() {
  const int N = 4096, blocks = 16, threads = 256;
  int* icnt; unsigned* ucnt; float* fsum; int* imax; int* imin; unsigned* bits; int* cas; float* fmax_;
  CK(cudaMalloc(&icnt, 4)); CK(cudaMalloc(&ucnt, 32)); CK(cudaMalloc(&fsum, 4)); CK(cudaMalloc(&imax, 4)); CK(cudaMalloc(&imin, 4));
  CK(cudaMalloc(&bits, 16)); CK(cudaMalloc(&cas, 4)); CK(cudaMalloc(&fmax_, 4));
  CK(cudaMemset(icnt, 0, 4)); CK(cudaMemset(ucnt, 0, 32)); CK(cudaMemset(fsum, 0, 4)); CK(cudaMemset(cas, 0, 4));
  int mn = INT32_MIN, mx = INT32_MAX; float neg = -1e30f;
  CK(cudaMemcpy(imax, &mn, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(imin, &mx, 4, cudaMemcpyHostToDevice));
  unsigned b0[4] = {0u, 0xffffffffu, 0u, 0u}; CK(cudaMemcpy(bits, b0, 16, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(fmax_, &neg, 4, cudaMemcpyHostToDevice));
  atomic_kernel<<<blocks, threads>>>(icnt, ucnt, fsum, imax, imin, bits, cas, fmax_);
  int hi, hmax, hmin, hcas; unsigned hu[8], hb[4]; float hf, hfm;
  CK(cudaMemcpy(&hi, icnt, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hu, ucnt, 32, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&hf, fsum, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hmax, imax, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&hmin, imin, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb, bits, 16, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&hcas, cas, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hfm, fmax_, 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  bad += hi != N; for (int i = 0; i < 8; ++i) bad += hu[i] != (unsigned)(N / 8 * 2);
  bad += hf != 0.5f * N;  // 2048.0 exactly representable, every partial sum exact
  bad += hmax != (N - 1) * 3 - 1000; bad += hmin != 5000 - (N - 1);
  bad += hb[0] != 0xffffffffu; bad += hb[1] != 0u; bad += hb[2] != 0u /* N/32 = 128 flips: even */; bad += hb[3] != 0xabcdefu;
  bad += hcas != 2 * N; bad += hfm != (float)(N - 1) * 0.25f - 100.f;
  if (bad) fprintf(stderr, "    icnt %d fsum %g imax %d imin %d bits %08x %08x %08x %08x cas %d fmax %g\n", hi, hf, hmax, hmin, hb[0], hb[1], hb[2], hb[3], hcas, hfm);
  report("atomics under contention", bad, 19);
}

// ------------------------------------------------------------------ math
// out[i*24 + j] = f_j(x_i) for a grid of inputs incl. specials.
__global__ void math_kernel(const float* x, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  float* o = out + i * 24;
  o[0] = expf(v); o[1] = logf(fabsf(v)); o[2] = sinf(v); o[3] = cosf(v); o[4] = sqrtf(fabsf(v)); o[5] = rsqrtf(fabsf(v));
  o[6] = tanhf(v); o[7] = erff(v); o[8] = exp2f(v); o[9] = log2f(fabsf(v)); o[10] = floorf(v); o[11] = ceilf(v);
  o[12] = rintf(v); o[13] = roundf(v); o[14] = truncf(v); o[15] = fmodf(v, 1.7f); o[16] = fminf(v, 0.5f); o[17] = fmaxf(v, 0.5f);
  o[18] = fmaf(v, 1.5f, -2.f); o[19] = powf(fabsf(v), 1.3f); o[20] = __expf(v); o[21] = __logf(fabsf(v)); o[22] = __fdividef(v, 3.f);
  o[23] = log1pf(fabsf(v)) + expm1f(-fabsf(v));
}
static int ulp_diff(float a, float b) {
  if (isnan(a) && isnan(b)) return 0;
  if (isnan(a) || isnan(b)) return 1 << 20;
  if (a == b) return 0;
  if (isinf(a) || isinf(b)) return 1 << 20;
  int32_t ia, ib; memcpy(&ia, &a, 4); memcpy(&ib, &b, 4);
  if ((ia < 0) != (ib < 0)) return (fabsf(a) < 1e-30f && fabsf(b) < 1e-30f) ? 0 : 1 << 20;  // +0/-0
  return abs(ia - ib);
}
static void test_math() {
  std::vector<float> xs;
  for (int i = -200; i <= 200; ++i) xs.push_back(i * 0.137f);
  const float specials[] = {0.f, -0.f, 1e-38f, -1e-38f, 1e-45f, 3.4e38f, -3.4e38f, INFINITY, -INFINITY, NAN, 88.f, -104.f, 0.5f, 1.f, 2.f, 1e-3f, 87.3f, -87.3f};
  for (float s : specials) xs.push_back(s);
  for (int i = 0; i < 1000; ++i) { uint32_t u = 0x9e3779b9u * (i + 7); u ^= u >> 13; float f; memcpy(&f, &u, 4); if (isfinite(f) && fabsf(f) < 1e6f) xs.push_back(f); }
  const int n = (int)xs.size();
  float *dx, *dout; CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dout, n * 24 * 4));
  CK(cudaMemcpy(dx, xs.data(), n * 4, cudaMemcpyHostToDevice));
  math_kernel<<<(n + 255) / 256, 256>>>(dx, dout, n);
  std::vector<float> got(n * 24); CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
  // tolerance in ULPs per function (precise libm-class: 2; approximations: as documented for CUDA's fast paths)
  const int tol[24] = {2, 2, 2, 2, 0, 2, 4, 2, 2, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 4, 2 + (1 << 10), 2 + (1 << 10), 2, 4};
  const char* names[24] = {"expf", "logf", "sinf", "cosf", "sqrtf", "rsqrtf", "tanhf", "erff", "exp2f", "log2f", "floorf", "ceilf", "rintf", "roundf", "truncf", "fmodf", "fminf", "fmaxf", "fmaf", "powf", "__expf", "__logf", "__fdividef", "log1pf+expm1f"};
  int bad_total = 0;
  for (int j = 0; j < 24; ++j) {
    int bad = 0; int worst = 0; float wx = 0;
    for (int i = 0; i < n; ++i) {
      const float v = xs[i]; float ref;
      switch (j) {
        case 0: ref = expf(v); break; case 1: ref = logf(fabsf(v)); break; case 2: ref = sinf(v); break; case 3: ref = cosf(v); break;
        case 4: ref = sqrtf(fabsf(v)); break; case 5: ref = 1.f / sqrtf(fabsf(v)); break; case 6: ref = tanhf(v); break; case 7: ref = erff(v); break;
        case 8: ref = exp2f(v); break; case 9: ref = log2f(fabsf(v)); break; case 10: ref = floorf(v); break; case 11: ref = ceilf(v); break;
        case 12: ref = rintf(v); break; case 13: ref = roundf(v); break; case 14: ref = truncf(v); break; case 15: ref = fmodf(v, 1.7f); break;
        case 16: ref = fminf(v, 0.5f); break; case 17: ref = fmaxf(v, 0.5f); break; case 18: ref = fmaf(v, 1.5f, -2.f); break; case 19: ref = powf(fabsf(v), 1.3f); break;
        case 20: ref = expf(v); break; case 21: ref = logf(fabsf(v)); break; case 22: ref = v / 3.f; break; default: ref = log1pf(fabsf(v)) + expm1f(-fabsf(v)); break;
      }
      // Apple GPUs flush fp32 denormals to zero (documented deviation from CUDA's default -ftz=false):
      // skip inputs and reference results in the denormal range.
      auto denorm = [](float f) { return f != 0.f && fabsf(f) < 1.17549435e-38f; };
      if (denorm(v) || denorm(ref)) continue;
      // sinf/cosf of huge arguments: allow absolute 1e-6 (argument reduction differs between libms)
      const float g = got[i * 24 + j];
      int d = ulp_diff(g, ref);
      if (g == 0.f && denorm(ref)) d = 0;
      if ((j == 2 || j == 3 || j == 6 || j == 7 || j == 23) && fabsf(g - ref) <= 2e-6f) d = 0;
      if (j == 5 && v == 0.f) d = (isinf(g) ? 0 : d);
      if (d > tol[j]) { if (bad < 4) fprintf(stderr, "    %s(%g): got %.9g want %.9g (%d ulp)\n", names[j], v, g, ref, d); ++bad; }
      if (d > worst && d < (1 << 20)) { worst = d; wx = v; }
    }
    (void)wx;
    if (bad) { fprintf(stderr, "    %s: %d bad\n", names[j], bad); }
    bad_total += bad;
  }
  report("math (libm, ULP-bounded)", bad_total, n * 24);
  CK(cudaFree(dx)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------ shared memory + barriers
__global__ void smem_kernel(const int* in, int* out) {
  __shared__ int tile[32][33];
  __shared__ int red[256];
  const int t = threadIdx.x;
  // transpose a 32x32 block through smem (padded to avoid bank conflicts), then block-reduce the row sums
  for (int i = t; i < 1024; i += blockDim.x) tile[i / 32][i % 32] = in[i];
  __syncthreads();
  for (int i = t; i < 1024; i += blockDim.x) out[i] = tile[i % 32][i / 32];
  int s = 0;
  for (int i = t; i < 1024; i += blockDim.x) s += in[i];
  red[t] = s;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) { if (t < stride) red[t] += red[t + stride]; __syncthreads(); }
  if (t == 0) out[1024] = red[0];
  // dynamic shared memory: write then read back reversed
  extern __shared__ int dyn[];
  dyn[t] = t * 3;
  __syncthreads();
  out[1025 + t] = dyn[255 - t];
}
static void test_smem() {
  std::vector<int> in(1024); for (int i = 0; i < 1024; ++i) in[i] = (i * 7919) % 1000 - 500;
  int *din, *dout; CK(cudaMalloc(&din, 1024 * 4)); CK(cudaMalloc(&dout, (1025 + 256) * 4));
  CK(cudaMemcpy(din, in.data(), 1024 * 4, cudaMemcpyHostToDevice));
  smem_kernel<<<1, 256, 256 * 4>>>(din, dout);
  std::vector<int> got(1025 + 256); CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
  int bad = 0, sum = 0;
  for (int i = 0; i < 1024; ++i) { if (got[i] != in[(i % 32) * 32 + i / 32]) ++bad; sum += in[i]; }
  bad += got[1024] != sum;
  for (int t = 0; t < 256; ++t) bad += got[1025 + t] != (255 - t) * 3;
  report("shared memory transpose / reduce / dynamic", bad, 1025 + 256);
  CK(cudaFree(din)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------ 64-bit integer + vector loads
__global__ void int64_kernel(const uint4* in, uint64_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint4 v = in[i];
  const uint64_t a = ((uint64_t)v.y << 32) | v.x, b = ((uint64_t)v.w << 32) | v.z;
  out[i * 4 + 0] = a * b + (a >> 7);
  out[i * 4 + 1] = b ? a / b : 0;
  out[i * 4 + 2] = (uint64_t)((int64_t)a >> 5) ^ (a << (b & 63));
  out[i * 4 + 3] = (uint64_t)__popcll(a) + (uint64_t)__clzll(a | 1) * 1000 + (uint64_t)(__ffsll((long long)b)) * 1000000;
}
static void test_int64() {
  const int n = 2048;
  std::vector<uint32_t> in(n * 4); for (int i = 0; i < n * 4; ++i) { uint32_t u = 0x9e3779b9u * (i + 3); u ^= u >> 15; in[i] = u; }
  uint4* din; uint64_t* dout; CK(cudaMalloc(&din, n * 16)); CK(cudaMalloc(&dout, n * 32));
  CK(cudaMemcpy(din, in.data(), n * 16, cudaMemcpyHostToDevice));
  int64_kernel<<<(n + 255) / 256, 256>>>(din, dout, n);
  std::vector<uint64_t> got(n * 4); CK(cudaMemcpy(got.data(), dout, n * 32, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    const uint64_t a = ((uint64_t)in[i * 4 + 1] << 32) | in[i * 4], b = ((uint64_t)in[i * 4 + 3] << 32) | in[i * 4 + 2];
    uint64_t e[4] = {a * b + (a >> 7), b ? a / b : 0, (uint64_t)((int64_t)a >> 5) ^ (a << (b & 63)),
                     (uint64_t)__builtin_popcountll(a) + (uint64_t)__builtin_clzll(a | 1) * 1000 + (uint64_t)__builtin_ffsll((long long)b) * 1000000};
    for (int j = 0; j < 4; ++j) if (got[i * 4 + j] != e[j]) { if (bad < 3) fprintf(stderr, "    [%d.%d] got %llx want %llx\n", i, j, (unsigned long long)got[i * 4 + j], (unsigned long long)e[j]); ++bad; }
  }
  report("64-bit integer ops + uint4 loads", bad, n * 4);
  CK(cudaFree(din)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------ unaligned memcpy loads/stores
// A small memcpy on a byte pointer lowers to `load/store iN, align 1`; on NVIDIA those are byte accesses that work at
// any address. Thread i reads 2/4/8 bytes at byte offset i (so every residue mod 8 is exercised) and writes an 8-byte
// value back at an odd offset. Metal would round a natural-width access down to its alignment.
__global__ void unaligned_kernel(const uint8_t* in, uint8_t* out, uint64_t* got, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint16_t h; memcpy(&h, in + i, 2);
  uint32_t w; memcpy(&w, in + i, 4);
  uint64_t q; memcpy(&q, in + i, 8);
  got[i * 3 + 0] = h; got[i * 3 + 1] = w; got[i * 3 + 2] = q;
  const uint64_t v = q * 0x9e3779b97f4a7c15ull + (uint64_t)i;
  memcpy(out + (size_t)i * 9 + 1, &v, 8);
}
static void test_unaligned() {
  const int n = 4096;
  std::vector<uint8_t> in(n + 16); for (int i = 0; i < n + 16; ++i) in[i] = (uint8_t)(0x9e3779b9u * (i + 1) >> 13);
  uint8_t *din, *dout; uint64_t* dgot;
  CK(cudaMalloc(&din, n + 16)); CK(cudaMalloc(&dout, (size_t)n * 9 + 16)); CK(cudaMalloc(&dgot, (size_t)n * 24));
  CK(cudaMemcpy(din, in.data(), n + 16, cudaMemcpyHostToDevice)); CK(cudaMemset(dout, 0, (size_t)n * 9 + 16));
  unaligned_kernel<<<(n + 255) / 256, 256>>>(din, dout, dgot, n);
  std::vector<uint64_t> got(n * 3); std::vector<uint8_t> out((size_t)n * 9 + 16);
  CK(cudaMemcpy(got.data(), dgot, (size_t)n * 24, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(out.data(), dout, (size_t)n * 9 + 16, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    uint16_t h; uint32_t w; uint64_t q, v;
    memcpy(&h, &in[i], 2); memcpy(&w, &in[i], 4); memcpy(&q, &in[i], 8); memcpy(&v, &out[(size_t)i * 9 + 1], 8);
    const uint64_t e[4] = {h, w, q, q * 0x9e3779b97f4a7c15ull + (uint64_t)i}, g[4] = {got[i * 3], got[i * 3 + 1], got[i * 3 + 2], v};
    for (int j = 0; j < 4; ++j) if (g[j] != e[j]) { if (bad < 3) fprintf(stderr, "    [%d.%d] got %llx want %llx\n", i, j, (unsigned long long)g[j], (unsigned long long)e[j]); ++bad; }
    if (out[(size_t)i * 9] != 0) { if (bad < 3) fprintf(stderr, "    [%d] store spilled below its offset\n", i); ++bad; }
  }
  report("unaligned memcpy loads/stores", bad, n * 5);
  CK(cudaFree(din)); CK(cudaFree(dout)); CK(cudaFree(dgot));
}

// prefetch.global.L2 is a cache hint: the subsequent load must still see the stored bytes.
__global__ void prefetch_kernel(const uint8_t* p, uint8_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i));
  out[i] = p[i];
}
static void test_prefetch() {
  const int n = 4096;
  std::vector<uint8_t> in(n);
  for (int i = 0; i < n; ++i) in[i] = (uint8_t)(0x9e3779b9u * (i + 1) >> 13);
  uint8_t *d, *o; CK(cudaMalloc(&d, n)); CK(cudaMalloc(&o, n));
  CK(cudaMemcpy(d, in.data(), n, cudaMemcpyHostToDevice));
  prefetch_kernel<<<(n + 255) / 256, 256>>>(d, o, n);
  std::vector<uint8_t> got(n); CK(cudaMemcpy(got.data(), o, n, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) if (got[i] != in[i]) ++bad;
  report("prefetch.global.L2 then load", bad, n);
  CK(cudaFree(d)); CK(cudaFree(o));
}

// cvt.rn.f16x2.e4m3x2 via a .reg temp (the mx GEMV widening sequence).
__global__ void e4m3x2_kernel(const uint16_t* in, uint32_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t w = in[i], d;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(d) : "r"(w));
  out[i] = d;
}
static uint16_t e4m3_to_f16_bits(uint8_t b) {
  const uint32_t s = (uint32_t)(b & 0x80u) << 8, e = (b >> 3) & 0xfu, m = b & 7u;
  if ((b & 0x7fu) == 0x7fu) return 0x7e00u;
  if (e == 0u) {
    float f = (s ? -1.f : 1.f) * (float)m * 0.001953125f;
    _Float16 h = (_Float16)f;
    uint16_t r; memcpy(&r, &h, 2);
    return r;
  }
  return (uint16_t)(s | ((e + 8u) << 10) | (m << 7));
}
static void test_e4m3x2() {
  const int n = 65536;
  std::vector<uint16_t> in(n);
  for (int i = 0; i < n; ++i) in[i] = (uint16_t)i;
  uint16_t* d; uint32_t* o; CK(cudaMalloc(&d, n * 2)); CK(cudaMalloc(&o, n * 4));
  CK(cudaMemcpy(d, in.data(), n * 2, cudaMemcpyHostToDevice));
  e4m3x2_kernel<<<(n + 255) / 256, 256>>>(d, o, n);
  std::vector<uint32_t> got(n); CK(cudaMemcpy(got.data(), o, n * 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    const uint32_t want = (uint32_t)e4m3_to_f16_bits((uint8_t)in[i]) | ((uint32_t)e4m3_to_f16_bits((uint8_t)(in[i] >> 8)) << 16);
    if (got[i] != want) { if (bad < 3) fprintf(stderr, "    e4m3x2 %04x: got %08x want %08x\n", in[i], got[i], want); ++bad; }
  }
  report("cvt.rn.f16x2.e4m3x2 (exhaustive u16)", bad, n);
  CK(cudaFree(d)); CK(cudaFree(o));
}

// ------------------------------------------------------------------ mov pack/unpack, e4m3x2/e5m2x2/e2m1x2, cvta, PDL
__global__ void ptx_pack_fp4_kernel(const uint32_t* in_u32, const float* in_f32, uint32_t* out_e4m3_h,
                                    uint32_t* out_e4m3_h16, uint32_t* out_e5m2_h, uint32_t* out_e2m1_h,
                                    uint32_t* out_e2m1_pack, uint64_t* out_u64, int* out_cvta, int64_t n) {
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t w = in_u32[i];

  // mov.b32 {lo, hi}, %2 + cvt.rn.f16x2.e4m3x2
  uint32_t h0, h1;
  asm("{\n"
      "  .reg .b16 lo, hi;\n"
      "  mov.b32 {lo, hi}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, hi;\n"
      "}\n"
      : "=r"(h0), "=r"(h1) : "r"(w));
  out_e4m3_h[i * 2 + 0] = h0;
  out_e4m3_h[i * 2 + 1] = h1;

  // "h" 16-bit operand directly to cvt.rn.f16x2.e4m3x2 and e5m2x2
  const uint16_t b2 = (uint16_t)(w & 0xffffu);
  uint32_t h16 = 0, h52 = 0;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h16) : "h"(b2));
  asm("cvt.rn.f16x2.e5m2x2 %0, %1;\n" : "=r"(h52) : "h"(b2));
  out_e4m3_h16[i] = h16;
  out_e5m2_h[i] = h52;

  // mov.b32 {b0, b1, b2, b3}, %4 + 4x cvt.rn.f16x2.e2m1x2
  uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  asm("{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3) : "r"(w));
  out_e2m1_h[i * 4 + 0] = e0;
  out_e2m1_h[i * 4 + 1] = e1;
  out_e2m1_h[i * 4 + 2] = e2;
  out_e2m1_h[i * 4 + 3] = e3;

  // 4x cvt.rn.satfinite.e2m1x2.f32 + mov.b32 %0, {b0, b1, b2, b3}
  const float* f = in_f32 + i * 8;
  uint32_t packed = 0;
  asm("{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(packed)
      : "f"(f[0]), "f"(f[1]), "f"(f[2]), "f"(f[3]), "f"(f[4]), "f"(f[5]), "f"(f[6]), "f"(f[7]));
  out_e2m1_pack[i] = packed;

  // mov.b64 unpack + repack
  const uint64_t q = ((uint64_t)w << 32) | (w ^ 0x5a5a5a5au);
  uint64_t q_out = 0;
  asm("{\n"
      "  .reg .b32 lo, hi;\n"
      "  mov.b64 {lo, hi}, %1;\n"
      "  mov.b64 %0, {hi, lo};\n"
      "}\n"
      : "=l"(q_out) : "l"(q));
  out_u64[i] = q_out;

  // cvta.to.shared.u32: stride between adjacent shared elements must match sizeof(int)
  __shared__ int sm[32];
  if (threadIdx.x < 32) sm[threadIdx.x] = (int)threadIdx.x * 7 + 1;
  __syncthreads();
  uint32_t a0 = 0, a1 = 0;
  asm volatile("cvta.to.shared.u32 %0, %1;\n" : "=r"(a0) : "l"(&sm[0]));
  asm volatile("cvta.to.shared.u32 %0, %1;\n" : "=r"(a1) : "l"(&sm[5]));
  if (i == 0) *out_cvta = (int)(a1 - a0);
}
static uint16_t e2m1_to_f16_bits(uint8_t nib) {
  static const uint16_t mag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
  return (uint16_t)(mag[nib & 7u] | ((nib & 8u) << 12));
}
static uint8_t f32_to_e2m1_ref(float v) {
  uint32_t bits; memcpy(&bits, &v, 4);
  const uint8_t sign = (uint8_t)((bits >> 28) & 8u);
  const float a = fabsf(v);
  uint8_t c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3
            : a <= 2.5f  ? 4 : a < 3.5f  ? 5 : a <= 5.0f  ? 6 : 7;
  return sign | c;
}
static void test_ptx_pack_fp4_pdl() {
  const int n = 256;
  std::vector<uint32_t> in_u32(n);
  std::vector<float> in_f32(n * 8);
  // Cover all 256 byte values in every lane, plus exact E2M1 rounding boundaries and saturation.
  const float probes[] = {-100.f, -6.f, -5.f, -3.5f, -2.5f, -1.75f, -1.25f, -0.75f, -0.25f, -0.0f,
                          0.0f, 0.25f, 0.26f, 0.74f, 0.75f, 1.25f, 1.26f, 1.74f, 1.75f, 2.5f, 2.51f, 3.49f, 3.5f, 5.0f, 5.01f, 100.f};
  const int np = (int)(sizeof(probes) / sizeof(probes[0]));
  for (int i = 0; i < n; ++i) {
    uint8_t b0 = (uint8_t)i, b1 = (uint8_t)(i * 37 + 13), b2 = (uint8_t)(255 - i), b3 = (uint8_t)(i * 73 + 5);
    in_u32[i] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    for (int j = 0; j < 8; ++j) in_f32[i * 8 + j] = probes[(i * 8 + j) % np];
  }
  uint32_t *du, *de4, *de4h, *de5, *de2, *dpk; float* df; uint64_t* dq; int* dcv;
  CK(cudaMalloc(&du, n * 4)); CK(cudaMalloc(&df, n * 8 * 4));
  CK(cudaMalloc(&de4, n * 8)); CK(cudaMalloc(&de4h, n * 4)); CK(cudaMalloc(&de5, n * 4));
  CK(cudaMalloc(&de2, n * 16)); CK(cudaMalloc(&dpk, n * 4)); CK(cudaMalloc(&dq, n * 8)); CK(cudaMalloc(&dcv, 4));
  CK(cudaMemcpy(du, in_u32.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(df, in_f32.data(), n * 8 * 4, cudaMemcpyHostToDevice));

  // Launch through cudaLaunchKernelEx with ProgrammaticStreamSerialization and int -> int64_t arg conversion.
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n + 31) / 32);
  cfg.blockDim = dim3(32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = 0;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, ptx_pack_fp4_kernel, du, df, de4, de4h, de5, de2, dpk, dq, dcv, n));

  std::vector<uint32_t> ge4(n * 2), ge4h(n), ge5(n), ge2(n * 4), gpk(n);
  std::vector<uint64_t> gq(n);
  int gcv = 0;
  CK(cudaMemcpy(ge4.data(), de4, n * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ge4h.data(), de4h, n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ge5.data(), de5, n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ge2.data(), de2, n * 16, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gpk.data(), dpk, n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gq.data(), dq, n * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&gcv, dcv, 4, cudaMemcpyDeviceToHost));

  int bad = 0;
  for (int i = 0; i < n; ++i) {
    const uint32_t w = in_u32[i];
    const uint32_t w0 = (uint32_t)e4m3_to_f16_bits((uint8_t)w) | ((uint32_t)e4m3_to_f16_bits((uint8_t)(w >> 8)) << 16);
    const uint32_t w1 = (uint32_t)e4m3_to_f16_bits((uint8_t)(w >> 16)) | ((uint32_t)e4m3_to_f16_bits((uint8_t)(w >> 24)) << 16);
    if (ge4[i * 2 + 0] != w0 || ge4[i * 2 + 1] != w1 || ge4h[i] != w0) ++bad;
    const uint32_t w5 = ((uint32_t)(uint8_t)w << 8) | ((uint32_t)(uint8_t)(w >> 8) << 24);
    if (ge5[i] != w5) ++bad;
    for (int b = 0; b < 4; ++b) {
      const uint8_t by = (uint8_t)(w >> (b * 8));
      const uint32_t we = (uint32_t)e2m1_to_f16_bits(by & 0xfu) | ((uint32_t)e2m1_to_f16_bits(by >> 4) << 16);
      if (ge2[i * 4 + b] != we) ++bad;
    }
    uint32_t wp = 0;
    for (int b = 0; b < 4; ++b) {
      uint8_t lo = f32_to_e2m1_ref(in_f32[i * 8 + b * 2 + 0]);
      uint8_t hi = f32_to_e2m1_ref(in_f32[i * 8 + b * 2 + 1]);
      wp |= (uint32_t)(lo | (hi << 4)) << (b * 8);
    }
    if (gpk[i] != wp) ++bad;
    const uint64_t wq = ((uint64_t)(w ^ 0x5a5a5a5au) << 32) | (uint64_t)w;
    if (gq[i] != wq) ++bad;
  }
  if (gcv != 5 * (int)sizeof(int)) ++bad;
  report("mov pack/unpack, e4m3/e5m2/e2m1, cvta, PDL", bad, n * 9 + 1);
  CK(cudaFree(du)); CK(cudaFree(df)); CK(cudaFree(de4)); CK(cudaFree(de4h)); CK(cudaFree(de5));
  CK(cudaFree(de2)); CK(cudaFree(dpk)); CK(cudaFree(dq)); CK(cudaFree(dcv));
}

// ------------------------------------------------------------------ double atomics (device + shared)
__global__ void atomic_f64_kernel(double* g_sum, double* g_bins, double* g_old_sum, double* g_shared_out) {
  __shared__ double s_bins[8];
  if (threadIdx.x < 8) s_bins[threadIdx.x] = 0.0;
  __syncthreads();

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int bin = threadIdx.x & 7;
  // Use exact binary64 dyadic values so summation is associative regardless of scheduling order.
  const double v = (double)(1 + (gid & 15)) * 0.125;
  double old = atomicAdd(g_sum, v);
  atomicAdd(g_bins + (gid & 7), v);
  atomicAdd(g_old_sum, old);
  atomicAdd(&s_bins[bin], v);
  __syncthreads();

  if (threadIdx.x < 8) g_shared_out[blockIdx.x * 8 + threadIdx.x] = s_bins[threadIdx.x];
}

static void test_atomic_f64() {
  const int blocks = 16, threads = 128, n = blocks * threads;
  double *g_sum, *g_bins, *g_old_sum, *g_shared;
  CK(cudaMalloc(&g_sum, sizeof(double)));
  CK(cudaMalloc(&g_bins, 8 * sizeof(double)));
  CK(cudaMalloc(&g_old_sum, sizeof(double)));
  CK(cudaMalloc(&g_shared, blocks * 8 * sizeof(double)));
  CK(cudaMemset(g_sum, 0, sizeof(double)));
  CK(cudaMemset(g_bins, 0, 8 * sizeof(double)));
  CK(cudaMemset(g_old_sum, 0, sizeof(double)));
  CK(cudaMemset(g_shared, 0, blocks * 8 * sizeof(double)));

  atomic_f64_kernel<<<blocks, threads>>>(g_sum, g_bins, g_old_sum, g_shared);

  double h_sum = 0.0, h_old_sum = 0.0, h_bins[8] = {};
  std::vector<double> h_shared(blocks * 8);
  CK(cudaMemcpy(&h_sum, g_sum, sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&h_old_sum, g_old_sum, sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_bins, g_bins, 8 * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_shared.data(), g_shared, blocks * 8 * sizeof(double), cudaMemcpyDeviceToHost));

  double want_sum = 0.0, want_bins[8] = {};
  std::vector<double> want_shared(blocks * 8, 0.0);
  for (int b = 0; b < blocks; ++b) {
    for (int t = 0; t < threads; ++t) {
      const int gid = b * threads + t;
      const double v = (double)(1 + (gid & 15)) * 0.125;
      want_sum += v;
      want_bins[gid & 7] += v;
      want_shared[b * 8 + (t & 7)] += v;
    }
  }

  int bad = 0;
  if (h_sum != want_sum) { fprintf(stderr, "    f64 g_sum got %.17g want %.17g\n", h_sum, want_sum); ++bad; }
  for (int i = 0; i < 8; ++i) {
    if (h_bins[i] != want_bins[i]) { fprintf(stderr, "    f64 bin[%d] got %.17g want %.17g\n", i, h_bins[i], want_bins[i]); ++bad; }
  }
  for (int i = 0; i < blocks * 8; ++i) {
    if (h_shared[i] != want_shared[i]) { if (bad < 4) fprintf(stderr, "    f64 shared[%d] got %.17g want %.17g\n", i, h_shared[i], want_shared[i]); ++bad; }
  }
  // Old values returned by atomicAdd must be strictly in [0, want_sum) and their sum must be positive.
  if (!(h_old_sum > 0.0 && h_old_sum < want_sum * (double)n)) {
    fprintf(stderr, "    f64 old_sum out of range: %.17g\n", h_old_sum);
    ++bad;
  }
  report("atomicAdd(double*) device + shared", bad, 1 + 8 + blocks * 8 + 1);
  CK(cudaFree(g_sum)); CK(cudaFree(g_bins)); CK(cudaFree(g_old_sum)); CK(cudaFree(g_shared));
}

// ------------------------------------------------------------------ CUtensorMap + driver entry point query
__global__ void tmap_param_kernel(const __grid_constant__ CUtensorMap tmap, uint64_t* out) {
  if (threadIdx.x < 16) out[threadIdx.x] = tmap.opaque[threadIdx.x];
}

static void test_driver_entry_points_and_tmap() {
  static_assert(CU_TENSOR_MAP_NUM_QWORDS == 16, "CU_TENSOR_MAP_NUM_QWORDS must be 16");
  static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap must be 128 bytes");
  static_assert(alignof(CUtensorMap) == 64, "CUtensorMap must be 64-byte aligned");
  static_assert(cudaSharedmemCarveoutDefault == -1 && cudaSharedmemCarveoutMaxL1 == 0 &&
                cudaSharedmemCarveoutMaxShared == 100, "cudaSharedCarveout enum values");

  int bad = 0;
  // Query an implemented driver entry point and call it.
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  CK(cudaGetDriverEntryPointByVersion("cuDriverGetVersion", &fn, 12000, cudaEnableDefault, &status));
  if (status != cudaDriverEntryPointSuccess || fn == nullptr) {
    ++bad;
  } else {
    using PFN_cuDriverGetVersion = CUresult (*)(int*);
    int ver = 0;
    if (reinterpret_cast<PFN_cuDriverGetVersion>(fn)(&ver) != CUDA_SUCCESS || ver < 12000) ++bad;
  }

  // Unsupported symbol returns cudaSuccess with SymbolNotFound and nullptr.
  fn = reinterpret_cast<void*>(0x1);
  status = cudaDriverEntryPointSuccess;
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
  if (status != cudaDriverEntryPointSymbolNotFound || fn != nullptr) ++bad;

  fn = reinterpret_cast<void*>(0x1);
  status = cudaDriverEntryPointSuccess;
  CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &status));
  if (status != cudaDriverEntryPointSymbolNotFound || fn != nullptr) ++bad;

  // Version higher than reported driver version returns VersionNotSufficent.
  fn = reinterpret_cast<void*>(0x1);
  status = cudaDriverEntryPointSuccess;
  CK(cudaGetDriverEntryPointByVersion("cuDriverGetVersion", &fn, 99999, cudaEnableDefault, &status));
  if (status != cudaDriverEntryPointVersionNotSufficent || fn != nullptr) ++bad;

  // Direct call to cuTensorMapEncodeTiled returns CUDA_ERROR_NOT_SUPPORTED.
  CUtensorMap tmap{};
  cuuint64_t gdim[2] = {64, 64}, gstr[1] = {64};
  cuuint32_t bdim[2] = {16, 16}, estr[2] = {1, 1};
  if (cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, nullptr, gdim, gstr, bdim, estr,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != 801) {
    ++bad;
  }

  // Passing const __grid_constant__ CUtensorMap by value to a kernel preserves its 16 uint64_t words.
  for (int i = 0; i < 16; ++i) tmap.opaque[i] = 0x1122334455667700ull + (uint64_t)i;
  uint64_t* dout = nullptr;
  CK(cudaMalloc(&dout, 16 * sizeof(uint64_t)));
  tmap_param_kernel<<<1, 32>>>(tmap, dout);
  uint64_t got[16] = {};
  CK(cudaMemcpy(got, dout, 16 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 16; ++i) if (got[i] != tmap.opaque[i]) ++bad;
  CK(cudaFree(dout));

  report("driver entry points + CUtensorMap", bad, 5 + 16);
}

// ------------------------------------------------------------------ atomicInc / atomicDec (device + shared)
__global__ void atomic_wrap_kernel(unsigned int* g_inc, unsigned int* g_dec, unsigned int* g_inc_hist,
                                   unsigned int* g_dec_hist, unsigned int* g_oob_inc, unsigned int* g_oob_dec,
                                   unsigned int* g_oob_res, unsigned int* g_shared_out) {
  __shared__ unsigned int s_inc;
  __shared__ unsigned int s_dec;
  if (threadIdx.x == 0) { s_inc = 0u; s_dec = 3u; }
  __syncthreads();

  unsigned int oi = atomicInc(g_inc, 3u);
  unsigned int od = atomicDec(g_dec, 3u);
  atomicAdd(&g_inc_hist[oi & 3u], 1u);
  atomicAdd(&g_dec_hist[od & 3u], 1u);

  unsigned int soi = atomicInc(&s_inc, 3u);
  unsigned int sod = atomicDec(&s_dec, 3u);
  atomicAdd(&g_shared_out[soi & 3u], 1u);
  atomicAdd(&g_shared_out[4u + (sod & 3u)], 1u);

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    g_oob_res[0] = atomicInc(g_oob_inc, 3u); // old=10 >= 3 -> stores 0, returns 10
    g_oob_res[1] = *g_oob_inc;
    g_oob_res[2] = atomicDec(g_oob_dec, 3u); // old=10 > 3 -> stores 3, returns 10
    g_oob_res[3] = *g_oob_dec;
  }
}

static void test_atomic_inc_dec() {
  const unsigned int blocks = 16, threads = 128, n = blocks * threads; // 2048 = 512 * 4
  unsigned int *g_inc, *g_dec, *g_inc_hist, *g_dec_hist, *g_oob_inc, *g_oob_dec, *g_oob_res, *g_shared;
  CK(cudaMalloc(&g_inc, 4)); CK(cudaMalloc(&g_dec, 4));
  CK(cudaMalloc(&g_inc_hist, 16)); CK(cudaMalloc(&g_dec_hist, 16));
  CK(cudaMalloc(&g_oob_inc, 4)); CK(cudaMalloc(&g_oob_dec, 4));
  CK(cudaMalloc(&g_oob_res, 16)); CK(cudaMalloc(&g_shared, 32));
  unsigned int z = 0u, three = 3u, ten = 10u;
  CK(cudaMemcpy(g_inc, &z, 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g_dec, &three, 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(g_inc_hist, 0, 16)); CK(cudaMemset(g_dec_hist, 0, 16));
  CK(cudaMemcpy(g_oob_inc, &ten, 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g_oob_dec, &ten, 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(g_oob_res, 0, 16)); CK(cudaMemset(g_shared, 0, 32));

  atomic_wrap_kernel<<<blocks, threads>>>(g_inc, g_dec, g_inc_hist, g_dec_hist, g_oob_inc, g_oob_dec, g_oob_res, g_shared);

  unsigned int h_inc = 99u, h_dec = 99u, h_ih[4] = {}, h_dh[4] = {}, h_oob[4] = {}, h_sh[8] = {};
  CK(cudaMemcpy(&h_inc, g_inc, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&h_dec, g_dec, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_ih, g_inc_hist, 16, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_dh, g_dec_hist, 16, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_oob, g_oob_res, 16, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_sh, g_shared, 32, cudaMemcpyDeviceToHost));

  int bad = 0;
  if (h_inc != 0u) ++bad;
  if (h_dec != 3u) ++bad;
  for (int i = 0; i < 4; ++i) {
    if (h_ih[i] != n / 4) ++bad;
    if (h_dh[i] != n / 4) ++bad;
    if (h_sh[i] != n / 4) ++bad;
    if (h_sh[4 + i] != n / 4) ++bad;
  }
  if (h_oob[0] != 10u || h_oob[1] != 0u || h_oob[2] != 10u || h_oob[3] != 3u) ++bad;
  report("atomicInc/atomicDec device + shared", bad, 2 + 16 + 4);
  CK(cudaFree(g_inc)); CK(cudaFree(g_dec)); CK(cudaFree(g_inc_hist)); CK(cudaFree(g_dec_hist));
  CK(cudaFree(g_oob_inc)); CK(cudaFree(g_oob_dec)); CK(cudaFree(g_oob_res)); CK(cudaFree(g_shared));
}

// ------------------------------------------------------------------ __syncthreads_count/_and/_or
__global__ void syncthreads_red_kernel(const int* preds, int* out_per_thread, int* out_loop, int iters) {
  const int bs = (int)(blockDim.x * blockDim.y * blockDim.z);
  const int t = (int)((threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x);
  const int g = (int)blockIdx.x * bs + t;
  const int p = preds[g];
  const int c = __syncthreads_count(p);
  const int a = __syncthreads_and(p);
  const int o = __syncthreads_or(p);
  out_per_thread[g * 3 + 0] = c;
  out_per_thread[g * 3 + 1] = a;
  out_per_thread[g * 3 + 2] = o;
  for (int it = 0; it < iters; ++it) {
    int lp = 0;
    if (it == 0) lp = ((t % 3) == 0) ? -(it + 5) : 0;
    else if (it == 1) lp = 42;
    else if (it == 2) lp = 0;
    else lp = (t == bs - 1) ? -1 : 0;
    int lc = __syncthreads_count(lp);
    int la = __syncthreads_and(lp);
    int lo = __syncthreads_or(lp);
    const int base = ((int)blockIdx.x * iters + it) * bs * 3 + t * 3;
    out_loop[base + 0] = lc;
    out_loop[base + 1] = la;
    out_loop[base + 2] = lo;
  }
}

__global__ void syncthreads_red_spill_kernel(int* out) {
  extern __shared__ int s[];
  const int t = (int)threadIdx.x;
  s[t] = (t & 1) ? -3 : 0;
  int c = __syncthreads_count(s[t]);
  int a = __syncthreads_and(s[t]);
  int o = __syncthreads_or(s[t]);
  out[t * 3 + 0] = c;
  out[t * 3 + 1] = a;
  out[t * 3 + 2] = o;
}

static void test_syncthreads_red() {
  int bad = 0, total = 0;
  const int iters = 4;
  auto run_shape = [&](int grid, dim3 block) {
    const int bs = (int)(block.x * block.y * block.z);
    const int n = grid * bs;
    std::vector<int> h_preds(n, 0);
    for (int b = 0; b < grid; ++b) {
      for (int t = 0; t < bs; ++t) {
        int v = 0;
        if (b % 4 == 0) v = 0;                               // all false
        else if (b % 4 == 1) v = (t & 1) ? -7 : 42;          // all true (non-1 & negative)
        else if (b % 4 == 2) v = (t == bs - 1) ? 99 : 0;     // single last thread true
        else v = (t < bs / 2) ? (t + 1) : 0;                 // partial true
        h_preds[b * bs + t] = v;
      }
    }
    int *d_preds, *d_out, *d_loop;
    CK(cudaMalloc(&d_preds, (size_t)n * sizeof(int)));
    CK(cudaMalloc(&d_out, (size_t)n * 3 * sizeof(int)));
    CK(cudaMalloc(&d_loop, (size_t)grid * iters * bs * 3 * sizeof(int)));
    CK(cudaMemcpy(d_preds, h_preds.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    syncthreads_red_kernel<<<grid, block>>>(d_preds, d_out, d_loop, iters);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<int> h_out((size_t)n * 3), h_loop((size_t)grid * iters * bs * 3);
    CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_loop.data(), d_loop, h_loop.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < grid; ++b) {
      int exp_c = 0;
      for (int t = 0; t < bs; ++t) if (h_preds[b * bs + t] != 0) ++exp_c;
      int exp_a = (exp_c == bs) ? 1 : 0;
      int exp_o = (exp_c > 0) ? 1 : 0;
      for (int t = 0; t < bs; ++t) {
        const int idx = (b * bs + t) * 3;
        bad += (h_out[idx + 0] != exp_c);
        bad += ((h_out[idx + 1] != 0) != (exp_a != 0));
        bad += ((h_out[idx + 2] != 0) != (exp_o != 0));
        total += 3;
      }
      for (int it = 0; it < iters; ++it) {
        int ec = 0;
        if (it == 0) ec = (bs + 2) / 3;
        else if (it == 1) ec = bs;
        else if (it == 2) ec = 0;
        else ec = 1;
        int ea = (ec == bs) ? 1 : 0;
        int eo = (ec > 0) ? 1 : 0;
        for (int t = 0; t < bs; ++t) {
          const int base = (b * iters + it) * bs * 3 + t * 3;
          bad += (h_loop[base + 0] != ec);
          bad += ((h_loop[base + 1] != 0) != (ea != 0));
          bad += ((h_loop[base + 2] != 0) != (eo != 0));
          total += 3;
        }
      }
    }
    CK(cudaFree(d_preds)); CK(cudaFree(d_out)); CK(cudaFree(d_loop));
  };
  run_shape(4, dim3(128));
  run_shape(4, dim3(37));
  run_shape(2, dim3(1));
  run_shape(4, dim3(3, 5, 7));

  // Verify __syncthreads_count/_and/_or in the spill build (>32 KB dynamic smem).
  int* d_spill;
  CK(cudaMalloc(&d_spill, 64 * 3 * sizeof(int)));
  CK(cudaFuncSetAttribute(syncthreads_red_spill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
  syncthreads_red_spill_kernel<<<1, 64, 64 * 1024>>>(d_spill);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<int> h_spill(64 * 3);
  CK(cudaMemcpy(h_spill.data(), d_spill, h_spill.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (int t = 0; t < 64; ++t) {
    bad += (h_spill[t * 3 + 0] != 32);
    bad += (h_spill[t * 3 + 1] != 0);
    bad += (h_spill[t * 3 + 2] == 0);
    total += 3;
  }
  CK(cudaFree(d_spill));
  report("__syncthreads_count/_and/_or (1D/3D/partial/loop/spill)", bad, total);
}

// ------------------------------------------------------------------ dynamic shared memory opt-in (>48 KB)
__global__ void dyn_smem_optin_kernel(int* out, int n_ints) {
  extern __shared__ int s[];
  for (int i = (int)threadIdx.x; i < n_ints; i += (int)blockDim.x) s[i] = i + 1;
  __syncthreads();
  out[threadIdx.x] = s[threadIdx.x] + s[n_ints - 1 - threadIdx.x];
}

__global__ void static_plus_dyn_smem_kernel(int* out) {
  __shared__ int fixed[4096]; // 16 KB static
  extern __shared__ int dyn[];
  const int t = (int)threadIdx.x;
  fixed[t] = t + 10;
  dyn[t] = t + 20;
  __syncthreads();
  out[t] = fixed[t] + dyn[t];
}

static void test_dyn_smem_optin() {
  int bad = 0, total = 0;
  int* d;
  CK(cudaMalloc(&d, 256 * sizeof(int)));
  std::vector<int> h(256);

  // 1. Launch >48 KB without opt-in must fail with cudaErrorInvalidValue and leave output untouched.
  CK(cudaMemset(d, 0x55, 256 * sizeof(int)));
  dyn_smem_optin_kernel<<<1, 256, 64 * 1024>>>(d, 64 * 1024 / (int)sizeof(int));
  cudaError_t e = cudaGetLastError();
  bad += (e != cudaErrorInvalidValue); ++total;
  bad += (cudaDeviceSynchronize() != cudaSuccess); ++total;
  CK(cudaMemcpy(h.data(), d, 256 * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 256; ++i) { bad += (h[i] != 0x55555555); ++total; }

  // 2. Launch at default 48 KB limit without opt-in must succeed.
  const int n48 = 48 * 1024 / (int)sizeof(int);
  dyn_smem_optin_kernel<<<1, 256, 48 * 1024>>>(d, n48);
  bad += (cudaGetLastError() != cudaSuccess); ++total;
  bad += (cudaDeviceSynchronize() != cudaSuccess); ++total;
  CK(cudaMemcpy(h.data(), d, 256 * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 256; ++i) { bad += (h[i] != n48 + 1); ++total; }

  // 3. Static (16 KB) + dynamic (40 KB) > 48 KB without opt-in must fail; 32 KB dynamic must succeed.
  CK(cudaMemset(d, 0x33, 256 * sizeof(int)));
  static_plus_dyn_smem_kernel<<<1, 256, 40 * 1024>>>(d);
  bad += (cudaGetLastError() != cudaErrorInvalidValue); ++total;
  bad += (cudaDeviceSynchronize() != cudaSuccess); ++total;
  CK(cudaMemcpy(h.data(), d, 256 * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 256; ++i) { bad += (h[i] != 0x33333333); ++total; }

  static_plus_dyn_smem_kernel<<<1, 256, 32 * 1024>>>(d);
  bad += (cudaGetLastError() != cudaSuccess); ++total;
  bad += (cudaDeviceSynchronize() != cudaSuccess); ++total;
  CK(cudaMemcpy(h.data(), d, 256 * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 256; ++i) { bad += (h[i] != 2 * i + 30); ++total; }

  // 4. Opt in to 64 KB: 64 KB launch must succeed, 96 KB launch must still fail.
  CK(cudaFuncSetAttribute(dyn_smem_optin_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
  cudaFuncAttributes fa{};
  CK(cudaFuncGetAttributes(&fa, dyn_smem_optin_kernel));
  bad += (fa.maxDynamicSharedSizeBytes != 64 * 1024); ++total;

  const int n64 = 64 * 1024 / (int)sizeof(int);
  dyn_smem_optin_kernel<<<1, 256, 64 * 1024>>>(d, n64);
  bad += (cudaGetLastError() != cudaSuccess); ++total;
  bad += (cudaDeviceSynchronize() != cudaSuccess); ++total;
  CK(cudaMemcpy(h.data(), d, 256 * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 256; ++i) { bad += (h[i] != n64 + 1); ++total; }

  dyn_smem_optin_kernel<<<1, 256, 96 * 1024>>>(d, 96 * 1024 / (int)sizeof(int));
  bad += (cudaGetLastError() != cudaErrorInvalidValue); ++total;

  CK(cudaFree(d));
  report("dynamic shared memory >48 KB opt-in enforcement", bad, total);
}

int main() {
  printf("intrinsics tests\n");
  test_warp();
  test_cvt();
  test_atomics();
  test_atomic_f64();
  test_atomic_inc_dec();
  test_driver_entry_points_and_tmap();
  test_math();
  test_smem();
  test_syncthreads_red();
  test_dyn_smem_optin();
  test_int64();
  test_unaligned();
  test_prefetch();
  test_e4m3x2();
  test_ptx_pack_fp4_pdl();
  CK(cudaDeviceSynchronize());
  if (failures) { printf("%d FAILED\n", failures); return 1; }
  printf("all ok\n");
  return 0;
}
