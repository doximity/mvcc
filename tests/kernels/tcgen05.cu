// Blackwell SM100 tcgen05 (TMEM + mbarrier + block-scaled NVFP4 MMA) and SM120 warp-level block-scaled NVFP4 MMA.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

static float host_e2m1(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

static float host_ue4m3(uint8_t b) {
  b &= 0x7fu;
  uint32_t e = (b >> 3) & 0xfu, m = b & 7u;
  if (e == 0) return float(m) * (1.0f / 512.0f);
  if (b == 0x7fu) return NAN;
  return std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
}

static float host_ue8m0(uint8_t b) {
  if (b == 0xffu) return NAN;
  return std::ldexp(1.0f, int(b) - 127);
}

static uint32_t lcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

// ------------------------------------------------------------------ SM120 block-scaled NVFP4/MXF4 mma.sync
#if defined(TEST_SM120)
__global__ void sm120_mma_nvfp4_kernel(const uint8_t* A_packed, const uint8_t* B_packed,
                                       const uint8_t* sfA, const uint8_t* sfB,
                                       const float* C_in, float* D_out, int mode) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t lane = threadIdx.x & 31u;
  uint32_t gid = lane >> 2, tid = lane & 3u;
  auto load_u32 = [](const uint8_t* row, uint32_t byte_off) -> uint32_t {
    return uint32_t(row[byte_off]) | (uint32_t(row[byte_off + 1]) << 8) |
           (uint32_t(row[byte_off + 2]) << 16) | (uint32_t(row[byte_off + 3]) << 24);
  };
  uint32_t a0 = load_u32(A_packed + gid * 32u, tid * 4u);
  uint32_t a1 = load_u32(A_packed + (gid + 8u) * 32u, tid * 4u);
  uint32_t a2 = load_u32(A_packed + gid * 32u, 16u + tid * 4u);
  uint32_t a3 = load_u32(A_packed + (gid + 8u) * 32u, 16u + tid * 4u);
  uint32_t b0 = load_u32(B_packed + gid * 32u, tid * 4u);
  uint32_t b1 = load_u32(B_packed + gid * 32u, 16u + tid * 4u);
  float d0 = C_in[gid * 8u + 2u * tid];
  float d1 = C_in[gid * 8u + 2u * tid + 1u];
  float d2 = C_in[(gid + 8u) * 8u + 2u * tid];
  float d3 = C_in[(gid + 8u) * 8u + 2u * tid + 1u];
  if (mode == 0) {
    // scale_vec::4X ue4m3 with {0, 0}
    uint32_t row_a = (tid == 0u) ? gid : (gid + 8u);
    uint32_t sa = (tid < 2u) ? load_u32(sfA + row_a * 4u, 0u) : 0xdeadbeefu;
    uint32_t sb = (tid == 0u) ? load_u32(sfB + gid * 4u, 0u) : 0xcafebabeu;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
  } else if (mode == 1) {
    // scale_vec::4X ue4m3 with non-zero tidA=1 (lanes 2,3) and tidB=2 (lane 2)
    uint32_t row_a = (tid == 2u) ? gid : (gid + 8u);
    uint32_t sa = (tid >= 2u) ? load_u32(sfA + row_a * 4u, 0u) : 0x11223344u;
    uint32_t sb = (tid == 2u) ? load_u32(sfB + gid * 4u, 0u) : 0x55667788u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 1}, %11, {0, 2};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
  } else {
    // scale_vec::2X ue8m0 with {2, 0} and {2, 3} (high 2 bytes)
    uint32_t row_a = (tid == 0u) ? gid : (gid + 8u);
    uint32_t sa = (tid < 2u) ? (uint32_t(sfA[row_a * 2u]) << 16) | (uint32_t(sfA[row_a * 2u + 1u]) << 24) : 0u;
    uint32_t sb = (tid == 3u) ? (uint32_t(sfB[gid * 2u]) << 16) | (uint32_t(sfB[gid * 2u + 1u]) << 24) : 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {2, 0}, %11, {2, 3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
  }
  D_out[gid * 8u + 2u * tid] = d0;
  D_out[gid * 8u + 2u * tid + 1u] = d1;
  D_out[(gid + 8u) * 8u + 2u * tid] = d2;
  D_out[(gid + 8u) * 8u + 2u * tid + 1u] = d3;
#else
  (void)A_packed; (void)B_packed; (void)sfA; (void)sfB; (void)C_in; (void)D_out; (void)mode;
#endif
}
#endif

// ------------------------------------------------------------------ SM100 tcgen05 NVFP4 GEMM
#if !defined(TEST_SM120)
static __device__ __forceinline__ uint32_t tc_cvta_smem(const void* p) {
  uint32_t addr = 0;
  asm volatile("cvta.to.shared.u32 %0, %1;\n" : "=r"(addr) : "l"(p));
  return addr;
}

static __device__ __forceinline__ uint64_t tc_smem_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo,
                                                        uint32_t swizzle = 0u, uint32_t base_off = 0u) {
  uint64_t d = 0;
  d |= uint64_t((smem_addr >> 4) & 0x3FFFu);
  d |= uint64_t((lbo >> 4) & 0x3FFFu) << 16;
  d |= uint64_t((sbo >> 4) & 0x3FFFu) << 32;
  d |= uint64_t{1} << 46;
  d |= uint64_t(base_off & 0x7u) << 49;
  d |= uint64_t(swizzle & 0x7u) << 61;
  return d;
}

static __device__ __forceinline__ uint32_t tc_nvfp4_idesc(uint32_t m_dim, uint32_t n_dim) {
  uint32_t idesc = 0u;
  idesc |= (1u << 7);
  idesc |= (1u << 10);
  idesc |= ((n_dim >> 3) & 0x3Fu) << 17;
  idesc |= ((m_dim >> 4) & 0x1Fu) << 24;
  return idesc;
}

// 128 x 16 x 128 NVFP4 GEMM (2 K-steps of K=64) exercising alloc, cp.32x128b.warpx4, mma (acc=0 then acc=1),
// commit + mbarrier.try_wait.parity, fence::after_thread_sync, ld.32x32b.x4, st.32x32b.x4, wait::ld, dealloc.
__global__ void tcgen05_nvfp4_gemm_kernel(const uint8_t* A_gmem, const uint8_t* B_gmem,
                                          const uint8_t* sfA_gmem, const uint8_t* sfB_gmem,
                                          float* D_out, float* roundtrip_out, int use_swizzle_128b) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Align all SMEM buffers to 1024 B so 128B swizzle base_offset == 0.
  __shared__ alignas(1024) uint8_t sm_A[128 * 128];  // max 128 rows x 128B (for 128B swizzle)
  __shared__ alignas(1024) uint8_t sm_B[16 * 128];   // max 16 cols x 128B
  __shared__ alignas(128) uint8_t sm_sfA[32 * 16];   // 32x128b SF tile for M=128 (4 groups x 4 bytes)
  __shared__ alignas(128) uint8_t sm_sfB[32 * 16];   // 32x128b SF tile for N=16
  __shared__ alignas(8) uint64_t mbar;
  __shared__ uint32_t tmem_base;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t tmem_slot_addr = tc_cvta_smem(&tmem_base);
  const uint32_t mbar_addr = tc_cvta_smem(&mbar);

  if (warp == 0u) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 :: "r"(tmem_slot_addr), "r"(64u) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  if (tid == 0u) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(1u) : "memory");
  }
  __syncthreads();

  const uint32_t d_tmem = tmem_base;
  const uint32_t sfa_tmem = tmem_base + 32u;
  const uint32_t sfb_tmem = tmem_base + 48u;
  const uint32_t a_smem_addr = tc_cvta_smem(sm_A);
  const uint32_t b_smem_addr = tc_cvta_smem(sm_B);
  const uint32_t sfa_smem_addr = tc_cvta_smem(sm_sfA);
  const uint32_t sfb_smem_addr = tc_cvta_smem(sm_sfB);

  const uint32_t k_steps = use_swizzle_128b ? 1u : 2u;
  const uint32_t N = use_swizzle_128b ? 8u : 16u;
  uint32_t parity = 0u;

  for (uint32_t ks = 0u; ks < k_steps; ++ks) {
    // Stage A[128 x 32B] and B[N x 32B] into SMEM
    for (uint32_t idx = tid; idx < 128u * 32u; idx += blockDim.x) {
      uint32_t r = idx >> 5, b = idx & 31u;
      uint8_t v = A_gmem[r * (k_steps * 32u) + ks * 32u + b];
      if (use_swizzle_128b) {
        // 128B swizzle atom: row_stride = 128B, Swizzle<3,4,3>
        uint32_t addr = a_smem_addr + (r >> 3) * 1024u + (r & 7u) * 128u + b;
        uint32_t sw = addr ^ (((addr >> 7) & 7u) << 4);
        sm_A[sw - a_smem_addr] = v;
      } else {
        // Unswizzled 8x16B core matrices: sbo = 128, lbo = 2048
        uint32_t off = (b >> 4) * 2048u + r * 16u + (b & 15u);
        sm_A[off] = v;
      }
    }
    for (uint32_t idx = tid; idx < N * 32u; idx += blockDim.x) {
      uint32_t n = idx >> 5, b = idx & 31u;
      uint8_t v = B_gmem[n * (k_steps * 32u) + ks * 32u + b];
      if (use_swizzle_128b) {
        uint32_t addr = b_smem_addr + (n >> 3) * 1024u + (n & 7u) * 128u + b;
        uint32_t sw = addr ^ (((addr >> 7) & 7u) << 4);
        sm_B[sw - b_smem_addr] = v;
      } else {
        uint32_t off = (b >> 4) * (N * 16u) + n * 16u + (b & 15u);
        sm_B[off] = v;
      }
    }
    // Stage SFA (128x4 -> 32x16B tile) and SFB (Nx4 -> 32x16B tile)
    for (uint32_t r = tid; r < 32u; r += blockDim.x) {
      for (uint32_t g = 0u; g < 4u; ++g) {
        uint32_t row = g * 32u + r;
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
          sm_sfA[r * 16u + g * 4u + sb] = sfA_gmem[row * (k_steps * 4u) + ks * 4u + sb];
          sm_sfB[r * 16u + g * 4u + sb] = (row < N) ? sfB_gmem[row * (k_steps * 4u) + ks * 4u + sb] : 0u;
        }
      }
    }
    __syncthreads();

    if (tid == 0u) {
      uint64_t desc_sfa = tc_smem_desc(sfa_smem_addr, 16u, 128u, 0u);
      uint64_t desc_sfb = tc_smem_desc(sfb_smem_addr, 16u, 128u, 0u);
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(sfa_tmem), "l"(desc_sfa) : "memory");
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(sfb_tmem), "l"(desc_sfb) : "memory");

      uint64_t desc_a = use_swizzle_128b
                            ? tc_smem_desc(a_smem_addr, 16u, 1024u, 2u, 0u)
                            : tc_smem_desc(a_smem_addr, 2048u, 128u, 0u, 0u);
      uint64_t desc_b = use_swizzle_128b
                            ? tc_smem_desc(b_smem_addr, 16u, 1024u, 2u, 0u)
                            : tc_smem_desc(b_smem_addr, N * 16u, 128u, 0u, 0u);
      uint32_t idesc = tc_nvfp4_idesc(128u, N);
      uint32_t acc_flag = ks;  // 0 on first K-step, 1 on second
      asm volatile(
          "{\n"
          "  .reg .pred p;\n"
          "  setp.ne.b32 p, %4, 0;\n"
          "  tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p;\n"
          "}\n"
          :: "r"(d_tmem), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(acc_flag), "r"(sfa_tmem), "r"(sfb_tmem)
          : "memory");
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                   :: "r"(mbar_addr) : "memory");
    }
    // Wait for MMA commit via mbarrier parity
    uint32_t done = 0u;
    while (!done) {
      asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], %2;\n"
                   : "=r"(done) : "r"(mbar_addr), "r"(parity) : "memory");
    }
    parity ^= 1u;
    __syncthreads();
  }

  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

  // All 4 warps drain 128 rows of D from TMEM via tcgen05.ld.sync.aligned.32x32b.x4.b32
  uint32_t row = warp * 32u + lane;
  for (uint32_t c = 0u; c < N; c += 4u) {
    uint32_t taddr = ((warp * 32u) << 16) | (d_tmem + c);
    float r0, r1, r2, r3;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3) : "r"(taddr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    D_out[row * N + c + 0u] = r0;
    D_out[row * N + c + 1u] = r1;
    D_out[row * N + c + 2u] = r2;
    D_out[row * N + c + 3u] = r3;
  }

  // Also test tcgen05.st.sync.aligned.32x32b.x4.b32 + reload round-trip on cols [0..3]
  if (roundtrip_out) {
    uint32_t taddr = ((warp * 32u) << 16) | d_tmem;
    float s0 = float(row) + 0.25f, s1 = float(row) + 0.5f, s2 = float(row) + 0.75f, s3 = float(row) + 1.0f;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(taddr), "f"(s0), "f"(s1), "f"(s2), "f"(s3) : "memory");
    float l0, l1, l2, l3;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(l0), "=f"(l1), "=f"(l2), "=f"(l3) : "r"(taddr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    roundtrip_out[row * 4u + 0u] = l0;
    roundtrip_out[row * 4u + 1u] = l1;
    roundtrip_out[row * 4u + 2u] = l2;
    roundtrip_out[row * 4u + 3u] = l3;
  }

  __syncthreads();
  if (warp == 0u) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                 :: "r"(tmem_base), "r"(64u) : "memory");
  }
#else
  (void)A_gmem; (void)B_gmem; (void)sfA_gmem; (void)sfB_gmem; (void)D_out; (void)roundtrip_out; (void)use_swizzle_128b;
#endif
}
#endif

static int check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
  return 0;
}

#if defined(TEST_SM120)
static int run_sm120_tests() {
  int fails = 0;
  uint32_t rng = 0x12345678u;
  std::vector<uint8_t> hA(16 * 32), hB(8 * 32), hSfA(16 * 4), hSfB(8 * 4);
  std::vector<float> hC(16 * 8), hD(16 * 8);
  for (auto& x : hA) x = uint8_t(lcg(rng) >> 24);
  for (auto& x : hB) x = uint8_t(lcg(rng) >> 24);
  for (int i = 0; i < 16 * 8; ++i) hC[i] = float(int(lcg(rng) % 21) - 10) * 0.25f;

  uint8_t *dA, *dB, *dSfA, *dSfB;
  float *dC, *dD;
  check_cuda(cudaMalloc(&dA, hA.size()), "malloc A");
  check_cuda(cudaMalloc(&dB, hB.size()), "malloc B");
  check_cuda(cudaMalloc(&dSfA, hSfA.size()), "malloc sfA");
  check_cuda(cudaMalloc(&dSfB, hSfB.size()), "malloc sfB");
  check_cuda(cudaMalloc(&dC, hC.size() * 4), "malloc C");
  check_cuda(cudaMalloc(&dD, hD.size() * 4), "malloc D");
  check_cuda(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice), "cpy A");
  check_cuda(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice), "cpy B");
  check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice), "cpy C");

  for (int mode = 0; mode < 3; ++mode) {
    const bool is2x = (mode == 2);
    for (size_t i = 0; i < hSfA.size(); ++i)
      hSfA[i] = is2x ? uint8_t(125u + (lcg(rng) % 5u)) : uint8_t(0x28u + (lcg(rng) % 0x20u));
    for (size_t i = 0; i < hSfB.size(); ++i)
      hSfB[i] = is2x ? uint8_t(125u + (lcg(rng) % 5u)) : uint8_t(0x28u + (lcg(rng) % 0x20u));
    check_cuda(cudaMemcpy(dSfA, hSfA.data(), hSfA.size(), cudaMemcpyHostToDevice), "cpy sfA");
    check_cuda(cudaMemcpy(dSfB, hSfB.data(), hSfB.size(), cudaMemcpyHostToDevice), "cpy sfB");

    sm120_mma_nvfp4_kernel<<<1, 32>>>(dA, dB, dSfA, dSfB, dC, dD, mode);
    check_cuda(cudaDeviceSynchronize(), "sync sm120");
    check_cuda(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost), "cpy D");

    int bad = 0;
    for (int m = 0; m < 16; ++m) {
      for (int n = 0; n < 8; ++n) {
        float ref = hC[m * 8 + n];
        int n_blk = is2x ? 2 : 4;
        int blk_k = 64 / n_blk;
        for (int b = 0; b < n_blk; ++b) {
          float dot = 0.0f;
          for (int k = b * blk_k; k < (b + 1) * blk_k; ++k) {
            uint8_t ab = hA[m * 32 + (k >> 1)], bb = hB[n * 32 + (k >> 1)];
            float av = host_e2m1((k & 1) ? (ab >> 4) : (ab & 0xfu));
            float bv = host_e2m1((k & 1) ? (bb >> 4) : (bb & 0xfu));
            dot += av * bv;
          }
          float sa = is2x ? host_ue8m0(hSfA[m * 2 + b]) : host_ue4m3(hSfA[m * 4 + b]);
          float sb = is2x ? host_ue8m0(hSfB[n * 2 + b]) : host_ue4m3(hSfB[n * 4 + b]);
          ref += dot * (sa * sb);
        }
        float got = hD[m * 8 + n];
        float tol = std::fabs(ref) * 1e-5f + 1e-5f;
        if (!(std::fabs(got - ref) <= tol)) {
          if (bad < 4) std::fprintf(stderr, "sm120 mode %d [%d,%d]: got=%g ref=%g\n", mode, m, n, got, ref);
          bad++;
        }
      }
    }
    std::printf("  sm120 mma mode %d: %s (128 elems)\n", mode, bad ? "FAIL" : "ok");
    if (bad) fails++;
  }
  cudaFree(dA); cudaFree(dB); cudaFree(dSfA); cudaFree(dSfB); cudaFree(dC); cudaFree(dD);
  return fails;
}
#else
static int run_sm100_tests() {
  int fails = 0;
  uint32_t rng = 0x87654321u;
  for (int swz = 0; swz < 2; ++swz) {
    const int M = 128;
    const int N = swz ? 8 : 16;
    const int k_steps = swz ? 1 : 2;
    const int K = k_steps * 64;
    std::vector<uint8_t> hA(M * (K / 2)), hB(N * (K / 2)), hSfA(M * (K / 16)), hSfB(N * (K / 16));
    std::vector<float> hD(M * N), hRT(M * 4);
    for (auto& x : hA) x = uint8_t(lcg(rng) >> 24);
    for (auto& x : hB) x = uint8_t(lcg(rng) >> 24);
    for (auto& x : hSfA) x = uint8_t(0x28u + (lcg(rng) % 0x20u));
    for (auto& x : hSfB) x = uint8_t(0x28u + (lcg(rng) % 0x20u));

    uint8_t *dA, *dB, *dSfA, *dSfB;
    float *dD, *dRT;
    check_cuda(cudaMalloc(&dA, hA.size()), "malloc A");
    check_cuda(cudaMalloc(&dB, hB.size()), "malloc B");
    check_cuda(cudaMalloc(&dSfA, hSfA.size()), "malloc sfA");
    check_cuda(cudaMalloc(&dSfB, hSfB.size()), "malloc sfB");
    check_cuda(cudaMalloc(&dD, hD.size() * 4), "malloc D");
    check_cuda(cudaMalloc(&dRT, hRT.size() * 4), "malloc RT");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice), "cpy A");
    check_cuda(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice), "cpy B");
    check_cuda(cudaMemcpy(dSfA, hSfA.data(), hSfA.size(), cudaMemcpyHostToDevice), "cpy sfA");
    check_cuda(cudaMemcpy(dSfB, hSfB.data(), hSfB.size(), cudaMemcpyHostToDevice), "cpy sfB");

    tcgen05_nvfp4_gemm_kernel<<<1, 128>>>(dA, dB, dSfA, dSfB, dD, dRT, swz);
    check_cuda(cudaDeviceSynchronize(), "sync tcgen05");
    check_cuda(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost), "cpy D");
    check_cuda(cudaMemcpy(hRT.data(), dRT, hRT.size() * 4, cudaMemcpyDeviceToHost), "cpy RT");

    int bad = 0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float ref = 0.0f;
        for (int b = 0; b < K / 16; ++b) {
          float dot = 0.0f;
          for (int k = b * 16; k < (b + 1) * 16; ++k) {
            uint8_t ab = hA[m * (K / 2) + (k >> 1)], bb = hB[n * (K / 2) + (k >> 1)];
            float av = host_e2m1((k & 1) ? (ab >> 4) : (ab & 0xfu));
            float bv = host_e2m1((k & 1) ? (bb >> 4) : (bb & 0xfu));
            dot += av * bv;
          }
          ref += dot * (host_ue4m3(hSfA[m * (K / 16) + b]) * host_ue4m3(hSfB[n * (K / 16) + b]));
        }
        float got = hD[m * N + n];
        float tol = std::fabs(ref) * 1e-5f + 1e-5f;
        if (!(std::fabs(got - ref) <= tol)) {
          if (bad < 4) std::fprintf(stderr, "tcgen05 swz=%d [%d,%d]: got=%g ref=%g\n", swz, m, n, got, ref);
          bad++;
        }
      }
      for (int c = 0; c < 4; ++c) {
        float exp = float(m) + 0.25f * float(c + 1);
        if (hRT[m * 4 + c] != exp) {
          if (bad < 4) std::fprintf(stderr, "tcgen05 st/ld [%d,%d]: got=%g exp=%g\n", m, c, hRT[m * 4 + c], exp);
          bad++;
        }
      }
    }
    std::printf("  tcgen05 %s (%dx%dx%d): %s (%d elems + 512 st/ld)\n",
                swz ? "128B-swizzled" : "unswizzled", M, N, K, bad ? "FAIL" : "ok", M * N);
    if (bad) fails++;
    cudaFree(dA); cudaFree(dB); cudaFree(dSfA); cudaFree(dSfB); cudaFree(dD); cudaFree(dRT);
  }
  return fails;
}
#endif

int main() {
  int fails = 0;
#if defined(TEST_SM120)
  fails += run_sm120_tests();
#else
  fails += run_sm100_tests();
#endif
  if (fails) { std::printf("FAIL (%d)\n", fails); return 1; }
  std::printf("PASS\n");
  return 0;
}
