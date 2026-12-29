// GPU test for:
// 1. Single-arg __launch_bounds__(N) preserving 2D/3D threadIdx.{y,z} and blockDim.{y,z}
// 2. Inline PTX atom.acq_rel.gpu.global.inc.u32 / dec.u32
// 3. cudaDeviceGetP2PAttribute across logical devices
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed: %s at %s:%d\n", #c, __FILE__, __LINE__); std::exit(1); } } while (0)

__global__ void __launch_bounds__(128) kernel_2d_lb(int* out, unsigned int* cnt) {
  int idx = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  out[idx] = threadIdx.x + threadIdx.y * 100 + threadIdx.z * 10000 + blockDim.y * 1000000;
  if (idx < 8) {
    unsigned int old = 0;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], 3;" : "=r"(old) : "l"(cnt) : "memory");
    out[128 + idx] = (int)old;
  }
  // Exercise ptrtoint -> alignment mask -> inttoptr on __shared__ memory (must stay in threadgroup space).
  __shared__ unsigned char sm[64];
  if (idx < 64) sm[idx] = (unsigned char)(0xA0u + (unsigned)idx);
  __syncthreads();
  if (idx < 8) {
    uintptr_t a = reinterpret_cast<uintptr_t>(sm + idx + 1);
    const unsigned int* wp = reinterpret_cast<const unsigned int*>(a & ~static_cast<uintptr_t>(3));
    unsigned int v = __funnelshift_r(wp[0], wp[1], static_cast<unsigned int>(a & 3u) * 8u);
    out[136 + idx] = (int)v;
  }
}

int main() {
  int* d_out = nullptr;
  unsigned int* d_cnt = nullptr;
  CHECK(cudaMalloc(&d_out, 256 * sizeof(int)) == cudaSuccess);
  CHECK(cudaMalloc(&d_cnt, sizeof(unsigned int)) == cudaSuccess);
  CHECK(cudaMemset(d_out, 0, 256 * sizeof(int)) == cudaSuccess);
  CHECK(cudaMemset(d_cnt, 0, sizeof(unsigned int)) == cudaSuccess);

  dim3 blk(16, 4, 2); // 128 threads total, 3D block!
  kernel_2d_lb<<<1, blk>>>(d_out, d_cnt);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  int h_out[256];
  unsigned int h_cnt = 99;
  CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost) == cudaSuccess);

  for (int z = 0; z < 2; ++z) {
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 16; ++x) {
        int idx = (z * 4 + y) * 16 + x;
        int want = x + y * 100 + z * 10000 + 4 * 1000000;
        CHECK(h_out[idx] == want);
      }
    }
  }
  // 8 increments mod 4 (limit 3) wrap back to 0!
  CHECK(h_cnt == 0u);
  int hist[4] = {0, 0, 0, 0};
  for (int i = 0; i < 8; ++i) {
    int v = h_out[128 + i];
    CHECK(v >= 0 && v <= 3);
    hist[v]++;
  }
  for (int v = 0; v < 4; ++v) CHECK(hist[v] == 2);

  // Verify unaligned shared-memory word loads via (uintptr_t & ~3) stayed in threadgroup space.
  for (int i = 0; i < 8; ++i) {
    unsigned int b0 = 0xA0u + (unsigned)(i + 1);
    unsigned int want = b0 | ((b0 + 1u) << 8) | ((b0 + 2u) << 16) | ((b0 + 3u) << 24);
    CHECK((unsigned int)h_out[136 + i] == want);
  }

  // cudaDeviceGetP2PAttribute: verify invalid-self returns error, and multi-device works when MVCC_DEVICES >= 2.
  int val = -1;
  CHECK(cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrAccessSupported, 0, 0) != cudaSuccess);
  int ndev = 0;
  CHECK(cudaGetDeviceCount(&ndev) == cudaSuccess);
  if (ndev >= 2) {
    CHECK(cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrAccessSupported, 0, 1) == cudaSuccess && val == 1);
    CHECK(cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrNativeAtomicSupported, 0, 1) == cudaSuccess && val == 1);
    CHECK(cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrPerformanceRank, 0, 1) == cudaSuccess && val == 1);
  }

  CHECK(cudaFree(d_out) == cudaSuccess);
  CHECK(cudaFree(d_cnt) == cudaSuccess);
  std::printf("launch_bounds_p2p: PASS\n");
  return 0;
}
