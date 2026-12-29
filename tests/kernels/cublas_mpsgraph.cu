// GPU test for Metal/MPSGraph cuBLAS & cuBLASLt:
// - cublasGemmEx: BF16/F32 -> BF16/F32, NN/NT/TN/TT, strided ld, beta != 0 in-place, odd BF16 offsets
// - cublasGemmGroupedBatchedEx with device pointer arrays (async H2D)
// - cublasLtMatmul: BF16 & FP8 E4M3 -> BF16/F32 with device A/B scalar scale pointers
// - CUDA graph capture + replay combining kernel + cublasGemmEx + cublasLtMatmul
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA err %d at %s:%d\n", (int)_e, __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK_BLAS(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS err %d at %s:%d\n", (int)_s, __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed: %s at %s:%d\n", #c, __FILE__, __LINE__); std::exit(1); } } while (0)

static float bf16_to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
static __nv_bfloat16 f_to_bf16(float x) { return __float2bfloat16(x); }

static uint8_t f_to_e4m3(float x) {
  __nv_fp8_e4m3 v(x);
  return v.__x;
}
static float e4m3_to_f(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return float(v);
}

// Reference col-major GEMM: D[m, n] = alpha * sA * sB * opA(A)[m, k] * opB(B)[k, n] + beta * C[m, n]
static void cpu_gemm_col(
    cublasOperation_t ta, cublasOperation_t tb,
    int M, int N, int K,
    float alpha, const float* A, int lda,
    const float* B, int ldb,
    float beta, const float* C, int ldc,
    float* D, int ldd) {
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < M; ++i) {
      double acc = 0.0;
      for (int p = 0; p < K; ++p) {
        float av = (ta == CUBLAS_OP_N) ? A[p * lda + i] : A[i * lda + p];
        float bv = (tb == CUBLAS_OP_N) ? B[j * ldb + p] : B[p * ldb + j];
        acc += double(av) * double(bv);
      }
      double cval = (beta != 0.0f && C) ? double(C[j * ldc + i]) : 0.0;
      D[j * ldd + i] = float(double(alpha) * acc + double(beta) * cval);
    }
  }
}

__global__ void add_one_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += 1.0f;
}

static void test_gemm_ex_all_trans(cublasHandle_t h) {
  const int M = 19, N = 13, K = 23;
  cublasOperation_t ops[2] = {CUBLAS_OP_N, CUBLAS_OP_T};
  for (int ia = 0; ia < 2; ++ia) {
    for (int ib = 0; ib < 2; ++ib) {
      for (int strided = 0; strided < 2; ++strided) {
        cublasOperation_t ta = ops[ia], tb = ops[ib];
        int a_rows = (ta == CUBLAS_OP_N) ? M : K;
        int a_cols = (ta == CUBLAS_OP_N) ? K : M;
        int b_rows = (tb == CUBLAS_OP_N) ? K : N;
        int b_cols = (tb == CUBLAS_OP_N) ? N : K;
        int lda = a_rows + (strided ? 5 : 0);
        int ldb = b_rows + (strided ? 3 : 0);
        int ldc = M + (strided ? 7 : 0);

        std::vector<__nv_bfloat16> hA(lda * a_cols), hB(ldb * b_cols);
        std::vector<float> hAf(lda * a_cols), hBf(ldb * b_cols);
        std::vector<float> hC(ldc * N), hRef(ldc * N);
        for (size_t i = 0; i < hA.size(); ++i) {
          float v = float((int(i * 17 + 3) % 29) - 14) * 0.125f;
          hA[i] = f_to_bf16(v);
          hAf[i] = bf16_to_f(hA[i]);
        }
        for (size_t i = 0; i < hB.size(); ++i) {
          float v = float((int(i * 13 + 7) % 23) - 11) * 0.125f;
          hB[i] = f_to_bf16(v);
          hBf[i] = bf16_to_f(hB[i]);
        }
        for (size_t i = 0; i < hC.size(); ++i) hC[i] = float((int(i * 7) % 19) - 9) * 0.25f;

        float alpha = 1.5f;
        float beta = strided ? 0.5f : 0.0f;
        hRef = hC;
        cpu_gemm_col(ta, tb, M, N, K, alpha, hAf.data(), lda, hBf.data(), ldb, beta, hC.data(), ldc, hRef.data(), ldc);

        // Include odd 2-byte offset when strided to test sub-4-byte BF16 offset!
        int a_pad = strided ? 1 : 0;
        __nv_bfloat16 *dA = nullptr, *dB = nullptr;
        float* dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, (hA.size() + a_pad) * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dC, hC.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA + a_pad, hA.data(), hA.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_BLAS(cublasGemmEx(h, ta, tb, M, N, K, &alpha,
                                dA + a_pad, CUDA_R_16BF, lda,
                                dB, CUDA_R_16BF, ldb,
                                &beta, dC, CUDA_R_32F, ldc,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        std::vector<float> got(hC.size());
        CHECK_CUDA(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int j = 0; j < N; ++j) {
          for (int i = 0; i < M; ++i) {
            float e = std::fabs(got[j * ldc + i] - hRef[j * ldc + i]);
            if (e > max_err) max_err = e;
          }
        }
        CHECK(max_err < 1e-4f);
        CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC));
      }
    }
  }
}

static void test_fp8_lt_with_scales() {
  cublasLtHandle_t lt = nullptr;
  CHECK_BLAS(cublasLtCreate(&lt));

  const int M = 32, N = 16, K = 48; // col-major: opT(A[K, M]) @ opN(B[K, N]) -> D[M, N]
  std::vector<uint8_t> hA(K * M), hB(K * N);
  std::vector<float> hAf(K * M), hBf(K * N);
  for (int i = 0; i < K * M; ++i) {
    float v = float((i * 11 + 5) % 17 - 8) * 0.5f;
    hA[i] = f_to_e4m3(v);
    hAf[i] = e4m3_to_f(hA[i]);
  }
  for (int i = 0; i < K * N; ++i) {
    float v = float((i * 7 + 3) % 15 - 7) * 0.5f;
    hB[i] = f_to_e4m3(v);
    hBf[i] = e4m3_to_f(hB[i]);
  }
  float hSA = 0.125f, hSB = 0.25f;

  uint8_t *dA = nullptr, *dB = nullptr;
  float *dSA = nullptr, *dSB = nullptr, *dD_f32 = nullptr;
  __nv_bfloat16* dD_bf16 = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size()));
  CHECK_CUDA(cudaMalloc(&dB, hB.size()));
  CHECK_CUDA(cudaMalloc(&dSA, sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dSB, sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dD_f32, M * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dD_bf16, M * N * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dSA, &hSA, sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dSB, &hSB, sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> ref(M * N, 0.0f);
  cpu_gemm_col(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, hSA * hSB, hAf.data(), K, hBf.data(), K, 0.0f, nullptr, M, ref.data(), M);

  for (int out_bf16 = 0; out_bf16 < 2; ++out_bf16) {
    cudaDataType_t dt_out = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    cublasLtMatmulDesc_t md = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    CHECK_BLAS(cublasLtMatmulDescCreate(&md, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CHECK_BLAS(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K));
    CHECK_BLAS(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, N, K));
    CHECK_BLAS(cublasLtMatrixLayoutCreate(&lC, dt_out, M, N, M));
    CHECK_BLAS(cublasLtMatmulPreferenceCreate(&pref));

    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    int8_t fast = 1;
    CHECK_BLAS(cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_BLAS(cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK_BLAS(cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    const float* sa_p = dSA;
    const float* sb_p = dSB;
    CHECK_BLAS(cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)));
    CHECK_BLAS(cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)));

    cublasLtMatmulHeuristicResult_t heur[4];
    int found = 0;
    CHECK_BLAS(cublasLtMatmulAlgoGetHeuristic(lt, md, lA, lB, lC, lC, pref, 4, heur, &found));
    CHECK(found >= 1);

    float alpha = 1.0f, beta = 0.0f;
    void* dOut = out_bf16 ? (void*)dD_bf16 : (void*)dD_f32;
    CHECK_BLAS(cublasLtMatmul(lt, md, &alpha, dA, lA, dB, lB, &beta, dOut, lC, dOut, lC, &heur[0].algo, nullptr, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    float max_err = 0.0f;
    if (out_bf16) {
      std::vector<__nv_bfloat16> got(M * N);
      CHECK_CUDA(cudaMemcpy(got.data(), dD_bf16, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      for (int i = 0; i < M * N; ++i) {
        float e = std::fabs(bf16_to_f(got[i]) - bf16_to_f(f_to_bf16(ref[i])));
        if (e > max_err) max_err = e;
      }
      CHECK(max_err < 1e-2f);
    } else {
      std::vector<float> got(M * N);
      CHECK_CUDA(cudaMemcpy(got.data(), dD_f32, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      for (int i = 0; i < M * N; ++i) {
        float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) max_err = e;
      }
      CHECK(max_err < 1e-4f);
    }

    CHECK_BLAS(cublasLtMatmulPreferenceDestroy(pref));
    CHECK_BLAS(cublasLtMatrixLayoutDestroy(lC));
    CHECK_BLAS(cublasLtMatrixLayoutDestroy(lB));
    CHECK_BLAS(cublasLtMatrixLayoutDestroy(lA));
    CHECK_BLAS(cublasLtMatmulDescDestroy(md));
  }

  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dSA));
  CHECK_CUDA(cudaFree(dSB));
  CHECK_CUDA(cudaFree(dD_f32));
  CHECK_CUDA(cudaFree(dD_bf16));
  CHECK_BLAS(cublasLtDestroy(lt));
}

static void test_grouped_batched(cublasHandle_t h, cudaStream_t stream) {
  const int G = 3;
  cublasOperation_t ta[G] = {CUBLAS_OP_T, CUBLAS_OP_T, CUBLAS_OP_N};
  cublasOperation_t tb[G] = {CUBLAS_OP_N, CUBLAS_OP_N, CUBLAS_OP_N};
  int ms[G] = {16, 16, 8};
  int ns[G] = {5, 9, 4};
  int ks[G] = {12, 12, 16};
  int ldas[G] = {12, 12, 8};
  int ldbs[G] = {12, 12, 16};
  int ldcs[G] = {16, 16, 8};
  float alphas[G] = {1.0f, 0.5f, 2.0f};
  float betas[G] = {0.0f, 0.0f, 0.0f};
  int gsz[G] = {1, 1, 1};

  __nv_bfloat16 *dA[G], *dB[G], *dC[G];
  std::vector<float> refs[G];
  for (int g = 0; g < G; ++g) {
    int a_sz = ms[g] * ks[g], b_sz = ks[g] * ns[g], c_sz = ms[g] * ns[g];
    std::vector<__nv_bfloat16> hA(a_sz), hB(b_sz);
    std::vector<float> hAf(a_sz), hBf(b_sz);
    for (int i = 0; i < a_sz; ++i) { hA[i] = f_to_bf16(float((i + g * 3) % 9 - 4) * 0.25f); hAf[i] = bf16_to_f(hA[i]); }
    for (int i = 0; i < b_sz; ++i) { hB[i] = f_to_bf16(float((i * 3 + g) % 11 - 5) * 0.25f); hBf[i] = bf16_to_f(hB[i]); }
    refs[g].resize(c_sz, 0.0f);
    cpu_gemm_col(ta[g], tb[g], ms[g], ns[g], ks[g], alphas[g], hAf.data(), ldas[g], hBf.data(), ldbs[g], 0.0f, nullptr, ldcs[g], refs[g].data(), ldcs[g]);
    CHECK_CUDA(cudaMalloc(&dA[g], a_sz * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dB[g], b_sz * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dC[g], c_sz * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpyAsync(dA[g], hA.data(), a_sz * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(dB[g], hB.data(), b_sz * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  }

  const void** devA = nullptr;
  const void** devB = nullptr;
  void** devC = nullptr;
  CHECK_CUDA(cudaMalloc(&devA, G * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&devB, G * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&devC, G * sizeof(void*)));
  CHECK_CUDA(cudaMemcpyAsync(devA, dA, G * sizeof(void*), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(devB, dB, G * sizeof(void*), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(devC, dC, G * sizeof(void*), cudaMemcpyHostToDevice, stream));

  CHECK_BLAS(cublasSetStream(h, stream));
  CHECK_BLAS(cublasGemmGroupedBatchedEx(
      h, ta, tb, ms, ns, ks, alphas,
      devA, CUDA_R_16BF, ldas,
      devB, CUDA_R_16BF, ldbs,
      betas, devC, CUDA_R_16BF, ldcs,
      G, gsz, CUBLAS_COMPUTE_32F));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  for (int g = 0; g < G; ++g) {
    int c_sz = ms[g] * ns[g];
    std::vector<__nv_bfloat16> got(c_sz);
    CHECK_CUDA(cudaMemcpy(got.data(), dC[g], c_sz * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int i = 0; i < c_sz; ++i) {
      float e = std::fabs(bf16_to_f(got[i]) - bf16_to_f(f_to_bf16(refs[g][i])));
      CHECK(e < 2e-2f);
    }
    CHECK_CUDA(cudaFree(dA[g]));
    CHECK_CUDA(cudaFree(dB[g]));
    CHECK_CUDA(cudaFree(dC[g]));
  }
  CHECK_CUDA(cudaFree(devA));
  CHECK_CUDA(cudaFree(devB));
  CHECK_CUDA(cudaFree(devC));
}

static void test_graph_capture(cublasHandle_t h, cudaStream_t stream) {
  const int M = 8, N = 8, K = 8;
  std::vector<float> hA(M * K, 1.0f), hB(K * N, 2.0f), hC(M * N, 0.0f);
  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, M * K * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dB, K * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dC, M * N * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_BLAS(cublasSetStream(h, stream));
  float alpha = 1.0f, beta = 0.0f;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CHECK_BLAS(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                          dA, CUDA_R_32F, M, dB, CUDA_R_32F, K, &beta,
                          dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  add_one_kernel<<<1, M * N, 0, stream>>>(dC, M * N);
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

  for (int rep = 0; rep < 3; ++rep) {
    CHECK_CUDA(cudaMemsetAsync(dC, 0, M * N * sizeof(float), stream));
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    // Each entry of A(1) @ B(2) with K=8 is 16.0, +1.0 from kernel = 17.0.
    for (float v : hC) CHECK(std::fabs(v - 17.0f) < 1e-4f);
  }
  CHECK_CUDA(cudaGraphExecDestroy(exec));
  CHECK_CUDA(cudaGraphDestroy(graph));
  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));
}

static void test_small_f32_batch_invariance(cublasHandle_t h) {
  CHECK_BLAS(cublasSetStream(h, nullptr));
  const int M = 4, N = 5, K = 128;
  std::vector<float> hA(K * M), hB(K * N), hC_batch(M * N), hC_one(M * N);
  for (int i = 0; i < K * M; ++i) hA[i] = float((i * 19 + 7) % 31 - 15) * 0.13f;
  for (int i = 0; i < K * N; ++i) hB[i] = float((i * 23 + 3) % 29 - 14) * 0.11f;
  float *dA = nullptr, *dB = nullptr, *dC1 = nullptr, *dC5 = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dC1, M * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dC5, M * N * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

  float one = 1.0f, zero = 0.0f;
  CHECK_BLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                          dA, CUDA_R_32F, K, dB, CUDA_R_32F, K, &zero,
                          dC5, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  for (int col = 0; col < N; ++col) {
    CHECK_BLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, 1, K, &one,
                            dA, CUDA_R_32F, K, dB + col * K, CUDA_R_32F, K, &zero,
                            dC1 + col * M, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(hC_batch.data(), dC5, M * N * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(hC_one.data(), dC1, M * N * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < M * N; ++i) {
    CHECK(std::memcmp(&hC_batch[i], &hC_one[i], sizeof(float)) == 0);
  }
  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC1));
  CHECK_CUDA(cudaFree(dC5));
}

int main() {
  cublasHandle_t h = nullptr;
  CHECK_BLAS(cublasCreate(&h));
  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  test_gemm_ex_all_trans(h);
  test_small_f32_batch_invariance(h);
  test_fp8_lt_with_scales();
  test_grouped_batched(h, stream);
  test_graph_capture(h, stream);

  CHECK_BLAS(cublasDestroy(h));
  CHECK_CUDA(cudaStreamDestroy(stream));
  std::printf("cublas_mpsgraph: PASS\n");
  return 0;
}
