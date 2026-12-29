// Cooperative Groups (<cooperative_groups.h> and <cooperative_groups/reduce.h>) against CPU references:
// thread_block, thread_block_tile<Size>, nested tiles, coalesced_group (divergent active masks, binary/labeled
// partitions), generic thread_group, cluster_group (1-CTA cluster + DSMEM map_shared_rank + launch attribute
// validation), grid_group indexing, and reduce / inclusive_scan / exclusive_scan.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

namespace cg = cooperative_groups;

#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } \
  } while (0)

static int failures = 0;
static void report(const char* name, int bad, int total) {
  printf("  %-42s %s (%d/%d mismatches)\n", name, bad ? "FAIL" : "ok", bad, total);
  if (bad) ++failures;
}

// ------------------------------------------------------------------ thread_block + thread_group + grid_group
__device__ void helper_sync_generic(cg::thread_group g) {
  cg::sync(g);
}

__global__ void block_and_grid_kernel(uint32_t* out_block, uint64_t* out_grid) {
  auto tb = cg::this_thread_block();
  auto gg = cg::this_grid();
  __shared__ uint32_t sm[64];

  const unsigned int r = cg::thread_rank(tb);
  const unsigned int sz = cg::group_size(tb);
  sm[r] = r * 17u + tb.group_index().x * 1000u + tb.group_index().y * 10000u;
  helper_sync_generic(tb);

  const uint32_t partner = sm[(r + 1u) % sz];
  const uint64_t gr = gg.thread_rank();
  out_block[gr * 4 + 0] = r;
  out_block[gr * 4 + 1] = sz;
  out_block[gr * 4 + 2] = partner;
  out_block[gr * 4 + 3] = tb.thread_index().x + 100u * tb.thread_index().y + 10000u * tb.dim_threads().x;

  out_grid[gr * 4 + 0] = gg.thread_rank();
  out_grid[gr * 4 + 1] = gg.size();
  out_grid[gr * 4 + 2] = gg.block_rank();
  out_grid[gr * 4 + 3] = gg.num_blocks();
}

// ------------------------------------------------------------------ thread_block_tile<32 / 16 / 8 / 4 / 1> + nested
struct Pair16 {
  uint16_t a;
  uint16_t b;
  __device__ __host__ bool operator==(const Pair16& o) const { return a == o.a && b == o.b; }
};

template <unsigned int Size>
__device__ void check_tile(cg::thread_block_tile<Size> t, uint32_t* o, uint32_t base_val) {
  const unsigned int r = t.thread_rank();
  const unsigned int mr = t.meta_group_rank();
  const unsigned int ms = t.meta_group_size();
  const uint32_t v = base_val + r * 3u + mr * 100u;

  o[0] = r;
  o[1] = t.size();
  o[2] = mr;
  o[3] = ms;
  o[4] = t.shfl(v, (r + 1u) % Size);
  o[5] = t.shfl_down(v, 1u);
  o[6] = t.shfl_up(v, 1u);
  o[7] = t.shfl_xor(v, (Size > 1u) ? 1u : 0u);
  o[8] = t.ballot((r & 1u) == 0u);
  o[9] = static_cast<uint32_t>(t.any(r == Size - 1u)) |
         (static_cast<uint32_t>(t.all(r < Size)) << 1) |
         (static_cast<uint32_t>(t.all(r < Size - 1u)) << 2);

  // match_any / match_all on a grouped key
  const uint32_t key = r >> 1;
  int all_same = -1;
  o[10] = t.match_any(key);
  o[11] = t.match_all(mr, all_same);
  o[12] = static_cast<uint32_t>(all_same);

  // Non-native trivially-copyable struct shuffle
  Pair16 p{static_cast<uint16_t>(r + 10u), static_cast<uint16_t>(mr + 20u)};
  Pair16 ps = t.shfl(p, Size - 1u - r);
  o[13] = static_cast<uint32_t>(ps.a) | (static_cast<uint32_t>(ps.b) << 16);

  // <cooperative_groups/reduce.h> reductions & scans
  o[14] = cg::reduce(t, v, cg::plus<uint32_t>());
  o[15] = cg::reduce(t, v, cg::less<uint32_t>());
  o[16] = cg::reduce(t, v, cg::greater<uint32_t>());
  o[17] = cg::inclusive_scan(t, r + 1u);
  o[18] = cg::exclusive_scan(t, r + 1u);
  t.sync();
}

__global__ void tiles_kernel(uint32_t* out32, uint32_t* out8, uint32_t* out4_nested, uint32_t* out1) {
  auto tb = cg::this_thread_block();
  const unsigned int tid = tb.thread_rank();

  auto t32 = cg::tiled_partition<32>(tb);
  cg::thread_block_tile<32> t32_erased = t32; // implicit ParentT -> void conversion
  check_tile<32>(t32_erased, out32 + tid * 19, 10u);

  auto t8 = cg::tiled_partition<8>(tb);
  check_tile<8>(t8, out8 + tid * 19, 20u);

  auto t4 = cg::tiled_partition<4>(t8);
  check_tile<4>(t4, out4_nested + tid * 19, 30u);

  auto t1 = cg::this_thread();
  check_tile<1>(t1, out1 + tid * 19, 40u);
}

// ------------------------------------------------------------------ coalesced_group + partitions
__global__ void coalesced_kernel(uint32_t* out_active, uint32_t* out_bin, uint32_t* out_lbl) {
  const unsigned int lane = threadIdx.x;
  // Divergent subset with non-power-of-two cardinality (7 active lanes: 1, 4, 5, 11, 17, 23, 30)
  const bool in_sub = (lane == 1u || lane == 4u || lane == 5u || lane == 11u || lane == 17u || lane == 23u || lane == 30u);
  if (in_sub) {
    auto g = cg::coalesced_threads();
    const unsigned int r = g.thread_rank();
    const unsigned int s = g.size();
    const uint32_t v = lane * 10u + 1u;
    uint32_t* o = out_active + lane * 12;
    o[0] = r;
    o[1] = s;
    o[2] = g.shfl(v, (r + 2u) % s);
    o[3] = g.shfl_down(v, 1u);
    o[4] = g.shfl_up(v, 1u);
    o[5] = g.ballot((r & 1u) == 1u);
    o[6] = static_cast<uint32_t>(g.any(lane == 23u)) | (static_cast<uint32_t>(g.all(lane > 0u)) << 1);
    o[7] = cg::reduce(g, v, cg::plus<uint32_t>());
    o[8] = cg::reduce(g, v, cg::less<uint32_t>());
    o[9] = cg::reduce(g, v, cg::greater<uint32_t>());
    o[10] = cg::inclusive_scan(g, r + 1u);
    o[11] = cg::exclusive_scan(g, r + 1u);
    g.sync();
  }

  // binary_partition & labeled_partition on a 32-lane warp tile
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const bool is_mult3 = (lane % 3u) == 0u;
  auto bp = cg::binary_partition(warp, is_mult3);
  out_bin[lane * 4 + 0] = bp.thread_rank();
  out_bin[lane * 4 + 1] = bp.size();
  out_bin[lane * 4 + 2] = bp.meta_group_rank();
  out_bin[lane * 4 + 3] = cg::reduce(bp, lane, cg::plus<uint32_t>());

  const unsigned int lbl = lane % 5u;
  auto lp = cg::labeled_partition(warp, lbl);
  out_lbl[lane * 3 + 0] = lp.thread_rank();
  out_lbl[lane * 3 + 1] = lp.size();
  out_lbl[lane * 3 + 2] = cg::reduce(lp, lane, cg::plus<uint32_t>());
}

// ------------------------------------------------------------------ cluster_group (1-CTA cluster on Metal)
__global__ void cluster_kernel(float* out, uint32_t* meta) {
  __shared__ float s_cl[64];
  auto cl = cg::this_cluster();
  const unsigned int tid = cl.thread_rank();
  const unsigned int my_rank = cl.block_rank();

  if (tid < 64u) {
    cl.map_shared_rank(s_cl, my_rank)[tid] = static_cast<float>(tid + 1u) * 1.5f;
  }
  cl.sync();

  auto tok = cl.barrier_arrive();
  cl.barrier_wait(tok);

  if (tid < 64u) {
    out[tid] = s_cl[63u - tid];
  }
  if (tid == 0u) {
    meta[0] = cl.block_rank();
    meta[1] = cl.num_blocks();
    meta[2] = cl.dim_blocks().x * 100u + cl.dim_blocks().y * 10u + cl.dim_blocks().z;
    meta[3] = cl.block_index().x + cl.block_index().y + cl.block_index().z;
    meta[4] = cl.num_threads();
    meta[5] = cl.query_shared_rank(s_cl);
  }
}

static void test_block_and_grid() {
  const dim3 grid(3, 2, 1);
  const dim3 block(8, 4, 1);
  const uint64_t total_blocks = 6;
  const uint32_t block_threads = 32;
  const uint64_t total_threads = total_blocks * block_threads;

  uint32_t* d_blk = nullptr;
  uint64_t* d_grd = nullptr;
  CK(cudaMalloc(&d_blk, total_threads * 4 * sizeof(uint32_t)));
  CK(cudaMalloc(&d_grd, total_threads * 4 * sizeof(uint64_t)));
  block_and_grid_kernel<<<grid, block>>>(d_blk, d_grd);
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> h_blk(total_threads * 4);
  std::vector<uint64_t> h_grd(total_threads * 4);
  CK(cudaMemcpy(h_blk.data(), d_blk, h_blk.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_grd.data(), d_grd, h_grd.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CK(cudaFree(d_blk));
  CK(cudaFree(d_grd));

  int bad = 0;
  for (uint32_t by = 0; by < grid.y; ++by) {
    for (uint32_t bx = 0; bx < grid.x; ++bx) {
      const uint64_t br = bx + grid.x * by;
      for (uint32_t ty = 0; ty < block.y; ++ty) {
        for (uint32_t tx = 0; tx < block.x; ++tx) {
          const uint32_t r = tx + block.x * ty;
          const uint64_t gr = br * block_threads + r;
          const uint32_t partner_r = (r + 1u) % block_threads;
          const uint32_t exp_partner = partner_r * 17u + bx * 1000u + by * 10000u;
          const uint32_t exp_packed = tx + 100u * ty + 10000u * block.x;
          if (h_blk[gr * 4 + 0] != r || h_blk[gr * 4 + 1] != block_threads ||
              h_blk[gr * 4 + 2] != exp_partner || h_blk[gr * 4 + 3] != exp_packed) ++bad;
          if (h_grd[gr * 4 + 0] != gr || h_grd[gr * 4 + 1] != total_threads ||
              h_grd[gr * 4 + 2] != br || h_grd[gr * 4 + 3] != total_blocks) ++bad;
        }
      }
    }
  }
  report("thread_block + thread_group + grid_group", bad, static_cast<int>(total_threads));
}

static int verify_tile(const std::vector<uint32_t>& h, unsigned int Size, unsigned int ParentSize,
                       unsigned int nthreads, uint32_t base_val) {
  int bad = 0;
  for (unsigned int tid = 0; tid < nthreads; ++tid) {
    const uint32_t* o = h.data() + tid * 19;
    const unsigned int r = tid % Size;
    const unsigned int mr = (tid % ParentSize) / Size;
    const unsigned int ms = ParentSize / Size;
    auto val = [&](unsigned int lr) { return base_val + lr * 3u + mr * 100u; };

    uint32_t exp_ballot = 0u;
    uint32_t exp_sum = 0u, exp_min = 0xffffffffu, exp_max = 0u;
    uint32_t exp_inc = 0u, exp_exc = 0u;
    for (unsigned int lr = 0; lr < Size; ++lr) {
      if ((lr & 1u) == 0u) exp_ballot |= (1u << lr);
      const uint32_t lv = val(lr);
      exp_sum += lv;
      if (lv < exp_min) exp_min = lv;
      if (lv > exp_max) exp_max = lv;
      if (lr <= r) exp_inc += (lr + 1u);
      if (lr < r) exp_exc += (lr + 1u);
    }
    uint32_t exp_match_any = 0u;
    for (unsigned int lr = 0; lr < Size; ++lr) {
      if ((lr >> 1) == (r >> 1)) exp_match_any |= (1u << lr);
    }
    const uint32_t full = (Size == 32u) ? 0xffffffffu : ((1u << (Size & 31u)) - 1u);
    const uint32_t exp_shfl = val((r + 1u) % Size);
    const uint32_t exp_down = (r + 1u < Size) ? val(r + 1u) : val(r);
    const uint32_t exp_up = (r >= 1u) ? val(r - 1u) : val(r);
    const uint32_t exp_xor = val((Size > 1u) ? (r ^ 1u) : r);
    const uint32_t exp_votes = 1u | (1u << 1) | ((Size == 1u ? 0u : 0u) << 2);
    const uint32_t exp_pair = static_cast<uint32_t>((Size - 1u - r) + 10u) | (static_cast<uint32_t>(mr + 20u) << 16);

    if (o[0] != r || o[1] != Size || o[2] != mr || o[3] != ms ||
        o[4] != exp_shfl || o[5] != exp_down || o[6] != exp_up || o[7] != exp_xor ||
        o[8] != exp_ballot || o[9] != exp_votes || o[10] != exp_match_any ||
        o[11] != full || o[12] != 1u || o[13] != exp_pair ||
        o[14] != exp_sum || o[15] != exp_min || o[16] != exp_max ||
        o[17] != exp_inc || o[18] != exp_exc) {
      ++bad;
    }
  }
  return bad;
}

static void test_tiles() {
  const unsigned int n = 64;
  uint32_t *d32, *d8, *d4, *d1;
  CK(cudaMalloc(&d32, n * 19 * 4));
  CK(cudaMalloc(&d8, n * 19 * 4));
  CK(cudaMalloc(&d4, n * 19 * 4));
  CK(cudaMalloc(&d1, n * 19 * 4));
  tiles_kernel<<<1, n>>>(d32, d8, d4, d1);
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> h32(n * 19), h8(n * 19), h4(n * 19), h1(n * 19);
  CK(cudaMemcpy(h32.data(), d32, n * 19 * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h8.data(), d8, n * 19 * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h4.data(), d4, n * 19 * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h1.data(), d1, n * 19 * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(d32)); CK(cudaFree(d8)); CK(cudaFree(d4)); CK(cudaFree(d1));

  report("thread_block_tile<32> + reduce/scan", verify_tile(h32, 32, n, n, 10u), static_cast<int>(n));
  report("thread_block_tile<8> + reduce/scan", verify_tile(h8, 8, n, n, 20u), static_cast<int>(n));
  report("thread_block_tile<4> nested in <8>", verify_tile(h4, 4, 8, n, 30u), static_cast<int>(n));
  report("this_thread() / tile<1>", verify_tile(h1, 1, n, n, 40u), static_cast<int>(n));
}

static void test_coalesced() {
  uint32_t *d_act, *d_bin, *d_lbl;
  CK(cudaMalloc(&d_act, 32 * 12 * 4));
  CK(cudaMalloc(&d_bin, 32 * 4 * 4));
  CK(cudaMalloc(&d_lbl, 32 * 3 * 4));
  CK(cudaMemset(d_act, 0, 32 * 12 * 4));
  coalesced_kernel<<<1, 32>>>(d_act, d_bin, d_lbl);
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> h_act(32 * 12), h_bin(32 * 4), h_lbl(32 * 3);
  CK(cudaMemcpy(h_act.data(), d_act, h_act.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_bin.data(), d_bin, h_bin.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_lbl.data(), d_lbl, h_lbl.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(d_act)); CK(cudaFree(d_bin)); CK(cudaFree(d_lbl));

  const unsigned int lanes[7] = {1, 4, 5, 11, 17, 23, 30};
  uint32_t sum = 0u, mn = 0xffffffffu, mx = 0u;
  for (unsigned int i = 0; i < 7; ++i) {
    uint32_t v = lanes[i] * 10u + 1u;
    sum += v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  int bad_act = 0;
  for (unsigned int r = 0; r < 7; ++r) {
    const uint32_t* o = h_act.data() + lanes[r] * 12;
    const uint32_t exp_shfl = lanes[(r + 2u) % 7u] * 10u + 1u;
    const uint32_t exp_down = (r + 1u < 7u ? lanes[r + 1u] : lanes[r]) * 10u + 1u;
    const uint32_t exp_up = (r >= 1u ? lanes[r - 1u] : lanes[r]) * 10u + 1u;
    const uint32_t exp_bal = (1u << 1) | (1u << 3) | (1u << 5);
    const uint32_t exp_inc = (r + 1u) * (r + 2u) / 2u;
    const uint32_t exp_exc = r * (r + 1u) / 2u;
    if (o[0] != r || o[1] != 7u || o[2] != exp_shfl || o[3] != exp_down || o[4] != exp_up ||
        o[5] != exp_bal || o[6] != 3u || o[7] != sum || o[8] != mn || o[9] != mx ||
        o[10] != exp_inc || o[11] != exp_exc) ++bad_act;
  }
  report("coalesced_threads (7 active lanes)", bad_act, 7);

  int bad_part = 0;
  for (unsigned int l = 0; l < 32; ++l) {
    const bool p = (l % 3u) == 0u;
    unsigned int rank = 0, sz = 0, psum = 0;
    for (unsigned int j = 0; j < 32; ++j) {
      if (((j % 3u) == 0u) == p) {
        if (j < l) ++rank;
        ++sz;
        psum += j;
      }
    }
    if (h_bin[l * 4 + 0] != rank || h_bin[l * 4 + 1] != sz ||
        h_bin[l * 4 + 2] != (p ? 1u : 0u) || h_bin[l * 4 + 3] != psum) ++bad_part;

    unsigned int lrank = 0, lsz = 0, lsum = 0;
    for (unsigned int j = 0; j < 32; ++j) {
      if ((j % 5u) == (l % 5u)) {
        if (j < l) ++lrank;
        ++lsz;
        lsum += j;
      }
    }
    if (h_lbl[l * 3 + 0] != lrank || h_lbl[l * 3 + 1] != lsz || h_lbl[l * 3 + 2] != lsum) ++bad_part;
  }
  report("binary_partition & labeled_partition", bad_part, 32);
}

static void test_cluster() {
  float* d_out = nullptr;
  uint32_t* d_meta = nullptr;
  CK(cudaMalloc(&d_out, 64 * sizeof(float)));
  CK(cudaMalloc(&d_meta, 6 * sizeof(uint32_t)));

  // 1x1x1 cluster launch via cudaLaunchKernelEx succeeds.
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(64);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {1u, 1u, 1u};
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, cluster_kernel, d_out, d_meta));
  CK(cudaDeviceSynchronize());

  std::vector<float> h_out(64);
  uint32_t h_meta[6] = {};
  CK(cudaMemcpy(h_out.data(), d_out, 64 * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_meta, d_meta, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost));

  int bad = 0;
  for (int i = 0; i < 64; ++i) {
    const float exp = static_cast<float>(64 - i) * 1.5f;
    if (h_out[i] != exp) ++bad;
  }
  if (h_meta[0] != 0u || h_meta[1] != 1u || h_meta[2] != 111u ||
      h_meta[3] != 0u || h_meta[4] != 64u || h_meta[5] != 0u) ++bad;

  // Multi-CTA cluster launch (>1 CTA per cluster) must fail explicitly with cudaErrorInvalidClusterSize.
  cfg.gridDim = dim3(2);
  attr[0].val.clusterDim = {2u, 1u, 1u};
  cudaError_t multi_err = cudaLaunchKernelEx(&cfg, cluster_kernel, d_out, d_meta);
  if (multi_err != cudaErrorInvalidClusterSize) ++bad;
  (void)cudaGetLastError();

  CK(cudaFree(d_out));
  CK(cudaFree(d_meta));
  report("cluster_group (1-CTA + attr validation)", bad, 66);
}

int main() {
  test_block_and_grid();
  test_tiles();
  test_coalesced();
  test_cluster();
  return failures ? 1 : 0;
}
