// mvcc: clean-room subset of the CUDA Cooperative Groups API (<cooperative_groups.h>).
//
// Supports thread_block, thread_block_tile<Size>, coalesced_group, thread_group,
// cluster_group (1-CTA cluster on Metal; multi-CTA hardware clusters are not available),
// and grid_group (indexing/dimensions only; grid-wide sync is a compile error on Metal).
#ifndef MVCC_COOPERATIVE_GROUPS_H
#define MVCC_COOPERATIVE_GROUPS_H

#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__cplusplus)
namespace cooperative_groups {

#if defined(__CUDA__) && defined(__clang__)

namespace detail {

extern "C" __device__ void __mvcc_unsupported_grid_sync(void);

static __device__ __forceinline__ unsigned int linear_thread_rank() {
  return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

static __device__ __forceinline__ unsigned int block_num_threads() {
  return blockDim.x * blockDim.y * blockDim.z;
}

static __device__ __forceinline__ unsigned int lane_id() {
  return linear_thread_rank() & 31u;
}

static __device__ __forceinline__ unsigned int nth_set_bit(unsigned int mask, unsigned int rank) {
  unsigned int m = mask;
  for (unsigned int i = 0u; i < rank; ++i) m &= (m - 1u);
  return m ? static_cast<unsigned int>(__ffs(static_cast<int>(m)) - 1) : lane_id();
}

// Generic warp-shuffle helpers: native overloads for arithmetic types supported by
// __shfl*_sync, and 32-bit word shuffles for small / trivially-copyable types.
#define __MVCC_CG_NATIVE_SHFL(T)                                                                                     \
  static __device__ __forceinline__ T shfl_sync_any(unsigned int mask, T v, int src, int width) {                    \
    return ::__shfl_sync(mask, v, src, width);                                                                       \
  }                                                                                                                  \
  static __device__ __forceinline__ T shfl_down_sync_any(unsigned int mask, T v, unsigned int delta, int width) {    \
    return ::__shfl_down_sync(mask, v, delta, width);                                                                \
  }                                                                                                                  \
  static __device__ __forceinline__ T shfl_up_sync_any(unsigned int mask, T v, unsigned int delta, int width) {      \
    return ::__shfl_up_sync(mask, v, delta, width);                                                                  \
  }                                                                                                                  \
  static __device__ __forceinline__ T shfl_xor_sync_any(unsigned int mask, T v, int lane_mask, int width) {          \
    return ::__shfl_xor_sync(mask, v, lane_mask, width);                                                             \
  }

__MVCC_CG_NATIVE_SHFL(int)
__MVCC_CG_NATIVE_SHFL(unsigned int)
__MVCC_CG_NATIVE_SHFL(long)
__MVCC_CG_NATIVE_SHFL(unsigned long)
__MVCC_CG_NATIVE_SHFL(long long)
__MVCC_CG_NATIVE_SHFL(unsigned long long)
__MVCC_CG_NATIVE_SHFL(float)
__MVCC_CG_NATIVE_SHFL(double)
#undef __MVCC_CG_NATIVE_SHFL

template <typename T>
static __device__ __forceinline__ T shfl_sync_any(unsigned int mask, T v, int src, int width) {
  constexpr unsigned int kWords = (static_cast<unsigned int>(sizeof(T)) + 3u) / 4u;
  unsigned int w[kWords];
  w[kWords - 1u] = 0u;
  __builtin_memcpy(w, &v, sizeof(T));
#pragma unroll
  for (unsigned int i = 0u; i < kWords; ++i) w[i] = ::__shfl_sync(mask, w[i], src, width);
  T out;
  __builtin_memcpy(&out, w, sizeof(T));
  return out;
}

template <typename T>
static __device__ __forceinline__ T shfl_down_sync_any(unsigned int mask, T v, unsigned int delta, int width) {
  constexpr unsigned int kWords = (static_cast<unsigned int>(sizeof(T)) + 3u) / 4u;
  unsigned int w[kWords];
  w[kWords - 1u] = 0u;
  __builtin_memcpy(w, &v, sizeof(T));
#pragma unroll
  for (unsigned int i = 0u; i < kWords; ++i) w[i] = ::__shfl_down_sync(mask, w[i], delta, width);
  T out;
  __builtin_memcpy(&out, w, sizeof(T));
  return out;
}

template <typename T>
static __device__ __forceinline__ T shfl_up_sync_any(unsigned int mask, T v, unsigned int delta, int width) {
  constexpr unsigned int kWords = (static_cast<unsigned int>(sizeof(T)) + 3u) / 4u;
  unsigned int w[kWords];
  w[kWords - 1u] = 0u;
  __builtin_memcpy(w, &v, sizeof(T));
#pragma unroll
  for (unsigned int i = 0u; i < kWords; ++i) w[i] = ::__shfl_up_sync(mask, w[i], delta, width);
  T out;
  __builtin_memcpy(&out, w, sizeof(T));
  return out;
}

template <typename T>
static __device__ __forceinline__ T shfl_xor_sync_any(unsigned int mask, T v, int lane_mask, int width) {
  constexpr unsigned int kWords = (static_cast<unsigned int>(sizeof(T)) + 3u) / 4u;
  unsigned int w[kWords];
  w[kWords - 1u] = 0u;
  __builtin_memcpy(w, &v, sizeof(T));
#pragma unroll
  for (unsigned int i = 0u; i < kWords; ++i) w[i] = ::__shfl_xor_sync(mask, w[i], lane_mask, width);
  T out;
  __builtin_memcpy(&out, w, sizeof(T));
  return out;
}

} // namespace detail

class thread_group {
 protected:
  enum _Kind : unsigned char {
    _kind_block = 0,
    _kind_tile = 1,
    _kind_coalesced = 2,
    _kind_cluster = 3,
    _kind_grid = 4,
  };

  unsigned int _mask;
  unsigned int _size;
  unsigned char _kind;

  __device__ __forceinline__ thread_group(_Kind kind, unsigned int mask, unsigned int size)
      : _mask(mask), _size(size), _kind(static_cast<unsigned char>(kind)) {}

 public:
  __device__ __forceinline__ void sync() const {
    if (_kind == _kind_block || _kind == _kind_cluster) {
      __syncthreads();
    } else if (_kind == _kind_tile || _kind == _kind_coalesced) {
      __syncwarp(_mask);
    } else {
      detail::__mvcc_unsupported_grid_sync();
    }
  }

  __device__ __forceinline__ unsigned int size() const { return _size; }
  __device__ __forceinline__ unsigned int num_threads() const { return _size; }

  __device__ __forceinline__ unsigned int thread_rank() const {
    if (_kind == _kind_block || _kind == _kind_cluster) {
      return detail::linear_thread_rank();
    }
    if (_kind == _kind_tile) {
      return detail::lane_id() & (_size - 1u);
    }
    if (_kind == _kind_coalesced) {
      return static_cast<unsigned int>(__popc(_mask & ((1u << detail::lane_id()) - 1u)));
    }
    const unsigned int bsz = detail::block_num_threads();
    const unsigned int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    return bid * bsz + detail::linear_thread_rank();
  }

  __device__ __forceinline__ bool is_valid() const { return _size != 0u; }
};

class thread_block : public thread_group {
 public:
  __device__ __forceinline__ thread_block()
      : thread_group(_kind_block, 0xffffffffu, detail::block_num_threads()) {}

  __device__ __forceinline__ void sync() const { __syncthreads(); }
  __device__ __forceinline__ unsigned int size() const { return detail::block_num_threads(); }
  __device__ __forceinline__ unsigned int num_threads() const { return detail::block_num_threads(); }
  __device__ __forceinline__ unsigned int thread_rank() const { return detail::linear_thread_rank(); }
  __device__ __forceinline__ dim3 group_index() const { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
  __device__ __forceinline__ dim3 thread_index() const { return dim3(threadIdx.x, threadIdx.y, threadIdx.z); }
  __device__ __forceinline__ dim3 group_dim() const { return dim3(blockDim.x, blockDim.y, blockDim.z); }
  __device__ __forceinline__ dim3 dim_threads() const { return dim3(blockDim.x, blockDim.y, blockDim.z); }
  __device__ __forceinline__ bool is_valid() const { return true; }
};

template <unsigned int Size, typename ParentT = void>
class thread_block_tile : public thread_group {
  static_assert(Size >= 1u && Size <= 32u && (Size & (Size - 1u)) == 0u,
                "thread_block_tile Size must be a power of 2 in [1, 32]");

  unsigned int _meta_rank;
  unsigned int _meta_size;

  static __device__ __forceinline__ unsigned int tile_offset() {
    return detail::lane_id() & ~(Size - 1u);
  }

  static __device__ __forceinline__ unsigned int tile_mask() {
    if constexpr (Size == 32u) {
      return 0xffffffffu;
    } else {
      return ((1u << (Size & 31u)) - 1u) << tile_offset();
    }
  }

 public:
  __device__ __forceinline__ thread_block_tile(unsigned int meta_rank, unsigned int meta_size)
      : thread_group(_kind_tile, tile_mask(), Size), _meta_rank(meta_rank), _meta_size(meta_size) {}

  template <typename OtherParent>
  __device__ __forceinline__ thread_block_tile(const thread_block_tile<Size, OtherParent>& other)
      : thread_group(_kind_tile, tile_mask(), Size),
        _meta_rank(other.meta_group_rank()),
        _meta_size(other.meta_group_size()) {}

  static __device__ __forceinline__ constexpr unsigned int size() { return Size; }
  static __device__ __forceinline__ constexpr unsigned int num_threads() { return Size; }
  __device__ __forceinline__ unsigned int thread_rank() const { return detail::lane_id() & (Size - 1u); }
  __device__ __forceinline__ unsigned int meta_group_rank() const { return _meta_rank; }
  __device__ __forceinline__ unsigned int meta_group_size() const { return _meta_size; }
  __device__ __forceinline__ bool is_valid() const { return true; }

  __device__ __forceinline__ void sync() const { __syncwarp(tile_mask()); }

  template <typename T>
  __device__ __forceinline__ T shfl(T var, unsigned int src_rank) const {
    if constexpr (Size == 1u) return var;
    else return detail::shfl_sync_any(tile_mask(), var, static_cast<int>(src_rank), static_cast<int>(Size));
  }

  template <typename T>
  __device__ __forceinline__ T shfl_down(T var, unsigned int delta) const {
    if constexpr (Size == 1u) return var;
    else return detail::shfl_down_sync_any(tile_mask(), var, delta, static_cast<int>(Size));
  }

  template <typename T>
  __device__ __forceinline__ T shfl_up(T var, unsigned int delta) const {
    if constexpr (Size == 1u) return var;
    else return detail::shfl_up_sync_any(tile_mask(), var, delta, static_cast<int>(Size));
  }

  template <typename T>
  __device__ __forceinline__ T shfl_xor(T var, unsigned int lane_mask) const {
    if constexpr (Size == 1u) return var;
    else return detail::shfl_xor_sync_any(tile_mask(), var, static_cast<int>(lane_mask), static_cast<int>(Size));
  }

  __device__ __forceinline__ unsigned int ballot(int pred) const {
    if constexpr (Size == 32u) {
      return __ballot_sync(0xffffffffu, pred);
    } else {
      const unsigned int off = tile_offset();
      const unsigned int m = ((1u << (Size & 31u)) - 1u) << off;
      return (__ballot_sync(m, pred) & m) >> off;
    }
  }

  __device__ __forceinline__ int any(int pred) const { return ballot(pred) != 0u ? 1 : 0; }

  __device__ __forceinline__ int all(int pred) const {
    constexpr unsigned int full = (Size == 32u) ? 0xffffffffu : ((1u << (Size & 31u)) - 1u);
    return ballot(pred) == full ? 1 : 0;
  }

  template <typename T>
  __device__ __forceinline__ unsigned int match_any(T val) const {
    unsigned int mask = 0u;
#pragma unroll
    for (unsigned int r = 0u; r < Size; ++r) {
      T other = shfl(val, r);
      if (other == val) mask |= (1u << r);
    }
    return mask;
  }

  template <typename T>
  __device__ __forceinline__ unsigned int match_all(T val, int& pred) const {
    constexpr unsigned int full = (Size == 32u) ? 0xffffffffu : ((1u << (Size & 31u)) - 1u);
    const unsigned int m = match_any(val);
    pred = (m == full) ? 1 : 0;
    return pred ? full : 0u;
  }
};

class coalesced_group : public thread_group {
  unsigned int _meta_rank;
  unsigned int _meta_size;

 public:
  __device__ __forceinline__ explicit coalesced_group(unsigned int mask, unsigned int meta_rank = 0u,
                                                      unsigned int meta_size = 1u)
      : thread_group(_kind_coalesced, mask, static_cast<unsigned int>(__popc(mask))),
        _meta_rank(meta_rank),
        _meta_size(meta_size) {}

  __device__ __forceinline__ unsigned int size() const { return _size; }
  __device__ __forceinline__ unsigned int num_threads() const { return _size; }
  __device__ __forceinline__ unsigned int thread_rank() const {
    return static_cast<unsigned int>(__popc(_mask & ((1u << detail::lane_id()) - 1u)));
  }
  __device__ __forceinline__ unsigned int meta_group_rank() const { return _meta_rank; }
  __device__ __forceinline__ unsigned int meta_group_size() const { return _meta_size; }
  __device__ __forceinline__ bool is_valid() const { return _mask != 0u; }

  __device__ __forceinline__ void sync() const { __syncwarp(_mask); }

  template <typename T>
  __device__ __forceinline__ T shfl(T var, unsigned int src_rank) const {
    const unsigned int lane = (src_rank < _size) ? detail::nth_set_bit(_mask, src_rank) : detail::lane_id();
    return detail::shfl_sync_any(_mask, var, static_cast<int>(lane), 32);
  }

  template <typename T>
  __device__ __forceinline__ T shfl_down(T var, unsigned int delta) const {
    const unsigned int r = thread_rank();
    const unsigned int dst = (r + delta < _size) ? (r + delta) : r;
    return shfl(var, dst);
  }

  template <typename T>
  __device__ __forceinline__ T shfl_up(T var, unsigned int delta) const {
    const unsigned int r = thread_rank();
    const unsigned int dst = (r >= delta) ? (r - delta) : r;
    return shfl(var, dst);
  }

  template <typename T>
  __device__ __forceinline__ T shfl_xor(T var, unsigned int lane_mask) const {
    const unsigned int r = thread_rank();
    const unsigned int dst = r ^ lane_mask;
    return shfl(var, dst < _size ? dst : r);
  }

  __device__ __forceinline__ unsigned int ballot(int pred) const {
    const unsigned int raw = __ballot_sync(_mask, pred) & _mask;
    unsigned int out = 0u;
    unsigned int m = _mask;
    unsigned int bit = 0u;
    while (m) {
      const unsigned int lsb = m & (0u - m);
      if (raw & lsb) out |= (1u << bit);
      m &= (m - 1u);
      ++bit;
    }
    return out;
  }

  __device__ __forceinline__ int any(int pred) const { return (__ballot_sync(_mask, pred) & _mask) != 0u ? 1 : 0; }
  __device__ __forceinline__ int all(int pred) const { return (__ballot_sync(_mask, pred) & _mask) == _mask ? 1 : 0; }

  template <typename T>
  __device__ __forceinline__ unsigned int match_any(T val) const {
    unsigned int out = 0u;
    for (unsigned int r = 0u; r < _size; ++r) {
      T other = shfl(val, r);
      if (other == val) out |= (1u << r);
    }
    return out;
  }

  template <typename T>
  __device__ __forceinline__ unsigned int match_all(T val, int& pred) const {
    const unsigned int full = (_size == 32u) ? 0xffffffffu : ((1u << (_size & 31u)) - 1u);
    const unsigned int m = match_any(val);
    pred = (m == full) ? 1 : 0;
    return pred ? full : 0u;
  }
};

// Thread Block Cluster (Hopper+ sm_90). Metal has no multi-CTA hardware clusters
// (cudaDevAttrClusterLaunch == 0); every cluster is 1x1x1 (one threadgroup).
class cluster_group : public thread_group {
 public:
  struct arrival_token {};

  __device__ __forceinline__ cluster_group()
      : thread_group(_kind_cluster, 0xffffffffu, detail::block_num_threads()) {}

  __device__ __forceinline__ dim3 dim_blocks() const { return dim3(1u, 1u, 1u); }
  __device__ __forceinline__ dim3 block_index() const { return dim3(0u, 0u, 0u); }
  __device__ __forceinline__ unsigned int block_rank() const { return 0u; }
  __device__ __forceinline__ unsigned int num_blocks() const { return 1u; }
  __device__ __forceinline__ dim3 dim_threads() const { return dim3(blockDim.x, blockDim.y, blockDim.z); }
  __device__ __forceinline__ dim3 thread_index() const { return dim3(threadIdx.x, threadIdx.y, threadIdx.z); }
  __device__ __forceinline__ unsigned int thread_rank() const { return detail::linear_thread_rank(); }
  __device__ __forceinline__ unsigned int num_threads() const { return detail::block_num_threads(); }
  __device__ __forceinline__ unsigned int size() const { return detail::block_num_threads(); }
  __device__ __forceinline__ unsigned int query_shared_rank(const void* addr) const {
    (void)addr;
    return 0u;
  }
  template <typename T>
  __device__ __forceinline__ T* map_shared_rank(T* addr, unsigned int rank) const {
    (void)rank;
    return addr;
  }
  __device__ __forceinline__ void sync() const { __syncthreads(); }
  __device__ __forceinline__ arrival_token barrier_arrive() const {
    __syncthreads();
    return arrival_token{};
  }
  __device__ __forceinline__ void barrier_wait(arrival_token&&) const { __syncthreads(); }
  __device__ __forceinline__ void barrier_wait(const arrival_token&) const { __syncthreads(); }
  __device__ __forceinline__ bool is_valid() const { return true; }
};

class grid_group : public thread_group {
 public:
  __device__ __forceinline__ grid_group()
      : thread_group(_kind_grid, 0xffffffffu,
                     static_cast<unsigned int>(static_cast<unsigned long long>(gridDim.x) * gridDim.y * gridDim.z *
                                               detail::block_num_threads())) {}

  __device__ __forceinline__ unsigned long long num_blocks() const {
    return static_cast<unsigned long long>(gridDim.x) * gridDim.y * gridDim.z;
  }
  __device__ __forceinline__ unsigned long long block_rank() const {
    return static_cast<unsigned long long>(blockIdx.x) +
           static_cast<unsigned long long>(gridDim.x) *
               (static_cast<unsigned long long>(blockIdx.y) +
                static_cast<unsigned long long>(gridDim.y) * static_cast<unsigned long long>(blockIdx.z));
  }
  __device__ __forceinline__ unsigned long long num_threads() const {
    return num_blocks() * static_cast<unsigned long long>(detail::block_num_threads());
  }
  __device__ __forceinline__ unsigned long long size() const { return num_threads(); }
  __device__ __forceinline__ unsigned long long thread_rank() const {
    return block_rank() * static_cast<unsigned long long>(detail::block_num_threads()) +
           static_cast<unsigned long long>(detail::linear_thread_rank());
  }
  __device__ __forceinline__ dim3 group_dim() const { return dim3(gridDim.x, gridDim.y, gridDim.z); }
  __device__ __forceinline__ dim3 dim_blocks() const { return dim3(gridDim.x, gridDim.y, gridDim.z); }
  __device__ __forceinline__ dim3 block_index() const { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
  __device__ __forceinline__ dim3 dim_threads() const {
    return dim3(gridDim.x * blockDim.x, gridDim.y * blockDim.y, gridDim.z * blockDim.z);
  }
  __device__ __forceinline__ dim3 thread_index() const {
    return dim3(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y,
                blockIdx.z * blockDim.z + threadIdx.z);
  }
  __device__ __forceinline__ bool is_valid() const { return true; }
  __device__ void sync() const
      __attribute__((unavailable("grid-wide synchronization (cooperative_groups::grid_group::sync) is not supported on Metal")));
};

static __device__ __forceinline__ thread_block this_thread_block() { return thread_block(); }

static __device__ __forceinline__ thread_block_tile<1u, thread_block> this_thread() {
  return thread_block_tile<1u, thread_block>(detail::linear_thread_rank(), detail::block_num_threads());
}

static __device__ __forceinline__ cluster_group this_cluster() { return cluster_group(); }

static __device__ __forceinline__ grid_group this_grid() { return grid_group(); }

static __device__ __forceinline__ coalesced_group coalesced_threads() {
  return coalesced_group(__activemask(), 0u, 1u);
}

template <unsigned int Size>
static __device__ __forceinline__ thread_block_tile<Size, thread_block> tiled_partition(const thread_block& parent) {
  return thread_block_tile<Size, thread_block>(parent.thread_rank() / Size, (parent.size() + Size - 1u) / Size);
}

template <unsigned int Size, unsigned int ParentSize, typename GrandParentT>
static __device__ __forceinline__ thread_block_tile<Size, thread_block_tile<ParentSize, GrandParentT>>
tiled_partition(const thread_block_tile<ParentSize, GrandParentT>& parent) {
  static_assert(Size <= ParentSize, "sub-tile Size must not exceed parent tile size");
  return thread_block_tile<Size, thread_block_tile<ParentSize, GrandParentT>>(parent.thread_rank() / Size,
                                                                              ParentSize / Size);
}

static __device__ __forceinline__ thread_group tiled_partition(const thread_block& parent, unsigned int tilesz) {
  if (tilesz == 32u) return tiled_partition<32u>(parent);
  if (tilesz == 16u) return tiled_partition<16u>(parent);
  if (tilesz == 8u) return tiled_partition<8u>(parent);
  if (tilesz == 4u) return tiled_partition<4u>(parent);
  if (tilesz == 2u) return tiled_partition<2u>(parent);
  return tiled_partition<1u>(parent);
}

template <unsigned int Size, typename ParentT>
static __device__ __forceinline__ coalesced_group binary_partition(const thread_block_tile<Size, ParentT>& tile,
                                                                   bool pred) {
  const unsigned int off = detail::lane_id() & ~(Size - 1u);
  const unsigned int tile_m = (Size == 32u) ? 0xffffffffu : (((1u << (Size & 31u)) - 1u) << off);
  const unsigned int tmask = __ballot_sync(tile_m, pred ? 1 : 0) & tile_m;
  const unsigned int fmask = tile_m & ~tmask;
  const unsigned int my_mask = pred ? tmask : fmask;
  const unsigned int meta_size = (tmask != 0u && fmask != 0u) ? 2u : 1u;
  const unsigned int meta_rank = (meta_size == 2u && pred) ? 1u : 0u;
  return coalesced_group(my_mask, meta_rank, meta_size);
}

static __device__ __forceinline__ coalesced_group binary_partition(const coalesced_group& cg, bool pred) {
  const unsigned int active = __activemask();
  const unsigned int tmask = __ballot_sync(active, pred ? 1 : 0) & active;
  const unsigned int fmask = active & ~tmask;
  const unsigned int my_mask = pred ? tmask : fmask;
  const unsigned int meta_size = (tmask != 0u && fmask != 0u) ? 2u : 1u;
  const unsigned int meta_rank = (meta_size == 2u && pred) ? 1u : 0u;
  (void)cg;
  return coalesced_group(my_mask, meta_rank, meta_size);
}

template <unsigned int Size, typename ParentT, typename T>
static __device__ __forceinline__ coalesced_group labeled_partition(const thread_block_tile<Size, ParentT>& tile,
                                                                    T label) {
  const unsigned int off = detail::lane_id() & ~(Size - 1u);
  const unsigned int eq_local = tile.match_any(label);
  const unsigned int my_mask = eq_local << off;
  return coalesced_group(my_mask, 0u, 1u);
}

template <typename T>
static __device__ __forceinline__ coalesced_group labeled_partition(const coalesced_group& cg, T label) {
  const unsigned int eq_local = cg.match_any(label);
  unsigned int my_mask = 0u;
  const unsigned int s = cg.size();
  const unsigned int active = __activemask();
  unsigned int m = active;
  for (unsigned int r = 0u; r < s && m; ++r) {
    const unsigned int lsb = m & (0u - m);
    if (eq_local & (1u << r)) my_mask |= lsb;
    m &= (m - 1u);
  }
  return coalesced_group(my_mask, 0u, 1u);
}

template <typename Group>
static __device__ __forceinline__ void sync(Group& g) {
  g.sync();
}

template <typename Group>
static __device__ __forceinline__ void sync(const Group& g) {
  g.sync();
}

template <typename Group>
static __device__ __forceinline__ auto thread_rank(const Group& g) -> decltype(g.thread_rank()) {
  return g.thread_rank();
}

template <typename Group>
static __device__ __forceinline__ auto group_size(const Group& g) -> decltype(g.size()) {
  return g.size();
}

#endif // defined(__CUDA__) && defined(__clang__)

} // namespace cooperative_groups
#endif // defined(__cplusplus)

#endif // MVCC_COOPERATIVE_GROUPS_H
