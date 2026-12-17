// mvcc: clean-room subset of <cooperative_groups/reduce.h> (warp/tile/coalesced reductions and scans).
#ifndef MVCC_COOPERATIVE_GROUPS_REDUCE_H
#define MVCC_COOPERATIVE_GROUPS_REDUCE_H

#include <cooperative_groups.h>

#if defined(__cplusplus)
namespace cooperative_groups {

#if defined(__CUDA__) && defined(__clang__)

template <typename T>
struct plus {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a + b; }
};

template <typename T>
struct less {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a < b ? a : b; }
};

template <typename T>
struct greater {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a > b ? a : b; }
};

template <typename T>
struct bit_and {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a & b; }
};

template <typename T>
struct bit_or {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a | b; }
};

template <typename T>
struct bit_xor {
  __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a ^ b; }
};

template <unsigned int Size, typename ParentT, typename T, typename Op>
static __device__ __forceinline__ T reduce(const thread_block_tile<Size, ParentT>& g, T val, Op&& op) {
#pragma unroll
  for (unsigned int off = Size >> 1u; off > 0u; off >>= 1u) {
    val = op(val, g.shfl_xor(val, off));
  }
  return val;
}

template <typename T, typename Op>
static __device__ __forceinline__ T reduce(const coalesced_group& g, T val, Op&& op) {
  const unsigned int r = g.thread_rank();
  const unsigned int s = g.size();
  for (unsigned int off = 1u; off < s; off <<= 1u) {
    T other = g.shfl_down(val, off);
    if (r + off < s) val = op(val, other);
  }
  return g.shfl(val, 0u);
}

template <unsigned int Size, typename ParentT, typename T, typename Op = plus<T>>
static __device__ __forceinline__ T inclusive_scan(const thread_block_tile<Size, ParentT>& g, T val, Op&& op = Op()) {
  const unsigned int r = g.thread_rank();
#pragma unroll
  for (unsigned int off = 1u; off < Size; off <<= 1u) {
    T other = g.shfl_up(val, off);
    if (r >= off) val = op(other, val);
  }
  return val;
}

template <typename T, typename Op = plus<T>>
static __device__ __forceinline__ T inclusive_scan(const coalesced_group& g, T val, Op&& op = Op()) {
  const unsigned int r = g.thread_rank();
  const unsigned int s = g.size();
  for (unsigned int off = 1u; off < s; off <<= 1u) {
    T other = g.shfl_up(val, off);
    if (r >= off) val = op(other, val);
  }
  return val;
}

template <unsigned int Size, typename ParentT, typename T, typename Op = plus<T>>
static __device__ __forceinline__ T exclusive_scan(const thread_block_tile<Size, ParentT>& g, T val, Op&& op = Op()) {
  T inc = inclusive_scan(g, val, op);
  T prev = g.shfl_up(inc, 1u);
  return (g.thread_rank() == 0u) ? T{} : prev;
}

template <typename T, typename Op = plus<T>>
static __device__ __forceinline__ T exclusive_scan(const coalesced_group& g, T val, Op&& op = Op()) {
  T inc = inclusive_scan(g, val, op);
  T prev = g.shfl_up(inc, 1u);
  return (g.thread_rank() == 0u) ? T{} : prev;
}

#endif // defined(__CUDA__) && defined(__clang__)

} // namespace cooperative_groups
#endif // defined(__cplusplus)

#endif // MVCC_COOPERATIVE_GROUPS_REDUCE_H
