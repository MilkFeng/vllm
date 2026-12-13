// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
constexpr int kWide = 8;
constexpr int kHidden = 2048;
constexpr int kTop = 8;
constexpr unsigned kWarp = 0xffffffffu;
constexpr int kMaxRows = 4096;
constexpr int kVectors = kHidden * sizeof(__nv_bfloat16) / sizeof(uint4);

struct alignas(128) PrefillBox {
  uint4 hidden[kMaxRows][kVectors];
  int32_t ids[kMaxRows][kTop];
  float weights[kMaxRows][kTop];
  uint64_t epoch[2][kWide];
  uint32_t signature[2][kWide];
};

// One writer per source slice. Entry and completion have distinct flags
// so a new round cannot overtake a peer reading the previous slot.
__global__ void prefill_barrier(PrefillBox* shared, int rank, int phase,
                                uint64_t round, uint32_t signature) {
  int lane = threadIdx.x;
  if (lane == 0) {
    shared->signature[phase][rank] = signature;
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :
                 : "l"(&shared->epoch[phase][rank]), "l"(round)
                 : "memory");
  }
  if (lane < kWide) {
    auto start = clock64();
    for (;;) {
      uint64_t value;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(value)
                   : "l"(&shared->epoch[phase][lane])
                   : "memory");
      if (value == round) break;
      if (value > round || clock64() - start > 15000000000ULL) asm("trap;");
      __nanosleep(128);
    }
    if (shared->signature[phase][lane] != signature) asm("trap;");
  }
}

__global__ void prefill_stage(PrefillBox* shared, int offset, int rank,
                              const uint4* x, const int32_t* ids,
                              const float* weights) {
  int t = blockIdx.x;
  int row = offset + t;
  int i = threadIdx.x;
  int lane = i & 31;
  int id = lane < kTop ? ids[t * kTop + lane] : -1;
  if (id < -1 || id >= 256) asm("trap;");
  unsigned mask = __reduce_or_sync(kWarp, id < 0 ? 0u : 1u << (id / 32));
  if (mask & ~(1u << rank))
    shared->hidden[row][i] = x[t * kVectors + i];
  if (i < kTop) {
    shared->ids[row][i] = ids[t * kTop + i];
    shared->weights[row][i] = weights[t * kTop + i];
  }
}

// Read each remote activation at most once. Keep exact IDs, weights, M and
// slot order even for the rows Marlin will skip on this rank.
__global__ void prefill_pull(const PrefillBox* shared, int rank, int offset,
                             int n, const uint4* x, uint4* out, int32_t* ids,
                             float* weights) {
  int row = blockIdx.x;
  int i = threadIdx.x;
  __shared__ unsigned mask;
  if (i < 32) {
    int id = i < kTop ? shared->ids[row][i] : -1;
    unsigned bits = __reduce_or_sync(kWarp, id < 0 ? 0u : 1u << (id / 32));
    if (i == 0) mask = bits;
    if (i < kTop) {
      ids[row * kTop + i] = id;
      weights[row * kTop + i] = shared->weights[row][i];
    }
  }
  __syncthreads();
  uint4 v = make_uint4(0, 0, 0, 0);
  if (mask & (1u << rank)) {
    int t = row - offset;
    v = t >= 0 && t < n ? x[t * kVectors + i] : shared->hidden[row][i];
  }
  out[row * kVectors + i] = v;
}
}  // namespace

extern "C" size_t prefill_size() { return sizeof(PrefillBox); }

extern "C" const char* prefill_pull8(
    cudaStream_t stream, void* buffer, uint64_t round, uint32_t signature,
    int rank, int offset, int n, int total, const uint4* x, const int32_t* ids,
    const float* weights, uint4* out, int32_t* out_ids, float* out_weights) {
  auto* shared = static_cast<PrefillBox*>(buffer);
  if (offset < 0 || n < 0 || offset + n > total || total > kMaxRows)
    return "Invalid EP8 prefill layout";
  prefill_barrier<<<1, 32, 0, stream>>>(shared, rank, 0, round, signature);
  if (n)
    prefill_stage<<<n, kVectors, 0, stream>>>(shared, offset, rank, x, ids, weights);
  prefill_barrier<<<1, 32, 0, stream>>>(shared, rank, 1, round, signature);
  prefill_pull<<<total, kVectors, 0, stream>>>(shared, rank, offset, n, x, out,
                                               out_ids, out_weights);
  auto err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
