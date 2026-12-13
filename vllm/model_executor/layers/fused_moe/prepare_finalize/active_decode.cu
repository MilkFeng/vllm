// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <chrono>
#include <cstdint>

namespace {
constexpr int kRanks = 4;
constexpr int kWords = 27;
constexpr unsigned kWarp = 0xffffffffu;

// One lane per token. Keep the same wire format as the generic planner.
__device__ void summarize(const int32_t* ids, int64_t* packet, int n, int k,
                          int experts, int rank, int64_t step,
                          int64_t signature, int capability) {
  int lane = threadIdx.x;
  unsigned mask = 0;
  bool bad = false;
  if (lane < n) {
    for (int slot = 0; slot < k; ++slot) {
      int id = ids[lane * k + slot];
      if (id >= 0 && id < experts) {
        mask |= 1u << (id / (experts / kRanks));
      } else if (id != -1) {
        bad = true;
      }
    }
  }
  int remote = 0;
  for (int peer = 0; peer < kRanks; ++peer) {
    int count = __popc(__ballot_sync(kWarp, mask & (1u << peer)));
    if (lane == 0) packet[16 + peer] = count;
    if (peer != rank) remote += count;
  }
  for (int degree = 0; degree <= kRanks; ++degree) {
    int count =
        __popc(__ballot_sync(kWarp, lane < n && __popc(mask) == degree));
    if (lane == 0) packet[20 + degree] = count;
  }
  int invalid = __any_sync(kWarp, bad);
  if (lane == 0) {
    packet[0] = signature;
    packet[1] = step;
    packet[15] = capability;
    packet[25] = remote;
    packet[26] = invalid;
  }
}

__global__ void pack(const int32_t* ids, int64_t* packet, int n, int k,
                     int experts, int rank, int64_t step, int64_t signature,
                     int capability) {
  summarize(ids, packet, n, k, experts, rank, step, signature, capability);
}

int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

extern "C" const char* exchange_decode(cudaStream_t stream, ncclComm_t comm,
                                       const int32_t* ids, int64_t* packet,
                                       int64_t* received, int64_t* host, int n,
                                       int k, int experts, int rank,
                                       int64_t step, int64_t signature,
                                       int capability) {
  if (n > 32 || experts <= 0 || experts % kRanks != 0)
    return "invalid EP4 decode dimensions";
  pack<<<1, 32, 0, stream>>>(ids, packet, n, k, experts, rank, step, signature,
                             capability);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return cudaGetErrorString(status);
  auto start = now_ns();
  auto rc = ncclAllGather(packet, received, kWords, ncclInt64, comm, stream);
  if (rc != ncclSuccess) return ncclGetErrorString(rc);
  auto wait = now_ns();
  constexpr size_t words = kWords * kRanks;
  status = cudaMemcpyAsync(host, received, words * sizeof(int64_t),
                           cudaMemcpyDeviceToHost, stream);
  if (status != cudaSuccess) return cudaGetErrorString(status);
  status = cudaStreamSynchronize(stream);
  if (status != cudaSuccess) return cudaGetErrorString(status);
  auto end = now_ns();
  host[words] = end - start;
  host[words + 1] = end - wait;
  return nullptr;
}

// In a one-edge dispatch the source and destination already agree on the
// number, type and order of these three contiguous fields.
extern "C" const char* transfer_decode(cudaStream_t stream, ncclComm_t comm,
                                       void* x, void* ids, void* weights,
                                       int64_t elements, int64_t slots,
                                       int peer, int sending) {
  auto result = ncclGroupStart();
  if (result != ncclSuccess) return ncclGetErrorString(result);
  auto submit = [&](void* ptr, int64_t count, ncclDataType_t type) {
    if (result != ncclSuccess) return;
    result = sending ? ncclSend(ptr, count, type, peer, comm, stream)
                     : ncclRecv(ptr, count, type, peer, comm, stream);
  };
  submit(x, elements, ncclBfloat16);
  submit(ids, slots, ncclInt32);
  submit(weights, slots, ncclFloat32);
  auto end = ncclGroupEnd();
  if (result != ncclSuccess) return ncclGetErrorString(result);
  return end == ncclSuccess ? nullptr : ncclGetErrorString(end);
}

namespace {
constexpr int kHidden = 2048;
constexpr int kTop = 8;

struct Token {
  __nv_bfloat16 x[kHidden];
  int32_t ids[kTop];
  float weights[kTop];
};

struct alignas(128) Mailbox {
  int64_t headers[2][kRanks][kWords];
  uint64_t arrived[2][kRanks];
  Token token;
  uint64_t ready;
  __nv_bfloat16 result[2][kHidden];
  uint64_t done[2];
};

__device__ void publish(uint64_t* flag, uint64_t step) {
  __syncthreads();
  if (!threadIdx.x) {
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :
                 : "l"(flag), "l"(step)
                 : "memory");
  }
}

__device__ void await_step(const uint64_t* flag, uint64_t step) {
  if (!threadIdx.x) {
    auto start = clock64();
    for (;;) {
      uint64_t value;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(value)
                   : "l"(flag)
                   : "memory");
      if (value == step) break;
      // Abort the batch on a missing or out-of-order peer.
      if (value > step || clock64() - start > 15000000000ULL) asm("trap;");
      __nanosleep(64);
    }
  }
  __syncthreads();
}

struct Peers {
  Mailbox* box[kRanks];
};

// A peer may start the next round while we're still reading this one.
// The second slot cannot be recycled until all peers have published again.
__global__ void gather_headers(Peers peers, uint64_t round, const int32_t* ids,
                               int64_t* packet, int64_t* host, int n, int k,
                               int experts, int rank, int64_t step,
                               int64_t signature, int capability) {
  int slot = round & 1;
  int i = threadIdx.x;
  if (ids) {
    summarize(ids, packet, n, k, experts, rank, step, signature, capability);
    __syncwarp();
  }
  if (i < kWords) {
    for (int r = 0; r < kRanks; ++r)
      peers.box[r]->headers[slot][rank][i] = packet[i];
  }
  auto self = peers.box[rank];
  for (int r = 0; r < kRanks; ++r)
    publish(&peers.box[r]->arrived[slot][rank], round);
  for (int r = 0; r < kRanks; ++r) {
    await_step(&self->arrived[slot][r], round);
    if (i < kWords) host[r * kWords + i] = self->headers[slot][r][i];
  }
}

// Each endpoint only touches the two live edges. The next round's metadata
// rendezvous precedes any reuse of this layer's mailbox.
__global__ void dispatch(Mailbox* a, Mailbox* b, uint64_t step, int src,
                         const __nv_bfloat16* x, const int32_t* ids,
                         const float* weights, __nv_bfloat16* out,
                         int32_t* out_ids, float* out_weights) {
  const bool sending = b != nullptr;
  if (!sending) await_step(&a->ready, step);
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    __nv_bfloat16 v = sending ? x[i] : a->token.x[i];
    if (sending) {
      a->token.x[i] = v;
      b->token.x[i] = v;
    }
    for (int r = 0; r < kRanks; ++r)
      out[r * kHidden + i] = r == src ? v : __float2bfloat16(0.f);
  }
  int i = threadIdx.x;
  if (i < kTop) {
    int id = sending ? ids[i] : a->token.ids[i];
    float w = sending ? weights[i] : a->token.weights[i];
    if (sending) {
      a->token.ids[i] = b->token.ids[i] = id;
      a->token.weights[i] = b->token.weights[i] = w;
    }
    for (int r = 0; r < kRanks; ++r) {
      out_ids[r * kTop + i] = r == src ? id : -1;
      out_weights[r * kTop + i] = r == src ? w : 0.f;
    }
  }
  if (sending) {
    publish(&a->ready, step);
    publish(&b->ready, step);
  }
}

__global__ void combine(Mailbox* box, uint64_t step, int index,
                        const __nv_bfloat16* partial, __nv_bfloat16* out) {
  if (index < 0) {
    await_step(&box->done[0], step);
    await_step(&box->done[1], step);
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
      auto pair = __hadd(box->result[0][i], box->result[1][i]);
      out[i] = partial ? __hadd(pair, partial[i]) : pair;
    }
  } else {
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
      box->result[index][i] = partial[i];
      out[i] = __float2bfloat16(0.f);
    }
    publish(&box->done[index], step);
  }
}
}  // namespace

extern "C" size_t mailbox_size() { return sizeof(Mailbox); }

extern "C" const char* gather_trio(cudaStream_t stream, void** boxes,
                                   uint64_t round, const int32_t* ids,
                                   int64_t* packet, int64_t* host, int n, int k,
                                   int experts, int rank, int64_t step,
                                   int64_t signature, int capability) {
  Peers peers;
  for (int i = 0; i < kRanks; ++i)
    peers.box[i] = static_cast<Mailbox*>(boxes[i]);
  auto start = now_ns();
  gather_headers<<<1, 32, 0, stream>>>(peers, round, ids, packet, host, n, k,
                                       experts, rank, step, signature,
                                       capability);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return cudaGetErrorString(status);
  auto wait = now_ns();
  status = cudaStreamSynchronize(stream);
  if (status != cudaSuccess) return cudaGetErrorString(status);
  auto end = now_ns();
  host[kWords * kRanks] = end - start;
  host[kWords * kRanks + 1] = end - wait;
  return nullptr;
}

extern "C" void close_peer(void* ptr) { cudaIpcCloseMemHandle(ptr); }

extern "C" const char* dispatch_trio(cudaStream_t stream, uint64_t step,
                                     int src, void* a, void* b,
                                     const __nv_bfloat16* x, const int32_t* ids,
                                     const float* weights, __nv_bfloat16* out,
                                     int32_t* out_ids, float* out_weights) {
  dispatch<<<1, 512, 0, stream>>>(static_cast<Mailbox*>(a),
                                  static_cast<Mailbox*>(b), step, src, x, ids,
                                  weights, out, out_ids, out_weights);
  auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* combine_trio(cudaStream_t stream, uint64_t step, int src,
                                    void* box, int index,
                                    const __nv_bfloat16* partial,
                                    __nv_bfloat16* out) {
  if (partial) partial += src * kHidden;
  combine<<<1, 512, 0, stream>>>(static_cast<Mailbox*>(box), step, index,
                                 partial, out);
  auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

namespace {
constexpr int kWide = 8;

struct alignas(128) WideBox {
  uint64_t route[2][kWide];
  uint64_t epoch[2][kWide];
  Token token;
  uint64_t ready;
  __nv_bfloat16 result[kWide][kHidden];
  uint64_t done[kWide];
};

struct WidePeers {
  WideBox* box[kWide];
};

// Each source publishes a signature and one destination mask. A null input
// advertises an unsupported shape and forces all peers onto the native path.
__global__ void routes8(WidePeers peers, uint64_t round, uint64_t signature,
                        int rank, const int32_t* ids, uint64_t* host) {
  int lane = threadIdx.x;
  unsigned bits = 0;
  if (!ids) {
    bits = 256;
  } else if (lane < kTop) {
    int id = ids[lane];
    bits = id == -1 ? 0 : (unsigned(id) < 256 ? 1u << (id / 32) : 512u);
  }
  unsigned mask = __reduce_or_sync(kWarp, bits);
  int slot = round & 1;
  if (lane < kWide) {
    auto* remote = peers.box[lane];
    remote->route[slot][rank] = (signature << 32) | mask;
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 : : "l"(&remote->epoch[slot][rank]), "l"(round) : "memory");
  }
  auto* local = peers.box[rank];
  for (int r = 0; r < kWide; ++r) await_step(&local->epoch[slot][r], round);
  if (lane < kWide) host[lane] = local->route[slot][lane];
}

__global__ void dispatch8(WidePeers peers, uint64_t step, int src, int rank,
                          unsigned mask, const __nv_bfloat16* x,
                          const int32_t* ids, const float* weights,
                          __nv_bfloat16* out, int32_t* out_ids, float* out_w) {
  auto* local = peers.box[rank];
  if (rank != src) await_step(&local->ready, step);
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    auto v = rank == src ? x[i] : local->token.x[i];
    if (rank == src) {
      for (int r = 0; r < kWide; ++r)
        if (r != src && (mask & (1u << r))) peers.box[r]->token.x[i] = v;
    }
    for (int r = 0; r < kWide; ++r)
      out[r*kHidden+i] = r == src ? v : __float2bfloat16(0.f);
  }
  int i = threadIdx.x;
  if (i < kTop) {
    int id = rank == src ? ids[i] : local->token.ids[i];
    float w = rank == src ? weights[i] : local->token.weights[i];
    if (rank == src) {
      for (int r = 0; r < kWide; ++r) {
        if (r != src && (mask & (1u << r))) {
          peers.box[r]->token.ids[i] = id;
          peers.box[r]->token.weights[i] = w;
        }
      }
    }
    for (int r = 0; r < kWide; ++r) {
      out_ids[r*kTop+i] = r == src ? id : -1;
      out_w[r*kTop+i] = r == src ? w : 0.f;
    }
  }
  if (rank == src) {
    for (int r = 0; r < kWide; ++r)
      if (r != src && (mask & (1u << r))) publish(&peers.box[r]->ready, step);
  }
}

__global__ void combine8(WideBox* box, uint64_t step, int src, int rank,
                         unsigned mask, const __nv_bfloat16* partial,
                         __nv_bfloat16* out) {
  if (rank != src) {
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
      box->result[rank][i] = partial[src*kHidden+i];
      out[i] = __float2bfloat16(0.f);
    }
    publish(&box->done[rank], step);
    return;
  }
  for (int r = 0; r < kWide; ++r)
    if (r != src && (mask & (1u << r))) await_step(&box->done[r], step);
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    // Reproduce the qualified BF16 ring, including zero contributions.
    __nv_bfloat16 sum = __float2bfloat16(0.f);
    for (int j = 1; j <= kWide; ++j) {
      int r = (src+j) % kWide;
      __nv_bfloat16 v = __float2bfloat16(0.f);
      if (mask & (1u << r))
        v = r == src ? partial[src*kHidden+i] : box->result[r][i];
      sum = __hadd(sum, v);
    }
    out[i] = sum;
  }
}
} // namespace

extern "C" size_t wide_size() { return sizeof(WideBox); }

extern "C" const char* exchange8(cudaStream_t stream, void** boxes, uint64_t round,
                                 uint64_t signature, int rank, const int32_t* ids,
                                 uint64_t* host) {
  WidePeers peers;
  for (int i=0; i<kWide; ++i) peers.box[i] = static_cast<WideBox*>(boxes[i]);
  routes8<<<1,32,0,stream>>>(peers,round,signature,rank,ids,host);
  auto status = cudaGetLastError();
  if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* send8(cudaStream_t stream, void** boxes, uint64_t step,
                             int src, int rank, unsigned mask, const __nv_bfloat16* x,
                             const int32_t* ids, const float* weights,
                             __nv_bfloat16* out, int32_t* out_ids, float* out_w) {
  WidePeers peers;
  for (int i=0; i<kWide; ++i) peers.box[i] = static_cast<WideBox*>(boxes[i]);
  dispatch8<<<1,512,0,stream>>>(peers,step,src,rank,mask,x,ids,weights,out,out_ids,out_w);
  auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* return8(cudaStream_t stream, void** boxes, uint64_t step,
                               int src, int rank, unsigned mask,
                               const __nv_bfloat16* partial, __nv_bfloat16* out) {
  combine8<<<1,512,0,stream>>>(static_cast<WideBox*>(boxes[src]),step,src,rank,mask,partial,out);
  auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// Run the same routing and transport protocol in one host call. The caller
// still owns the native AG/RS fallback and the per-layer expert invocation.
extern "C" const char* prepare8(
    cudaStream_t stream, void** boxes, uint64_t round, uint64_t step,
    uint32_t signature, int rank, const __nv_bfloat16* x, const int32_t* ids,
    const float* weights, __nv_bfloat16* out, int32_t* out_ids, float* out_w,
    uint64_t* host) {
  auto error = exchange8(stream, boxes, round, signature, rank, ids, host);
  if (error) return error;
  int src = -1, sources = 0;
  uint32_t mask = 0;
  bool supported = true;
  for (int r = 0; r < kWide; ++r) {
    if (host[r] >> 32 != signature) return "EP8 layer or round mismatch";
    auto bits = static_cast<uint32_t>(host[r]);
    if (bits & 512) return "EP8 invalid expert ID";
    if (bits & 256) supported = false;
    if (bits) {
      ++sources;
      src = r;
      mask = bits;
    }
  }
  host[kWide] = 0;
  if (!supported || sources != 1 || (mask | (1u << src)) == 255) return nullptr;
  host[kWide] = (static_cast<uint64_t>(src) << 8) | mask;
  if (rank != src && !(mask & (1u << rank))) return nullptr;
  return send8(stream, boxes, step, src, rank, mask, x, ids, weights, out, out_ids, out_w);
}
