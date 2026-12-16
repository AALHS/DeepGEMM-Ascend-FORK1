#pragma once

#include <deep_gemm/simd/mega_compressor_group_decode.hpp>

namespace deep_gemm::mega_compressor {

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void decode_b16_group_vf(
    __ubuf__ const Args* a, __ubuf__ const DecodeGroupPlan* p, uint32_t slot0) {
    const uint32_t thread = threadIdx.x;
    const uint32_t first = 1 - p->start % 2;
    const uint32_t groups = (p->start % 2 + p->used) / 2;
    const uint32_t completed = groups ? first + 2 * (groups - 1) + 1 : 0;
    const auto scratch = reinterpret_cast<__gm__ const float*>(a->scratch);
    const auto ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(p->state_block) * a->state_stride;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;

    if (p->group < groups) {
        const uint32_t t = first + 2 * p->group;
        // A one-token window reads history. A two-token window gets its
        // predecessor from scratch and clears its non-emitting output row.
        const uint32_t span = t == 0 ? 1 : 2;
        const uint32_t offset = t + 1 - span;
        short_decode<8, 2, RecordBytes, RotaryDim, Neox>(
            a, p->begin + offset, span, span, p->start + offset, scratch, ring, kv_offset);
    }
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(a->out);
    for (uint32_t t = completed + p->group; t < p->length; t += p->groups_per_request) {
        const auto row = out + uint64_t(p->begin + t) * kHeadDim;
        #pragma unroll
        for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads) row[c] = __float2bfloat16_rn(0.f);
    }
    // With ring_size > 6, none of the six slots aliases the history at
    // start - 1. Each group owns two slots, including non-emitting tokens.
    static_assert(kEpilogueThreads == 256 && 2 * kHeadDim == 4 * kEpilogueThreads && sizeof(FourFloats) == 16);
    const bool aligned = ((a->scratch | a->state) & 15u) == 0 && (a->state_stride & 3u) == 0;
    // The second slot is three rows later, so it can wrap at most once.
    const uint32_t next = slot0 + 3;
    const uint32_t slot1 = next >= a->ring_size ? next - a->ring_size : next;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t t = p->group + i * 3;
        if (t >= p->used) continue;
        const uint32_t slot = i == 0 ? slot0 : slot1;
        const auto src = scratch + uint64_t(p->begin + t) * (2 * kHeadDim);
        const auto dst = ring + uint64_t(slot) * (2 * kHeadDim);
        if (aligned) {
            // Gate-first storage swaps the two 128-quad halves.
            const auto from = reinterpret_cast<__gm__ const FourFloats*>(src);
            const auto to = reinterpret_cast<__gm__ FourFloats*>(dst);
            to[thread ^ (kv_offset / 4)] = from[thread];
        } else {
            #pragma unroll
            for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads) {
                dst[kv_offset + c] = src[c];
                dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
            }
        }
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_decode_b16_groups(const Args& a, uint32_t sub) {
    constexpr uint32_t groups = 3;
    const uint32_t vector = 2 * asc_get_block_idx() + sub;
    const uint32_t request = vector / groups;
    auto plan = reinterpret_cast<__ubuf__ DecodeGroupPlan*>(kDecodeGroupPlanOffset);
    uint32_t slot0 = 0;
    bool live = request < a.batch;
    if (live) {
        constexpr uint32_t length = 6;
        const uint32_t begin = request * length;
        const int32_t start = reinterpret_cast<__gm__ const int32_t*>(a.starts)[request];
        const uint32_t used = a.used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.used)[request]) : length;
        const auto table = reinterpret_cast<__gm__ const int32_t*>(a.blocks);
        const uint32_t block = used && used <= length ? uint32_t(table[a.blocks_per_token ? begin : request]) : 0;
        live = start >= 0 && used <= length && (!used || block < a.state_blocks);
        if (live) {
            plan->begin = begin;
            plan->length = length;
            plan->used = used;
            plan->start = uint32_t(start);
            plan->state_block = block;
            const uint32_t group = vector % groups;
            plan->group = group;
            slot0 = (uint32_t(start) + group) % a.ring_size;
            plan->groups_per_request = groups;
            copy_prefill_args_to_ub(a);
        }
    }
    // All paired Vector cores consume the original signal, even idle ones.
    // Only argument and scheduler metadata may be touched before this acquire.
    wait_intra_block(PIPE_MTE2, sub, 0);
    if (live) {
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
        notify(projected);
        wait(projected);
        asc_vf_call<decode_b16_group_vf<RecordBytes, RotaryDim, Neox>>(
            cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
            reinterpret_cast<__ubuf__ const DecodeGroupPlan*>(kDecodeGroupPlanOffset), slot0);
        asc_sync_pipe(PIPE_ALL);
    }
}

} // namespace deep_gemm::mega_compressor
