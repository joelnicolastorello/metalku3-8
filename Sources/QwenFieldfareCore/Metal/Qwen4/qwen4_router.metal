#include <metal_stdlib>
using namespace metal;

struct Qwen4RouterParams {
    uint experts;
    uint cols;
    uint top_k;
    uint padding;
};

kernel void qwen4_router_logits(
    device const bfloat* weight             [[buffer(0)]],
    device const float* input               [[buffer(1)]],
    device float* logits                    [[buffer(2)]],
    constant Qwen4RouterParams& p           [[buffer(3)]],
    uint threadgroup_index                  [[threadgroup_position_in_grid]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint simdgroups                         [[simdgroups_per_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint row = threadgroup_index * simdgroups + simd_index;
    if (row >= p.experts) {
        return;
    }
    device const bfloat4* weight_row = reinterpret_cast<device const bfloat4*>(weight + row * p.cols);
    device const float4* input4 = reinterpret_cast<device const float4*>(input);
    float acc = 0.0f;
    for (uint i = lane; i < p.cols / 4u; i += 32u) {
        acc += dot(float4(weight_row[i]), input4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        logits[row] = acc;
    }
}

kernel void qwen4_router_top_k(
    device const float* logits              [[buffer(0)]],
    device uint* indices                    [[buffer(1)]],
    device float* weights                   [[buffer(2)]],
    constant Qwen4RouterParams& p           [[buffer(3)]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint simdgroups                         [[simdgroups_per_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    threadgroup float best_value[32];
    threadgroup uint best_index[32];
    threadgroup uint chosen_index[32];
    threadgroup float chosen_value[32];
    float value = tid < p.experts ? logits[tid] : -INFINITY;
    for (uint k = 0; k < p.top_k; ++k) {
        const float simd_best = simd_max(value);
        const uint candidate = value == simd_best ? tid : 0xFFFFFFFFu;
        const uint simd_best_index = simd_min(candidate);
        if (lane == 0) {
            best_value[simd_index] = simd_best;
            best_index[simd_index] = simd_best_index;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_index == 0) {
            const float group_value = lane < simdgroups ? best_value[lane] : -INFINITY;
            const float overall = simd_max(group_value);
            const uint group_index = lane < simdgroups && group_value == overall ? best_index[lane] : 0xFFFFFFFFu;
            const uint winner = simd_min(group_index);
            if (lane == 0) {
                chosen_index[k] = winner;
                chosen_value[k] = overall;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == chosen_index[k]) {
            value = -INFINITY;
        }
    }
    if (tid == 0) {
        const float top = chosen_value[0];
        float total = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            total += exp(chosen_value[k] - top);
        }
        const float inverse = 1.0f / total;
        for (uint k = 0; k < p.top_k; ++k) {
            indices[k] = chosen_index[k];
            weights[k] = exp(chosen_value[k] - top) * inverse;
        }
    }
}
