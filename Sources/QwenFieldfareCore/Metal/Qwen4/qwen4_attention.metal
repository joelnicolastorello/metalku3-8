#include <metal_stdlib>
using namespace metal;

struct Qwen4AttentionParams {
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint max_positions;
    float eps;
    float rope_theta;
    float scale;
};

struct Qwen4StepState {
    uint position;
    uint token;
    uint padding0;
    uint padding1;
};

kernel void qwen4_qk_norm_rope(
    device const float* q_projection        [[buffer(0)]],
    device const float* k_projection        [[buffer(1)]],
    device const float* v_projection        [[buffer(2)]],
    device const bfloat* q_norm             [[buffer(3)]],
    device const bfloat* k_norm             [[buffer(4)]],
    device float* queries                   [[buffer(5)]],
    device float* key_cache                 [[buffer(6)]],
    device float* value_cache               [[buffer(7)]],
    constant Qwen4AttentionParams& p        [[buffer(8)]],
    device const Qwen4StepState& step       [[buffer(9)]],
    uint head                               [[threadgroup_position_in_grid]],
    uint d                                  [[thread_position_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    threadgroup float normalized[512];
    const uint dim = p.head_dim;
    const bool is_query = head < p.query_heads;
    const uint kv_head = head - p.query_heads;
    const uint position = step.position;

    if (!is_query && kv_head >= p.kv_heads) {
        const uint value_head = kv_head - p.kv_heads;
        value_cache[(value_head * p.max_positions + position) * dim + d] = v_projection[value_head * dim + d];
        return;
    }

    const float value = is_query ? q_projection[head * dim * 2u + d] : k_projection[kv_head * dim + d];
    const float squares = simd_sum(value * value);
    if (lane == 0) {
        partial[simd_index] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float total = simd_sum(lane < dim / 32u ? partial[lane] : 0.0f);
        if (lane == 0) {
            partial[0] = rsqrt(total / float(dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float weight = is_query ? float(q_norm[d]) : float(k_norm[d]);
    normalized[d] = value * partial[0] * weight;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float result = normalized[d];
    const uint half_rotary = p.rotary_dim / 2u;
    if (d < p.rotary_dim) {
        const uint pair = d % half_rotary;
        const float inverse_frequency = precise::pow(p.rope_theta, -float(2u * pair) / float(p.rotary_dim));
        const float angle = float(position) * inverse_frequency;
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float first = normalized[pair];
        const float second = normalized[pair + half_rotary];
        result = d < half_rotary ? first * c - second * s : first * s + second * c;
    }
    if (is_query) {
        queries[head * dim + d] = result;
    } else {
        key_cache[(kv_head * p.max_positions + position) * dim + d] = result;
    }
}

kernel void qwen4_attention_decode(
    device const float* queries             [[buffer(0)]],
    device const float* key_cache           [[buffer(1)]],
    device const float* value_cache         [[buffer(2)]],
    device const float* q_projection        [[buffer(3)]],
    device float* output                    [[buffer(4)]],
    constant Qwen4AttentionParams& p        [[buffer(5)]],
    device const Qwen4StepState& step       [[buffer(6)]],
    uint head                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint threads                            [[threads_per_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float query[512];
    threadgroup float scores[2048];
    threadgroup float partial[32];
    const uint dim = p.head_dim;
    const uint length = step.position + 1u;
    const uint kv_head = head / (p.query_heads / p.kv_heads);
    device const float* keys = key_cache + kv_head * p.max_positions * dim;
    device const float* values = value_cache + kv_head * p.max_positions * dim;
    const uint simdgroups = threads / 32u;

    for (uint d = tid; d < dim; d += threads) {
        query[d] = queries[head * dim + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint t = tid; t < length; t += threads) {
        device const float4* key4 = reinterpret_cast<device const float4*>(keys + t * dim);
        threadgroup const float4* query4 = reinterpret_cast<threadgroup const float4*>(query);
        float acc = 0.0f;
        for (uint c = 0; c < dim / 4u; ++c) {
            acc += dot(key4[c], query4[c]);
        }
        acc *= p.scale;
        scores[t] = acc;
        local_max = max(local_max, acc);
    }
    local_max = simd_max(local_max);
    if (lane == 0) {
        partial[simd_index] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float overall = simd_max(lane < simdgroups ? partial[lane] : -INFINITY);
        if (lane == 0) {
            partial[0] = overall;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint t = tid; t < length; t += threads) {
        const float e = exp(scores[t] - maximum);
        scores[t] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) {
        partial[simd_index] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float total = simd_sum(lane < simdgroups ? partial[lane] : 0.0f);
        if (lane == 0) {
            partial[0] = 1.0f / total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = partial[0];

    for (uint d = tid; d < dim; d += threads) {
        float acc = 0.0f;
        for (uint t = 0; t < length; ++t) {
            acc = fma(scores[t], values[t * dim + d], acc);
        }
        const float gate = q_projection[head * dim * 2u + dim + d];
        output[head * dim + d] = acc * inverse / (1.0f + exp(-gate));
    }
}
