#include <metal_stdlib>
using namespace metal;

struct Qwen4PLEParams {
    uint hidden;
    uint streams;
    uint state_length;
    uint dilation;
};

kernel void qwen4_ple_gate(
    device const float* key                 [[buffer(0)]],
    device const float* query               [[buffer(1)]],
    device const float* value               [[buffer(2)]],
    device float* gated                     [[buffer(3)]],
    constant Qwen4PLEParams& p              [[buffer(4)]],
    uint stream                             [[threadgroup_position_in_grid]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint threads                            [[threads_per_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    const uint base = stream * p.hidden;
    float acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += threads) {
        acc = fma(key[base + i], query[base + i], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[simd_index] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float total = simd_sum(lane < threads / 32u ? partial[lane] : 0.0f);
        if (lane == 0) {
            const float score = total * rsqrt(float(p.hidden));
            const float shaped = sqrt(max(abs(score), 1e-6f)) * sign(score);
            partial[0] = 1.0f / (1.0f + exp(-shaped));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = partial[0];
    for (uint i = tid; i < p.hidden; i += threads) {
        gated[base + i] = gate * value[i];
    }
}

kernel void qwen4_ple_conv_add(
    device float* hyper                     [[buffer(0)]],
    device const float* gated               [[buffer(1)]],
    device const float* conv_input          [[buffer(2)]],
    device float* state                     [[buffer(3)]],
    device const bfloat* weight             [[buffer(4)]],
    constant Qwen4PLEParams& p              [[buffer(5)]],
    uint channel                            [[thread_position_in_grid]]
) {
    if (channel >= p.hidden * p.streams) {
        return;
    }
    device float* history = state + channel * p.state_length;
    device const bfloat* taps = weight + channel * 4u;
    const float x = conv_input[channel];
    float acc = x * float(taps[3]);
    for (uint j = 0; j < 3u; ++j) {
        acc = fma(history[j * p.dilation], float(taps[j]), acc);
    }
    for (uint j = 0; j + 1u < p.state_length; ++j) {
        history[j] = history[j + 1u];
    }
    history[p.state_length - 1u] = x;
    hyper[channel] += gated[channel] + acc / (1.0f + exp(-acc));
}
