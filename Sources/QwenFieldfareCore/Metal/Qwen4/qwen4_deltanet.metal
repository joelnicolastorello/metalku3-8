#include <metal_stdlib>
using namespace metal;

struct Qwen4DeltaNetParams {
    uint conv_channels;
    uint key_heads;
    uint value_heads;
    uint head_dim;
    float eps;
    uint padding0;
    uint padding1;
    uint padding2;
};

kernel void qwen4_conv_step(
    device const float* input               [[buffer(0)]],
    device float* state                     [[buffer(1)]],
    device const bfloat* weight             [[buffer(2)]],
    device float* output                    [[buffer(3)]],
    constant Qwen4DeltaNetParams& p         [[buffer(4)]],
    uint channel                            [[thread_position_in_grid]]
) {
    if (channel >= p.conv_channels) {
        return;
    }
    device float* history = state + channel * 3u;
    device const bfloat* taps = weight + channel * 4u;
    const float s0 = history[0];
    const float s1 = history[1];
    const float s2 = history[2];
    const float x = input[channel];
    history[0] = s1;
    history[1] = s2;
    history[2] = x;
    const float acc = fma(s0, float(taps[0]), fma(s1, float(taps[1]), fma(s2, float(taps[2]), x * float(taps[3]))));
    output[channel] = acc / (1.0f + exp(-acc));
}

kernel void qwen4_deltanet_step(
    device const float* conv_out            [[buffer(0)]],
    device const float* z                   [[buffer(1)]],
    device const float* a                   [[buffer(2)]],
    device const float* b                   [[buffer(3)]],
    device const bfloat* a_log              [[buffer(4)]],
    device const bfloat* dt_bias            [[buffer(5)]],
    device float* recurrent_state           [[buffer(6)]],
    device const bfloat* norm_weight        [[buffer(7)]],
    device float* output                    [[buffer(8)]],
    constant Qwen4DeltaNetParams& p         [[buffer(9)]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint threads                            [[threads_per_threadgroup]],
    uint head                               [[threadgroup_position_in_grid]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint simdgroups                         [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 shared_q[32];
    threadgroup float4 shared_k[32];
    threadgroup float shared_core[128];
    threadgroup float shared_scale;

    const uint dim = p.head_dim;
    const uint key_dim = p.key_heads * dim;
    const uint source_head = head / (p.value_heads / p.key_heads);
    if (simd_index == 0) {
        const float4 q = reinterpret_cast<device const float4*>(conv_out + source_head * dim)[lane];
        const float4 k = reinterpret_cast<device const float4*>(conv_out + key_dim + source_head * dim)[lane];
        const float q_total = simd_sum(dot(q, q));
        const float k_total = simd_sum(dot(k, k));
        shared_q[lane] = q * (rsqrt(q_total + 1e-6f) * rsqrt(float(dim)));
        shared_k[lane] = k * rsqrt(k_total + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b[head]));
    const float shifted = a[head] + float(dt_bias[head]);
    const float softplus = shifted > 20.0f ? shifted : log(1.0f + exp(shifted));
    const float decay = exp(-exp(float(a_log[head])) * softplus);
    const float4 k = shared_k[lane];
    const float4 q = shared_q[lane];
    device const float* values = conv_out + 2u * key_dim + head * dim;

    for (uint r = simd_index; r < dim; r += simdgroups) {
        device float4* row = reinterpret_cast<device float4*>(recurrent_state + (head * dim + r) * dim);
        float4 s = row[lane] * decay;
        const float memory = simd_sum(dot(s, k));
        s = fma(k, float4((values[r] - memory) * beta), s);
        row[lane] = s;
        const float core = simd_sum(dot(s, q));
        if (lane == 0) {
            shared_core[r] = core;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float4 c = reinterpret_cast<threadgroup const float4*>(shared_core)[lane];
        const float total = simd_sum(dot(c, c));
        if (lane == 0) {
            shared_scale = rsqrt(total / float(dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < dim; r += threads) {
        const uint index = head * dim + r;
        const float gate = 1.0f / (1.0f + exp(-z[index]));
        output[index] = shared_core[r] * shared_scale * float(norm_weight[r]) * gate;
    }
}
