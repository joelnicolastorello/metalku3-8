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
    uint r                                  [[thread_position_in_threadgroup]],
    uint head                               [[threadgroup_position_in_grid]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared_q[128];
    threadgroup float shared_k[128];
    threadgroup float partial[8];

    const uint dim = p.head_dim;
    const uint key_dim = p.key_heads * dim;
    const uint source_head = head / (p.value_heads / p.key_heads);
    const float qv = conv_out[source_head * dim + r];
    const float kv = conv_out[key_dim + source_head * dim + r];
    const float vv = conv_out[2u * key_dim + head * dim + r];

    const float q_squares = simd_sum(qv * qv);
    const float k_squares = simd_sum(kv * kv);
    if (lane == 0) {
        partial[simd_index * 2u] = q_squares;
        partial[simd_index * 2u + 1u] = k_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const uint simdgroups = dim / 32u;
        const float q_total = simd_sum(lane < simdgroups ? partial[lane * 2u] : 0.0f);
        const float k_total = simd_sum(lane < simdgroups ? partial[lane * 2u + 1u] : 0.0f);
        if (lane == 0) {
            partial[0] = rsqrt(q_total + 1e-6f) * rsqrt(float(dim));
            partial[1] = rsqrt(k_total + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    shared_q[r] = qv * partial[0];
    shared_k[r] = kv * partial[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b[head]));
    const float shifted = a[head] + float(dt_bias[head]);
    const float softplus = shifted > 20.0f ? shifted : log(1.0f + exp(shifted));
    const float decay = exp(-exp(float(a_log[head])) * softplus);

    device float4* row = reinterpret_cast<device float4*>(recurrent_state + (head * dim + r) * dim);
    threadgroup const float4* k4 = reinterpret_cast<threadgroup const float4*>(shared_k);
    threadgroup const float4* q4 = reinterpret_cast<threadgroup const float4*>(shared_q);
    const uint quads = dim / 4u;
    float memory = 0.0f;
    for (uint c = 0; c < quads; ++c) {
        const float4 s = row[c] * decay;
        row[c] = s;
        memory += dot(s, k4[c]);
    }
    const float4 delta = float4((vv - memory) * beta);
    float core = 0.0f;
    for (uint c = 0; c < quads; ++c) {
        const float4 s = fma(k4[c], delta, row[c]);
        row[c] = s;
        core += dot(s, q4[c]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float core_squares = simd_sum(core * core);
    if (lane == 0) {
        partial[simd_index] = core_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const float total = simd_sum(lane < dim / 32u ? partial[lane] : 0.0f);
        if (lane == 0) {
            partial[0] = rsqrt(total / float(dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint index = head * dim + r;
    const float gate = 1.0f / (1.0f + exp(-z[index]));
    output[index] = core * partial[0] * float(norm_weight[r]) * gate;
}
