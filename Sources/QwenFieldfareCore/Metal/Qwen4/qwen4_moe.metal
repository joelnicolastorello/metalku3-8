#include <metal_stdlib>
using namespace metal;

struct Qwen4QuantPointers {
    device const uchar* weight;
    device const bfloat* scales;
    device const bfloat* biases;
};

struct Qwen4MoeParams {
    uint hidden;
    uint intermediate;
    uint routed;
    uint padding;
};

constant uint qwen4_moe_rows_per_threadgroup = 8;

inline float qwen4_moe_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float qwen4_moe_row(
    Qwen4QuantPointers matrix,
    uint row,
    uint cols,
    device const float* input,
    uint lane
) {
    const uint groups = cols / 64u;
    device const uchar* weight_row = matrix.weight + row * (cols / 2u);
    device const bfloat* scale_row = matrix.scales + row * groups;
    device const bfloat* bias_row = matrix.biases + row * groups;
    float acc = 0.0f;
    for (uint block = 0; block < groups / 4u; ++block) {
        device const uchar* bytes = weight_row + block * 128u + lane * 4u;
        const uint packed = uint(bytes[0]) | (uint(bytes[1]) << 8) | (uint(bytes[2]) << 16) | (uint(bytes[3]) << 24);
        const uint element = block * 256u + lane * 8u;
        const uint g = block * 4u + (lane >> 3);
        float dot = 0.0f;
        float sum = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            const float x = input[element + k];
            dot = fma(float((packed >> (4u * k)) & 0xFu), x, dot);
            sum += x;
        }
        acc += fma(float(scale_row[g]), dot, float(bias_row[g]) * sum);
    }
    return acc;
}

kernel void qwen4_moe_gate_up(
    device const Qwen4QuantPointers* table  [[buffer(0)]],
    device const float* input               [[buffer(1)]],
    device float* activations               [[buffer(2)]],
    device float* shared_coefficient        [[buffer(3)]],
    constant Qwen4MoeParams& p              [[buffer(4)]],
    uint threadgroup_index                  [[threadgroup_position_in_grid]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint experts = p.routed + 1u;
    const uint row_groups = p.intermediate / qwen4_moe_rows_per_threadgroup;
    if (threadgroup_index == experts * row_groups) {
        if (simd_index == 0) {
            const float gate = simd_sum(qwen4_moe_row(table[experts * 3u], 0, p.hidden, input, lane));
            if (lane == 0) {
                shared_coefficient[0] = 1.0f / (1.0f + exp(-gate));
            }
        }
        return;
    }
    const uint expert = threadgroup_index / row_groups;
    const uint row = (threadgroup_index % row_groups) * qwen4_moe_rows_per_threadgroup + simd_index;
    const float gate = simd_sum(qwen4_moe_row(table[expert * 3u], row, p.hidden, input, lane));
    const float up = simd_sum(qwen4_moe_row(table[expert * 3u + 1u], row, p.hidden, input, lane));
    if (lane == 0) {
        activations[expert * p.intermediate + row] = qwen4_moe_silu(gate) * up;
    }
}

kernel void qwen4_moe_down_combine(
    device const Qwen4QuantPointers* table  [[buffer(0)]],
    device const float* activations         [[buffer(1)]],
    device const float* routing_weights     [[buffer(2)]],
    device const float* shared_coefficient  [[buffer(3)]],
    device float* output                    [[buffer(4)]],
    constant Qwen4MoeParams& p              [[buffer(5)]],
    uint threadgroup_index                  [[threadgroup_position_in_grid]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint row = threadgroup_index * qwen4_moe_rows_per_threadgroup + simd_index;
    if (row >= p.hidden) {
        return;
    }
    float total = 0.0f;
    for (uint expert = 0; expert <= p.routed; ++expert) {
        const float coefficient = expert < p.routed ? routing_weights[expert] : shared_coefficient[0];
        const float value = qwen4_moe_row(table[expert * 3u + 2u], row, p.intermediate, activations + expert * p.intermediate, lane);
        total = fma(coefficient, value, total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        output[row] = total;
    }
}
