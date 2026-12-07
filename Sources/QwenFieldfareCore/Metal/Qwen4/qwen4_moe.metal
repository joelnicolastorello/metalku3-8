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
    uint group_size;
    uint gate_group_size;
    uint padding0;
    uint padding1;
    uint padding2;
};

constant uint qwen4_moe_rows_per_threadgroup = 8;

inline float qwen4_moe_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float qwen4_moe_row(
    Qwen4QuantPointers matrix,
    uint row,
    uint cols,
    uint group_size,
    device const float* input,
    uint lane
) {
    return qwen4_q4_row_dot(
        matrix.weight + row * (cols / 2u), matrix.scales + row * (cols / group_size),
        matrix.biases + row * (cols / group_size), input, cols, group_size, lane);
}

inline float qwen4_moe_gate_row(
    Qwen4QuantPointers matrix,
    uint cols,
    uint group_size,
    device const float* input,
    uint lane
) {
    return qwen4_q8_row_dot(matrix.weight, matrix.scales, matrix.biases, input, cols, group_size, lane);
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
            const float gate = simd_sum(qwen4_moe_gate_row(table[experts * 3u], p.hidden, p.gate_group_size, input, lane));
            if (lane == 0) {
                shared_coefficient[0] = 1.0f / (1.0f + exp(-gate));
            }
        }
        return;
    }
    const uint expert = threadgroup_index / row_groups;
    const uint row = (threadgroup_index % row_groups) * qwen4_moe_rows_per_threadgroup + simd_index;
    const float gate = simd_sum(qwen4_moe_row(table[expert * 3u], row, p.hidden, p.group_size, input, lane));
    const float up = simd_sum(qwen4_moe_row(table[expert * 3u + 1u], row, p.hidden, p.group_size, input, lane));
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
        const float value = qwen4_moe_row(table[expert * 3u + 2u], row, p.intermediate, p.group_size, activations + expert * p.intermediate, lane);
        total = fma(coefficient, value, total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        output[row] = total;
    }
}
