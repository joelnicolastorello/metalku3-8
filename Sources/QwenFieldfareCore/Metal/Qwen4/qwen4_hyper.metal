#include <metal_stdlib>
using namespace metal;

struct Qwen4InjectNormParams {
    uint hidden;
    uint streams;
    uint apply_inject;
    float eps;
};

struct Qwen4GemvParams {
    uint rows;
    uint cols;
};

struct Qwen4UpMixParams {
    uint hidden;
    uint streams;
    uint lowrank;
    uint write_inject;
};

constant uint qwen4_simd_width = 32;
constant uint qwen4_rows_per_threadgroup = 8;

inline float qwen4_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float qwen4_q4_row_dot(
    device const uchar* weight_row,
    device const bfloat* scale_row,
    device const bfloat* bias_row,
    const thread float* x,
    uint group,
    uint lane
) {
    device const uchar* bytes = weight_row + group * 32u * 4u + lane * 4u;
    const uint packed = uint(bytes[0]) | (uint(bytes[1]) << 8) | (uint(bytes[2]) << 16) | (uint(bytes[3]) << 24);
    const uint g = group * 4u + (lane >> 3);
    float dot = 0.0f;
    float sum = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        const float q = float((packed >> (4u * k)) & 0xFu);
        dot = fma(q, x[k], dot);
        sum += x[k];
    }
    return fma(float(scale_row[g]), dot, float(bias_row[g]) * sum);
}

kernel void qwen4_inject_norm(
    device float* hyper                     [[buffer(0)]],
    device const float* block_output        [[buffer(1)]],
    device const float* inject              [[buffer(2)]],
    device const bfloat* norm_weight        [[buffer(3)]],
    device float* normed                    [[buffer(4)]],
    constant Qwen4InjectNormParams& p       [[buffer(5)]],
    uint stream                             [[threadgroup_position_in_grid]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint threads                            [[threads_per_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    const uint base = stream * p.hidden;
    const float scale = p.apply_inject != 0u ? inject[stream] : 0.0f;
    float squares = 0.0f;
    for (uint i = tid; i < p.hidden; i += threads) {
        float value = hyper[base + i];
        if (p.apply_inject != 0u) {
            value = fma(block_output[i], scale, value);
            hyper[base + i] = value;
        }
        squares = fma(value, value, squares);
    }
    squares = simd_sum(squares);
    if (lane == 0) {
        partial[simd_index] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index == 0) {
        const uint simdgroups = (threads + qwen4_simd_width - 1u) / qwen4_simd_width;
        float total = lane < simdgroups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = rsqrt(total / float(p.hidden) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = partial[0];
    for (uint i = tid; i < p.hidden; i += threads) {
        normed[base + i] = hyper[base + i] * inverse * float(norm_weight[base + i]);
    }
}

kernel void qwen4_q4_gemv(
    device const uchar* weight              [[buffer(0)]],
    device const bfloat* scales             [[buffer(1)]],
    device const bfloat* biases             [[buffer(2)]],
    device const float* input               [[buffer(3)]],
    device float* output                    [[buffer(4)]],
    constant Qwen4GemvParams& p             [[buffer(5)]],
    uint threadgroup_index                  [[threadgroup_position_in_grid]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint row = threadgroup_index * qwen4_rows_per_threadgroup + simd_index;
    if (row >= p.rows) {
        return;
    }
    const uint groups = p.cols / 64u;
    device const uchar* weight_row = weight + row * (p.cols / 2u);
    device const bfloat* scale_row = scales + row * groups;
    device const bfloat* bias_row = biases + row * groups;
    float acc = 0.0f;
    for (uint block = 0; block < groups / 4u; ++block) {
        float x[8];
        const uint element = (block * 128u + lane * 4u) * 2u;
        for (uint k = 0; k < 8u; ++k) {
            x[k] = input[element + k];
        }
        acc += qwen4_q4_row_dot(weight_row, scale_row, bias_row, x, block, lane);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        output[row] = acc;
    }
}

kernel void qwen4_hc_up_mix(
    device const float* down                [[buffer(0)]],
    device const uchar* weight              [[buffer(1)]],
    device const bfloat* scales             [[buffer(2)]],
    device const bfloat* biases             [[buffer(3)]],
    device const float* normed              [[buffer(4)]],
    device float* mixed                     [[buffer(5)]],
    device float* inject                    [[buffer(6)]],
    constant Qwen4UpMixParams& p            [[buffer(7)]],
    uint threadgroup_index                  [[threadgroup_position_in_grid]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint threads                            [[threads_per_threadgroup]],
    uint simd_index                         [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    threadgroup float lowrank[256];
    const float stream_scale = 1.0f / float(p.streams);
    for (uint i = tid; i < p.lowrank; i += threads) {
        lowrank[i] = qwen4_silu(down[i] * stream_scale);
    }
    if (p.write_inject != 0u && threadgroup_index == 0 && tid < p.streams) {
        inject[tid] = 2.0f * qwen4_sigmoid(down[p.lowrank + tid] * stream_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint column = threadgroup_index * qwen4_rows_per_threadgroup + simd_index;
    if (column >= p.hidden) {
        return;
    }
    const uint groups = p.lowrank / 64u;
    float x[8];
    float total = 0.0f;
    for (uint stream = 0; stream < p.streams; ++stream) {
        const uint row = stream * p.hidden + column;
        device const uchar* weight_row = weight + row * (p.lowrank / 2u);
        device const bfloat* scale_row = scales + row * groups;
        device const bfloat* bias_row = biases + row * groups;
        float acc = 0.0f;
        for (uint block = 0; block < groups / 4u; ++block) {
            const uint element = (block * 128u + lane * 4u) * 2u;
            for (uint k = 0; k < 8u; ++k) {
                x[k] = lowrank[element + k];
            }
            acc += qwen4_q4_row_dot(weight_row, scale_row, bias_row, x, block, lane);
        }
        acc = simd_sum(acc);
        total = fma(qwen4_sigmoid(acc), normed[row], total);
    }
    if (lane == 0) {
        mixed[column] = total * stream_scale;
    }
}
