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
    uint split;
    uint group_size;
};

struct Qwen4UpMixParams {
    uint hidden;
    uint streams;
    uint lowrank;
    uint write_inject;
    uint group_size;
    uint padding0;
    uint padding1;
    uint padding2;
};

constant uint qwen4_simd_width = 32;
constant uint qwen4_rows_per_threadgroup = 8;

inline float qwen4_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

template <typename Input>
inline float qwen4_q4_row_dot(
    device const uchar* weight_row,
    device const bfloat* scale_row,
    device const bfloat* bias_row,
    Input input,
    uint cols,
    uint group_size,
    uint lane
) {
    float acc = 0.0f;
    for (uint element = lane * 8u; element < cols; element += 256u) {
        device const uchar* bytes = weight_row + element / 2u;
        const uint packed = uint(bytes[0]) | (uint(bytes[1]) << 8) | (uint(bytes[2]) << 16) | (uint(bytes[3]) << 24);
        const uint g = element / group_size;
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

template <typename Input>
inline float qwen4_q8_row_dot(
    device const uchar* weight_row,
    device const bfloat* scale_row,
    device const bfloat* bias_row,
    Input input,
    uint cols,
    uint group_size,
    uint lane
) {
    float acc = 0.0f;
    for (uint element = lane * 8u; element < cols; element += 256u) {
        device const uchar* bytes = weight_row + element;
        const uint g = element / group_size;
        float dot = 0.0f;
        float sum = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            const float x = input[element + k];
            dot = fma(float(bytes[k]), x, dot);
            sum += x;
        }
        acc += fma(float(scale_row[g]), dot, float(bias_row[g]) * sum);
    }
    return acc;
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

constant uint qwen4_gemv_rows_per_simd = 4;

inline float4 qwen4_nibbles_low(uint bits) {
    return float4(float(bits & 0xFu), float((bits >> 4) & 0xFu), float((bits >> 8) & 0xFu), float((bits >> 12) & 0xFu));
}

inline float4 qwen4_nibbles_high(uint bits) {
    return float4(float((bits >> 16) & 0xFu), float((bits >> 20) & 0xFu), float((bits >> 24) & 0xFu), float(bits >> 28));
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
    threadgroup float partial[qwen4_rows_per_threadgroup][qwen4_gemv_rows_per_simd];
    const uint blocks = qwen4_rows_per_threadgroup / p.split;
    const uint block = simd_index / p.split;
    const uint part = simd_index % p.split;
    const uint first_row = (threadgroup_index * blocks + block) * qwen4_gemv_rows_per_simd;
    const uint span = p.cols / p.split;
    const uint groups = p.cols / p.group_size;
    const uint row_bytes = p.cols / 2u;
    uint rows[qwen4_gemv_rows_per_simd];
    for (uint r = 0; r < qwen4_gemv_rows_per_simd; ++r) {
        rows[r] = min(first_row + r, p.rows - 1u);
    }
    float acc[qwen4_gemv_rows_per_simd] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint end = (part + 1u) * span;
    for (uint column = part * span + lane * 32u; column < end; column += 1024u) {
        device const float4* x4 = reinterpret_cast<device const float4*>(input + column);
        float4 x[8];
        float4 total = float4(0.0f);
        for (uint k = 0; k < 8u; ++k) {
            x[k] = x4[k];
            total += x[k];
        }
        const float sum = total.x + total.y + total.z + total.w;
        const uint group = column / p.group_size;
        for (uint r = 0; r < qwen4_gemv_rows_per_simd; ++r) {
            const uint row = rows[r];
            const uint4 packed = *reinterpret_cast<device const uint4*>(weight + row * row_bytes + column / 2u);
            float products = 0.0f;
            for (uint word = 0; word < 4u; ++word) {
                products += dot(qwen4_nibbles_low(packed[word]), x[word * 2u]) + dot(qwen4_nibbles_high(packed[word]), x[word * 2u + 1u]);
            }
            acc[r] += fma(float(scales[row * groups + group]), products, float(biases[row * groups + group]) * sum);
        }
    }
    for (uint r = 0; r < qwen4_gemv_rows_per_simd; ++r) {
        acc[r] = simd_sum(acc[r]);
    }
    if (p.split == 1u) {
        if (lane == 0) {
            for (uint r = 0; r < qwen4_gemv_rows_per_simd; ++r) {
                if (first_row + r < p.rows) {
                    output[first_row + r] = acc[r];
                }
            }
        }
        return;
    }
    if (lane == 0) {
        for (uint r = 0; r < qwen4_gemv_rows_per_simd; ++r) {
            partial[simd_index][r] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && lane < qwen4_gemv_rows_per_simd && first_row + lane < p.rows) {
        float value = 0.0f;
        for (uint k = 0; k < p.split; ++k) {
            value += partial[simd_index + k][lane];
        }
        output[first_row + lane] = value;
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
    threadgroup float lowrank[512];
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
    const uint groups = p.lowrank / p.group_size;
    float total = 0.0f;
    for (uint stream = 0; stream < p.streams; ++stream) {
        const uint row = stream * p.hidden + column;
        device const uchar* weight_row = weight + row * (p.lowrank / 2u);
        device const bfloat* scale_row = scales + row * groups;
        device const bfloat* bias_row = biases + row * groups;
        float acc = qwen4_q4_row_dot(weight_row, scale_row, bias_row, (threadgroup const float*)lowrank, p.lowrank, p.group_size, lane);
        acc = simd_sum(acc);
        total = fma(qwen4_sigmoid(acc), normed[row], total);
    }
    if (lane == 0) {
        mixed[column] = total * stream_scale;
    }
}
