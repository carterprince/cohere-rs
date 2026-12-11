// Shared declarations for the Vulkan kernels. Buffers are raw device addresses (push constants);
// 0 means "absent". Row-major everywhere; "rows" are time steps / tokens.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32x2 { uvec2 d[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer I8 { int8_t d[]; };

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }

shared float red_[64];

// Workgroup-wide reductions; every invocation gets the result. Must be reached by the whole workgroup.
float wg_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (gl_SubgroupInvocationID == 0) red_[gl_SubgroupID] = v;
    barrier();
    float s = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) s += red_[i];
    return s;
}

float wg_max(float v) {
    v = subgroupMax(v);
    barrier();
    if (gl_SubgroupInvocationID == 0) red_[gl_SubgroupID] = v;
    barrier();
    float s = -1.0 / 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) s = max(s, red_[i]);
    return s;
}

// Store v as int8 with a per-32-element f32 scale (d = max|x| / 127), at flat index i of a q8 tensor.
// The 32 invocations of an aligned cluster must hold the 32 consecutive elements of one block
// (i % 32 == cluster lane), and all of them must be active.
void store_q8(uint64_t q, uint64_t qd, uint i, float v) {
    const float amax = subgroupClusteredMax(abs(v), 32);
    const float d = amax / 127.0;
    const float id = d > 0.0 ? 1.0 / d : 0.0;
    I8(q).d[i] = int8_t(int(round(v * id)));
    if ((i & 31u) == 0u) F32(qd).d[i >> 5] = d;
}

// Bits 0..15 of m (one per value) -> 0x10 in the byte of each set value: the 5th bits of 16 Q5_K values
// laid out like a uvec4 of 16 bytes.
uint hb_spread4(uint n) { return ((n * 0x00204081u) & 0x01010101u) << 4; }
uvec4 hb_spread(uint m) { return uvec4(hb_spread4(m & 15u), hb_spread4((m >> 4) & 15u), hb_spread4((m >> 8) & 15u), hb_spread4((m >> 12) & 15u)); }
