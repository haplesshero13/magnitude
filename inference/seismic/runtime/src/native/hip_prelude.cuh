
// ---------------------------------------------------------------------------
// Seismic HIP device library. Every native HIP source receives this prelude
// ahead of its generated ABI macros; sources compile under HIPRTC with no
// vendor headers. Warp-collective helpers require all 32 lanes of the wave32
// wavefront (RDNA4 / gfx1201) to execute them convergently. Global pointers
// are generic pointers into global memory; shared pointers are generic
// pointers into LDS (shared) memory.
// ---------------------------------------------------------------------------

// Conversions (IEEE-754 round-to-nearest-even).
__device__ __forceinline__ float seismic_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}
__device__ __forceinline__ unsigned short seismic_f32_to_bf16(float value) {
    unsigned int bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}
__device__ __forceinline__ float seismic_f16_to_f32(unsigned short value) {
    union { unsigned short u; _Float16 f; } conv;
    conv.u = value;
    return (float)conv.f;
}
__device__ __forceinline__ unsigned short seismic_f32_to_f16(float value) {
    union { unsigned short u; _Float16 f; } conv;
    conv.f = (_Float16)value;
    return conv.u;
}

// Packed pairs: `lo` occupies bits 0..15 (the lower address in memory), `hi`
// bits 16..31. Packing rounds to nearest even.
__device__ __forceinline__ unsigned seismic_pack_bf16x2(float lo, float hi) {
    return (unsigned)seismic_f32_to_bf16(lo) | (((unsigned)seismic_f32_to_bf16(hi)) << 16);
}
__device__ __forceinline__ unsigned seismic_pack_f16x2(float lo, float hi) {
    return (unsigned)seismic_f32_to_f16(lo) | (((unsigned)seismic_f32_to_f16(hi)) << 16);
}
__device__ __forceinline__ float2 seismic_unpack_bf16x2(unsigned pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
__device__ __forceinline__ float2 seismic_unpack_f16x2(unsigned pair) {
    return make_float2(
        seismic_f16_to_f32((unsigned short)(pair & 0xffffu)),
        seismic_f16_to_f32((unsigned short)(pair >> 16)));
}

// Explicitly rounded arithmetic. Formation runs with `-ffp-contract=off`, so a
// fused multiply-add happens only where a kernel writes `seismic_fma_rn`.
__device__ __forceinline__ float seismic_fma_rn(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}
__device__ __forceinline__ float seismic_mul_rn(float a, float b) {
    return a * b;
}
__device__ __forceinline__ float seismic_add_rn(float a, float b) {
    return a + b;
}

// Hardware approximations (transcendental unit). Admitted only where an entry's
// precision gate allows them.
__device__ __forceinline__ float seismic_ex2_approx(float x) {
    return exp2f(x);
}
__device__ __forceinline__ float seismic_lg2_approx(float x) {
    return log2f(x);
}
__device__ __forceinline__ float seismic_rcp_approx(float x) {
    return __builtin_amdgcn_rcpf(x);
}
__device__ __forceinline__ float seismic_rsqrt_approx(float x) {
    return __builtin_amdgcn_rsqf(x);
}
__device__ __forceinline__ float seismic_tanh_approx(float x) {
    return tanhf(x);
}

// Address spaces.
__device__ __forceinline__ unsigned seismic_shared_address(const void* shared) {
    return (unsigned)((unsigned long long)shared);
}

// Non-coherent (read-only path) global loads. The memory must not be written
// while the kernel runs.
__device__ __forceinline__ unsigned seismic_ld_nc_u32(const void* global) {
    return *(const unsigned*)global;
}
__device__ __forceinline__ uint2 seismic_ld_nc_v2(const void* global) {
    return *(const uint2*)global;
}
__device__ __forceinline__ uint4 seismic_ld_nc_v4(const void* global) {
    return *(const uint4*)global;
}
__device__ __forceinline__ unsigned seismic_ld_nc_na_u32(const void* global) {
    return *(const unsigned*)global;
}
__device__ __forceinline__ uint2 seismic_ld_nc_na_v2(const void* global) {
    return *(const uint2*)global;
}
__device__ __forceinline__ uint4 seismic_ld_nc_na_v4(const void* global) {
    return *(const uint4*)global;
}

// Prefetch hint into L2.
__device__ __forceinline__ void seismic_prefetch_l2(const void* global) {
    (void)global;
}

// Programmatic dependent launch hooks (no-ops on HIP).
__device__ __forceinline__ void seismic_dependency_wait() {}
__device__ __forceinline__ void seismic_dependents_launch() {}
__device__ __forceinline__ void seismic_dependency_start() {}
#define SEISMIC_PROGRAMMATIC_DEPENDENCY

// Synchronous 16-byte global-to-shared copies (HIP fallback for cp.async).
__device__ __forceinline__ void seismic_cp_async_16(void* shared, const void* global) {
    *(uint4*)shared = *(const uint4*)global;
}
__device__ __forceinline__ void seismic_cp_async_16_zfill(void* shared, const void* global,
                                                          unsigned source_bytes) {
    unsigned char* dst = (unsigned char*)shared;
    const unsigned char* src = (const unsigned char*)global;
    for (unsigned i = 0; i < 16u; ++i) {
        dst[i] = i < source_bytes ? src[i] : 0u;
    }
}
__device__ __forceinline__ void seismic_cp_async_commit() {}
template <int PENDING>
__device__ __forceinline__ void seismic_cp_async_wait() {}
__device__ __forceinline__ void seismic_cp_async_wait_all() {}

// Wave32 shuffles over the 32-lane wavefront.
__device__ __forceinline__ unsigned seismic_shfl_xor_u32(unsigned value, unsigned lane_mask) {
    return __shfl_xor(value, (int)lane_mask, 32);
}
__device__ __forceinline__ unsigned seismic_shfl_idx_u32(unsigned value, unsigned source_lane) {
    return __shfl(value, (int)source_lane, 32);
}
__device__ __forceinline__ unsigned seismic_shfl_down_u32(unsigned value, unsigned delta) {
    return __shfl_down(value, (unsigned int)delta, 32);
}
__device__ __forceinline__ unsigned seismic_shfl_up_u32(unsigned value, unsigned delta) {
    return __shfl_up(value, (unsigned int)delta, 32);
}
__device__ __forceinline__ float seismic_shfl_xor_f32(float value, unsigned lane_mask) {
    return __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(value), lane_mask));
}
__device__ __forceinline__ float seismic_shfl_idx_f32(float value, unsigned source_lane) {
    return __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(value), source_lane));
}
__device__ __forceinline__ float seismic_shfl_down_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_down_u32(__float_as_uint(value), delta));
}
__device__ __forceinline__ float seismic_shfl_up_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_up_u32(__float_as_uint(value), delta));
}

// Butterfly reductions: every lane receives the result, combined in the fixed
// order xor 16, 8, 4, 2, 1 (bitwise identical on every lane and every run).
__device__ __forceinline__ float seismic_warp_sum_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = seismic_add_rn(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}
__device__ __forceinline__ float seismic_warp_max_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = fmaxf(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}

// Integer wave32 reductions; every lane receives the result.
__device__ __forceinline__ unsigned seismic_redux_add_u32(unsigned value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value += seismic_shfl_xor_u32(value, mask);
    }
    return value;
}
__device__ __forceinline__ unsigned seismic_redux_min_u32(unsigned value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        unsigned other = seismic_shfl_xor_u32(value, mask);
        value = other < value ? other : value;
    }
    return value;
}
__device__ __forceinline__ unsigned seismic_redux_max_u32(unsigned value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        unsigned other = seismic_shfl_xor_u32(value, mask);
        value = other > value ? other : value;
    }
    return value;
}
__device__ __forceinline__ int seismic_redux_add_s32(int value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value += (int)seismic_shfl_xor_u32((unsigned)value, mask);
    }
    return value;
}
__device__ __forceinline__ int seismic_redux_min_s32(int value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        int other = (int)seismic_shfl_xor_u32((unsigned)value, mask);
        value = other < value ? other : value;
    }
    return value;
}
__device__ __forceinline__ int seismic_redux_max_s32(int value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        int other = (int)seismic_shfl_xor_u32((unsigned)value, mask);
        value = other > value ? other : value;
    }
    return value;
}

// Four-way byte dot products accumulated into `acc`: bytes of `a` and `b` in
// little-endian order, signed (s8) or unsigned (u8).
__device__ __forceinline__ int seismic_dp4a_s8(int a, int b, int acc) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#elif defined(__GFX9__) || defined(__GFX10__)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    int sum = acc;
    sum += (int)(signed char)((a >> 0) & 0xff) * (int)(signed char)((b >> 0) & 0xff);
    sum += (int)(signed char)((a >> 8) & 0xff) * (int)(signed char)((b >> 8) & 0xff);
    sum += (int)(signed char)((a >> 16) & 0xff) * (int)(signed char)((b >> 16) & 0xff);
    sum += (int)(signed char)((a >> 24) & 0xff) * (int)(signed char)((b >> 24) & 0xff);
    return sum;
#endif
}
__device__ __forceinline__ int seismic_dp4a_u8s8(unsigned a, int b, int acc) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(false, (int)a, true, b, acc, false);
#else
    int sum = acc;
    sum += (int)((a >> 0) & 0xffu) * (int)(signed char)((b >> 0) & 0xff);
    sum += (int)((a >> 8) & 0xffu) * (int)(signed char)((b >> 8) & 0xff);
    sum += (int)((a >> 16) & 0xffu) * (int)(signed char)((b >> 16) & 0xff);
    sum += (int)((a >> 24) & 0xffu) * (int)(signed char)((b >> 24) & 0xff);
    return sum;
#endif
}

// ldmatrix equivalents over LDS for wave32 (lane l = 4g + t).
__device__ __forceinline__ void seismic_ldmatrix_x1(unsigned (&fragment)[1], const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned row_lane = lane >> 2;
    unsigned col = lane & 3u;
    unsigned long long ptr =
        ((unsigned long long)seismic_shfl_idx_u32((unsigned)((unsigned long long)shared), row_lane))
        | (((unsigned long long)seismic_shfl_idx_u32((unsigned)((unsigned long long)shared >> 32), row_lane)) << 32);
    fragment[0] = ((const unsigned*)ptr)[col];
}
__device__ __forceinline__ void seismic_ldmatrix_x2(unsigned (&fragment)[2], const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned col = lane & 3u;
    unsigned long long lo = (unsigned long long)shared;
    for (unsigned m = 0; m < 2u; ++m) {
        unsigned src = 8u * m + g;
        unsigned long long ptr =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, src))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), src)) << 32);
        fragment[m] = ((const unsigned*)ptr)[col];
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x4(unsigned (&fragment)[4], const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned col = lane & 3u;
    unsigned long long lo = (unsigned long long)shared;
    for (unsigned m = 0; m < 4u; ++m) {
        unsigned src = 8u * m + g;
        unsigned long long ptr =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, src))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), src)) << 32);
        fragment[m] = ((const unsigned*)ptr)[col];
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x1_trans(unsigned (&fragment)[1],
                                                          const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    unsigned long long lo = (unsigned long long)shared;
    unsigned r0 = 2u * t;
    unsigned r1 = r0 + 1u;
    unsigned long long p0 =
        ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r0))
        | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r0)) << 32);
    unsigned long long p1 =
        ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r1))
        | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r1)) << 32);
    unsigned short v0 = ((const unsigned short*)p0)[g];
    unsigned short v1 = ((const unsigned short*)p1)[g];
    fragment[0] = (unsigned)v0 | (((unsigned)v1) << 16);
}
__device__ __forceinline__ void seismic_ldmatrix_x2_trans(unsigned (&fragment)[2],
                                                          const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    unsigned long long lo = (unsigned long long)shared;
    for (unsigned m = 0; m < 2u; ++m) {
        unsigned r0 = 8u * m + 2u * t;
        unsigned r1 = r0 + 1u;
        unsigned long long p0 =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r0))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r0)) << 32);
        unsigned long long p1 =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r1))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r1)) << 32);
        unsigned short v0 = ((const unsigned short*)p0)[g];
        unsigned short v1 = ((const unsigned short*)p1)[g];
        fragment[m] = (unsigned)v0 | (((unsigned)v1) << 16);
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x4_trans(unsigned (&fragment)[4],
                                                          const void* shared) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    unsigned long long lo = (unsigned long long)shared;
    for (unsigned m = 0; m < 4u; ++m) {
        unsigned r0 = 8u * m + 2u * t;
        unsigned r1 = r0 + 1u;
        unsigned long long p0 =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r0))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r0)) << 32);
        unsigned long long p1 =
            ((unsigned long long)seismic_shfl_idx_u32((unsigned)lo, r1))
            | (((unsigned long long)seismic_shfl_idx_u32((unsigned)(lo >> 32), r1)) << 32);
        unsigned short v0 = ((const unsigned short*)p0)[g];
        unsigned short v1 = ((const unsigned short*)p1)[g];
        fragment[m] = (unsigned)v0 | (((unsigned)v1) << 16);
    }
}

// Wave32 MMA fragment helpers matching the m16n8k16 / m16n8k32 fragment
// contract (lane l = 4g + t, g = l/4, t = l%4).
__device__ __forceinline__ void seismic_mma_m16n8k16_f16(float (&acc)[4], const unsigned (&a)[4],
                                                         const unsigned (&b)[2]) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    for (unsigned c = 0; c < 2u; ++c) {
        unsigned col = 2u * t + c;
        for (unsigned k_grp = 0; k_grp < 4u; ++k_grp) {
            unsigned a_lane = 4u * g + k_grp;
            unsigned b_lane = 4u * col + k_grp;
            float2 a0 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[0], a_lane));
            float2 a1 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[1], a_lane));
            float2 a2 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[2], a_lane));
            float2 a3 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[3], a_lane));
            float2 b0 = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[0], b_lane));
            float2 b1 = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[1], b_lane));
            acc[c] = seismic_fma_rn(a0.x, b0.x, acc[c]);
            acc[c] = seismic_fma_rn(a0.y, b0.y, acc[c]);
            acc[c] = seismic_fma_rn(a2.x, b1.x, acc[c]);
            acc[c] = seismic_fma_rn(a2.y, b1.y, acc[c]);
            acc[2u + c] = seismic_fma_rn(a1.x, b0.x, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a1.y, b0.y, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a3.x, b1.x, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a3.y, b1.y, acc[2u + c]);
        }
    }
}
__device__ __forceinline__ void seismic_mma_m16n8k16_f16_acc16(unsigned (&acc)[2],
                                                               const unsigned (&a)[4],
                                                               const unsigned (&b)[2]) {
    float2 lo = seismic_unpack_f16x2(acc[0]);
    float2 hi = seismic_unpack_f16x2(acc[1]);
    float tmp[4] = {lo.x, lo.y, hi.x, hi.y};
    seismic_mma_m16n8k16_f16(tmp, a, b);
    acc[0] = seismic_pack_f16x2(tmp[0], tmp[1]);
    acc[1] = seismic_pack_f16x2(tmp[2], tmp[3]);
}
__device__ __forceinline__ void seismic_mma_m16n8k16_bf16(float (&acc)[4], const unsigned (&a)[4],
                                                          const unsigned (&b)[2]) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    for (unsigned c = 0; c < 2u; ++c) {
        unsigned col = 2u * t + c;
        for (unsigned k_grp = 0; k_grp < 4u; ++k_grp) {
            unsigned a_lane = 4u * g + k_grp;
            unsigned b_lane = 4u * col + k_grp;
            float2 a0 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[0], a_lane));
            float2 a1 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[1], a_lane));
            float2 a2 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[2], a_lane));
            float2 a3 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[3], a_lane));
            float2 b0 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[0], b_lane));
            float2 b1 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[1], b_lane));
            acc[c] = seismic_fma_rn(a0.x, b0.x, acc[c]);
            acc[c] = seismic_fma_rn(a0.y, b0.y, acc[c]);
            acc[c] = seismic_fma_rn(a2.x, b1.x, acc[c]);
            acc[c] = seismic_fma_rn(a2.y, b1.y, acc[c]);
            acc[2u + c] = seismic_fma_rn(a1.x, b0.x, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a1.y, b0.y, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a3.x, b1.x, acc[2u + c]);
            acc[2u + c] = seismic_fma_rn(a3.y, b1.y, acc[2u + c]);
        }
    }
}
__device__ __forceinline__ void seismic_mma_m16n8k32_s8(int (&acc)[4], const unsigned (&a)[4],
                                                        const unsigned (&b)[2]) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    for (unsigned c = 0; c < 2u; ++c) {
        unsigned col = 2u * t + c;
        for (unsigned k_grp = 0; k_grp < 4u; ++k_grp) {
            unsigned a_lane = 4u * g + k_grp;
            unsigned b_lane = 4u * col + k_grp;
            int a0 = (int)seismic_shfl_idx_u32(a[0], a_lane);
            int a1 = (int)seismic_shfl_idx_u32(a[1], a_lane);
            int a2 = (int)seismic_shfl_idx_u32(a[2], a_lane);
            int a3 = (int)seismic_shfl_idx_u32(a[3], a_lane);
            int b0 = (int)seismic_shfl_idx_u32(b[0], b_lane);
            int b1 = (int)seismic_shfl_idx_u32(b[1], b_lane);
            acc[c] = seismic_dp4a_s8(a0, b0, acc[c]);
            acc[c] = seismic_dp4a_s8(a2, b1, acc[c]);
            acc[2u + c] = seismic_dp4a_s8(a1, b0, acc[2u + c]);
            acc[2u + c] = seismic_dp4a_s8(a3, b1, acc[2u + c]);
        }
    }
}
__device__ __forceinline__ void seismic_mma_m16n8k16_s8(int (&acc)[4], unsigned a0, unsigned a1, unsigned b) {
    unsigned lane = threadIdx.x & 31u;
    unsigned g = lane >> 2;
    unsigned t = lane & 3u;
    for (unsigned c = 0; c < 2u; ++c) {
        unsigned col = 2u * t + c;
        for (unsigned k_grp = 0; k_grp < 4u; ++k_grp) {
            unsigned a_lane = 4u * g + k_grp;
            unsigned b_lane = 4u * col + k_grp;
            int va0 = (int)seismic_shfl_idx_u32(a0, a_lane);
            int va1 = (int)seismic_shfl_idx_u32(a1, a_lane);
            int vb = (int)seismic_shfl_idx_u32(b, b_lane);
            acc[c] = seismic_dp4a_s8(va0, vb, acc[c]);
            acc[2u + c] = seismic_dp4a_s8(va1, vb, acc[2u + c]);
        }
    }
}
