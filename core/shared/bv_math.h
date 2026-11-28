#pragma once

// Small vector maths shared by the CPU side and the GPU programs.
// float3 / float4 / uint3 come from CUDA's vector types.

#include <cuda_runtime.h>
#include <cstdint>

#define BV_HD __host__ __device__ __forceinline__

namespace bv
{

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 0.31830988618379067154f;

BV_HD float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
BV_HD float3 f3(float s) { return make_float3(s, s, s); }

BV_HD float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
BV_HD float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
BV_HD float3 operator-(float3 a) { return f3(-a.x, -a.y, -a.z); }
BV_HD float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
BV_HD float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
BV_HD float3 operator*(float s, float3 a) { return f3(a.x * s, a.y * s, a.z * s); }
BV_HD float3 operator/(float3 a, float s) { return a * (1.0f / s); }
BV_HD float3& operator+=(float3& a, float3 b) { a = a + b; return a; }
BV_HD float3& operator*=(float3& a, float3 b) { a = a * b; return a; }
BV_HD float3& operator*=(float3& a, float s) { a = a * s; return a; }

BV_HD float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
BV_HD float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
BV_HD float4 operator*(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }

BV_HD float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
BV_HD float3 cross(float3 a, float3 b)
{
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
BV_HD float length(float3 a) { return sqrtf(dot(a, a)); }
BV_HD float3 normalize(float3 a) { return a * (1.0f / sqrtf(dot(a, a))); }
BV_HD float maxComponent(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
BV_HD float3 lerp(float3 a, float3 b, float t) { return a + (b - a) * t; }
BV_HD float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

// Builds two axes perpendicular to n (Duff et al. 2017, "Building an Orthonormal Basis, Revisited").
BV_HD void basis(float3 n, float3& t, float3& b)
{
    const float sign = copysignf(1.0f, n.z);
    const float a = -1.0f / (sign + n.z);
    const float c = n.x * n.y * a;
    t = f3(1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x);
    b = f3(c, sign + n.y * n.y * a, -n.y);
}

} // namespace bv
