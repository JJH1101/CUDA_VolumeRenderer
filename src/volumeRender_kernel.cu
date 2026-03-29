/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// Simple 3D volume renderer

#ifndef _VOLUMERENDER_KERNEL_CU_
#define _VOLUMERENDER_KERNEL_CU_

#include <hostDeviceCommon.h>

typedef struct
{
    float4 m[3];
} float3x4;

__constant__ float3x4 c_invViewMatrix; // inverse view matrix

struct Ray
{
    float3 o; // origin
    float3 d; // direction
};

// intersect ray with a box
// http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter3.htm

__device__ int intersectBox(Ray r, float3 boxmin, float3 boxmax, float *tnear, float *tfar)
{
    // compute intersection of ray with all six bbox planes
    float3 invR = make_float3(1.0f) / r.d;
    float3 tbot = invR * (boxmin - r.o);
    float3 ttop = invR * (boxmax - r.o);

    // re-order intersections to find smallest and largest on each axis
    float3 tmin = fminf(ttop, tbot);
    float3 tmax = fmaxf(ttop, tbot);

    // find the largest tmin and the smallest tmax
    float largest_tmin  = fmaxf(fmaxf(tmin.x, tmin.y), fmaxf(tmin.x, tmin.z));
    float smallest_tmax = fminf(fminf(tmax.x, tmax.y), fminf(tmax.x, tmax.z));

    *tnear = largest_tmin;
    *tfar  = smallest_tmax;

    return smallest_tmax > largest_tmin;
}

// transform vector by matrix (no translation)
__device__ float3 mul(const float3x4 &M, const float3 &v)
{
    float3 r;
    r.x = dot(v, make_float3(M.m[0]));
    r.y = dot(v, make_float3(M.m[1]));
    r.z = dot(v, make_float3(M.m[2]));
    return r;
}

// transform vector by matrix with translation
__device__ float4 mul(const float3x4 &M, const float4 &v)
{
    float4 r;
    r.x = dot(v, M.m[0]);
    r.y = dot(v, M.m[1]);
    r.z = dot(v, M.m[2]);
    r.w = 1.0f;
    return r;
}

__device__ uint rgbaFloatToInt(float4 rgba)
{
    rgba.x = __saturatef(rgba.x); // clamp to [0.0, 1.0]
    rgba.y = __saturatef(rgba.y);
    rgba.z = __saturatef(rgba.z);
    rgba.w = __saturatef(rgba.w);
    return (uint(rgba.w * 255) << 24) | (uint(rgba.z * 255) << 16) | (uint(rgba.y * 255) << 8) | uint(rgba.x * 255);
}

__device__ float3 calcNormal(cudaTextureObject_t tex, float3 texCoords, float3 h) {
    float3 grad;
    grad.x = (tex3D<float>(tex, texCoords.x - h.x, texCoords.y, texCoords.z) 
        - tex3D<float>(tex, texCoords.x + h.x, texCoords.y, texCoords.z));
    grad.y = (tex3D<float>(tex, texCoords.x, texCoords.y - h.y, texCoords.z)
        - tex3D<float>(tex, texCoords.x, texCoords.y + h.y, texCoords.z));
    grad.z = (tex3D<float>(tex, texCoords.x, texCoords.y, texCoords.z - h.z)
        - tex3D<float>(tex, texCoords.x, texCoords.y, texCoords.z + h.z));

    return grad * 0.5f;
}

__global__ void d_render(uint* d_output,
                         uint  imageW,
                         uint  imageH,
                         UIParams params,
                         VolumeDataCommon volumeData)
{
    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if ((x >= imageW) || (y >= imageH))
        return;

    const float aspect = static_cast<float>(imageW) / static_cast<float>(imageH);
    // FOV = 45 degrees
    const float angle = tanf(45.0f * 0.5f * 0.0174533f);

    float u = (x / static_cast<float>(imageW)) * 2.0f - 1.0f;
    float v = (y / static_cast<float>(imageH)) * 2.0f - 1.0f;
    u *= aspect * angle;
    v *= angle;

    // calculate eye ray in world space
    Ray eyeRay;
    eyeRay.o = make_float3(mul(c_invViewMatrix, make_float4(0.0f, 0.0f, 0.0f, 1.0f)));
    eyeRay.d = normalize(make_float3(u, v, -1.0f));
    eyeRay.d = mul(c_invViewMatrix, eyeRay.d);

    float3 halfway = normalize(make_float3(-1.0f) * eyeRay.d + volumeData.lightDirection);

    // find intersection with box
    float tnear, tfar;
    int   hit = intersectBox(eyeRay, -volumeData.boxHalfSize, volumeData.boxHalfSize, &tnear, &tfar);

    if (!hit)
        return;

    if (tnear < 0.0f)
        tnear = 0.0f; // clamp to near plane

    // march along ray from front to back, accumulating color
    float4 sum  = make_float4(0.0f);
    float  t    = tnear;
    float3 pos  = eyeRay.o + eyeRay.d * tnear;
    float3 step = eyeRay.d * volumeData.voxelSize;
    while(t < tfar) {
        // read from 3D texture
        // remap position to [0, 1] coordinates
        float3 texCoords = make_float3(
            pos.x * volumeData.invBoxSize.x + 0.5f,
            pos.y * volumeData.invBoxSize.y + 0.5f,
            pos.z * volumeData.invBoxSize.z + 0.5f
        );

        float sample = tex3D<float>(volumeData.volumeTex, texCoords.x, texCoords.y, texCoords.z);

        // calculate normal (normal = -gradient)
        float3 normal = calcNormal(volumeData.volumeTex, texCoords, volumeData.texelSize);
        float magnitude = length(normal);
        if (magnitude < 1e-6f) {
            t += volumeData.voxelSize;
            pos += step;
            continue;
        }
        normal /= magnitude;
        float gradWeight = clamp((magnitude - volumeData.gradientMin) / (volumeData.gradientMax - volumeData.gradientMin), 0.f, 1.f);

        // lookup in transfer function texture
        float4 lut = tex1D<float4>(volumeData.transferTex, (sample - params.transferOffset) * params.transferScale);

        float w0 = lut.x * params.matWeight1;
        float w1 = lut.y * params.matWeight2;

        float4 col;
        col.w = lut.w * fminf(w0 + w1, 1.f) * params.density * gradWeight;
        if (col.w < volumeData.minVoxelOpacity) {
            t += volumeData.voxelSize;
            pos += step;
            continue;
        }
        
        // Phong shading
        float3 rgb = (w0 * volumeData.matColor1 + w1 * volumeData.matColor2) / fmaxf(w0 + w1, 0.001f);
        rgb *= make_float3(volumeData.ambient
            + volumeData.diffuse * fmaxf(dot(normal, volumeData.lightDirection), 0.f)
            + volumeData.specular * powf(fmaxf(dot(normal, halfway), 0.f), volumeData.shinyness));

        // pre-multiply alpha
        col.x = rgb.x * col.w;
        col.y = rgb.y * col.w;
        col.z = rgb.z * col.w;

        // "over" operator for front-to-back blending
        sum = sum + col * (1.0f - sum.w);

        // exit early if opaque
        if (sum.w > volumeData.maxRayOpacity)
            break;

        t += volumeData.voxelSize;
        pos += step;
    }

    sum *= params.brightness;

    // write output color
    d_output[y * imageW + x] = rgbaFloatToInt(sum);
}

extern "C" void render_kernel(dim3  gridSize,
                              dim3  blockSize,
                              uint* d_output,
                              uint  imageW,
                              uint  imageH,
                              UIParams params,
                              VolumeDataCommon volumeData)
{
    d_render<<<gridSize, blockSize>>>(
        d_output, imageW, imageH, params, volumeData);
}

extern "C" void copyInvViewMatrix(float *invViewMatrix, size_t sizeofMatrix)
{
    checkCudaErrors(cudaMemcpyToSymbol(c_invViewMatrix, invViewMatrix, sizeofMatrix));
}

#endif // #ifndef _VOLUMERENDER_KERNEL_CU_
