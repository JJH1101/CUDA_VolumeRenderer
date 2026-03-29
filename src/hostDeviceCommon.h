#pragma once
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_math.h>

typedef unsigned int  uint;
typedef unsigned char uchar;
typedef unsigned char VolumeType;

struct VolumeDataCommon {
	cudaTextureObject_t volumeTex = 0;
	cudaTextureObject_t transferTex = 0;
	float3 boxHalfSize;
	float minVoxelOpacity;
	float3 invBoxSize;
	float maxRayOpacity;
	float3 texelSize;
	float gradientMin;
	float3 lightDirection;
	float gradientMax;
	float3 matColor1;
	float voxelSize;
	float3 matColor2;
	float ambient;
	float diffuse;
	float specular;
	int shinyness;
};

struct UIParams {
	float density = 0.5f;
	float brightness = 1.f;
	float transferOffset = 0.f;
	float transferScale = 1.f;
	float matWeight1 = 1.f;
	float matWeight2 = 1.f;
};

extern "C" void render_kernel(dim3  gridSize,
	dim3  blockSize,
	uint* d_output,
	uint  imageW,
	uint  imageH,
	UIParams params,
	VolumeDataCommon volumeData);
extern "C" void copyInvViewMatrix(float* invViewMatrix, size_t sizeofMatrix);
