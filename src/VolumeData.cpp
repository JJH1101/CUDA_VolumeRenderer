#include "volumeData.h"
#include "json/json.hpp"
#include "denfile.h"

#include <fstream>
#include <stdexcept>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;
using json = nlohmann::json;

void VolumeDataHost::loadFromFile(std::string jsonPath) {
	
    cleanup();

	std::ifstream file(jsonPath);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open file: " + fs::absolute(jsonPath).string());
	}

	json j;
	file >> j;
	file.close();

	fs::path dir(jsonPath);
	dir = dir.parent_path();

	if (!j.contains("denFile")) {
		throw std::runtime_error("There's no denFile attribute in json file");
	}
	std::string denFile = j["denFile"];
	std::string denFilePath = (dir / denFile).string();

	int width, height, depth;
	void* h_volume = read_den(const_cast<char*>(denFilePath.c_str()), &width, &height, &depth);

	std::vector<std::pair<int, float>> opacityRamp;
    for (const auto& item : j["opacityRamp"]) {
        int den = item["density"].get<int>();
        float alpha = item["opacity"].get<float>();

        opacityRamp.push_back({ den, alpha });
    }

    std::vector<Material> materials;
    for (const auto& item : j["materials"]) {
        Material mat;
        mat.name = item["name"].get<std::string>();
        
        auto c = item["color"];
        mat.color = make_float3(
            c[0].get<float>(),
            c[1].get<float>(),
            c[2].get<float>()
        );

        for (const auto& comp : item["composition"]) {
            int den = comp["density"].get<int>();
            float w = comp["weight"].get<float>();

            mat.composition.push_back({ den, w });
        }

        materials.push_back(mat);
    }

    cudaExtent extent = { width, height, depth };
	createTextureObject(h_volume, extent, opacityRamp, materials);
	free(h_volume);

    float maxSize = static_cast<float>(std::max(std::max(width, height), depth));
    volumeData.boxHalfSize = make_float3(width / maxSize, height / maxSize, depth / maxSize);
    volumeData.invBoxSize = make_float3(0.5f / volumeData.boxHalfSize.x, 0.5f / volumeData.boxHalfSize.y, 0.5f / volumeData.boxHalfSize.z);
    volumeData.texelSize = make_float3(1.f / width, 1.f / height, 1.f / depth);
    volumeData.voxelSize = 2.f / maxSize;

    int matSize = materials.size();
    if (matSize > 0)
        volumeData.matColor1 = materials[0].color;
    else
        volumeData.matColor1 = make_float3(0.f);
    if (matSize > 1)
        volumeData.matColor2 = materials[1].color;
    else
        volumeData.matColor2 = make_float3(0.f);

    volumeData.minVoxelOpacity = j["minVoxelOpacity"];
    volumeData.maxRayOpacity = j["maxRayOpacity"];
    volumeData.gradientMin = j["gradientMin"] / 255.f;
    volumeData.gradientMax = j["gradientMax"] / 255.f;

    volumeData.ambient = j["ambient"];
    volumeData.diffuse = j["diffuse"];
    volumeData.specular = j["specular"];
    volumeData.shinyness = j["shinyness"];

    auto lightDir = j["lightDir"];
    volumeData.lightDirection = normalize(make_float3(
        lightDir[0].get<float>(),
        lightDir[1].get<float>(),
        lightDir[2].get<float>()
    ));
}

void VolumeDataHost::createTextureObject(void* h_volume, cudaExtent volumeSize, std::vector<std::pair<int, float>> opacityRamp, std::vector<Material> materials) {

    // create 3D array
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<VolumeType>();
    checkCudaErrors(cudaMalloc3DArray(&d_volumeArray, &channelDesc, volumeSize));

    // copy data to 3D array
    cudaMemcpy3DParms copyParams = { 0 };
    copyParams.srcPtr =
        make_cudaPitchedPtr(h_volume, volumeSize.width * sizeof(VolumeType), volumeSize.width, volumeSize.height);
    copyParams.dstArray = d_volumeArray;
    copyParams.extent = volumeSize;
    copyParams.kind = cudaMemcpyHostToDevice;
    checkCudaErrors(cudaMemcpy3D(&copyParams));

    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType = cudaResourceTypeArray;
    texRes.res.array.array = d_volumeArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    texDescr.normalizedCoords = true;                 // access with normalized texture coordinates
    texDescr.filterMode = cudaFilterModeLinear; // linear interpolation

    texDescr.addressMode[0] = cudaAddressModeClamp; // clamp texture coordinates
    texDescr.addressMode[1] = cudaAddressModeClamp;
    texDescr.addressMode[2] = cudaAddressModeClamp;

    texDescr.readMode = cudaReadModeNormalizedFloat;

    checkCudaErrors(cudaCreateTextureObject(&volumeData.volumeTex, &texRes, &texDescr, NULL));

    // create transfer function texture
    float4 transferFunc[256];
    int numMaterials = std::min(static_cast<int>(materials.size()), 3);
    std::array<float, 3> weights;
    for (int density = 0; density < 256; density++) {
        float opacity;

        for (int i = 0; i < numMaterials; i++) {
            const auto& comp = materials[i].composition;

            auto it = std::upper_bound(comp.begin(), comp.end(), density,
                [](int val, const std::pair<int, float>& p) { return val < p.first; });

            if (it == comp.begin()) {
                weights[i] = it->second;
            }
            else if (it == comp.end()) {
                weights[i] = comp.back().second;
            }
            else {
                auto prev = std::prev(it);
                float t = static_cast<float>(density - prev->first) / (it->first - prev->first);
                weights[i] = prev->second * (1.f - t) + it->second * t;
            }
        }
        for (int i = numMaterials; i < 3; i++) {
            weights[i] = 0.f;
        }

        auto it = std::upper_bound(opacityRamp.begin(), opacityRamp.end(), density,
            [](int val, const std::pair<int, float>& p) { return val < p.first; });

        if (it == opacityRamp.begin()) {
            opacity = it->second;
        }
        else if (it == opacityRamp.end()) {
            opacity = opacityRamp.back().second;
        }
        else {
            auto prev = std::prev(it);
            float t = static_cast<float>(density - prev->first) / (it->first - prev->first);
            opacity = prev->second * (1.f - t) + it->second * t;
        }

        transferFunc[density] = make_float4(
            weights[0],   
            weights[1],  
            weights[2],
            opacity  
        );
    }

    cudaChannelFormatDesc channelDesc2 = cudaCreateChannelDesc<float4>();
    cudaArray* d_transferFuncArray;
    checkCudaErrors(cudaMallocArray(&d_transferFuncArray, &channelDesc2, sizeof(transferFunc) / sizeof(float4), 1));
    checkCudaErrors(cudaMemcpy2DToArray(
        d_transferFuncArray, 0, 0, transferFunc, 0, sizeof(transferFunc), 1, cudaMemcpyHostToDevice));

    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType = cudaResourceTypeArray;
    texRes.res.array.array = d_transferFuncArray;

    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    texDescr.normalizedCoords = true; // access with normalized texture coordinates
    texDescr.filterMode = cudaFilterModeLinear;

    texDescr.addressMode[0] = cudaAddressModeClamp; // wrap texture coordinates

    texDescr.readMode = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&volumeData.transferTex, &texRes, &texDescr, NULL));
}

void VolumeDataHost::setTextureFilterMode(bool bLinearFilter) {
   if (volumeData.volumeTex) {
      checkCudaErrors(cudaDestroyTextureObject(volumeData.volumeTex));
  }
  cudaResourceDesc texRes;
  memset(&texRes, 0, sizeof(cudaResourceDesc));

  texRes.resType         = cudaResourceTypeArray;
  texRes.res.array.array = d_volumeArray;

  cudaTextureDesc texDescr;
  memset(&texDescr, 0, sizeof(cudaTextureDesc));

  texDescr.normalizedCoords = true;
  texDescr.filterMode       = bLinearFilter ? cudaFilterModeLinear : cudaFilterModePoint;

  texDescr.addressMode[0] = cudaAddressModeWrap;
  texDescr.addressMode[1] = cudaAddressModeWrap;
  texDescr.addressMode[2] = cudaAddressModeWrap;

  texDescr.readMode = cudaReadModeNormalizedFloat;

  checkCudaErrors(cudaCreateTextureObject(&volumeData.volumeTex, &texRes, &texDescr, NULL));
}


VolumeDataCommon VolumeDataHost::getVolumeDataCommon() {
    return volumeData;
}

void VolumeDataHost::cleanup() {
    if (volumeData.volumeTex) {
        checkCudaErrors(cudaDestroyTextureObject(volumeData.volumeTex));
        volumeData.volumeTex = 0;
    }
    if (volumeData.transferTex) {
        checkCudaErrors(cudaDestroyTextureObject(volumeData.transferTex));
        volumeData.transferTex = 0;
    }
    if (d_volumeArray) {
        checkCudaErrors(cudaFreeArray(d_volumeArray));
        d_volumeArray = nullptr;
    }
    if (d_transferFuncArray) {
        checkCudaErrors(cudaFreeArray(d_transferFuncArray));
        d_transferFuncArray = nullptr;
    }
}