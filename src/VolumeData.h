#pragma once
#include "hostDeviceCommon.h"
#include "string"
#include <vector>

class VolumeDataHost {
private:
	VolumeDataCommon volumeData;

	cudaArray* d_volumeArray = nullptr;
	cudaArray* d_transferFuncArray = nullptr;

	struct Material {
		std::string name;
		float3 color;
		std::vector<std::pair<int, float>> composition;
	};

	void cleanup();
	void createTextureObject(void* h_volume, cudaExtent volumeSize, std::vector<std::pair<int, float>> opacityRamp, std::vector<Material> materials);

public:
	VolumeDataHost() {};
	~VolumeDataHost() {
		cleanup();
	};

	void loadFromFile(std::string filePath);
	VolumeDataCommon getVolumeDataCommon();
	void setTextureFilterMode(bool bLinearFilter);

};
