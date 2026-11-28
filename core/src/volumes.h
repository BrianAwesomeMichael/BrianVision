// Volumes to the GPU: each OpenVDB grid becomes cells of 8^3 voxels with their values in 9^3 bricks of a half-float
// 3D texture (see GpuVolumeGrid in launch_params.h). Grids already on the GPU are kept while a scene still uses
// them (same VdbGrid object), so a new frame or a shading change doesn't rebuild them.
#pragma once

#include "bv/scene.h"
#include "launch_params.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bv
{

class VolumeUploader
{
public:
    VolumeUploader() = default;
    ~VolumeUploader();
    VolumeUploader(const VolumeUploader&) = delete;
    VolumeUploader& operator=(const VolumeUploader&) = delete;

    void upload(const std::vector<Volume>& volumes, std::vector<std::string>& warnings);
    void release();
    const GpuVolume* device() const { return device_; }
    uint32_t count() const { return count_; }
    size_t gpuBytes() const;

    // Glowing volumes, to be lights (LightVolume): which volume, where its cells / chances start in emitCells() /
    // emitCdf(), how many, one cell's volume (cm^3) and half a voxel's width (cm).
    struct Emitter
    {
        uint32_t volume, cellFirst, cdfFirst, count;
        float cellVolume, halfVoxel;
    };
    const std::vector<Emitter>& emitters() const { return emitters_; }
    const float* emitCdf() const { return emitCdf_; }
    const int32_t* emitCells() const { return emitCells_; }

private:
    struct Grid; // bricks on the GPU
    std::map<const VdbGrid*, std::shared_ptr<Grid>> grids_;
    GpuVolume* device_ = nullptr;
    std::vector<Emitter> emitters_;
    float* emitCdf_ = nullptr;
    int32_t* emitCells_ = nullptr;
    std::vector<float*> blurBuffers_; // motion-blur majorants and emission ramps of the last upload
    uint32_t count_ = 0;
    std::shared_ptr<Grid> gridFor(const std::shared_ptr<const VdbGrid>& g, std::vector<std::string>& warnings);
};

} // namespace bv
