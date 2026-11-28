// OpenVDB files (.vdb): BrianVision's own reader for float grids (no OpenVDB library needed).
// Written from OpenVDB's file format (versions 220-224: Houdini, Cinema 4D, Maya Bifrost, EmberGen ... write
// these); grids of type Tree_float_5_4_3 and Tree_vec3s_5_4_3 (also stored as half floats; a vector grid becomes three
// float grids <name>.x / .y / .z). Compression: none, ZIP (zlib) and Blosc
// (LZ4 or zlib inside), with OpenVDB's active-mask compression. Not read: vector / int / point grids, frustum
// transforms.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bv
{

struct VdbGrid
{
    std::string name;
    std::string gridClass;            // "fog volume", "level set", ... (the grid's "class" metadata)
    // Index space (voxel centres at whole numbers) -> the file's world space: row-major 3x4 (column vectors).
    std::array<double, 12> indexToWorld{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    float background = 0.0f;
    // Every 8^3 leaf: its origin (index space, a multiple of 8) and its 512 values, x-major (offset = x*64 + y*8 + z).
    std::vector<std::array<int32_t, 3>> leafOrigins;
    std::vector<float> leafValues;
    // Regions of one value larger than a leaf (OpenVDB "tiles"): origin, edge length in voxels (128, 4096...).
    struct Tile
    {
        std::array<int32_t, 3> origin;
        int32_t size;
        float value;
    };
    std::vector<Tile> tiles;
    // Bounds of the leaves and tiles in index space (inclusive min, exclusive max).
    std::array<int32_t, 3> indexMin{0, 0, 0}, indexMax{0, 0, 0};
};

struct VdbGridInfo
{
    std::string name;
    std::string type; // e.g. "Tree_float_5_4_3", "Tree_vec3s_5_4_3"
    // From the grid's metadata (file_bbox_min / max, written by OpenVDB 3+) and its transform, when present:
    // the active voxels' index box (inclusive) and index -> world.
    bool hasBounds = false;
    std::array<int32_t, 3> bboxMin{0, 0, 0}, bboxMax{0, 0, 0};
    std::array<double, 12> indexToWorld{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
};

// Grids named in `wanted` (all float grids when empty). False with `error` set if the file can't be read; grids
// of other types are skipped (listed in `skipped`).
bool readVdb(const std::string& path, const std::vector<std::string>& wanted, std::vector<VdbGrid>& grids,
             std::string& error, std::vector<std::string>* skipped = nullptr);

// Just the grid list (names and types), for menus.
bool listVdbGrids(const std::string& path, std::vector<VdbGridInfo>& grids, std::string& error);

} // namespace bv
