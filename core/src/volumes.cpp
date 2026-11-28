// Volumes to the GPU (see volumes.h).
#include "volumes.h"

#include "blackbody.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace bv
{
namespace
{

void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error (volumes, ") + what + "): " + cudaGetErrorString(e));
}

uint16_t floatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    const int32_t exp = int32_t((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF)
        return uint16_t(sign | 0x7C00 | (mant ? 0x200 : 0));
    if (exp >= 31)
        return uint16_t(sign | 0x7C00); // too big: infinity
    if (exp <= 0)
    {
        if (exp < -10)
            return uint16_t(sign);
        mant |= 0x800000;
        const uint32_t shift = uint32_t(14 - exp);
        uint32_t h = mant >> shift;
        if ((mant >> (shift - 1)) & 1)
            ++h; // round
        return uint16_t(sign | h);
    }
    uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
    if (mant & 0x1000)
        ++h; // round to nearest
    return uint16_t(h);
}

float halfToFloat(uint16_t h)
{
    const uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF, bits;
    if (e == 0)
    {
        if (m == 0)
            bits = s;
        else
        {
            e = 113;
            while (!(m & 0x400))
            {
                m <<= 1;
                --e;
            }
            bits = s | (e << 23) | ((m & 0x3FF) << 13);
        }
    }
    else if (e == 31)
        bits = s | 0x7F800000u | (m << 13);
    else
        bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// 3x4 row-major affine maps (double).
using M34 = std::array<double, 12>;

M34 mul(const M34& a, const M34& b) // a after b
{
    M34 r{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 4; ++j)
            r[i * 4 + j] = a[i * 4 + 0] * b[0 * 4 + j] + a[i * 4 + 1] * b[1 * 4 + j] + a[i * 4 + 2] * b[2 * 4 + j];
        r[i * 4 + 3] += a[i * 4 + 3];
    }
    return r;
}

M34 inverse(const M34& m)
{
    const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (std::fabs(det) < 1e-300)
        throw std::runtime_error("a volume's transform can't be inverted (scaled to zero?)");
    const double k = 1.0 / det;
    M34 r{};
    r[0] = (e * i - f * h) * k;
    r[1] = (c * h - b * i) * k;
    r[2] = (b * f - c * e) * k;
    r[4] = (f * g - d * i) * k;
    r[5] = (a * i - c * g) * k;
    r[6] = (c * d - a * f) * k;
    r[8] = (d * h - e * g) * k;
    r[9] = (b * g - a * h) * k;
    r[10] = (a * e - b * d) * k;
    for (int row = 0; row < 3; ++row)
        r[row * 4 + 3] = -(r[row * 4] * m[3] + r[row * 4 + 1] * m[7] + r[row * 4 + 2] * m[11]);
    return r;
}

} // namespace

struct VolumeUploader::Grid
{
    std::shared_ptr<const VdbGrid> source; // (keeps the key pointer valid)
    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    int32_t* cells = nullptr;
    float* cellMax = nullptr;
    float* cellMin = nullptr;
    std::vector<int32_t> hostCells; // (copies, for glowing volumes' light tables)
    std::vector<float> hostMax, hostMin;
    int32_t cellLo[3] = {0, 0, 0}, cellCount[3] = {0, 0, 0};
    uint32_t atlasBricks[3] = {1, 1, 1};
    size_t bytes = 0;
    ~Grid()
    {
        if (texture)
            cudaDestroyTextureObject(texture);
        if (array)
            cudaFreeArray(array);
        cudaFree(cells);
        cudaFree(cellMax);
        cudaFree(cellMin);
    }
};

VolumeUploader::~VolumeUploader() { release(); }

void VolumeUploader::release()
{
    grids_.clear();
    emitters_.clear();
    for (float* p : blurBuffers_)
        cudaFree(p);
    blurBuffers_.clear();
    cudaFree(emitCdf_);
    cudaFree(emitCells_);
    emitCdf_ = nullptr;
    emitCells_ = nullptr;
    cudaFree(device_);
    device_ = nullptr;
    count_ = 0;
}

size_t VolumeUploader::gpuBytes() const
{
    size_t n = 0;
    for (const auto& [k, g] : grids_)
        n += g->bytes;
    return n;
}

std::shared_ptr<VolumeUploader::Grid> VolumeUploader::gridFor(const std::shared_ptr<const VdbGrid>& src,
                                                            std::vector<std::string>& warnings)
{
    const auto found = grids_.find(src.get());
    if (found != grids_.end())
        return found->second;
    const VdbGrid& v = *src;
    auto grid = std::make_shared<Grid>();
    grid->source = src;
    int64_t total = 1;
    for (int k = 0; k < 3; ++k)
    {
        // (One cell more below: filtering reaches one voxel down from the lowest leaves.)
        const int32_t lo = int32_t(std::floor(double(v.indexMin[k]) / 8.0)) - 1;
        const int32_t hi = int32_t(std::ceil(double(v.indexMax[k]) / 8.0));
        grid->cellLo[k] = lo;
        grid->cellCount[k] = std::max(hi - lo, 1);
        total *= grid->cellCount[k];
    }
    if (total > 256ll * 1024 * 1024)
    {
        warnings.push_back("Volume grid '" + v.name + "' spans too many cells (" + std::to_string(total) +
                           "; a huge constant region?): not rendered.");
        return nullptr;
    }
    const int32_t cx = grid->cellCount[0], cy = grid->cellCount[1], cz = grid->cellCount[2];
    auto cellOf = [&](int32_t i, int32_t j, int32_t k) -> int64_t {
        const int32_t a = int32_t(std::floor(i / 8.0)) - grid->cellLo[0], b = int32_t(std::floor(j / 8.0)) - grid->cellLo[1],
                      c = int32_t(std::floor(k / 8.0)) - grid->cellLo[2];
        if (a < 0 || b < 0 || c < 0 || a >= cx || b >= cy || c >= cz)
            return -1;
        return (int64_t(c) * cy + b) * cx + a;
    };
    // What each cell holds: a leaf (index), a constant (tile) or nothing.
    std::vector<int32_t> leafOf(size_t(total), -1);
    std::vector<float> constant(size_t(total), 0.0f);
    std::vector<uint8_t> isConstant(size_t(total), 0);
    for (const auto& t : v.tiles)
        for (int32_t k = t.origin[2]; k < t.origin[2] + t.size; k += 8)
            for (int32_t j = t.origin[1]; j < t.origin[1] + t.size; j += 8)
                for (int32_t i = t.origin[0]; i < t.origin[0] + t.size; i += 8)
                {
                    const int64_t c = cellOf(i, j, k);
                    if (c >= 0)
                    {
                        isConstant[size_t(c)] = 1;
                        constant[size_t(c)] = t.value;
                    }
                }
    for (size_t l = 0; l < v.leafOrigins.size(); ++l)
    {
        const auto& o = v.leafOrigins[l];
        const int64_t c = cellOf(o[0], o[1], o[2]);
        if (c >= 0)
            leafOf[size_t(c)] = int32_t(l);
    }
    auto valueAt = [&](int32_t i, int32_t j, int32_t k) -> float {
        const int64_t c = cellOf(i, j, k);
        if (c < 0)
            return 0.0f;
        const int32_t l = leafOf[size_t(c)];
        if (l >= 0)
            return v.leafValues[size_t(l) * 512 + size_t(((i & 7) << 6) | ((j & 7) << 3) | (k & 7))];
        return isConstant[size_t(c)] ? constant[size_t(c)] : 0.0f;
    };
    // Cells that need a brick: every leaf, and any other cell whose filtered values aren't all one value (its own
    // value, tile or 0, differs from a neighbour's on its far faces, or a neighbour there is a leaf: filtering reaches
    // one voxel into the next cell). (Only leaves and their lower neighbours before: a tile's edge next to empty space
    // ended sharply instead of fading over a voxel; the volume test's tile half caught it.)
    std::vector<uint8_t> wants(size_t(total), 0);
    for (size_t c = 0; c < size_t(total); ++c)
    {
        if (leafOf[c] >= 0)
        {
            wants[c] = 1;
            continue;
        }
        const int32_t a = int32_t(c % size_t(cx)), b = int32_t((c / size_t(cx)) % size_t(cy)), d = int32_t(c / (size_t(cx) * cy));
        const float own = isConstant[c] ? constant[c] : 0.0f;
        for (int n = 1; n < 8 && !wants[c]; ++n)
        {
            const int32_t na = a + (n & 1), nb = b + ((n >> 1) & 1), nd = d + ((n >> 2) & 1);
            if (na >= cx || nb >= cy || nd >= cz)
            {
                if (own != 0.0f)
                    wants[c] = 1; // (outside the grid is empty)
                continue;
            }
            const size_t q = (size_t(nd) * cy + nb) * cx + na;
            if (leafOf[q] >= 0 || (isConstant[q] ? constant[q] : 0.0f) != own)
                wants[c] = 1;
        }
    }    std::vector<int32_t> cells(size_t(total), kVolumeCellEmpty);
    std::vector<float> cmax(size_t(total), 0.0f), cmin(size_t(total), 0.0f);
    std::vector<uint16_t> bricks; // 729 halves each
    uint32_t brickCount = 0;
    std::vector<float> tmp(729);
    for (size_t c = 0; c < size_t(total); ++c)
    {
        if (!wants[c])
        {
            if (isConstant[c] && constant[c] != 0.0f)
            {
                cells[c] = kVolumeCellConstant;
                cmax[c] = cmin[c] = constant[c];
            }
            continue;
        }
        const int32_t ox = (int32_t(c % size_t(cx)) + grid->cellLo[0]) * 8;
        const int32_t oy = (int32_t((c / size_t(cx)) % size_t(cy)) + grid->cellLo[1]) * 8;
        const int32_t oz = (int32_t(c / (size_t(cx) * cy)) + grid->cellLo[2]) * 8;
        const int32_t l = leafOf[c];
        float lo = 1e30f, hi = -1e30f;
        for (int z = 0; z < 9; ++z)
            for (int y = 0; y < 9; ++y)
                for (int x = 0; x < 9; ++x)
                {
                    float value;
                    if (l >= 0 && x < 8 && y < 8 && z < 8)
                        value = v.leafValues[size_t(l) * 512 + size_t((x << 6) | (y << 3) | z)];
                    else
                        value = valueAt(ox + x, oy + y, oz + z);
                    value = halfToFloat(floatToHalf(value)); // (bounds of what the texture holds)
                    tmp[size_t((z * 9 + y) * 9 + x)] = value;
                    lo = std::min(lo, value);
                    hi = std::max(hi, value);
                }
        if (lo == hi)
        {
            if (hi != 0.0f)
            {
                cells[c] = kVolumeCellConstant;
                cmax[c] = cmin[c] = hi;
            }
            continue;
        }
        cells[c] = int32_t(brickCount++);
        cmax[c] = hi;
        cmin[c] = lo;
        for (float f : tmp)
            bricks.push_back(floatToHalf(f));
    }
    // Atlas: bricks in a near-cube block.
    uint32_t ax = std::max(1u, uint32_t(std::ceil(std::cbrt(double(std::max(brickCount, 1u))))));
    ax = std::min(ax, 1800u);
    const uint32_t ay = ax;
    const uint32_t az = std::max(1u, (std::max(brickCount, 1u) + ax * ay - 1) / (ax * ay));
    grid->atlasBricks[0] = ax;
    grid->atlasBricks[1] = ay;
    grid->atlasBricks[2] = az;
    const size_t W = size_t(ax) * 9, H = size_t(ay) * 9, D = size_t(az) * 9;
    std::vector<uint16_t> atlas(W * H * D, 0);
    for (uint32_t b = 0; b < brickCount; ++b)
    {
        const size_t bx = b % ax, by = (b / ax) % ay, bz = b / (ax * ay);
        const uint16_t* src = bricks.data() + size_t(b) * 729;
        for (int z = 0; z < 9; ++z)
            for (int y = 0; y < 9; ++y)
                std::memcpy(&atlas[((bz * 9 + z) * H + (by * 9 + y)) * W + bx * 9], src + (z * 9 + y) * 9, 9 * 2);
    }
    const cudaChannelFormatDesc desc = cudaCreateChannelDescHalf();
    check(cudaMalloc3DArray(&grid->array, &desc, make_cudaExtent(W, H, D)), "3D array");
    cudaMemcpy3DParms copy = {};
    copy.srcPtr = make_cudaPitchedPtr(atlas.data(), W * 2, W, H);
    copy.dstArray = grid->array;
    copy.extent = make_cudaExtent(W, H, D);
    copy.kind = cudaMemcpyHostToDevice;
    check(cudaMemcpy3D(&copy), "bricks");
    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = grid->array;
    cudaTextureDesc tex = {};
    tex.addressMode[0] = tex.addressMode[1] = tex.addressMode[2] = cudaAddressModeClamp;
    tex.filterMode = cudaFilterModeLinear;
    tex.readMode = cudaReadModeElementType;
    tex.normalizedCoords = 0;
    check(cudaCreateTextureObject(&grid->texture, &res, &tex, nullptr), "texture");
    auto put = [&](auto*& dst, const auto& vec) {
        using T = std::remove_reference_t<decltype(vec[0])>;
        check(cudaMalloc(reinterpret_cast<void**>(&dst), vec.size() * sizeof(T)), "cells");
        check(cudaMemcpy(dst, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice), "cells");
    };
    put(grid->cells, cells);
    put(grid->cellMax, cmax);
    put(grid->cellMin, cmin);
    grid->hostCells = cells;
    grid->hostMax = cmax;
    grid->hostMin = cmin;
    grid->bytes = atlas.size() * 2 + size_t(total) * 12;
    grids_[src.get()] = grid;
    return grid;
}

void VolumeUploader::upload(const std::vector<Volume>& volumes, std::vector<std::string>& warnings)
{
    for (float* p : blurBuffers_)
        cudaFree(p);
    blurBuffers_.clear();
    // Grids no volume uses any more are let go after this upload.
    std::map<const VdbGrid*, std::shared_ptr<Grid>> keep;
    std::vector<GpuVolume> out;
    auto fill = [](GpuVolumeGrid& d, const Grid& g, const M34& worldToIndex, const M34& indexToWorld) {
        d.atlas = (unsigned long long)g.texture;
        d.cells = g.cells;
        d.cellMax = g.cellMax;
        d.cellMin = g.cellMin;
        for (int k = 0; k < 3; ++k)
        {
            d.cellLo[k] = g.cellLo[k];
            d.cellCount[k] = g.cellCount[k];
            d.atlasBricks[k] = g.atlasBricks[k];
        }
        for (int k = 0; k < 12; ++k)
        {
            d.worldToIndex[k] = float(worldToIndex[k]);
            d.indexToWorld[k] = float(indexToWorld[k]);
        }
    };
    std::vector<Emitter> emitters;
    std::vector<float> cdf;
    std::vector<int32_t> emitCells;
    for (const Volume& vol : volumes)
    {
        if (!vol.density || vol.density->leafOrigins.empty() && vol.density->tiles.empty())
        {
            warnings.push_back("Volume '" + vol.name + "' has no density: not rendered.");
            continue;
        }
        try
        {
            const std::shared_ptr<Grid> dg = gridFor(vol.density, warnings);
            if (!dg)
                continue;
            keep[vol.density.get()] = dg;
            GpuVolume gv = {};
            M34 placement;
            for (int k = 0; k < 12; ++k)
                placement[k] = vol.transform[k];
            const M34 indexToWorld = mul(placement, vol.density->indexToWorld);
            const M34 worldToIndex = inverse(indexToWorld);
            fill(gv.density, *dg, worldToIndex, indexToWorld);
            for (int k = 0; k < 12; ++k)
                gv.indexToWorld[k] = float(indexToWorld[k]);
            // World box: the corners of the cells' box.
            float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
            for (int corner = 0; corner < 8; ++corner)
            {
                double p[3];
                for (int k = 0; k < 3; ++k)
                    p[k] = double((dg->cellLo[k] + ((corner >> k) & 1 ? dg->cellCount[k] : 0)) * 8);
                for (int r = 0; r < 3; ++r)
                {
                    const double w = indexToWorld[r * 4] * p[0] + indexToWorld[r * 4 + 1] * p[1] + indexToWorld[r * 4 + 2] * p[2] +
                                     indexToWorld[r * 4 + 3];
                    lo[r] = std::min(lo[r], float(w));
                    hi[r] = std::max(hi[r], float(w));
                }
            }
            gv.boundsLo = make_float3(lo[0], lo[1], lo[2]);
            gv.boundsHi = make_float3(hi[0], hi[1], hi[2]);
            gv.scatter = make_float3(vol.scatterCoeff * vol.scatterTint.x, vol.scatterCoeff * vol.scatterTint.y,
                                     vol.scatterCoeff * vol.scatterTint.z);
            gv.absorb = make_float3(vol.absorptionCoeff * vol.absorptionTint.x, vol.absorptionCoeff * vol.absorptionTint.y,
                                    vol.absorptionCoeff * vol.absorptionTint.z);
            gv.scatter = make_float3(std::max(gv.scatter.x, 0.0f), std::max(gv.scatter.y, 0.0f), std::max(gv.scatter.z, 0.0f));
            gv.absorb = make_float3(std::max(gv.absorb.x, 0.0f), std::max(gv.absorb.y, 0.0f), std::max(gv.absorb.z, 0.0f));
            gv.extinctionMax = std::max({gv.scatter.x + gv.absorb.x, gv.scatter.y + gv.absorb.y, gv.scatter.z + gv.absorb.z});
            gv.anisotropy = std::clamp(vol.anisotropy, -0.99f, 0.99f);
            const float span = vol.densityOldMax - vol.densityOldMin;
            gv.densityScale = span != 0.0f ? (vol.densityNewMax - vol.densityNewMin) / span : 0.0f;
            gv.densityOffset = vol.densityNewMin - vol.densityOldMin * gv.densityScale;
            gv.emissionMode = 0;
            if (vol.emissionMode && vol.emission && (!vol.emission->leafOrigins.empty() || !vol.emission->tiles.empty()))
            {
                const std::shared_ptr<Grid> eg = gridFor(vol.emission, warnings);
                if (eg)
                {
                    keep[vol.emission.get()] = eg;
                    const M34 eToWorld = mul(placement, vol.emission->indexToWorld);
                    fill(gv.emission, *eg, inverse(eToWorld), eToWorld);
                    gv.emissionMode = vol.emissionMode;
                    const float es = vol.emissionOldMax - vol.emissionOldMin;
                    gv.emissionScale = es != 0.0f ? (vol.emissionNewMax - vol.emissionNewMin) / es : 0.0f;
                    gv.emissionOffset = vol.emissionNewMin - vol.emissionOldMin * gv.emissionScale;
                    gv.emissionTint = make_float3(vol.emissionTint.x, vol.emissionTint.y, vol.emissionTint.z);
                    gv.blackbodyKelvin = vol.blackbodyKelvin;
                    gv.blackbodyIntensity = vol.blackbodyIntensity;
                    if (gv.emissionMode == 1 && vol.emissionRamp.size() >= 2)
                    {
                        std::vector<float3> ramp;
                        for (const Vec3& c : vol.emissionRamp)
                            ramp.push_back(make_float3(std::max(c.x, 0.0f), std::max(c.y, 0.0f), std::max(c.z, 0.0f)));
                        float3* dev = nullptr;
                        check(cudaMalloc(reinterpret_cast<void**>(&dev), ramp.size() * sizeof(float3)), "ramp");
                        check(cudaMemcpy(dev, ramp.data(), ramp.size() * sizeof(float3), cudaMemcpyHostToDevice), "ramp");
                        blurBuffers_.push_back(reinterpret_cast<float*>(dev));
                        gv.emissionRamp = dev;
                        gv.emissionRampSize = uint32_t(ramp.size());
                    }
                    {
                        float r, g, b, Y;
                        blackbodyRgb(vol.blackbodyKelvin, r, g, b, Y);
                        gv.blackbodyNorm = Y > 0.0f ? Y : 1.0f;
                    }
                    // As a light: every cell that can glow, by how brightly it can (largest value x tint).
                    const float tint = std::max({vol.emissionTint.x, vol.emissionTint.y, vol.emissionTint.z, 0.0f}) *
                                       (gv.emissionMode == 2 ? std::max(vol.blackbodyIntensity, 0.0f) : 1.0f);
                    Emitter em{uint32_t(out.size()), uint32_t(emitCells.size()), uint32_t(cdf.size()), 0, 0.0f, 0.0f};
                    double total = 0.0;
                    std::vector<double> w;
                    for (size_t c = 0; c < eg->hostCells.size(); ++c)
                    {
                        if (eg->hostCells[c] == kVolumeCellEmpty)
                            continue;
                        float e = std::max({eg->hostMax[c] * gv.emissionScale + gv.emissionOffset,
                                            eg->hostMin[c] * gv.emissionScale + gv.emissionOffset, 0.0f}) * tint;
                        if (gv.emissionMode == 1 && gv.emissionRamp && e > 0.0f)
                        {
                            // (the brightest ramp colour up to the cell's largest value)
                            const size_t n = vol.emissionRamp.size();
                            const size_t last = std::min(n - 1, size_t(std::ceil(std::min(e / tint, 1.0f) * float(n - 1))));
                            float m = 0.0f;
                            for (size_t r = 0; r <= last; ++r)
                                m = std::max({m, vol.emissionRamp[r].x, vol.emissionRamp[r].y, vol.emissionRamp[r].z});
                            e = tint * m;
                        }
                        if (gv.emissionMode == 2 && e > 0.0f)
                        {
                            // (how brightly the hottest value in the cell glows: blackbody brightness climbs steeply)
                            float r, g, b, Y;
                            blackbodyRgb(e / tint * gv.blackbodyKelvin, r, g, b, Y);
                            e = tint * Y / gv.blackbodyNorm;
                        }
                        if (e <= 0.0f)
                            continue;
                        emitCells.push_back(int32_t(c));
                        w.push_back(e);
                        total += e;
                    }
                    if (!w.empty() && total > 0.0)
                    {
                        em.count = uint32_t(w.size());
                        double run = 0.0;
                        cdf.push_back(0.0f);
                        for (double x : w)
                        {
                            run += x;
                            cdf.push_back(float(run / total));
                        }
                        cdf.back() = 1.0f;
                        const double det = std::fabs(eToWorld[0] * (eToWorld[5] * eToWorld[10] - eToWorld[6] * eToWorld[9]) -
                                                     eToWorld[1] * (eToWorld[4] * eToWorld[10] - eToWorld[6] * eToWorld[8]) +
                                                     eToWorld[2] * (eToWorld[4] * eToWorld[9] - eToWorld[5] * eToWorld[8]));
                        em.cellVolume = float(det * 512.0);
                        em.halfVoxel = float(0.5 * std::cbrt(det));
                        emitters.push_back(em);
                    }
                    else
                        emitCells.resize(em.cellFirst);
                }
            }
            // Velocity motion blur.
            if (vol.velocity[0] && vol.velocity[1] && vol.velocity[2] && vol.shutterClose != vol.shutterOpen)
            {
                std::shared_ptr<Grid> vg[3];
                for (int k = 0; k < 3; ++k)
                    vg[k] = gridFor(vol.velocity[k], warnings);
                if (vg[0] && vg[1] && vg[2])
                {
                    double vmax2 = 0.0; // largest speed (bound: each component's largest size)
                    for (int k = 0; k < 3; ++k)
                    {
                        keep[vol.velocity[k].get()] = vg[k];
                        const M34 vToWorld = mul(placement, vol.velocity[k]->indexToWorld);
                        fill(gv.velocity[k], *vg[k], inverse(vToWorld), vToWorld);
                        float m = 0.0f;
                        for (size_t c = 0; c < vg[k]->hostMax.size(); ++c)
                            m = std::max({m, std::fabs(vg[k]->hostMax[c]), std::fabs(vg[k]->hostMin[c])});
                        vmax2 += double(m) * m;
                    }
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            gv.velocityToWorld[r * 3 + c] = float(placement[r * 4 + c] * vol.velocityScale);
                    gv.shutterOpen = vol.shutterOpen;
                    gv.shutterSpan = vol.shutterClose - vol.shutterOpen;
                    // How far anything moves (world), and in density cells.
                    double stretch = 0.0; // largest length the placement gives a unit vector (column norms)
                    for (int c = 0; c < 3; ++c)
                        stretch = std::max(stretch, std::sqrt(placement[c] * placement[c] + placement[4 + c] * placement[4 + c] +
                                                              placement[8 + c] * placement[8 + c]));
                    const double dtMax = std::max(std::fabs(vol.shutterOpen), std::fabs(vol.shutterClose));
                    const double moveWorld = std::sqrt(vmax2) * std::fabs(vol.velocityScale) * stretch * dtMax;
                    double toIndex = 0.0; // largest length worldToIndex gives a unit vector
                    for (int c = 0; c < 3; ++c)
                        toIndex = std::max(toIndex, std::sqrt(worldToIndex[c] * worldToIndex[c] + worldToIndex[4 + c] * worldToIndex[4 + c] +
                                                              worldToIndex[8 + c] * worldToIndex[8 + c]));
                    const int reach = int(std::ceil(moveWorld * toIndex / 8.0));
                    if (std::getenv("BV_TIMING"))
                        std::printf("BV_TIMING     volume '%s' motion blur: moves up to %.3g cm, %d cells\n", vol.name.c_str(), moveWorld, reach);
                    if (reach > 0)
                    {
                        // Each cell's majorant: the largest density within `reach` cells (a max filter, axis by axis).
                        int32_t n[3];
                        for (int k = 0; k < 3; ++k)
                        {
                            gv.blurLo[k] = dg->cellLo[k] - reach;
                            n[k] = gv.blurCount[k] = dg->cellCount[k] + 2 * reach;
                        }
                        const size_t total = size_t(n[0]) * n[1] * n[2];
                        if (total > 256ull * 1024 * 1024)
                            warnings.push_back("Volume '" + vol.name + "': motion blur reaches too far (" + std::to_string(reach) +
                                               " cells); left sharp.");
                        else
                        {
                            std::vector<float> a(total, 0.0f), b(total, 0.0f);
                            for (int z = 0; z < dg->cellCount[2]; ++z)
                                for (int y = 0; y < dg->cellCount[1]; ++y)
                                    for (int x = 0; x < dg->cellCount[0]; ++x)
                                    {
                                        const size_t src = (size_t(z) * dg->cellCount[1] + y) * dg->cellCount[0] + x;
                                        const float m = dg->hostCells[src] == kVolumeCellEmpty ? 0.0f : dg->hostMax[src];
                                        a[(size_t(z + reach) * n[1] + (y + reach)) * n[0] + (x + reach)] = m;
                                    }
                            auto at = [&](int x, int y, int z) { return (size_t(z) * n[1] + y) * n[0] + x; };
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                for (int z = 0; z < n[2]; ++z)
                                    for (int y = 0; y < n[1]; ++y)
                                        for (int x = 0; x < n[0]; ++x)
                                        {
                                            float m = 0.0f;
                                            const int c[3] = {x, y, z};
                                            for (int d = -reach; d <= reach; ++d)
                                            {
                                                int q[3] = {c[0], c[1], c[2]};
                                                q[axis] += d;
                                                if (q[axis] < 0 || q[axis] >= n[axis])
                                                    continue;
                                                m = std::max(m, a[at(q[0], q[1], q[2])]);
                                            }
                                            b[at(x, y, z)] = m;
                                        }
                                a.swap(b);
                            }
                            float* devMax = nullptr;
                            check(cudaMalloc(reinterpret_cast<void**>(&devMax), total * sizeof(float)), "blur");
                            check(cudaMemcpy(devMax, a.data(), total * sizeof(float), cudaMemcpyHostToDevice), "blur");
                            blurBuffers_.push_back(devMax);
                            gv.blurMax = devMax;
                            const float grow = float(moveWorld);
                            gv.boundsLo = make_float3(gv.boundsLo.x - grow, gv.boundsLo.y - grow, gv.boundsLo.z - grow);
                            gv.boundsHi = make_float3(gv.boundsHi.x + grow, gv.boundsHi.y + grow, gv.boundsHi.z + grow);
                        }
                    }
                    if (!gv.blurMax)
                    {
                        // (no blur after all: plain lookups)
                        for (int k = 0; k < 3; ++k)
                            gv.velocity[k].atlas = 0;
                    }
                }
            }
            // Colour grids.
            auto colourGrids = [&](const std::shared_ptr<const VdbGrid>* src, GpuVolumeGrid* dst) {
                if (!src[0] || !src[1] || !src[2])
                    return;
                std::shared_ptr<Grid> cg[3];
                for (int k = 0; k < 3; ++k)
                    if (!(cg[k] = gridFor(src[k], warnings)))
                        return;
                for (int k = 0; k < 3; ++k)
                {
                    keep[src[k].get()] = cg[k];
                    const M34 toWorld = mul(placement, src[k]->indexToWorld);
                    fill(dst[k], *cg[k], inverse(toWorld), toWorld);
                }
            };
            colourGrids(vol.scatterColor, gv.scatterColor);
            colourGrids(vol.absorptionColor, gv.absorbColor);
            colourGrids(vol.emissionColor, gv.emitColor);
            gv.shadowDensityScale = std::max(vol.shadowDensityScale, 0.0f);
            gv.visibility = (vol.visibleToCamera ? VisCamera : 0u) | (vol.castsShadows ? VisShadow : 0u) |
                            (vol.visibleInReflections ? VisReflection : 0u) | (vol.visibleInRefractions ? VisRefraction : 0u) |
                            (vol.visibleToGI ? VisGI : 0u);
            if (std::getenv("BV_TIMING"))
                std::printf("BV_TIMING     volume '%s': velocity atlas %llu, shutter %g + %g, blur %p, ext %g\n", vol.name.c_str(),
                            gv.velocity[0].atlas, gv.shutterOpen, gv.shutterSpan, (const void*)gv.blurMax, gv.extinctionMax);
            if (gv.extinctionMax <= 0.0f && gv.emissionMode == 0)
                continue; // (nothing to see)
            out.push_back(gv);
        }
        catch (const std::exception& e)
        {
            warnings.push_back("Volume '" + vol.name + "': " + e.what());
        }
    }
    if (out.size() > 32)
    {
        warnings.push_back("More than 32 volumes: only the first 32 are rendered.");
        out.resize(32);
    }
    grids_.swap(keep);
    cudaFree(emitCdf_);
    cudaFree(emitCells_);
    emitCdf_ = nullptr;
    emitCells_ = nullptr;
    emitters_ = emitters;
    if (!emitters.empty())
    {
        check(cudaMalloc(reinterpret_cast<void**>(&emitCdf_), cdf.size() * sizeof(float)), "glow");
        check(cudaMemcpy(emitCdf_, cdf.data(), cdf.size() * sizeof(float), cudaMemcpyHostToDevice), "glow");
        check(cudaMalloc(reinterpret_cast<void**>(&emitCells_), emitCells.size() * sizeof(int32_t)), "glow");
        check(cudaMemcpy(emitCells_, emitCells.data(), emitCells.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "glow");
    }
    cudaFree(device_);
    device_ = nullptr;
    count_ = uint32_t(out.size());
    if (!out.empty())
    {
        check(cudaMalloc(reinterpret_cast<void**>(&device_), out.size() * sizeof(GpuVolume)), "volumes");
        check(cudaMemcpy(device_, out.data(), out.size() * sizeof(GpuVolume), cudaMemcpyHostToDevice), "volumes");
    }
}

} // namespace bv
