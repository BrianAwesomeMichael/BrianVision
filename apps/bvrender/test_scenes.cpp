#include "test_scenes.h"

#include "bv/exr.h"
#include "bv/fur.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>

namespace fs = std::filesystem;

namespace bv
{
namespace
{

constexpr float kPiF = 3.14159265f;

// --- geometry helpers ---------------------------------------------------------------------

// UV sphere with smooth normals and UVs (u around, v up), centred on the origin.
// uSpan stretches u (2 = covers UDIM tiles 1001 and 1002).
Mesh makeSphereMesh(float radius, int rings, int segments, uint32_t material, float uSpan = 1.0f)
{
    Mesh m;
    m.materialId = material;
    for (int r = 0; r <= rings; ++r)
    {
        const float v = float(r) / rings * kPiF;
        for (int s = 0; s <= segments; ++s)
        {
            const float u = float(s) / segments * 2.0f * kPiF;
            const Vec3 n{std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u)};
            m.normals.push_back(n);
            m.positions.push_back({n.x * radius, n.y * radius, n.z * radius});
            m.uvs.push_back({uSpan * float(s) / segments, 1.0f - float(r) / rings});
        }
    }
    for (int r = 0; r < rings; ++r)
        for (int s = 0; s < segments; ++s)
        {
            const uint32_t a = r * (segments + 1) + s, b = a + segments + 1;
            m.indices.insert(m.indices.end(), {a, a + 1, b, a + 1, b + 1, b});
        }
    return m;
}

// A square in the XZ plane facing +Y, with UVs repeating `uvRepeat` times across it.
Mesh makeFloor(float halfSize, uint32_t material, float uvRepeat = 1.0f)
{
    Mesh m;
    m.materialId = material;
    m.positions = {{-halfSize, 0, -halfSize}, {halfSize, 0, -halfSize}, {halfSize, 0, halfSize}, {-halfSize, 0, halfSize}};
    m.normals = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
    m.uvs = {{0, uvRepeat}, {uvRepeat, uvRepeat}, {uvRepeat, 0}, {0, 0}};
    m.indices = {0, 2, 1, 0, 3, 2};
    return m;
}

// A wall in the XY plane facing +Z.
Mesh makeWall(float halfWidth, float height, uint32_t material)
{
    Mesh m;
    m.materialId = material;
    m.positions = {{-halfWidth, 0, 0}, {halfWidth, 0, 0}, {halfWidth, height, 0}, {-halfWidth, height, 0}};
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uvs = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 1, 2, 0, 2, 3};
    return m;
}

Transform translate(float x, float y, float z)
{
    return {1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z};
}

Vec3 normalized(Vec3 v)
{
    const float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return {v.x / l, v.y / l, v.z / l};
}

Vec3 crossV(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// Light transform at `pos` shining along `dir` (lights shine down local -Z, like Maya).
// sx, sy scale local X and Y (an area light is -1..1, so its size is 2 * sx by 2 * sy).
Transform lightTransform(Vec3 pos, Vec3 dir, float sx = 1.0f, float sy = 1.0f)
{
    const Vec3 z = normalized({-dir.x, -dir.y, -dir.z});
    Vec3 up{0, 1, 0};
    if (std::fabs(z.y) > 0.99f)
        up = {0, 0, 1};
    const Vec3 x = normalized(crossV(up, z));
    const Vec3 y = crossV(z, x);
    return {x.x * sx, y.x * sy, z.x, pos.x, x.y * sx, y.y * sy, z.y, pos.y, x.z * sx, y.z * sy, z.z, pos.z};
}

Light sunLight(Vec3 towardsSun, float irradiance, Vec3 colour = {1.0f, 0.95f, 0.85f}, float angleDeg = 0.53f)
{
    Light l;
    l.name = "sun";
    l.type = LightType::Directional;
    l.transform = lightTransform({0, 0, 0}, {-towardsSun.x, -towardsSun.y, -towardsSun.z});
    l.intensity = irradiance;
    l.color = colour;
    l.angularDiameter = angleDeg;
    return l;
}

Light domeLight(const std::string& hdri, float intensity, Vec3 colour = {1, 1, 1})
{
    Light l;
    l.name = "dome";
    l.type = LightType::Dome;
    l.texture.path = hdri;
    l.intensity = intensity;
    l.color = colour;
    l.visibleToCamera = true;
    return l;
}

// Writes a small latitude-longitude sky gradient to the temp folder and returns its path.
std::string gradientSky(const std::string& name, Vec3 zenith, Vec3 horizon, Vec3 ground)
{
    const uint32_t w = 256, h = 128;
    std::vector<float> rgb(size_t(w) * h * 3);
    for (uint32_t y = 0; y < h; ++y)
    {
        const float up = std::cos(kPiF * (y + 0.5f) / h); // direction's height, +1 at the top
        Vec3 c;
        if (up >= 0.0f)
        {
            const float t = std::sqrt(up);
            c = {horizon.x + (zenith.x - horizon.x) * t, horizon.y + (zenith.y - horizon.y) * t,
                 horizon.z + (zenith.z - horizon.z) * t};
        }
        else
        {
            const float t = std::fmin(1.0f, -up * 8.0f);
            c = {horizon.x + (ground.x - horizon.x) * t, horizon.y + (ground.y - horizon.y) * t,
                 horizon.z + (ground.z - horizon.z) * t};
        }
        for (uint32_t x = 0; x < w; ++x)
        {
            float* p = &rgb[(size_t(y) * w + x) * 3];
            p[0] = c.x;
            p[1] = c.y;
            p[2] = c.z;
        }
    }
    const std::string path = (fs::temp_directory_path() / ("bv_sky_" + name + ".exr")).string();
    writeExrRgb(path, w, h, rgb);
    return path;
}

std::string dayGradient() { return gradientSky("day", {0.25f, 0.45f, 1.0f}, {0.9f, 0.95f, 1.0f}, {0.25f, 0.23f, 0.2f}); }

Material diffuse(const char* name, Vec3 colour, float roughness = 0.5f)
{
    Material m;
    m.name = name;
    m.baseColor = colour;
    m.specularRoughness = roughness;
    return m;
}

uint32_t addBall(Scene& s, uint32_t material, float x, float y, float z, float radius)
{
    SphereSet ball;
    ball.materialId = material;
    ball.spheres.push_back({x, y, z, radius});
    s.sphereSets.push_back(ball);
    const uint32_t geometry = uint32_t(s.meshes.size() + s.sphereSets.size() - 1);
    s.instances.push_back({geometry, identityTransform()});
    return geometry;
}

// --- scenes ---------------------------------------------------------------------------------

// Floor, a mesh sphere placed three times (instancing), a cluster of "cells" made of
// built-in spheres, and one glowing sphere. Centimetres, Y up.
Scene basicScene()
{
    Scene s;
    Material glowMat = diffuse("glow", {0.1f, 0.1f, 0.1f});
    glowMat.emissionColor = {4.0f, 6.0f, 12.0f};
    glowMat.emissionWeight = 1.0f;
    s.materials = {diffuse("floor", {0.55f, 0.55f, 0.55f}, 0.7f), diffuse("tissue", {0.8f, 0.25f, 0.2f}, 0.4f),
                   diffuse("cells", {0.85f, 0.75f, 0.6f}, 0.5f), glowMat};

    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.meshes.push_back(makeSphereMesh(20.0f, 64, 128, 1));

    SphereSet cells;
    cells.materialId = 2;
    uint32_t seed = 12345;
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / 16777216.0f;
    };
    for (int i = 0; i < 4000; ++i)
    {
        const float a = rnd() * 6.2831853f, r = std::sqrt(rnd()) * 60.0f;
        const float radius = 1.0f + rnd() * 2.5f;
        cells.spheres.push_back({std::cos(a) * r, radius + rnd() * 25.0f * (1.0f - r / 60.0f), std::sin(a) * r - 40.0f, radius});
    }
    s.sphereSets.push_back(cells);
    SphereSet glow;
    glow.materialId = 3;
    glow.spheres.push_back({0, 0, 0, 6.0f});
    s.sphereSets.push_back(glow);

    // Geometry index: meshes first (0 floor, 1 sphere), then sphere sets (2 cells, 3 glow).
    s.instances = {{0, identityTransform()}, {1, translate(-55, 20, 20)}, {1, translate(0, 20, 35)},
                   {1, translate(55, 20, 20)}, {2, identityTransform()}, {3, translate(25, 6, 70)}};

    s.lights = {domeLight(dayGradient(), 1.0f), sunLight({0.5f, 0.8f, 0.3f}, 3.0f)};
    s.camera.position = {0, 70, 230};
    s.camera.target = {0, 15, 10};
    s.camera.focalLengthMm = 40.0f;
    return s;
}

// One ball per kind of material, in two rows, lit from behind-right so translucency shows.
Scene materialsScene()
{
    Scene s;
    std::vector<Material> mats;
    mats.push_back(diffuse("floor", {0.45f, 0.45f, 0.45f}, 0.6f));

    mats.push_back(diffuse("plastic", {0.7f, 0.08f, 0.06f}, 0.25f));
    Material coated = diffuse("coated paint", {0.05f, 0.15f, 0.55f}, 0.5f);
    coated.coatWeight = 1.0f;
    coated.coatRoughness = 0.02f;
    mats.push_back(coated);
    Material gold;
    gold.name = "gold";
    gold.metalness = 1.0f;
    gold.baseColor = {1.0f, 0.71f, 0.29f};
    gold.specularColor = {1.0f, 0.86f, 0.6f};
    gold.specularRoughness = 0.2f;
    mats.push_back(gold);
    Material steel;
    steel.name = "brushed steel";
    steel.metalness = 1.0f;
    steel.baseColor = {0.62f, 0.62f, 0.64f};
    steel.specularRoughness = 0.5f;
    mats.push_back(steel);
    Material glass;
    glass.name = "clear glass";
    glass.transmissionWeight = 1.0f;
    glass.specularRoughness = 0.0f;
    mats.push_back(glass);
    Material frosted = glass;
    frosted.name = "frosted glass";
    frosted.specularRoughness = 0.35f;
    mats.push_back(frosted);

    Material green = glass;
    green.name = "green liquid";
    green.transmissionColor = {0.25f, 0.8f, 0.45f};
    green.transmissionDepth = 8.0f;
    mats.push_back(green);
    Material skin;
    skin.name = "skin";
    skin.baseColor = {0.8f, 0.5f, 0.4f};
    skin.subsurfaceWeight = 1.0f;
    skin.subsurfaceColor = {0.85f, 0.5f, 0.4f};
    skin.subsurfaceRadius = {1.0f, 0.35f, 0.2f};
    skin.specularRoughness = 0.35f;
    skin.specularIor = 1.4f;
    mats.push_back(skin);
    Material wax = skin;
    wax.name = "organ / wax";
    wax.subsurfaceColor = {0.9f, 0.72f, 0.55f};
    wax.subsurfaceRadius = {1.0f, 0.8f, 0.6f};
    wax.subsurfaceScale = 4.0f;
    wax.specularRoughness = 0.15f;
    mats.push_back(wax);
    Material membrane;
    membrane.name = "membrane";
    membrane.thinWalled = true;
    membrane.subsurfaceWeight = 1.0f;
    membrane.subsurfaceColor = {0.9f, 0.55f, 0.45f};
    membrane.baseColor = {0.9f, 0.55f, 0.45f};
    membrane.specularRoughness = 0.2f;
    mats.push_back(membrane);
    Material velvet = diffuse("velvet", {0.08f, 0.01f, 0.1f}, 0.6f);
    velvet.sheenWeight = 1.0f;
    velvet.sheenColor = {0.75f, 0.45f, 0.9f};
    mats.push_back(velvet);
    Material glow = diffuse("emission", {0.2f, 0.2f, 0.2f});
    glow.emissionWeight = 4.0f;
    glow.emissionColor = {1.0f, 0.55f, 0.2f};
    mats.push_back(glow);
    s.materials = mats;

    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.instances.push_back({0, identityTransform()});
    const float radius = 9.0f, spacing = 22.0f;
    for (uint32_t i = 1; i < mats.size(); ++i)
    {
        const int k = int(i) - 1, row = k / 6, col = k % 6;
        addBall(s, i, (col - 2.5f) * spacing, radius, row == 0 ? -14.0f : 14.0f, radius);
    }
    s.lights = {domeLight(dayGradient(), 1.0f), sunLight({0.45f, 0.55f, -0.7f}, 3.5f)};
    s.camera.position = {0, 48, 140};
    s.camera.target = {0, 8, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// 30,000 subsurface "cells", glassy vesicles, a glowing core, backlit, on a membrane dome.
Scene cellsScene()
{
    Scene s;
    Material floor = diffuse("floor", {0.2f, 0.2f, 0.22f}, 0.5f);
    Material cell;
    cell.name = "cells";
    cell.baseColor = {0.8f, 0.25f, 0.25f};
    cell.subsurfaceWeight = 1.0f;
    cell.subsurfaceColor = {0.85f, 0.25f, 0.22f};
    cell.subsurfaceRadius = {1.0f, 0.3f, 0.2f};
    cell.subsurfaceScale = 0.6f;
    cell.specularRoughness = 0.25f;
    cell.specularIor = 1.38f;
    Material vesicle;
    vesicle.name = "vesicles";
    vesicle.transmissionWeight = 1.0f;
    vesicle.transmissionColor = {0.75f, 0.9f, 1.0f};
    vesicle.transmissionDepth = 3.0f;
    vesicle.specularRoughness = 0.05f;
    vesicle.specularIor = 1.33f;
    Material core = diffuse("core", {0.1f, 0.1f, 0.1f});
    core.emissionWeight = 6.0f;
    core.emissionColor = {0.3f, 0.7f, 1.0f};
    Material membrane;
    membrane.name = "membrane";
    membrane.thinWalled = true;
    membrane.subsurfaceWeight = 1.0f;
    membrane.subsurfaceColor = {0.95f, 0.75f, 0.6f};
    membrane.specularRoughness = 0.3f;
    s.materials = {floor, cell, vesicle, core, membrane};

    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.instances.push_back({0, identityTransform()});
    s.meshes.push_back(makeSphereMesh(1.0f, 64, 128, 4));
    s.instances.push_back({1, Transform{70, 0, 0, 0, 0, 70, 0, 0, 0, 0, 70, -120}});

    uint32_t seed = 777;
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / 16777216.0f;
    };
    SphereSet cells, vesicles, coreSet;
    cells.materialId = 1;
    vesicles.materialId = 2;
    coreSet.materialId = 3;
    for (int i = 0; i < 30000; ++i)
    {
        const float u = rnd(), v = rnd(), w = rnd();
        const float theta = 6.2831853f * u, phi = std::acos(2.0f * v - 1.0f), r = 40.0f * std::cbrt(w);
        const float x = r * std::sin(phi) * std::cos(theta), y = 45.0f + r * std::cos(phi), z = r * std::sin(phi) * std::sin(theta);
        if (i % 40 == 0)
            vesicles.spheres.push_back({x, y, z, 2.0f + 2.0f * rnd()});
        else
            cells.spheres.push_back({x, y, z, 0.5f + 0.7f * rnd()});
    }
    coreSet.spheres.push_back({0.0f, 45.0f, 0.0f, 5.0f});
    s.sphereSets = {cells, vesicles, coreSet};
    for (uint32_t g = 2; g < 5; ++g)
        s.instances.push_back({g, identityTransform()});

    s.lights = {domeLight(gradientSky("dusk", {0.05f, 0.07f, 0.12f}, {0.12f, 0.12f, 0.15f}, {0.03f, 0.03f, 0.03f}), 1.0f),
                sunLight({0.7f, 0.5f, -0.5f}, 4.0f, {1.0f, 0.95f, 0.85f}, 3.0f)};
    s.camera.position = {0, 60, 230};
    s.camera.target = {0, 45, 10};
    s.camera.focalLengthMm = 50.0f;
    s.camera.fStop = 2.8f;
    return s;
}

// White furnace: white versions of each material inside a uniform white dome, nothing else.
// A material that neither loses nor invents energy disappears into the background (value 1).
Scene furnaceScene(bool meshBalls)
{
    Scene s;
    const Vec3 white{1, 1, 1};
    std::vector<Material> mats;
    Material m;
    m.baseColor = white;
    m.specularWeight = 0.0f;
    m.name = "diffuse";
    mats.push_back(m);
    m = Material{};
    m.baseColor = white;
    m.specularRoughness = 0.3f;
    m.name = "plastic r0.3";
    mats.push_back(m);
    m = Material{};
    m.metalness = 1.0f;
    m.baseColor = white;
    m.specularRoughness = 0.05f;
    m.name = "metal r0.05";
    mats.push_back(m);
    m.specularRoughness = 0.5f;
    m.name = "metal r0.5";
    mats.push_back(m);
    m = Material{};
    m.transmissionWeight = 1.0f;
    m.specularRoughness = 0.0f;
    m.name = "glass r0";
    mats.push_back(m);
    m = Material{};
    m.transmissionWeight = 1.0f;
    m.specularRoughness = 0.3f;
    m.name = "glass r0.3";
    mats.push_back(m);
    m = Material{};
    m.baseColor = white;
    m.coatWeight = 1.0f;
    m.name = "coat on plastic";
    mats.push_back(m);
    m = Material{};
    m.subsurfaceWeight = 1.0f;
    m.subsurfaceColor = white;
    m.name = "subsurface";
    mats.push_back(m);
    m = Material{};
    m.baseColor = white;
    m.sheenWeight = 1.0f;
    m.name = "sheen on plastic";
    mats.push_back(m);
    m = Material{};
    m.thinWalled = true;
    m.subsurfaceWeight = 1.0f;
    m.subsurfaceColor = white;
    m.name = "thin translucent";
    mats.push_back(m);
    m = Material{};
    m.baseColor = white;
    m.opacity = 0.5f;
    m.name = "half opacity";
    mats.push_back(m);
    m = Material{};
    m.metalness = 1.0f;
    m.baseColor = white;
    m.specularRoughness = 0.4f;
    m.specularAnisotropy = 0.8f;
    m.name = "anisotropic metal";
    mats.push_back(m);
    // Redshift classic Material's Beckmann highlight shape.
    m = Material{};
    m.metalness = 1.0f;
    m.baseColor = white;
    m.specularRoughness = 0.5f;
    m.beckmann = true;
    m.name = "beckmann metal r0.5";
    mats.push_back(m);
    m = Material{};
    m.transmissionWeight = 1.0f;
    m.specularRoughness = 0.3f;
    m.beckmann = true;
    m.name = "beckmann glass r0.3";
    mats.push_back(m);
    m = Material{};
    m.baseColor = white;
    m.coatWeight = 1.0f;
    m.coatRoughness = 0.3f;
    m.coatBeckmann = true;
    m.name = "beckmann coat r0.3";
    mats.push_back(m);
    m = Material{};
    m.transmissionWeight = 1.0f;
    m.skipInsideReflections = true;
    m.name = "glass skip inside";
    mats.push_back(m);
    // BV_FURNACE_FULL=1: also materials only the full programs draw (the scene then runs those).
    if (std::getenv("BV_FURNACE_FULL"))
    {
        m = Material{};
        m.baseColor = white;
        m.specularWeight = 0.0f;
        m.diffuseRoughness = 1.0f;
        m.name = "rough diffuse r1";
        mats.push_back(m);
        m = Material{};
        m.metalness = 1.0f;
        m.baseColor = white;
        m.specularRoughness = 0.5f;
        m.ashikhmin = true;
        m.name = "ashikhmin metal r0.5";
        mats.push_back(m);
    }
    s.materials = mats;

    const float radius = 9.0f, spacing = 22.0f;
    for (uint32_t i = 0; i < mats.size(); ++i)
    {
        // BV_FURNACE_ONLY=<n>: just that ball (the others reflect in a shiny one and hide what it does itself).
        if (const char* only = std::getenv("BV_FURNACE_ONLY"))
            if (uint32_t(std::atoi(only)) != i)
                continue;
        const int row = int(i) / 6, col = int(i) % 6;
        const float x = (col - 2.5f) * spacing, y = 20.0f - 20.0f * float(row);
        if (meshBalls)
        {
            // BV_FURNACE_TESS=<rings>: coarser or finer balls (does a loss come from the facets?).
            const char* tess = std::getenv("BV_FURNACE_TESS");
            const uint32_t rings = tess ? uint32_t(std::max(4, std::atoi(tess))) : 96u;
            s.meshes.push_back(makeSphereMesh(radius, rings, rings * 2, i));
            s.instances.push_back({uint32_t(s.meshes.size() - 1), translate(x, y, 0.0f)});
        }
        else
        {
            SphereSet ball;
            ball.materialId = i;
            ball.spheres.push_back({x, y, 0.0f, radius});
            s.sphereSets.push_back(ball);
            s.instances.push_back({uint32_t(s.sphereSets.size() - 1), identityTransform()});
        }
    }
    Light dome;
    dome.type = LightType::Dome;
    dome.name = "white dome";
    dome.visibleToCamera = true;
    s.lights = {dome};
    s.camera.position = {0, 0, 150};
    s.camera.target = {0, 0, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// A small stage with one of each light: point, spot, rect, disk, and a dim HDRI dome.
Scene lightsScene(const std::string& tex)
{
    Scene s;
    s.textureFolder = tex;
    s.materials = {diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.4f), diffuse("wall", {0.6f, 0.6f, 0.6f}, 0.8f),
                   diffuse("white", {0.8f, 0.8f, 0.8f}, 0.3f)};
    Material chrome;
    chrome.name = "chrome";
    chrome.metalness = 1.0f;
    chrome.baseColor = {0.9f, 0.9f, 0.9f};
    chrome.specularRoughness = 0.05f;
    s.materials.push_back(chrome);

    s.meshes.push_back(makeFloor(300.0f, 0));
    s.meshes.push_back(makeWall(300.0f, 300.0f, 1));
    s.instances = {{0, identityTransform()}, {1, translate(0, 0, -60)}};
    addBall(s, 2, -60, 15, 0, 15);
    addBall(s, 2, -20, 15, 0, 15);
    addBall(s, 3, 20, 15, 0, 15);
    addBall(s, 2, 60, 15, 0, 15);

    Light point;
    point.name = "point";
    point.type = LightType::Point;
    point.transform = translate(-60, 50, 20);
    point.radius = 3.0f;
    point.color = {1.0f, 0.7f, 0.4f};
    point.intensity = 2500.0f;
    point.visibleToCamera = true;

    Light spot;
    spot.name = "spot";
    spot.type = LightType::Spot;
    spot.transform = lightTransform({-20, 90, 30}, {0, -1, -0.35f});
    spot.radius = 1.0f;
    spot.coneAngle = 30.0f;
    spot.penumbraAngle = 6.0f;
    spot.intensity = 9000.0f;

    Light rect;
    rect.name = "rect";
    rect.type = LightType::Rect;
    rect.transform = lightTransform({20, 70, 20}, {0, -1, 0}, 15.0f, 8.0f);
    rect.intensity = 5000.0f;
    rect.visibleToCamera = true;

    Light disk;
    disk.name = "disk";
    disk.type = LightType::Disk;
    disk.transform = lightTransform({100, 30, 10}, {-1, -0.2f, 0}, 10.0f, 10.0f);
    disk.color = {0.4f, 0.6f, 1.0f};
    disk.intensity = 4000.0f;
    disk.visibleToCamera = true;

    s.lights = {point, spot, rect, disk, domeLight("sky_sun.hdr", 0.05f)};
    s.camera.position = {0, 45, 170};
    s.camera.target = {0, 20, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// Textures, UDIMs, normal and bump maps, anisotropy and thin film, lit by an HDRI with a sun.
// Cylinder and mesh lights over matte, glossy and chrome balls. The mesh light is a ball of triangles;
// BV_SHAPES_BALL=1 swaps it for the built-in ball light of the same size and brightness (the two
// pictures should match), BV_SHAPES_ONLY=cylinder|mesh keeps one light.
Scene lightShapesScene()
{
    Scene s;
    s.materials = {diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.4f), diffuse("wall", {0.6f, 0.6f, 0.6f}, 0.8f),
                   diffuse("white", {0.8f, 0.8f, 0.8f}, 0.3f)};
    Material chrome;
    chrome.name = "chrome";
    chrome.metalness = 1.0f;
    chrome.baseColor = {0.9f, 0.9f, 0.9f};
    chrome.specularRoughness = 0.05f;
    s.materials.push_back(chrome);
    Material satin = chrome;
    satin.name = "satin";
    satin.specularRoughness = 0.3f;
    s.materials.push_back(satin);
    s.materials.push_back(diffuse("mesh light", {0, 0, 0})); // (replaced by the light)

    const char* only = std::getenv("BV_SHAPES_ONLY");
    const bool asBall = std::getenv("BV_SHAPES_BALL") != nullptr;
    s.meshes.push_back(makeFloor(300.0f, 0));
    s.meshes.push_back(makeWall(300.0f, 300.0f, 1));
    s.meshes.push_back(makeSphereMesh(8.0f, 48, 96, 5));
    s.instances = {{0, identityTransform()}, {1, translate(0, 0, -60)}};
    if (!asBall && !(only && std::string(only) == "cylinder"))
        s.instances.push_back({2, translate(45, 45, 10)});
    addBall(s, 2, -60, 15, 0, 15);
    addBall(s, 4, -20, 15, 0, 15);
    addBall(s, 3, 20, 15, 0, 15);
    addBall(s, 2, 60, 15, 0, 15);

    Light tube;
    tube.name = "tube";
    tube.type = LightType::Cylinder;
    tube.transform = {25, 0, 0, -45, 0, 3, 0, 50, 0, 0, 3, 15}; // 50 cm long along X, 3 cm radius
    tube.color = {1.0f, 0.75f, 0.5f};
    tube.intensity = 30.0f;
    tube.normalize = false;
    tube.visibleToCamera = true;

    Light glow;
    glow.name = "mesh";
    glow.color = {0.5f, 0.7f, 1.0f};
    glow.intensity = 40.0f;
    glow.normalize = false;
    glow.visibleToCamera = true;
    if (asBall)
    {
        glow.type = LightType::Point;
        glow.radius = 8.0f;
        glow.transform = translate(45, 45, 10);
    }
    else
    {
        glow.type = LightType::Mesh;
        glow.meshInstances = {2};
    }
    if (!only)
        s.lights = {tube, glow};
    else
        s.lights = {std::string(only) == "cylinder" ? tube : glow};
    s.camera.position = {0, 45, 170};
    s.camera.target = {0, 25, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

Scene texturesScene(const std::string& tex)
{
    Scene s;
    s.textureFolder = tex;

    Material floor = diffuse("checker floor", {1, 1, 1}, 0.5f);
    floor.baseColorTexture.path = "checker.png";
    floor.baseColorTexture.uvScale = {12, 12};

    Material udim = diffuse("UDIM tiles", {1, 1, 1}, 0.4f);
    udim.baseColorTexture.path = "tiles_<UDIM>.png";

    Material normalMapped = diffuse("normal map", {0.75f, 0.3f, 0.25f}, 0.3f);
    normalMapped.normalMap.path = "normal_bumps.png";

    Material bumped = diffuse("bump map", {0.3f, 0.6f, 0.75f}, 0.3f);
    bumped.bumpMap.path = "height_bumps.png";
    bumped.bumpHeight = 0.6f;

    Material stripes;
    stripes.name = "roughness map";
    stripes.metalness = 1.0f;
    stripes.baseColor = {0.95f, 0.93f, 0.88f};
    stripes.specularRoughnessTexture.path = "rough_stripes.png";

    Material brushed;
    brushed.name = "anisotropic";
    brushed.metalness = 1.0f;
    brushed.baseColor = {0.9f, 0.9f, 0.92f};
    brushed.specularRoughness = 0.35f;
    brushed.specularAnisotropy = 0.85f;

    Material bubble;
    bubble.name = "soap bubble";
    bubble.thinWalled = true;
    bubble.transmissionWeight = 1.0f;
    bubble.specularRoughness = 0.0f;
    bubble.specularIor = 1.33f;
    bubble.thinFilmWeight = 1.0f;
    bubble.thinFilmThickness = 600.0f;
    bubble.thinFilmIor = 1.33f;
    bubble.thinFilmThicknessTexture.path = "film_thickness.png";

    Material titanium;
    titanium.name = "anodised metal";
    titanium.metalness = 1.0f;
    titanium.baseColor = {0.55f, 0.5f, 0.45f};
    titanium.specularRoughness = 0.15f;
    titanium.thinFilmWeight = 1.0f;
    titanium.thinFilmThickness = 350.0f;
    titanium.thinFilmIor = 2.2f;

    s.materials = {floor, udim, normalMapped, bumped, stripes, brushed, bubble, titanium};

    s.meshes.push_back(makeFloor(400.0f, 0, 1.0f));
    s.instances.push_back({0, identityTransform()});
    s.meshes.push_back(makeSphereMesh(10.0f, 96, 192, 1, 2.0f)); // u 0..2: tiles 1001 and 1002
    s.instances.push_back({1, translate(-48, 10, -12)});
    s.meshes.push_back(makeSphereMesh(10.0f, 96, 192, 2));        // mesh: MikkTSpace tangents
    s.instances.push_back({2, translate(-16, 10, -12)});
    addBall(s, 3, 16, 10, -12, 10);
    addBall(s, 4, 48, 10, -12, 10);
    addBall(s, 5, -32, 10, 14, 10);
    addBall(s, 6, 0, 10, 14, 10);
    addBall(s, 7, 32, 10, 14, 10);

    s.lights = {domeLight("sky_sun.hdr", 1.0f)};
    s.camera.position = {0, 45, 120};
    s.camera.target = {0, 8, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// Orientation check for bump and normal maps: two squares seen from straight above, lit by a
// low sun from the upper right of the image (+X, -Z). Raised bumps must be bright on their
// upper-right side on BOTH squares (left: bump map, right: normal map).
Scene bumpTestScene(const std::string& tex)
{
    Scene s;
    s.textureFolder = tex;
    Material bump = diffuse("bump", {0.7f, 0.7f, 0.7f}, 0.6f);
    bump.specularWeight = 0.0f;
    bump.bumpMap.path = "height_bumps.png";
    bump.bumpHeight = 1.0f;
    Material normal = bump;
    normal.name = "normal map";
    normal.bumpMap = TextureRef{};
    normal.normalMap.path = "normal_bumps.png";
    s.materials = {bump, normal};
    s.meshes.push_back(makeFloor(40.0f, 0));
    s.meshes.push_back(makeFloor(40.0f, 1));
    s.instances = {{0, translate(-42, 0, 0)}, {1, translate(42, 0, 0)}};
    s.lights = {sunLight({1.0f, 0.5f, -1.0f}, 3.0f, {1, 1, 1})};
    s.camera.position = {0, 200, 0.01f};
    s.camera.target = {0, 0, 0};
    s.camera.up = {0, 0, -1}; // image up = -Z
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// --- shader nodes ------------------------------------------------------------------------------

int addNode(Scene& s, const ShaderNode& n)
{
    s.shaderNodes.push_back(n);
    return int(s.shaderNodes.size() - 1);
}

ShaderNode node(const char* name, ShaderOp op)
{
    ShaderNode n;
    n.name = name;
    n.op = op;
    return n;
}

NodeInput link(int node, uint32_t component = 0)
{
    NodeInput in;
    in.node = node;
    in.component = component;
    return in;
}

NodeInput colour(float r, float g, float b)
{
    NodeInput in;
    in.set(r, g, b);
    return in;
}

ShaderNode noiseNode(const char* name, NoiseType type, Vec3 c1, Vec3 c2, float scale)
{
    ShaderNode n = node(name, OpNoise);
    n.in[0] = colour(c1.x, c1.y, c1.z);
    n.in[1] = colour(c2.x, c2.y, c2.z);
    n.i = {int32_t(type), 5, NoiseObject, 7};
    n.f[1] = 0.0f; // range
    n.f[2] = 1.0f;
    n.f[3] = 0.5f; // bias
    n.f[4] = 0.5f; // gain
    n.f[5] = 2.0f; // lacunarity
    n.f[9] = n.f[10] = n.f[11] = scale;
    return n;
}

// Ramp keys (position, r, g, b).
std::vector<float> rampKeys(std::initializer_list<std::array<float, 4>> keys)
{
    std::vector<float> t;
    for (const auto& k : keys)
        t.insert(t.end(), k.begin(), k.end());
    return t;
}

// One ball per kind of shader node, on a floor shaded by an ambient-occlusion node.
Scene nodesScene(const std::string& tex)
{
    Scene s;
    s.textureFolder = tex;
    auto mat = [&](const char* name) {
        Material m = diffuse(name, {0.8f, 0.8f, 0.8f}, 0.4f);
        s.materials.push_back(m);
        return &s.materials.back();
    };
    s.materials.reserve(32);

    // 0 floor: ambient occlusion (dark under and between the balls)
    {
        ShaderNode ao = node("floor AO", OpOcclusion);
        ao.in[0] = colour(0.75f, 0.75f, 0.75f);
        ao.in[1] = colour(0.05f, 0.05f, 0.08f);
        ao.f[0] = 1.0f;  // spread
        ao.f[1] = 1.0f;  // falloff
        ao.f[2] = 25.0f; // max distance
        ao.i[0] = 16;
        // BV_NODES_NO_AO=1: the floor without its AO node (to time what the node costs).
        size_t len = 0;
        const bool noAo = getenv_s(&len, nullptr, 0, "BV_NODES_NO_AO") == 0 && len > 0;
        mat("floor")->baseColorTexture.node = noAo ? -1 : addNode(s, ao);
    }
    // 1 fractal noise
    mat("fractal noise")->baseColorTexture.node =
        addNode(s, noiseNode("fractal", NoiseFractal, {0.1f, 0.15f, 0.4f}, {0.95f, 0.8f, 0.5f}, 0.25f));
    // 2 cell noise
    mat("cell noise")->baseColorTexture.node =
        addNode(s, noiseNode("cells", NoiseCell, {0.9f, 0.3f, 0.3f}, {0.15f, 0.02f, 0.02f}, 0.4f));
    // 3 turbulence as a bump map
    {
        Material* m = mat("turbulence bump");
        m->baseColor = {0.6f, 0.45f, 0.35f};
        m->bumpMap.node = addNode(s, noiseNode("turbulence", NoiseTurbulence, {0, 0, 0}, {1, 1, 1}, 0.5f));
        m->bumpHeight = 0.3f;
    }
    // 4 ramp (V)
    {
        ShaderNode r = node("ramp", OpRamp);
        r.f = {1, 1, 0, 0};
        r.i = {0, 1, 0, 3};
        r.table = rampKeys({{0.0f, 0.1f, 0.1f, 0.6f}, {0.5f, 0.9f, 0.9f, 0.9f}, {1.0f, 0.8f, 0.2f, 0.1f}});
        mat("ramp")->baseColorTexture.node = addNode(s, r);
    }
    // 5 Fresnel: dark blue facing, white at the edges
    {
        ShaderNode f = node("fresnel", OpFresnel);
        f.in[0] = colour(0.02f, 0.05f, 0.3f);
        f.in[1] = colour(1, 1, 1);
        f.f[0] = 1.0f;
        f.f[2] = 1.5f;
        f.f[4] = 1.0f;
        mat("fresnel")->baseColorTexture.node = addNode(s, f);
    }
    // 6 colour layer: checker with a multiplied noise layer
    {
        ShaderNode c = node("checker", OpChecker);
        c.in[0] = colour(0.9f, 0.9f, 0.9f);
        c.in[1] = colour(0.2f, 0.5f, 0.2f);
        c.f = {1, 4, 4, 0, 0};
        const int checker = addNode(s, c);
        const int noise = addNode(s, noiseNode("layer noise", NoiseFractal, {0.2f, 0.2f, 0.2f}, {1, 1, 1}, 0.6f));
        ShaderNode layer = node("layer", OpLayer);
        layer.in[0] = link(checker);
        layer.in[1] = link(noise);
        layer.in[2].set(1.0f);
        layer.i[0] = BlendMultiply;
        mat("layers")->baseColorTexture.node = addNode(s, layer);
    }
    // 7 colour correction: the ramp, hue turned 120 degrees and more saturated
    {
        ShaderNode r = node("ramp 2", OpRamp);
        r.f = {1, 1, 0, 0};
        r.i = {1, 4, 0, 2};
        r.table = rampKeys({{0.0f, 0.8f, 0.2f, 0.2f}, {1.0f, 0.8f, 0.7f, 0.2f}});
        const int ramp = addNode(s, r);
        ShaderNode cc = node("color correct", OpColorCorrect);
        cc.in[0] = link(ramp);
        cc.f = {1.0f, 0.5f, 120.0f, 1.5f, 1.0f};
        mat("color correct")->baseColorTexture.node = addNode(s, cc);
    }
    // 8 x-ray look: facing ratio -> remapValue colour ramp, into emission
    {
        ShaderNode st = node("facing ratio", OpState);
        st.i[0] = StateFacingRatio;
        const int facing = addNode(s, st);
        ShaderNode rv = node("remap", OpRemapValue);
        rv.in[0] = link(facing, 1);
        rv.f = {0, 1, 0, 1};
        // value curve (position, value, interp) x2, then colour ramp (position, r, g, b, interp) x2
        rv.table = {0, 0, 1, 1, 1, 1, /*colours*/ 0, 0.3f, 0.8f, 1.0f, 1, 0.6f, 0, 0, 0, 1};
        rv.i = {0, 2, 6, 2};
        Material* m = mat("x-ray (facing ratio + remap)");
        m->baseColor = {0, 0, 0};
        m->specularWeight = 0.0f;
        m->emissionWeight = 1.0f;
        m->emissionColorTexture.node = addNode(s, rv);
    }
    // 9 tri-planar checker image
    {
        ShaderNode file = node("checker image", OpFile);
        file.file.path = "checker.png";
        file.f = {1, 1, 0, 0, 0, 0, 1, 0};
        file.in[0] = colour(1, 1, 1);
        const int img = addNode(s, file);
        ShaderNode tp = node("triplanar", OpTriPlanar);
        tp.in[0] = tp.in[1] = tp.in[2] = link(img);
        tp.f = {0.1f, 2.0f, 0.08f, 0.08f, 0.08f, 0, 0, 0, 0, 0, 0};
        tp.i[1] = 1; // object space
        mat("tri-planar")->baseColorTexture.node = addNode(s, tp);
    }
    // 10 vertex colours (a mesh with a colour set by height)
    {
        ShaderNode a = node("vertex colour", OpAttribute);
        a.attribute = "colorSet1";
        a.in[0] = colour(1, 0, 1);
        a.in[1] = colour(1, 1, 1);
        a.f[0] = 1.0f;
        mat("vertex colours")->baseColorTexture.node = addNode(s, a);
    }
    // 11 jitter: random colour per particle
    {
        ShaderNode j = node("jitter", OpJitter);
        j.in[0] = colour(0.8f, 0.3f, 0.25f);
        j.i = {2, 7, 0, 0};
        j.f = {-0.08f, 0.08f, 0.6f, 1.2f, 0.5f, 1.0f, 0, 1};
        mat("jitter (per particle)")->baseColorTexture.node = addNode(s, j);
    }
    // 12 per-particle attribute "Cd"
    {
        ShaderNode a = node("particle Cd", OpAttribute);
        a.attribute = "Cd";
        a.in[0] = colour(1, 0, 1);
        a.in[1] = colour(1, 1, 1);
        a.f[0] = 1.0f;
        mat("particle attribute")->baseColorTexture.node = addNode(s, a);
    }
    // 13 per-object user data "tint" (two instances of one ball, different tints)
    {
        ShaderNode a = node("object tint", OpAttribute);
        a.attribute = "tint";
        a.in[0] = colour(1, 0, 1);
        a.in[1] = colour(1, 1, 1);
        a.f[0] = 1.0f;
        mat("object user data")->baseColorTexture.node = addNode(s, a);
    }
    // 14 curvature (convex edges bright) on a bumpy blob
    {
        ShaderNode c = node("curvature", OpCurvature);
        c.i = {2, 16, 0, 0};
        c.f = {1.5f, 0, 0.25f, 1, 0, 0.5f, 0.5f, 0.05f, 1.0f, 0, 0, 1};
        mat("curvature")->baseColorTexture.node = addNode(s, c);
    }

    // Geometry: meshes are numbered before sphere sets, so instances are made at the end.
    struct Place
    {
        bool sphereSet;
        uint32_t index;
        Instance inst;
    };
    std::vector<Place> places;
    auto placeMesh = [&](Mesh m, Transform t) {
        s.meshes.push_back(std::move(m));
        places.push_back({false, uint32_t(s.meshes.size() - 1), Instance{0, t}});
        return &places.back().inst;
    };
    auto placeSet = [&](SphereSet set) {
        s.sphereSets.push_back(std::move(set));
        places.push_back({true, uint32_t(s.sphereSets.size() - 1), Instance{0, identityTransform()}});
    };

    placeMesh(makeFloor(2000.0f, 0), identityTransform());
    const float r = 8.0f, sp = 21.0f;
    auto at = [&](int i, float& x, float& z) {
        x = (float(i % 5) - 2.0f) * sp;
        z = (float(i / 5) - 1.0f) * sp;
    };
    for (int i = 1; i <= 9; ++i)
    {
        float x, z;
        at(i - 1, x, z);
        if (i == 9)
            placeMesh(makeSphereMesh(r, 64, 128, 9), translate(x, r, z));
        else
        {
            SphereSet ball;
            ball.materialId = uint32_t(i);
            ball.spheres.push_back({x, r, z, r});
            placeSet(ball);
        }
    }
    // Vertex colours: a mesh sphere coloured by height.
    {
        float x, z;
        at(9, x, z);
        Mesh m = makeSphereMesh(r, 64, 128, 10);
        AttributeSet cs;
        cs.name = "colorSet1";
        for (const Vec3& p : m.positions)
        {
            const float t = (p.y / r) * 0.5f + 0.5f;
            cs.values.push_back({t, 0.3f, 1.0f - t, 1.0f});
        }
        m.attributes.push_back(cs);
        placeMesh(m, translate(x, r, z));
    }
    // Particles: jitter and a per-particle attribute.
    uint32_t seed = 99;
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / 16777216.0f;
    };
    for (int k = 0; k < 2; ++k)
    {
        float x, z;
        at(10 + k, x, z);
        SphereSet set;
        set.materialId = uint32_t(11 + k);
        AttributeSet cd;
        cd.name = "Cd";
        for (int i = 0; i < 300; ++i)
        {
            const float a = rnd() * 6.2831853f, d = std::sqrt(rnd()) * r, h = rnd() * r * 1.4f;
            set.spheres.push_back({x + std::cos(a) * d, 1.0f + h, z + std::sin(a) * d, 0.9f + rnd() * 0.6f});
            cd.values.push_back({rnd(), rnd() * 0.5f, rnd(), 1.0f});
        }
        set.attributes.push_back(cd);
        placeSet(set);
    }
    // Per-object user data: one sphere geometry placed twice with different tints.
    {
        float x, z;
        at(12, x, z);
        Instance* a = placeMesh(makeSphereMesh(r * 0.6f, 48, 96, 13), translate(x - r * 0.65f, r * 0.6f, z));
        a->userData.push_back({"tint", {0.9f, 0.6f, 0.1f, 1.0f}});
        Place copy = places.back();
        copy.inst.transform = translate(x + r * 0.65f, r * 0.6f, z);
        copy.inst.userData = {{"tint", {0.1f, 0.6f, 0.9f, 1.0f}}};
        places.push_back(copy);
    }
    // Curvature: a ball with a ring of smaller balls (convex everywhere, concave where they meet).
    {
        float x, z;
        at(13, x, z);
        placeMesh(makeSphereMesh(1.0f, 48, 96, 14), Transform{r * 0.8f, 0, 0, x, 0, r * 0.8f, 0, r * 0.8f, 0, 0, r * 0.8f, z});
        const Place base = places.back();
        for (int k = 0; k < 6; ++k)
        {
            const float a = k * 1.0471976f;
            Place p = base;
            p.inst.transform = Transform{3, 0, 0, x + std::cos(a) * r * 0.8f, 0, 3, 0, r * 0.8f, 0, 0, 3, z + std::sin(a) * r * 0.8f};
            places.push_back(p);
        }
    }
    for (Place& p : places)
    {
        p.inst.geometry = p.sphereSet ? uint32_t(s.meshes.size()) + p.index : p.index;
        s.instances.push_back(p.inst);
    }

    s.lights = {domeLight(dayGradient(), 0.6f), sunLight({0.4f, 0.8f, 0.5f}, 2.5f)};
    s.camera.position = {0, 95, 150};
    s.camera.target = {0, 2, 3};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

float envFloat(const char* name, float fallback)
{
    const char* v = std::getenv(name);
    return v ? float(std::atof(v)) : fallback;
}

// Faux Volume node: three blobs (a ball with an arm and a thin fin, one mesh each) whose emission is the node:
// thick parts glow, the same with noise inside, thin parts glow.
Scene fauxVolumeScene()
{
    Scene s;
    s.materials = {diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.6f)};
    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.instances.push_back({0, identityTransform()});
    auto append = [](Mesh& to, const Mesh& part, Vec3 scale, Vec3 move) {
        const uint32_t base = uint32_t(to.positions.size());
        for (size_t i = 0; i < part.positions.size(); ++i)
        {
            const Vec3 p = part.positions[i];
            to.positions.push_back({p.x * scale.x + move.x, p.y * scale.y + move.y, p.z * scale.z + move.z});
            Vec3 n = part.normals[i];
            n = {n.x / scale.x, n.y / scale.y, n.z / scale.z};
            const float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            to.normals.push_back({n.x / l, n.y / l, n.z / l});
            to.uvs.push_back(part.uvs[i]);
        }
        for (uint32_t i : part.indices)
            to.indices.push_back(base + i);
    };
    for (int k = 0; k < 3; ++k)
    {
        Material m = diffuse(k == 0 ? "thick glow" : k == 1 ? "thick glow, noise" : "thin glow", {0.25f, 0.3f, 0.45f}, 0.4f);
        ShaderNode n = node(m.name.c_str(), OpFauxVolume);
        n.in[0] = k == 2 ? colour(1.0f, 0.25f, 0.1f) : colour(0.2f, 0.8f, 1.0f);
        n.in[1] = colour(1, 1, 1);
        n.f[0] = k == 2 ? 0.5f : 0.12f;
        n.f[1] = 3.0f;
        n.f[2] = k == 1 ? 1.0f : 0.0f;
        n.f[3] = 100.0f;
        n.f[4] = 1.0f;
        n.i = {1, 4, k == 2 ? 1 : 0, 3};
        n.f[5] = envFloat("BV_FAUX_BLUR", 0.0f); // Blur Inside
        n.f[6] = envFloat("BV_FAUX_SOLID", 0.0f); // 1 = Solid (fill hollows)
        m.emissionWeight = 1.0f;
        m.emissionColor = {1, 1, 1};
        m.emissionColorTexture.node = int(s.shaderNodes.size());
        s.shaderNodes.push_back(n);
        s.materials.push_back(m);
        const Mesh ball = makeSphereMesh(1.0f, 48, 96, uint32_t(k + 1));
        Mesh blob;
        blob.materialId = uint32_t(k + 1);
        append(blob, ball, {8, 8, 8}, {0, 10, 0});         // body
        append(blob, ball, {7, 1.6f, 1.6f}, {10, 12, 0});   // arm
        append(blob, ball, {0.5f, 5, 5}, {-9, 10, 0});      // thin fin
        append(blob, ball, {1.5f, 6, 1.5f}, {-3, 4, 0});    // legs
        append(blob, ball, {1.5f, 6, 1.5f}, {3, 4, 0});
        s.meshes.push_back(blob);
        s.instances.push_back({uint32_t(k + 1), translate(float(k - 1) * 34.0f, 0, 0)});
    }
    s.lights = {domeLight(dayGradient(), 0.5f), sunLight({0.4f, 0.8f, 0.5f}, 1.5f)};
    s.camera.position = {0, 30, 120};
    s.camera.target = {0, 10, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// Motion vectors: a ball moving right, a deforming mesh growing, particles moving up and a camera
// turning a little.
Scene motionScene()
{
    Scene s;
    s.materials = {diffuse("floor", {0.5f, 0.5f, 0.5f}), diffuse("ball", {0.8f, 0.3f, 0.2f}),
                   diffuse("blob", {0.3f, 0.6f, 0.3f}), diffuse("particles", {0.3f, 0.4f, 0.8f})};
    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.instances.push_back({0, identityTransform()});
    // Ball: moves 10 cm along +X over the frame.
    s.meshes.push_back(makeSphereMesh(8.0f, 48, 96, 1));
    Instance ball{1, translate(-30, 8, 0)};
    ball.motionStart = translate(-35, 8, 0);
    ball.motionEnd = translate(-25, 8, 0);
    s.instances.push_back(ball);
    // Blob: still, but its vertices move outwards 2 cm over the frame.
    Mesh blob = makeSphereMesh(8.0f, 48, 96, 2);
    for (const Vec3& p : blob.positions)
        blob.motion.push_back({p.x * 0.25f, p.y * 0.25f, p.z * 0.25f});
    s.meshes.push_back(blob);
    s.instances.push_back({2, translate(0, 8, 0)});
    // Particles: rise 6 cm over the frame.
    SphereSet parts;
    parts.materialId = 3;
    for (int i = 0; i < 20; ++i)
    {
        parts.spheres.push_back({30.0f + (i % 5) * 3.0f, 3.0f + (i / 5) * 3.0f, 0.0f, 1.2f});
        parts.motion.push_back({0.0f, 6.0f, 0.0f});
    }
    s.sphereSets.push_back(parts);
    s.instances.push_back({3, identityTransform()});

    s.lights = {domeLight(dayGradient(), 1.0f), sunLight({0.4f, 0.8f, 0.5f}, 2.5f)};
    s.camera.position = {0, 30, 120};
    s.camera.target = {0, 8, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// A faceted glass cube over a gradient sky, seen from above at an angle (like the artist test
// scene's ice cube). For checking glass: total internal reflection, Skip Inside Reflections,
// separate refraction roughness. BV_GLASS_NOSKIP=1 / BV_GLASS_SAMEROUGH=1 switch those off.
Scene glassBoxScene()
{
    auto envOn = [](const char* name) {
        char* v = nullptr;
        size_t n = 0;
        const bool on = _dupenv_s(&v, &n, name) == 0 && v && v[0] == '1';
        free(v);
        return on;
    };
    Scene s;
    Material glass;
    glass.name = "glass";
    glass.transmissionWeight = 1.0f;
    glass.specularRoughness = 0.0f;
    glass.transmissionRoughness = envOn("BV_GLASS_SAMEROUGH") ? -1.0f : 0.1f;
    {
        char* v = nullptr;
        size_t n = 0;
        if (_dupenv_s(&v, &n, "BV_GLASS_REFR_ROUGH") == 0 && v)
            glass.transmissionRoughness = float(std::atof(v));
        free(v);
    }
    glass.specularIor = 1.5f;
    glass.beckmann = true;
    glass.skipInsideReflections = !envOn("BV_GLASS_NOSKIP");
    s.materials = {glass};
    Mesh box;
    box.materialId = 0;
    const float h = 2.0f;
    const Vec3 n6[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const Vec3& n : n6)
    {
        // Two axes across the face, ordered so the triangles face outwards.
        const Vec3 u = std::fabs(n.y) > 0.5f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const Vec3 v{n.y * u.z - n.z * u.y, n.z * u.x - n.x * u.z, n.x * u.y - n.y * u.x};
        const uint32_t base = uint32_t(box.positions.size());
        for (int k = 0; k < 4; ++k)
        {
            const float a = (k == 1 || k == 2) ? h : -h, b = (k >= 2) ? h : -h;
            box.positions.push_back({n.x * h + u.x * a + v.x * b, n.y * h + u.y * a + v.y * b, n.z * h + u.z * a + v.z * b});
        }
        box.indices.insert(box.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    s.meshes.push_back(box);
    s.instances.push_back({0, translate(0, 2, 0)});
    s.lights = {domeLight(dayGradient(), 1.0f)};
    s.camera.position = {153.0f * 0.06f, 278.0f * 0.06f + 2.0f, 280.0f * 0.06f};
    s.camera.target = {0, 2, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// Axis-aligned box from lo to hi, faces outwards.
Mesh makeBox(Vec3 lo, Vec3 hi, uint32_t material)
{
    Mesh box;
    box.materialId = material;
    const Vec3 c{(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f};
    const Vec3 e{(hi.x - lo.x) * 0.5f, (hi.y - lo.y) * 0.5f, (hi.z - lo.z) * 0.5f};
    const Vec3 n6[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const Vec3& n : n6)
    {
        const Vec3 u = std::fabs(n.y) > 0.5f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const Vec3 v{n.y * u.z - n.z * u.y, n.z * u.x - n.x * u.z, n.x * u.y - n.y * u.x};
        const uint32_t base = uint32_t(box.positions.size());
        for (int k = 0; k < 4; ++k)
        {
            const float a = (k == 1 || k == 2) ? 1.0f : -1.0f, b = (k >= 2) ? 1.0f : -1.0f;
            box.positions.push_back({c.x + e.x * (n.x + u.x * a + v.x * b), c.y + e.y * (n.y + u.y * a + v.y * b),
                                     c.z + e.z * (n.z + u.z * a + v.z * b)});
        }
        box.indices.insert(box.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return box;
}

// Nested glass check: a tall see-through block over a checker floor, made of a top part (glass) and a
// bottom part (liquid). BV_NESTED_MODE: one (a single block, all glass), touch, overlap (0.2 cm), gap
// (0.04 cm of air), apart (1 cm of air: really two blocks). BV_NESTED_IOR2: the liquid's IOR (1.5 = the
// same as the glass, then touch / overlap / gap must look like one). BV_NESTED_TINT=1: coloured liquid.
Scene nestedScene(const std::string& tex)
{
    auto envStr = [](const char* name, const char* def) {
        char* v = nullptr;
        size_t n = 0;
        std::string out = def;
        if (_dupenv_s(&v, &n, name) == 0 && v)
            out = v;
        free(v);
        return out;
    };
    const std::string mode = envStr("BV_NESTED_MODE", "touch");
    Scene s;
    s.textureFolder = tex;
    Material floor = diffuse("checker floor", {1, 1, 1}, 0.5f);
    floor.baseColorTexture.path = "checker.png";
    floor.baseColorTexture.uvScale = {8, 8};
    Material glass;
    glass.name = "glass";
    glass.transmissionWeight = 1.0f;
    glass.specularRoughness = 0.0f;
    glass.specularIor = 1.5f;
    Material liquid = glass;
    liquid.name = "liquid";
    liquid.specularIor = float(std::atof(envStr("BV_NESTED_IOR2", "1.33").c_str()));
    if (envStr("BV_NESTED_TINT", "0") == "1")
    {
        liquid.transmissionColor = {0.9f, 0.45f, 0.2f};
        liquid.transmissionDepth = 3.0f;
    }
    s.materials = {floor, glass, liquid};
    s.meshes.push_back(makeFloor(40.0f, 0, 1.0f));
    s.instances.push_back({0, identityTransform()});
    const float split = 3.0f;
    float top = split, bottom = split; // glass from `top` up, liquid up to `bottom`
    if (mode == "overlap")
        top = split - 0.1f, bottom = split + 0.1f;
    else if (mode == "gap")
        top = split + 0.02f, bottom = split - 0.02f;
    else if (mode == "apart")
        top = split + 0.5f, bottom = split - 0.5f;
    if (mode == "one")
        s.meshes.push_back(makeBox({-2, 0.001f, -2}, {2, 6, 2}, 1));
    else
    {
        s.meshes.push_back(makeBox({-2, top, -2}, {2, 6, 2}, 1));
        s.meshes.push_back(makeBox({-2, 0.001f, -2}, {2, bottom, 2}, 2));
    }
    for (uint32_t g = 1; g < s.meshes.size(); ++g)
        s.instances.push_back({g, identityTransform()});
    s.lights = {domeLight(dayGradient(), 1.0f)};
    s.camera.position = {7.0f, 9.0f, 12.0f};
    s.camera.target = {0, 2.6f, 0};
    s.camera.focalLengthMm = 50.0f;
    return s;
}

// A closed profile (r, y) turned around the Y axis; faces outwards. Segments on the axis are skipped.
Mesh makeLathe(std::vector<std::array<float, 2>> profile, int segments, uint32_t material)
{
    double area = 0.0; // make the loop counter-clockwise (inside on the left)
    for (size_t i = 0; i < profile.size(); ++i)
    {
        const auto& a = profile[i];
        const auto& b = profile[(i + 1) % profile.size()];
        area += double(a[0]) * b[1] - double(b[0]) * a[1];
    }
    if (area < 0.0)
        std::reverse(profile.begin(), profile.end());
    Mesh m;
    m.materialId = material;
    const float kTau = 6.28318530718f;
    for (size_t i = 0; i < profile.size(); ++i)
    {
        const auto& a = profile[i];
        const auto& b = profile[(i + 1) % profile.size()];
        if (a[0] <= 0.0f && b[0] <= 0.0f)
            continue;
        const float nr = b[1] - a[1], ny = a[0] - b[0]; // outward in the profile plane
        for (int j = 0; j < segments; ++j)
        {
            const float t0 = kTau * j / segments, t1 = kTau * (j + 1) / segments;
            const Vec3 p00{a[0] * std::cos(t0), a[1], a[0] * std::sin(t0)}, p01{a[0] * std::cos(t1), a[1], a[0] * std::sin(t1)};
            const Vec3 p10{b[0] * std::cos(t0), b[1], b[0] * std::sin(t0)}, p11{b[0] * std::cos(t1), b[1], b[0] * std::sin(t1)};
            const float tm = 0.5f * (t0 + t1);
            const Vec3 out{nr * std::cos(tm), ny, nr * std::sin(tm)};
            auto tri = [&](Vec3 x, Vec3 y, Vec3 z) {
                const Vec3 e1{y.x - x.x, y.y - x.y, y.z - x.z}, e2{z.x - x.x, z.y - x.y, z.z - x.z};
                const Vec3 n{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                const float len2 = n.x * n.x + n.y * n.y + n.z * n.z;
                if (len2 < 1e-14f)
                    return;
                const uint32_t base = uint32_t(m.positions.size());
                m.positions.push_back(x);
                if (n.x * out.x + n.y * out.y + n.z * out.z >= 0.0f)
                    m.positions.push_back(y), m.positions.push_back(z);
                else
                    m.positions.push_back(z), m.positions.push_back(y);
                m.indices.insert(m.indices.end(), {base, base + 1, base + 2});
            };
            tri(p00, p10, p11);
            tri(p00, p11, p01);
        }
    }
    return m;
}

// Nested glass, a tumbler of tinted water: glass wall 0.25 cm, water touching the inside
// (BV_NESTED_MODE touch), pushed 0.05 cm into the wall (overlap), or 0.03 cm short of it (gap).
Scene cupScene(const std::string& tex)
{
    char* v = nullptr;
    size_t n = 0;
    std::string mode = "touch";
    if (_dupenv_s(&v, &n, "BV_NESTED_MODE") == 0 && v)
        mode = v;
    free(v);
    Scene s;
    s.textureFolder = tex;
    Material floor = diffuse("checker floor", {1, 1, 1}, 0.5f);
    floor.baseColorTexture.path = "checker.png";
    floor.baseColorTexture.uvScale = {8, 8};
    Material glass;
    glass.name = "glass";
    glass.transmissionWeight = 1.0f;
    glass.specularRoughness = 0.0f;
    glass.specularIor = 1.5f;
    Material water = glass;
    water.name = "water";
    water.specularIor = 1.33f;
    water.transmissionColor = {0.95f, 0.55f, 0.25f};
    water.transmissionDepth = 6.0f;
    s.materials = {floor, glass, water};
    s.meshes.push_back(makeFloor(60.0f, 0, 1.0f));
    const float R = 3.0f, H = 8.0f, rin = 2.75f, b = 0.4f, level = 5.5f;
    s.meshes.push_back(makeLathe({{0, 0.001f}, {R, 0.001f}, {R, H}, {rin, H}, {rin, b}, {0, b}}, 160, 1));
    const float d = mode == "overlap" ? 0.05f : mode == "gap" ? -0.03f : 0.0f;
    s.meshes.push_back(makeLathe({{0, b - d}, {rin + d, b - d}, {rin + d, level}, {0, level}}, 160, 2));
    for (uint32_t g = 0; g < s.meshes.size(); ++g)
        s.instances.push_back({g, identityTransform()});
    s.lights = {domeLight(dayGradient(), 1.0f)};
    s.camera.position = {9.0f, 9.5f, 15.0f};
    s.camera.target = {0, 3.6f, 0};
    s.camera.focalLengthMm = 50.0f;
    return s;
}

// Hair: three heads (balls) of combed strands: dark (melanin 0.85), brown (0.5), blond (0.15).
// BV_HAIR_STRANDS = strands per head (default 30000), BV_HAIR_ROUGH = longitudinal roughness,
// BV_HAIR_RADIUS = strand radius in cm (default 0.004: an 80 micron hair).
Scene hairScene(const std::string& tex)
{
    auto envf = [](const char* n, float d) {
        char* v = nullptr;
        size_t k = 0;
        float r = d;
        if (_dupenv_s(&v, &k, n) == 0 && v)
            r = float(std::atof(v));
        free(v);
        return r;
    };
    Scene s;
    s.textureFolder = tex;
    Material floor = diffuse("checker floor", {1, 1, 1}, 0.5f);
    floor.baseColorTexture.path = "checker.png";
    floor.baseColorTexture.uvScale = {8, 8};
    Material scalp = diffuse("scalp", {0.35f, 0.22f, 0.17f}, 0.5f);
    s.materials = {floor, scalp};
    const float melanin[3] = {0.85f, 0.5f, 0.15f};
    for (float mel : melanin)
    {
        Material h;
        h.name = "hair";
        h.hair = true;
        h.metalness = mel;
        h.hairPheomelanin = mel < 0.3f ? 0.1f : 0.05f;
        h.specularRoughness = envf("BV_HAIR_ROUGH", 0.3f);
        h.hairRoughnessA = 0.3f;
        h.specularIor = 1.55f;
        if (envf("BV_HAIR_EXTRAS", 0.0f) > 0.0f)
        {
            // Per-strand variety: melanin +-60%, 4% white strays, glints.
            h.hairMelaninVar = 0.6f;
            h.hairRoughnessVar = 0.3f;
            h.hairStrayFraction = 0.04f;
            h.hairStrayColor = {0.95f, 0.95f, 0.95f};
            h.hairGlintStrength = 0.8f;
            h.hairGlintSize = 40.0f;
        }
        s.materials.push_back(h);
    }
    s.meshes.push_back(makeFloor(60.0f, 0, 1.0f));
    const float R = 4.0f;
    const int strands = int(envf("BV_HAIR_STRANDS", 30000.0f));
    const float rad = envf("BV_HAIR_RADIUS", 0.004f);
    uint32_t rng = 12345u;
    auto rnd = [&]() {
        rng = rng * 747796405u + 2891336453u;
        return float((rng >> 8) & 0xFFFFFFu) / 16777216.0f;
    };
    for (int head = 0; head < 3; ++head)
    {
        const float cx = (head - 1) * 11.0f, cy = R + 0.5f;
        SphereSet ball;
        ball.materialId = 1;
        ball.spheres.push_back({cx, cy, 0.0f, R});
        s.sphereSets.push_back(ball);
        CurveSet c;
        c.materialId = uint32_t(2 + head);
        for (int i = 0; i < strands; ++i)
        {
            // A root on the upper part of the ball, then the strand falls outwards and down.
            float z = rnd() * 1.3f - 0.3f; // y of the root on the unit sphere
            const float ph = 2.0f * 3.14159265f * rnd();
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            Vec3 n{r * std::cos(ph), z, r * std::sin(ph)};
            Vec3 p{cx + n.x * R, cy + n.y * R, n.z * R};
            Vec3 d{n.x, n.y, n.z};
            const int pts = 12;
            const float len = 3.0f + 2.0f * rnd(), step = len / (pts - 1);
            c.strandStarts.push_back(uint32_t(c.points.size()));
            for (int k = 0; k < pts; ++k)
            {
                const float taper = 1.0f - 0.7f * float(k) / float(pts - 1);
                c.points.push_back({p.x, p.y, p.z, rad * taper});
                // Gravity bends it down; it stays outside the ball.
                d.y -= 0.35f;
                float l = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                d = {d.x / l, d.y / l, d.z / l};
                p = {p.x + d.x * step, p.y + d.y * step, p.z + d.z * step};
                Vec3 o{p.x - cx, p.y - cy, p.z};
                const float lo = std::sqrt(o.x * o.x + o.y * o.y + o.z * o.z);
                if (lo < R + 0.05f)
                {
                    const float k2 = (R + 0.05f) / lo;
                    p = {cx + o.x * k2, cy + o.y * k2, o.z * k2};
                }
            }
        }
        s.curveSets.push_back(std::move(c));
    }
    const uint32_t meshes = uint32_t(s.meshes.size()), spheres = uint32_t(s.sphereSets.size());
    s.instances.push_back({0, identityTransform()});
    for (uint32_t i = 0; i < spheres; ++i)
        s.instances.push_back({meshes + i, identityTransform()});
    for (uint32_t i = 0; i < uint32_t(s.curveSets.size()); ++i)
        s.instances.push_back({meshes + spheres + i, identityTransform()});
    s.lights = {domeLight(dayGradient(), 0.6f), sunLight({0.4f, 0.7f, 0.6f}, 3.0f)};
    s.camera.position = {0.0f, 10.0f, 42.0f};
    s.camera.target = {0, 3.5f, 0};
    s.camera.focalLengthMm = 40.0f;
    return s;
}

// White furnace for hair: one sheet of parallel, widely spaced white strands (no absorption) in a
// uniform white dome. A strand that conserves energy disappears: every pixel should read 1.
// BV_HAIR_ROUGH / BV_HAIR_ROUGHA = longitudinal / azimuthal roughness, BV_HAIR_TILT = strand tilt
// towards the camera (degrees).
Scene hairFurnaceScene()
{
    auto envf = [](const char* n, float d) {
        char* v = nullptr;
        size_t k = 0;
        float r = d;
        if (_dupenv_s(&v, &k, n) == 0 && v)
            r = float(std::atof(v));
        free(v);
        return r;
    };
    Scene s;
    Material h;
    h.name = "white hair";
    h.hair = true;
    h.metalness = 0.0f; // no melanin
    h.hairPheomelanin = 0.0f;
    h.specularRoughness = envf("BV_HAIR_ROUGH", 0.3f);
    h.hairRoughnessA = envf("BV_HAIR_ROUGHA", 0.3f);
    h.specularIor = 1.55f;
    s.materials = {h};
    CurveSet c;
    const float tilt = envf("BV_HAIR_TILT", 0.0f) * 3.14159265f / 180.0f;
    for (int i = 0; i < 9; ++i)
    {
        const float y = (i - 4) * 4.0f;
        c.strandStarts.push_back(uint32_t(c.points.size()));
        for (int k = 0; k < 6; ++k)
        {
            const float x = -30.0f + 12.0f * k;
            c.points.push_back({x, y + 0.02f * x * x * 0.0f, x * std::sin(tilt), 0.6f});
        }
    }
    s.curveSets.push_back(c);
    s.instances.push_back({0, identityTransform()});
    Light dome;
    dome.type = LightType::Dome;
    dome.name = "white dome";
    dome.visibleToCamera = true;
    s.lights = {dome};
    s.camera.position = {0, 0, 80};
    s.camera.target = {0, 0, 0};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// Photon caustics: a glass ball (caustic caster) over a grey floor, a small area light above firing photons.
// BV_PHOTONS = photons (default 200000; 0 = none), BV_CAUSTIC_LIGHT = rect | point | sun | dome | cylinder | mesh, BV_CAUSTIC_SHAPE =
// ball | ring (a mirror-like metal ring: reflection caustic).
Scene causticsScene()
{
    auto envs = [](const char* n, const char* d) {
        char* v = nullptr;
        size_t k = 0;
        std::string r = d;
        if (_dupenv_s(&v, &k, n) == 0 && v)
            r = v;
        free(v);
        return r;
    };
    Scene s;
    Material floor = diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.5f);
    floor.specularWeight = 0.0f;
    Material glass;
    glass.name = "glass";
    glass.transmissionWeight = 1.0f;
    glass.specularRoughness = 0.0f;
    glass.specularIor = 1.5f;
    Material metal;
    metal.name = "ring";
    metal.metalness = 1.0f;
    metal.baseColor = {0.95f, 0.9f, 0.8f};
    metal.specularRoughness = 0.05f;
    s.materials = {floor, glass, metal};
    s.meshes.push_back(makeFloor(60.0f, 0, 1.0f));
    const bool ring = envs("BV_CAUSTIC_SHAPE", "ball") == "ring";
    if (ring)
        s.meshes.push_back(makeLathe({{9.6f, 0.001f}, {10.0f, 0.001f}, {10.0f, 6.0f}, {9.6f, 6.0f}}, 256, 2));
    else
        s.meshes.push_back(makeSphereMesh(5.0f, 128, 256, 1));
    s.instances.push_back({0, identityTransform()});
    Instance caster{1, ring ? identityTransform() : translate(0, 6, 0)};
    caster.causticCaster = true;
    s.instances.push_back(caster);
    const uint32_t photons = uint32_t(std::atoi(envs("BV_PHOTONS", "200000").c_str()));
    const std::string kind = envs("BV_CAUSTIC_LIGHT", "rect");
    Light l;
    l.name = "key";
    if (kind == "point")
    {
        l.type = LightType::Point;
        l.transform = translate(8, 40, 0);
        l.intensity = 1600.0f;
    }
    else if (kind == "sun")
        l = sunLight({0.2f, 1.0f, 0.1f}, 3.0f, {1, 1, 1}, 0.53f);
    else if (kind == "dome")
        l = domeLight(dayGradient(), 1.0f);
    else if (kind == "cylinder")
    {
        l.type = LightType::Cylinder;
        l.transform = {3, 0, 0, 8, 0, 0.5f, 0, 40, 0, 0, 0.5f, 0}; // 6 cm long along X, 0.5 cm radius
        l.intensity = 1600.0f;
    }
    else if (kind == "mesh")
    {
        // A small ball of triangles as the light (its own black material).
        Material glow = diffuse("mesh light", {0, 0, 0});
        s.materials.push_back(glow);
        s.meshes.push_back(makeSphereMesh(1.0f, 24, 48, uint32_t(s.materials.size() - 1)));
        s.instances.push_back({uint32_t(s.meshes.size() - 1), translate(8, 40, 0)});
        l.type = LightType::Mesh;
        l.meshInstances = {uint32_t(s.instances.size() - 1)};
        l.intensity = 1600.0f;
    }
    else
    {
        l.type = LightType::Rect;
        l.transform = lightTransform({8, 40, 0}, {0, -1, 0}, 1.0f, 1.0f);
        l.intensity = 1600.0f;
    }
    l.causticPhotons = photons;
    s.lights = {l};
    s.camera.position = {0, 70, 0.01f};
    s.camera.target = {0, 0, 0};
    s.camera.focalLengthMm = 50.0f;
    return s;
}

// Volumes: an OpenVDB file (BV_VDB, required) scaled to stand 40 cm tall on a grey floor, under a sky dome and a
// sun. BV_VDB_DENSITY / BV_VDB_EMIT = grid names (density / emission; default "density" or the first grid, none),
// BV_VDB_SCATTER, BV_VDB_ABSORB (coefficients, default 1 / 0.1 per cm at density 1 after scaling to 40 cm),
// BV_VDB_TINT=r,g,b (scatter tint), BV_VDB_G (anisotropy), BV_VDB_KELVIN (blackbody: grid 1 = this many K;
// 0 = emission grid x tint), BV_VDB_GLOW (emission intensity), BV_VDB_SUN (sun irradiance, default 3).
Scene volumeScene()
{
    auto envs = [](const char* n, const char* d) {
        char* v = nullptr;
        size_t k = 0;
        std::string r = d;
        if (_dupenv_s(&v, &k, n) == 0 && v)
            r = v;
        free(v);
        return r;
    };
    auto envf = [&](const char* n, float d) {
        const std::string s = envs(n, "");
        return s.empty() ? d : float(std::atof(s.c_str()));
    };
    Scene s;
    s.materials = {diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.6f)};
    s.meshes.push_back(makeFloor(2000.0f, 0));
    s.instances.push_back({0, identityTransform()});
    s.lights = {domeLight(dayGradient(), 1.0f), sunLight({0.5f, 0.7f, 0.4f}, envf("BV_VDB_SUN", 3.0f))};
    s.camera.position = {0, 30, 110};
    s.camera.target = {0, 20, 0};
    s.camera.focalLengthMm = 35.0f;

    const std::string path = envs("BV_VDB", "");
    if (path.empty())
    {
        std::fprintf(stderr, "volume scene: set BV_VDB to an OpenVDB file\n");
        return s;
    }
    std::vector<VdbGrid> grids;
    std::string error;
    const std::string densityName = envs("BV_VDB_DENSITY", ""), emitName = envs("BV_VDB_EMIT", "");
    if (!readVdb(path, {}, grids, error))
    {
        std::fprintf(stderr, "volume scene: %s: %s\n", path.c_str(), error.c_str());
        return s;
    }
    std::shared_ptr<const VdbGrid> density, emission;
    std::map<std::string, std::shared_ptr<const VdbGrid>> byName;
    for (VdbGrid& g : grids)
    {
        auto p = std::make_shared<const VdbGrid>(std::move(g));
        byName[p->name] = p;
        if (!density && (densityName.empty() ? (p->name == "density") : (p->name == densityName)))
            density = p;
        if (!emitName.empty() && p->name == emitName)
            emission = p;
        if (!density && densityName.empty() && &g == &grids.back())
            density = p;
    }
    if (!density)
    {
        std::fprintf(stderr, "volume scene: no density grid in %s\n", path.c_str());
        return s;
    }
    // Fit: the grid's world box -> 40 cm tall, centred on the floor.
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int c = 0; c < 8; ++c)
    {
        const double p[3] = {double((c & 1) ? density->indexMax[0] : density->indexMin[0]),
                             double((c & 2) ? density->indexMax[1] : density->indexMin[1]),
                             double((c & 4) ? density->indexMax[2] : density->indexMin[2])};
        for (int r = 0; r < 3; ++r)
        {
            const auto& m = density->indexToWorld;
            const double w = m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
            lo[r] = std::min(lo[r], w);
            hi[r] = std::max(hi[r], w);
        }
    }
    const float k = float(40.0 / std::max(hi[1] - lo[1], 1e-6));
    Volume v;
    v.name = density->name;
    v.transform = {k, 0, 0, float(-k * 0.5 * (lo[0] + hi[0])), 0, k, 0, float(-k * lo[1]), 0, 0, k, float(-k * 0.5 * (lo[2] + hi[2]))};
    v.density = density;
    // Coefficients per cm: the grid's voxels shrank by k, so keep the look of 1 / unit in the file's units.
    v.scatterCoeff = envf("BV_VDB_SCATTER", 1.0f);
    v.absorptionCoeff = envf("BV_VDB_ABSORB", 0.1f);
    const std::string tint = envs("BV_VDB_TINT", "");
    if (!tint.empty())
        std::sscanf(tint.c_str(), "%f,%f,%f", &v.scatterTint.x, &v.scatterTint.y, &v.scatterTint.z);
    v.anisotropy = envf("BV_VDB_G", 0.0f);
    if (emission)
    {
        v.emission = emission;
        const float kelvin = envf("BV_VDB_KELVIN", 2000.0f);
        v.emissionMode = kelvin > 0.0f ? 2 : 1;
        v.blackbodyKelvin = kelvin;
        v.blackbodyIntensity = envf("BV_VDB_GLOW", 1.0f);
        v.emissionTint = {1, 1, 1};
    }
    // BV_VDB_BLUR = seconds the shutter is open (centred on the file's moment), BV_VDB_VEL = the velocity grid (default v).
    const float blur = envf("BV_VDB_BLUR", 0.0f);
    if (blur > 0.0f)
    {
        const std::string vel = envs("BV_VDB_VEL", "v");
        for (int c = 0; c < 3; ++c)
        {
            const auto it = byName.find(vel + (c == 0 ? ".x" : c == 1 ? ".y" : ".z"));
            if (it != byName.end())
                v.velocity[c] = it->second;
        }
        v.shutterOpen = -0.5f * blur;
        v.shutterClose = 0.5f * blur;
        s.motionBlur = true;
        std::printf("velocity blur: %s, shutter %.4g s\n", v.velocity[0] ? "found" : "NOT found", blur);
    }
    s.volumes.push_back(v);
    std::printf("volume '%s': %zu leaves, scaled x%.3g to 40 cm\n", v.name.c_str(), density->leafOrigins.size(), k);
    return s;
}

// Volume checks with exact answers: a 32 cm cube of density 1 (32^3 voxels of 1 cm; half of it made of leaves,
// half of 8^3 constant tiles, to test both) in a white dome of radiance 1, no floor.
// BV_VOLCHECK = absorb (default): absorption only, coefficient 0.05 x BV_VOLCHECK_TINT; an orthographic camera
//   looks straight through the middle (32 cm of density 1): every pixel = exp(-1.6 x tint).
// BV_VOLCHECK = furnace: scattering only (coefficient BV_VOLCHECK_SIGMA, default 0.2, x tint), perspective view:
//   nothing is lost, every pixel = 1 (needs enough --volume-depth and --total).
Scene volumeCheckScene()
{
    auto envs = [](const char* n, const char* d) {
        char* v = nullptr;
        size_t k = 0;
        std::string r = d;
        if (_dupenv_s(&v, &k, n) == 0 && v)
            r = v;
        free(v);
        return r;
    };
    Scene s;
    s.materials = {diffuse("unused", {0.5f, 0.5f, 0.5f})};
    auto g = std::make_shared<VdbGrid>();
    g->name = "density";
    g->gridClass = "fog volume";
    g->indexToWorld = {1, 0, 0, -15.5, 0, 1, 0, -15.5, 0, 0, 1, -15.5};
    for (int z = 0; z < 32; z += 8)
        for (int y = 0; y < 32; y += 8)
            for (int x = 0; x < 32; x += 8)
                if (x < 16)
                {
                    g->leafOrigins.push_back({x, y, z});
                    g->leafValues.insert(g->leafValues.end(), 512, 1.0f);
                }
                else
                    g->tiles.push_back({{x, y, z}, 8, 1.0f});
    g->indexMin = {0, 0, 0};
    g->indexMax = {32, 32, 32};
    Volume v;
    v.name = "check cube";
    v.density = g;
    Vec3 tint{1, 1, 1};
    const std::string t = envs("BV_VOLCHECK_TINT", "");
    if (!t.empty())
        std::sscanf(t.c_str(), "%f,%f,%f", &tint.x, &tint.y, &tint.z);
    const bool furnace = envs("BV_VOLCHECK", "absorb") == "furnace";
    if (envs("BV_VOLCHECK", "absorb") == "glow")
    {
        // A glowing cube (glow 0.05 per cm, absorbing 0.02, scattering BV_VOLCHECK_SIGMA, default 0) over a white
        // floor, nothing else lighting it: the floor and the cube must read the same whether the glow is sampled
        // as a light or only found by chance (BV_NO_VOLUME_LIGHTS=1).
        s.materials = {diffuse("floor", {0.8f, 0.8f, 0.8f}, 1.0f)};
        s.materials[0].specularWeight = 0.0f;
        s.meshes.push_back(makeFloor(200.0f, 0));
        s.instances.push_back({0, translate(0, -20, 0)});
        v.scatterCoeff = float(std::atof(envs("BV_VOLCHECK_SIGMA", "0").c_str()));
        v.absorptionCoeff = 0.02f;
        v.emission = g;
        v.emissionMode = 1;
        v.emissionTint = {0.05f * tint.x, 0.05f * tint.y, 0.05f * tint.z};
        if (envs("BV_VOLCHECK_RAMP", "") == "1")
            v.emissionRamp = {{0, 0, 0}, {0.5f, 1.0f, 2.0f}}; // (glow 1 picks the end: the floor x (0.5, 1, 2))
        v.shadowDensityScale = float(std::atof(envs("BV_VOLCHECK_SHADOW", "1").c_str()));
        s.volumes.push_back(v);
        s.camera.position = {0, 30, 90};
        s.camera.target = {0, -10, 0};
        s.camera.focalLengthMm = 30.0f;
        return s;
    }
    if (furnace)
    {
        v.scatterCoeff = float(std::atof(envs("BV_VOLCHECK_SIGMA", "0.2").c_str()));
        v.scatterTint = tint;
        v.absorptionCoeff = 0.0f;
        s.camera.position = {0, 0, 80};
        s.camera.target = {0, 0, 0};
        s.camera.focalLengthMm = 35.0f;
    }
    else
    {
        v.scatterCoeff = 0.0f;
        v.absorptionCoeff = 0.05f;
        v.absorptionTint = tint;
        if (envs("BV_VOLCHECK_COLOURGRID", "") == "1")
        {
            // The tint as an absorption colour grid instead (same answer).
            for (int c = 0; c < 3; ++c)
            {
                auto cg = std::make_shared<VdbGrid>();
                cg->name = c == 0 ? "Cd.x" : c == 1 ? "Cd.y" : "Cd.z";
                cg->indexToWorld = g->indexToWorld;
                const float value = c == 0 ? tint.x : c == 1 ? tint.y : tint.z;
                for (int z = -8; z < 40; z += 8)
                    for (int y = -8; y < 40; y += 8)
                        for (int x = -8; x < 40; x += 8)
                            cg->tiles.push_back({{x, y, z}, 8, value});
                cg->indexMin = {-8, -8, -8};
                cg->indexMax = {40, 40, 40};
                v.absorptionColor[c] = cg;
            }
            v.absorptionTint = {1, 1, 1};
        }
        s.camera.position = {0, 0, 80};
        s.camera.target = {0, 0, 0};
        s.camera.orthographicWidth = 10.0f;
        // BV_VOLCHECK_VEL = speed along x (cm/s) over a 1 s shutter centred on the file: the cube slides by +-speed/2;
        // rays through the middle still cross 32 cm of it while the slide stays under 11 cm (same answer).
        const float speed = float(std::atof(envs("BV_VOLCHECK_VEL", "0").c_str()));
        if (speed != 0.0f)
        {
            for (int c = 0; c < 3; ++c)
            {
                auto vg = std::make_shared<VdbGrid>();
                vg->name = c == 0 ? "v.x" : c == 1 ? "v.y" : "v.z";
                vg->indexToWorld = g->indexToWorld;
                for (int z = -64; z < 96; z += 8)
                    for (int y = -64; y < 96; y += 8)
                        for (int x = -64; x < 96; x += 8)
                            vg->tiles.push_back({{x, y, z}, 8, c == 0 ? speed : 0.0f});
                vg->indexMin = {-64, -64, -64};
                vg->indexMax = {96, 96, 96};
                if (c != 0)
                    vg->tiles.clear(); // (all zero)
                if (c != 0)
                    vg->indexMax = vg->indexMin;
                v.velocity[c] = vg;
            }
            v.shutterOpen = -0.5f;
            v.shutterClose = 0.5f;
            s.motionBlur = true;
        }
    }
    s.volumes.push_back(v);
    Light dome;
    dome.type = LightType::Dome;
    dome.name = "white dome";
    dome.visibleToCamera = true;
    s.lights = {dome};
    return s;
}

// Texture filtering check: a long checkered floor seen from low down (it runs off toward the
// horizon). Trilinear blurs the far squares to grey; anisotropic keeps them. Reference: bilinear at
// many samples per pixel (each sample reads the sharpest level; the samples do the averaging).
Scene texFloorScene(const std::string& tex)
{
    Scene s;
    s.textureFolder = tex;
    Material floor = diffuse("checker floor", {1, 1, 1}, 0.5f);
    floor.baseColorTexture.path = "checker.png";
    floor.baseColorTexture.uvScale = {200, 200};
    s.materials = {floor};
    s.meshes.push_back(makeFloor(4000.0f, 0, 1.0f));
    s.instances.push_back({0, identityTransform()});
    s.lights = {domeLight(dayGradient(), 1.0f)};
    s.camera.position = {0, 12, 0};
    s.camera.target = {300, 0, -1200};
    s.camera.focalLengthMm = 35.0f;
    return s;
}

// --- fur (the Fur node's generator, bv/fur.h) ----------------------------------------------------
//
// fur-sphere: radial comb on a ball. fur-plane: striped density / length maps. fur-head: a head stand-in
// with a part line. Maps from tests/fur (tools/make_fur_test_maps.py).
// BV_FUR_PHASE: 1 = roots only, as dots coloured by the Groom map's density (blue 0 .. red 1);
//               2 = grown hair, flat colour (plain diffuse); 3 (default) = hair shader + colours.
// BV_FUR_STYLE: none (default for phases 1-3) | curl | clump | frizz | all (curl + clump + frizz, the default from
//               phase 4; on the head: the preset's values).
// BV_FUR_SPEC / BV_FUR_TT / BV_FUR_ROUGH (Specular Strength, Transmission, Longitudinal Roughness), BV_FUR_DENSITY (hairs / cm^2), BV_FUR_PRESET (.fur.json: replaces the scene's parameters and maps),
// BV_FUR_MOTION=1 (the mesh moves 0.5 cm along +X and swells 10% over the shutter: deformation blur; needs
// --motion-blur), BV_FUR_LOD=1 (auto LOD from the camera; a value > 1 = pixels per segment), BV_FUR_BUDGET (MB), BV_FUR_MAX (max hairs).
float furEnv(const char* n, float d)
{
    char* v = nullptr;
    size_t k = 0;
    float r = d;
    if (_dupenv_s(&v, &k, n) == 0 && v)
        r = float(std::atof(v));
    free(v);
    return r;
}
std::string furEnvText(const char* n, const std::string& d)
{
    char* v = nullptr;
    size_t k = 0;
    std::string r = d;
    if (_dupenv_s(&v, &k, n) == 0 && v)
        r = v;
    free(v);
    return r;
}

Scene furScene(const std::string& kind, const std::string& tex)
{
    const std::string folder = (fs::path(tex).parent_path() / "fur").string() + "/";
    const int phase = int(furEnv("BV_FUR_PHASE", 3.0f));
    std::string style = furEnvText("BV_FUR_STYLE", phase >= 4 ? "all" : "none");

    Scene s;
    Material skin = diffuse("skin", {0.55f, 0.38f, 0.3f}, 0.5f);
    Material floor = diffuse("floor", {0.5f, 0.5f, 0.5f}, 0.5f);
    s.materials = {skin, floor};
    Mesh surface;
    FurParams p;
    FurMapPaths paths;
    p.memoryBudgetMb = furEnv("BV_FUR_BUDGET", 4096.0f);
    if (kind == "sphere")
    {
        surface = makeSphereMesh(5.0f, 64, 128, 0);
        paths.groom = folder + "sphere_groom.png";
        paths.style = folder + "sphere_style.png";
        p.density = 400.0f;
        p.length = 1.6f;
        p.segments = 8;
        p.thicknessRoot = 0.012f;
        p.thicknessTip = 0.004f;
        p.defaultColor = {0.45f, 0.28f, 0.12f};
        p.tipTint = {1.8f, 1.6f, 1.3f};
        p.rootTipBlend = 0.6f;
        p.hueVariation = 6.0f;
        p.valueVariation = 0.25f;
        p.gravity = 0.3f;
        if (phase >= 3)
        {
            // Colour maps: root colour in bands around the ball, paler tips.
            paths.color = folder + "sphere_color.png";
            paths.tipColor = folder + "sphere_tipcolor.png";
            p.tipTint = {1, 1, 1};
        }
    }
    else if (kind == "plane")
    {
        surface = makeFloor(10.0f, 0);
        paths.groom = folder + "plane_groom.png";
        paths.style = folder + "plane_style.png";
        p.density = 150.0f;
        p.length = 2.0f;
        p.segments = 12;
        p.thicknessRoot = 0.012f;
        p.thicknessTip = 0.004f;
        p.defaultColor = {0.6f, 0.6f, 0.62f};
        p.valueVariation = 0.2f;
        // Melanin mode, dyed pink.
        p.colorMode = 1;
        p.melanin = 0.15f;
        p.pheomelanin = 0.3f;
        p.dyeColor = {1.0f, 0.65f, 0.7f};
    }
    else // head
    {
        surface = makeSphereMesh(9.0f, 96, 192, 0);
        std::string error;
        if (!loadFurPreset(folder + "head.fur.json", p, paths, error))
            std::printf("fur-head: %s\n", error.c_str());
        p.memoryBudgetMb = furEnv("BV_FUR_BUDGET", 4096.0f);
    }
    const std::string preset = furEnvText("BV_FUR_PRESET", "");
    if (!preset.empty())
    {
        std::string error;
        paths = FurMapPaths();
        if (!loadFurPreset(preset, p, paths, error))
            std::printf("BV_FUR_PRESET: %s\n", error.c_str());
    }
    p.density = furEnv("BV_FUR_DENSITY", p.density);
    p.specularStrength = furEnv("BV_FUR_SPEC", p.specularStrength);
    p.transmission = furEnv("BV_FUR_TT", p.transmission);
    p.longitudinalRoughness = furEnv("BV_FUR_ROUGH", p.longitudinalRoughness);
    p.maxHairs = uint32_t(furEnv("BV_FUR_MAX", float(p.maxHairs)));
    if (style == "none" || style == "curl" || style == "clump" || style == "frizz")
    {
        // Only what was asked for (the head preset has all three).
        if (style != "curl")
            p.curlRadius = 0.0f;
        if (style != "clump")
            p.clumpCount = 0, p.clumpAmount = 0.0f;
        if (style != "frizz")
            p.frizzRoot = p.frizzTip = 0.0f;
    }
    if (kind != "head" && preset.empty())
    {
        if (style == "curl" || style == "all")
            p.curlRadius = 0.12f, p.curlFrequency = 1.5f, p.curlRandomness = 0.3f, p.curlStart = 0.2f, p.segments = 24;
        if (style == "clump" || style == "all")
            p.clumpCount = kind == "sphere" ? 1500 : 600, p.clumpAmount = 0.7f, p.clumpShape = 1.0f;
        if (style == "frizz" || style == "all")
            p.frizzRoot = 0.0f, p.frizzTip = 0.12f, p.frizzFrequency = 3.0f;
    }

    FurMaps maps;
    std::vector<std::string> warnings;
    loadFurMaps(paths, maps, warnings);
    for (const std::string& w : warnings)
        std::printf("fur: %s\n", w.c_str());

    // Shutter: the mesh moves 0.5 cm along +X and swells 10% (open = as built, close = moved).
    std::unique_ptr<Mesh> closeMesh;
    if (furEnv("BV_FUR_MOTION", 0.0f) > 0.0f)
    {
        closeMesh = std::make_unique<Mesh>(surface);
        for (Vec3& v : closeMesh->positions)
            v = {v.x * 1.1f + 0.5f, v.y * 1.1f, v.z * 1.1f};
        surface.motion.resize(surface.positions.size());
        for (size_t i = 0; i < surface.positions.size(); ++i)
        {
            const Vec3 a = surface.positions[i], b = closeMesh->positions[i];
            surface.motion[i] = {b.x - a.x, b.y - a.y, b.z - a.z};
        }
        s.motionBlur = true;
    }

    // Placement: the ball and head sit on the floor; the plane is the floor.
    const float lift = kind == "sphere" ? 5.0f : kind == "head" ? 9.0f : 0.0f;
    if (kind == "sphere")
        s.camera.position = {0, 9.0f, 22.0f}, s.camera.target = {0, 5.0f, 0}, s.camera.focalLengthMm = 45.0f;
    else if (kind == "plane")
        s.camera.position = {0, 22.0f, 20.0f}, s.camera.target = {0, 0, 0}, s.camera.focalLengthMm = 40.0f;
    else
        s.camera.position = {26.0f, 18.0f, 40.0f}, s.camera.target = {0, 9.0f, 0}, s.camera.focalLengthMm = 35.0f;
    if (furEnv("BV_FUR_LOD", 0.0f) > 0.0f)
    {
        // Camera in the mesh's own space; a pixel's angle at 1280 pixels across.
        p.autoLod = true;
        p.lodCamera = {s.camera.position.x, s.camera.position.y - lift, s.camera.position.z};
        p.lodPixelAngle = s.camera.horizontalFilmApertureMm / s.camera.focalLengthMm / 1280.0f;
        if (furEnv("BV_FUR_LOD", 0.0f) > 1.0f)
            p.lodPixelsPerSegment = furEnv("BV_FUR_LOD", 4.0f); // coarser: stands in for a camera further away
    }

    CurveSet fur;
    FurStats st;
    const auto t0 = std::chrono::steady_clock::now();
    if (phase <= 1)
    {
        // Roots only: a small ball per root, coloured by the Groom map's density there.
        st = FurStats();
        std::vector<FurRoot> roots = scatterFurRoots(surface, p, FurMaps{}, st); // every candidate (no density thinning)
        SphereSet dots;
        dots.materialId = 2;
        AttributeSet colour;
        colour.name = "furDensity";
        for (const FurRoot& r : roots)
        {
            const uint32_t i0 = surface.indices[r.triangle * 3], i1 = surface.indices[r.triangle * 3 + 1],
                           i2 = surface.indices[r.triangle * 3 + 2];
            const float b0 = 1.0f - r.b1 - r.b2;
            const Vec3 q{surface.positions[i0].x * b0 + surface.positions[i1].x * r.b1 + surface.positions[i2].x * r.b2,
                         surface.positions[i0].y * b0 + surface.positions[i1].y * r.b1 + surface.positions[i2].y * r.b2,
                         surface.positions[i0].z * b0 + surface.positions[i1].z * r.b1 + surface.positions[i2].z * r.b2};
            float g[4] = {0.5f, 0.5f, 1, 1};
            if (maps.groom.valid())
                maps.groom.sample(surface.uvs[i0].x * b0 + surface.uvs[i1].x * r.b1 + surface.uvs[i2].x * r.b2,
                                  surface.uvs[i0].y * b0 + surface.uvs[i1].y * r.b1 + surface.uvs[i2].y * r.b2, g);
            dots.spheres.push_back({q.x, q.y + lift, q.z, 0.035f});
            colour.values.push_back({g[3], 0.15f, 1.0f - g[3], 1.0f});
        }
        dots.attributes.push_back(colour);
        Material dot = diffuse("root dots", {1, 1, 1}, 0.6f);
        ShaderNode a;
        a.name = "density colour";
        a.op = OpAttribute;
        a.attribute = "furDensity";
        a.i = {-1, 0, 0, 0};
        a.in[0].set(1, 0, 1, 1);
        a.in[1].set(1.0f);
        a.in[2].set(0.0f);
        a.f[0] = 1.0f;
        s.shaderNodes.push_back(a);
        dot.baseColorTexture.node = 0;
        s.materials.push_back(dot);
        st.hairs = dots.spheres.size();
        s.sphereSets.push_back(std::move(dots));
    }
    else
    {
        st = generateFur(surface, p, maps, fur, nullptr, closeMesh.get());
        if (phase == 2)
            s.materials.push_back(diffuse("flat fur", {0.75f, 0.5f, 0.25f}, 0.6f));
        else
            s.materials.push_back(furMaterial(p, s.shaderNodes));
        fur.materialId = 2;
        for (auto& q : fur.points)
            q[1] += lift;
    }
    const double genSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("fur-%s: %zu hairs, %zu points, %zu clumps, thinning %.3f, generation %.3f s (scatter %.3f, grow %.3f), "
                "estimated GPU memory %.1f MB\n",
                kind.c_str(), st.hairs, st.points, st.clumps, st.thinning, genSeconds, st.scatterSeconds, st.growSeconds,
                double(st.estimatedBytes) / (1024.0 * 1024.0));
    for (const std::string& w : st.warnings)
        std::printf("fur: %s\n", w.c_str());

    // Surface, floor, fur.
    Transform place = translate(0, lift, 0);
    s.meshes.push_back(surface);
    s.instances.push_back({0, place});
    if (kind != "plane")
    {
        s.meshes.push_back(makeFloor(60.0f, 1));
        s.instances.push_back({1, identityTransform()});
    }
    if (!fur.strandStarts.empty())
    {
        s.curveSets.push_back(std::move(fur));
        s.instances.push_back({uint32_t(s.meshes.size() + s.sphereSets.size()), identityTransform()});
    }
    if (!s.sphereSets.empty())
        s.instances.push_back({uint32_t(s.meshes.size()), identityTransform()});

    s.lights = {domeLight(dayGradient(), 0.6f), sunLight({0.5f, 0.8f, 0.6f}, 3.0f)};
    return s;
}

} // namespace

std::vector<std::string> testSceneNames()
{
    return {"materials", "textures", "lights", "lightshapes", "cells", "basic", "furnace", "furnace-mesh", "bumptest", "nodes", "motion", "glassbox", "texfloor", "nested", "cup", "hair", "furnace-hair", "caustics", "volume", "volume-check", "fur-sphere", "fur-plane", "fur-head"};
}

bool makeTestScene(const std::string& name, const std::string& textureFolder, Scene& out)
{
    if (name == "mnode")
    {
        Material mat;
        mat.bumpHeight = .15f;
        mat.displacementScale = .04f;
        out.materials.push_back(mat);
        Mesh ball = makeSphereMesh(3, 256, 512, 0, 2);
        for (auto& uv : ball.uvs) uv.x = 1 - uv.x;
        ball.displace = true;
        out.meshes.push_back(std::move(ball));
        out.instances = {{0, identityTransform()}};
        out.camera.orthographicWidth = 6 / .92f;
        out.lights = {domeLight("", .32f), sunLight({-.45f, .6f, .66f}, 2.5f, {1,1,1}, 38),
                      sunLight({.75f, .4f, -.6f}, 1.6f, {.8f,.9f,1}, 45)};
        out.lights.front().cameraScale = .16f;
    }
    else if (name == "materials") out = materialsScene();
    else if (name == "textures") out = texturesScene(textureFolder);
    else if (name == "lights") out = lightsScene(textureFolder);
    else if (name == "lightshapes") out = lightShapesScene();
    else if (name == "cells") out = cellsScene();
    else if (name == "basic") out = basicScene();
    else if (name == "glassbox") out = glassBoxScene();
    else if (name == "furnace") out = furnaceScene(false);
    else if (name == "furnace-mesh") out = furnaceScene(true);
    else if (name == "bumptest") out = bumpTestScene(textureFolder);
    else if (name == "nodes") out = nodesScene(textureFolder);
    else if (name == "motion") out = motionScene();
    else if (name == "fauxvolume") out = fauxVolumeScene();
    else if (name == "texfloor") out = texFloorScene(textureFolder);
    else if (name == "nested") out = nestedScene(textureFolder);
    else if (name == "cup") out = cupScene(textureFolder);
    else if (name == "volume") out = volumeScene();
    else if (name == "volume-check") out = volumeCheckScene();
    else if (name == "hair") out = hairScene(textureFolder);
    else if (name == "furnace-hair") out = hairFurnaceScene();
    else if (name == "caustics") out = causticsScene();
    else if (name.rfind("fur-", 0) == 0 && (name == "fur-sphere" || name == "fur-plane" || name == "fur-head")) out = furScene(name.substr(4), textureFolder);
    else return false;
    return true;
}

} // namespace bv
