#include "SwatchRender.h"

#include "BrianVisionPlugin.h"
#include "SceneTranslator.h"
#include "bv/exr.h"
#include "bv/renderer.h"

#include <maya/MGlobal.h>
#include <maya/MImage.h>

#include <algorithm>
#include <cmath>
#include <filesystem>

const char* SwatchRender::name = "bvSwatch";

namespace
{

// The swatches get their own small renderer, so they can render while the Render View window
// is busy with a frame on its background thread.
bv::Renderer* g_swatchRenderer = nullptr;
bool g_swatchFailed = false;

constexpr float kBall = 5.0f; // ball radius in cm: subsurface and bump read at a realistic size

// A dark grey checker (linear values), written once to the temp folder.
const std::string& checkerTexture()
{
    static std::string path;
    if (path.empty())
    {
        const uint32_t n = 64;
        std::vector<float> rgb(size_t(n) * n * 3);
        for (uint32_t y = 0; y < n; ++y)
            for (uint32_t x = 0; x < n; ++x)
            {
                const float v = (((x / 8) + (y / 8)) & 1) ? 0.10f : 0.035f;
                float* p = &rgb[(size_t(y) * n + x) * 3];
                p[0] = p[1] = p[2] = v;
            }
        const std::filesystem::path p = std::filesystem::temp_directory_path() / "brianvision_swatch_checker.exr";
        bv::writeExrRgb(p.string(), n, n, rgb, false);
        path = p.string();
    }
    return path;
}

// A soft studio sky (latitude-longitude, linear): bright above, grey at the horizon, dark
// below. Gives metal and glass something to reflect. Written once to the temp folder.
const std::string& skyTexture()
{
    static std::string path;
    if (path.empty())
    {
        const uint32_t w = 64, h = 32;
        std::vector<float> rgb(size_t(w) * h * 3);
        for (uint32_t y = 0; y < h; ++y)
        {
            const float up = std::cos(3.14159265f * (y + 0.5f) / h); // +1 straight up
            const float v = up >= 0.0f ? 0.55f + 0.45f * std::sqrt(up) : 0.55f + 0.43f * std::max(up * 3.0f, -1.0f);
            for (uint32_t x = 0; x < w; ++x)
            {
                float* p = &rgb[(size_t(y) * w + x) * 3];
                p[0] = v * 0.97f;
                p[1] = v * 0.99f;
                p[2] = v;
            }
        }
        const std::filesystem::path p = std::filesystem::temp_directory_path() / "brianvision_swatch_sky.exr";
        bv::writeExrRgb(p.string(), w, h, rgb, false);
        path = p.string();
    }
    return path;
}

// A directional light shining from `towardsLight` (lights shine down their local -Z).
bv::Light keyLight(bv::Vec3 towardsLight, float irradiance, float angleDeg)
{
    const float len = std::sqrt(towardsLight.x * towardsLight.x + towardsLight.y * towardsLight.y +
                                towardsLight.z * towardsLight.z);
    const bv::Vec3 z{towardsLight.x / len, towardsLight.y / len, towardsLight.z / len};
    // x = up cross z, y = z cross x (up = Y)
    bv::Vec3 x{z.z, 0.0f, -z.x};
    const float xl = std::sqrt(x.x * x.x + x.z * x.z);
    x = {x.x / xl, 0.0f, x.z / xl};
    const bv::Vec3 y{z.y * x.z - z.z * x.y, z.z * x.x - z.x * x.z, z.x * x.y - z.y * x.x};
    bv::Light l;
    l.name = "swatch key";
    l.type = bv::LightType::Directional;
    l.transform = {x.x, y.x, z.x, 0, x.y, y.y, z.y, 0, x.z, y.z, z.z, 0};
    l.intensity = irradiance;
    l.angularDiameter = angleDeg;
    return l;
}

bv::Scene swatchScene(const bv::Material& material, std::vector<bv::ShaderNode> nodes)
{
    bv::Scene s;
    s.materials.push_back(material);
    s.shaderNodes = std::move(nodes);

    // Backdrop: a flat checker that glows faintly (unlit), so glass and coats have something to show.
    bv::Material backdrop;
    backdrop.name = "swatch backdrop";
    backdrop.baseWeight = 0.0f;
    backdrop.specularWeight = 0.0f;
    backdrop.emissionWeight = 1.0f;
    backdrop.emissionColor = {1, 1, 1};
    backdrop.emissionColorTexture.path = checkerTexture();
    backdrop.emissionColorTexture.colorSpace = bv::ColorSpace::Linear;
    s.materials.push_back(backdrop);

    bv::Mesh quad;
    const float half = 12.0f * kBall, z = -3.0f * kBall;
    quad.positions = {{-half, -half, z}, {half, -half, z}, {half, half, z}, {-half, half, z}};
    quad.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    quad.uvs = {{0, 0}, {3, 0}, {3, 3}, {0, 3}};
    quad.indices = {0, 1, 2, 0, 2, 3};
    quad.materialId = 1;
    s.meshes.push_back(quad);

    bv::SphereSet ball;
    ball.spheres.push_back({0.0f, 0.0f, 0.0f, kBall});
    ball.materialId = 0;
    s.sphereSets.push_back(ball);

    s.instances.push_back({0, bv::identityTransform()}); // geometry 0: the quad (meshes come first)
    s.instances.push_back({1, bv::identityTransform()}); // geometry 1: the ball

    // A soft sky all round, plus a key from the upper left.
    bv::Light dome;
    dome.name = "swatch fill";
    dome.type = bv::LightType::Dome;
    dome.color = {1, 1, 1};
    dome.intensity = 0.6f;
    dome.texture.path = skyTexture();
    dome.texture.colorSpace = bv::ColorSpace::Linear;
    dome.visibleToCamera = false;
    s.lights.push_back(dome);
    s.lights.push_back(keyLight({-0.6f, 0.7f, 0.6f}, 2.0f, 8.0f));

    // 50 mm lens; the ball fills about 80% of the frame.
    s.camera.position = {0.0f, 0.0f, 3.6f * kBall};
    s.camera.target = {0.0f, 0.0f, 0.0f};
    s.camera.focalLengthMm = 50.0f;
    s.camera.horizontalFilmApertureMm = 36.0f;
    return s;
}

uint8_t toSrgb8(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::lround(s * 255.0f));
}

} // namespace

void renderMaterialPreview(const MObject& material, int res, std::vector<float>& rgb)
{
    if (!g_swatchRenderer)
        g_swatchRenderer = new bv::Renderer(brianVisionPluginFolder());
    TranslatedScene scratch;
    bv::Material m = translateMaterial(material, scratch);
    if (m.blendBase >= 0 && size_t(m.blendBase) < scratch.scene.materials.size())
        m = scratch.scene.materials[m.blendBase]; // a material blender's swatch shows its base
    bv::Scene scene = swatchScene(m, scratch.scene.shaderNodes);
    scene.mnodes = scratch.scene.mnodes; // (bvMNode outputs point into it)
    g_swatchRenderer->setScene(scene);
    bv::RenderSettings settings;
    settings.width = uint32_t(res);
    settings.height = uint32_t(res);
    settings.samples = res <= 128 ? 256 : 128;
    settings.samplesPerLaunch = 32;
    rgb = g_swatchRenderer->render(settings).beauty;
}

bool SwatchRender::doIteration()
{
    const int res = std::max(resolution(), 8);
    image().create(unsigned(res), unsigned(res), 4, MImage::kByte);
    unsigned char* px = image().pixels();
    std::fill(px, px + size_t(res) * res * 4, uint8_t(60));
    if (g_swatchFailed)
        return true;

    std::vector<float> rgb;
    try
    {
        renderMaterialPreview(node(), res, rgb);
    }
    catch (const std::exception& e)
    {
        if (!g_swatchRenderer)
        {
            // The GPU couldn't start: don't retry on every swatch (and flood the Script Editor).
            g_swatchFailed = true;
            MGlobal::displayError(MString("BrianVision swatches are off: ") + e.what());
        }
        else
            MGlobal::displayWarning(MString("BrianVision swatch: ") + e.what());
        return true;
    }

    // MImage rows run bottom to top; ours top to bottom.
    for (int y = 0; y < res; ++y)
    {
        const float* src = &rgb[size_t(res - 1 - y) * res * 3];
        unsigned char* dst = px + size_t(y) * res * 4;
        for (int x = 0; x < res; ++x)
        {
            dst[x * 4 + 0] = toSrgb8(src[x * 3 + 0]);
            dst[x * 4 + 1] = toSrgb8(src[x * 3 + 1]);
            dst[x * 4 + 2] = toSrgb8(src[x * 3 + 2]);
            dst[x * 4 + 3] = 255;
        }
    }
    return true;
}

void releaseSwatchRenderer()
{
    delete g_swatchRenderer;
    g_swatchRenderer = nullptr;
}
