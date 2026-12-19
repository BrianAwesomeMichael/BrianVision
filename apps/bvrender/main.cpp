// bvrender: the standalone command-line renderer.
//
// For now it renders built-in test scenes, so the GPU side can be checked without Maya:
//   bvrender [--scene materials] [--out renders/test.exr] [--width 1280] [--height 720] [--spp 256]
//            [--gi 3] [--reflection 4] [--refraction 8] [--total 16] [--clamp 0] [--sss-steps 1024]
//            [--fstop 0] [--focal 0] [--sun -1] [--gpu 0] [--combined 16] [--transparency 64]
//            [--caustics] [--texture-sampling aniso|trilinear|bilinear] [--motion-raw] [--ao-distance cm] [--filter box|triangle|gauss] [--filter-size 1] [--aov all|name,name...]
// Writes <out>, plus <out>.albedo.exr and <out>.normal.exr (the denoiser guides).
// With --aov: also <out>.aovs.exr (all AOVs as layers) and a check that the light AOVs add up
// to the beauty.

#include "bv/exr.h"
#include "bv/postfx.h"
#include "bv/renderer.h"
#include "bv/vdb.h"
#include "test_scenes.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;
using namespace bv;

namespace
{

std::string exeFolder()
{
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return fs::path(std::wstring(buf, n)).parent_path().string();
}

const char* argValue(int& i, int argc, char** argv)
{
    if (i + 1 >= argc)
    {
        std::fprintf(stderr, "Missing value after %s\n", argv[i]);
        std::exit(2);
    }
    return argv[++i];
}

} // namespace

int main(int argc, char** argv)
{
    RenderSettings settings;
    std::string out = "renders/test.exr";
    std::string sceneName = "materials";
    std::string network;
    bool widthSet = false, heightSet = false;
    std::vector<std::string> overrides;
    float fStop = 0.0f;
    float sunOverride = -1.0f;  // <0 = keep the scene's sun
    float focalOverride = 0.0f; // 0 = keep the scene's lens
    int gpu = 0;
    bool motionBlur = false; // --motion-blur: the scene's motion (motion test scene) blurred over the frame
    uint32_t blades = 0;  // --blades: polygonal bokeh
    float vignette = 0.0f; // --vignette 0..1
    bool denoise = false;
    std::string postText; // --denoise optix|oidn: also write <out>.denoised.exr

    for (int i = 1; i < argc; ++i)
    {
        const char* a = argv[i];
        if (!std::strcmp(a, "--vdb-info"))
        {
            // What the OpenVDB reader makes of a file: grids, leaves, tiles, value range, bounds.
            const std::string path = argValue(i, argc, argv);
            std::vector<bv::VdbGridInfo> list;
            std::string error;
            if (!bv::listVdbGrids(path, list, error))
            {
                std::fprintf(stderr, "%s: %s\n", path.c_str(), error.c_str());
                return 1;
            }
            for (const auto& g : list)
                std::printf("grid '%s' %s\n", g.name.c_str(), g.type.c_str());
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<bv::VdbGrid> grids;
            std::vector<std::string> skipped;
            if (!bv::readVdb(path, {}, grids, error, &skipped))
            {
                std::fprintf(stderr, "%s: %s\n", path.c_str(), error.c_str());
                return 1;
            }
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (const auto& g : grids)
            {
                float lo = 1e30f, hi = -1e30f;
                double sum = 0.0;
                for (float v : g.leafValues)
                {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                    sum += v;
                }
                std::printf("'%s' class '%s': %zu leaves, %zu tiles, values %g..%g (mean %g), background %g\n"
                            "   index bounds (%d %d %d)..(%d %d %d), voxel x axis (%g %g %g), origin (%g %g %g)\n",
                            g.name.c_str(), g.gridClass.c_str(), g.leafOrigins.size(), g.tiles.size(), lo, hi,
                            g.leafValues.empty() ? 0.0 : sum / double(g.leafValues.size()), g.background, g.indexMin[0],
                            g.indexMin[1], g.indexMin[2], g.indexMax[0], g.indexMax[1], g.indexMax[2], g.indexToWorld[0],
                            g.indexToWorld[4], g.indexToWorld[8], g.indexToWorld[3], g.indexToWorld[7], g.indexToWorld[11]);
            }
            for (const auto& s : skipped)
                std::printf("skipped %s\n", s.c_str());
            std::printf("read in %.3f s\n", took);
            return 0;
        }
        if (!std::strcmp(a, "--out")) out = argValue(i, argc, argv);
        else if (!std::strcmp(a, "--mnode")) network = argValue(i, argc, argv);
        else if (!std::strcmp(a, "--mnode-set")) overrides.emplace_back(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--scene")) sceneName = argValue(i, argc, argv);
        else if (!std::strcmp(a, "--width")) { settings.width = std::atoi(argValue(i, argc, argv)); widthSet = true; }
        else if (!std::strcmp(a, "--height")) { settings.height = std::atoi(argValue(i, argc, argv)); heightSet = true; }
        else if (!std::strcmp(a, "--spp")) settings.samples = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--gi")) settings.maxDiffuse = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--reflection")) settings.maxReflection = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--refraction")) settings.maxRefraction = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--total")) settings.maxTotal = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--volume-depth")) settings.maxVolume = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--sss-steps")) settings.maxSubsurfaceSteps = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--sss-gi")) settings.subsurfaceInGi = std::atoi(argValue(i, argc, argv)) != 0;
        else if (!std::strcmp(a, "--sss-fast")) settings.subsurfaceFast = true;
        else if (!std::strcmp(a, "--sss-thin")) settings.subsurfaceThinAmount = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--sss-thin-depth")) settings.subsurfaceThinDepth = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--clamp")) settings.clampIndirect = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--fstop")) fStop = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--sun")) sunOverride = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--focal")) focalOverride = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--gpu")) gpu = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--blades")) blades = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--motion-blur")) motionBlur = true;
        else if (!std::strcmp(a, "--post"))
        {
            // Post FX settings file (text, see bv/postfx.h): writes <out>.post.exr too.
            std::ifstream f(argValue(i, argc, argv));
            postText.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        else if (!std::strcmp(a, "--vignette")) vignette = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--denoise"))
        {
            denoise = true;
            const std::string e = argValue(i, argc, argv);
            using DE = RenderSettings::DenoiseEngine;
            settings.denoiseEngine = e == "oidn"     ? DE::Oidn
                                     : e == "scunet" ? DE::AiScunetReal
                                     : e == "scunet-gan" ? DE::AiScunetRealGan
                                     : e == "nafnet"     ? DE::AiNafnet
                                     : e == "nlm"        ? DE::NonLocalMeans
                                                         : DE::Optix;
        }
        else if (!std::strcmp(a, "--combined")) settings.maxCombined = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--transparency")) settings.maxTransparency = std::atoi(argValue(i, argc, argv));
        else if (!std::strcmp(a, "--caustics")) settings.caustics = true;
        else if (!std::strcmp(a, "--no-nested")) settings.nestedGlass = false;
        else if (!std::strcmp(a, "--no-photons")) settings.photonCaustics = false;
        else if (!std::strcmp(a, "--photon-exact")) settings.photonFastIrradiance = false;
        else if (!std::strcmp(a, "--photon-radius")) settings.photonRadius = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--photon-gather")) settings.photonGather = uint32_t(std::atoi(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--seed")) settings.seed = uint32_t(std::atoi(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--nested-gap")) settings.nestedGlassGap = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--texture-sampling"))
        {
            const std::string t = argValue(i, argc, argv);
            settings.textureSampling = t == "trilinear" ? 1u : t == "bilinear" ? 2u : 0u;
        }
        else if (!std::strcmp(a, "--bucket"))
        {
            settings.bucket = true;
            settings.bucketSize = std::atoi(argValue(i, argc, argv));
        }
        else if (!std::strcmp(a, "--bucket-order"))
        {
            const std::string o = argValue(i, argc, argv);
            settings.bucketOrder = o == "horizontal" ? RenderSettings::BucketOrder::Horizontal
                                   : o == "hilbert"  ? RenderSettings::BucketOrder::Hilbert
                                                     : RenderSettings::BucketOrder::Spiral;
        }
        else if (!std::strcmp(a, "--adaptive"))
        {
            settings.adaptive = true;
            settings.adaptiveThreshold = float(std::atof(argValue(i, argc, argv)));
        }
        else if (!std::strcmp(a, "--motion-raw")) settings.motionRaw = true;
        else if (!std::strcmp(a, "--ao-distance")) settings.aoMaxDistance = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--filter-size")) settings.filterSize = float(std::atof(argValue(i, argc, argv)));
        else if (!std::strcmp(a, "--filter"))
        {
            const std::string f = argValue(i, argc, argv);
            settings.filterType = f == "gauss" ? 2u : f == "triangle" ? 1u : 0u;
        }
        else if (!std::strcmp(a, "--aov"))
        {
            const std::string list = argValue(i, argc, argv);
            size_t start = 0;
            while (start <= list.size())
            {
                const size_t comma = std::min(list.find(',', start), list.size());
                const std::string key = list.substr(start, comma - start);
                if (key == "all")
                {
                    for (const AovInfo& known : aovList())
                        settings.aovMask |= 1u << known.id;
                    for (const CryptoInfo& known : cryptoList())
                        settings.cryptoMask |= 1u << known.id;
                }
                else if (const AovInfo* info = findAov(key))
                    settings.aovMask |= 1u << info->id;
                else if (const CryptoInfo* crypto = findCrypto(key))
                    settings.cryptoMask |= 1u << crypto->id;
                else if (!key.empty())
                {
                    std::fprintf(stderr, "Unknown AOV %s. AOVs:", key.c_str());
                    for (const AovInfo& known : aovList())
                        std::fprintf(stderr, " %s", known.key);
                    std::fprintf(stderr, "\n");
                    return 2;
                }
                start = comma + 1;
            }
        }
        else
        {
            std::fprintf(stderr, "Unknown option %s\n", a);
            return 2;
        }
    }

    const PostFxSettings post = parsePostFx(postText);
    if (post.enabled)
    {
        for (const AovInfo& a : aovList())
            if (isLightPass(a.key))
                settings.aovMask |= 1u << a.id;
        for (const std::string& key : postFxNeededPasses(post))
            if (const AovInfo* a = findAov(key))
                settings.aovMask |= 1u << a->id;
    }

    try
    {
        Scene scene;
        const std::string textures = (fs::path(BV_SOURCE_DIR) / "tests" / "textures").string();
        if (!network.empty()) sceneName = "mnode";
        else if (!overrides.empty()) throw std::runtime_error("--mnode-set needs --mnode");
        if (!makeTestScene(sceneName, textures, scene))
        {
            std::fprintf(stderr, "Unknown scene %s. Scenes:", sceneName.c_str());
            for (const std::string& n : testSceneNames())
                std::fprintf(stderr, " %s", n.c_str());
            std::fprintf(stderr, "\n");
            return 2;
        }
        if (!network.empty())
        {
            if (!widthSet) settings.width = heightSet ? settings.height : 512;
            if (!heightSet) settings.height = settings.width;
            if (settings.width > settings.height && settings.height)
                scene.camera.orthographicWidth *= float(settings.width) / float(settings.height);
            scene.materials[0].mnodeFile = network;
            scene.materials[0].mnodeSettings = overrides;
        }
        if (fStop > 0.0f)
            scene.camera.fStop = fStop;
        scene.camera.bladeCount = blades;
        scene.motionBlur = motionBlur || scene.motionBlur; // (a scene may ask for it itself: volume velocity blur)
        scene.camera.vignetting = vignette;
        if (focalOverride > 0.0f)
            scene.camera.focalLengthMm = focalOverride;
        if (sunOverride >= 0.0f)
            for (Light& l : scene.lights)
                if (l.type == LightType::Directional)
                    l.intensity = sunOverride;

        Renderer renderer(exeFolder(), gpu);
        const GpuInfo info = renderer.gpuInfo();
        std::printf("GPU: %s (compute %d.%d, %.1f GB)\n", info.name.c_str(), info.computeMajor, info.computeMinor,
                    info.memoryBytes / (1024.0 * 1024.0 * 1024.0));

        renderer.setScene(scene);
        for (const std::string& w : renderer.warnings())
            std::printf("Warning: %s\n", w.c_str());

        std::printf("Rendering '%s' %ux%u, %u samples (GI %u, reflection %u, refraction %u)...\n", sceneName.c_str(),
                    settings.width, settings.height, settings.samples, settings.maxDiffuse, settings.maxReflection,
                    settings.maxRefraction);
        int lastPercent = -1;
        const RenderResult r = renderer.render(settings, [&](uint32_t done, uint32_t total) {
            const int percent = int(100.0 * done / total);
            if (percent / 10 != lastPercent / 10)
            {
                std::printf("  %3d%%\n", percent);
                lastPercent = percent;
            }
            return true;
        });

        const double paths = double(r.width) * r.height * settings.samples;
        std::printf("Scene build: %.3f s (GPU memory %.0f MB, %.0f MB at the peak of the build)\n", r.sceneBuildSeconds, r.sceneMemoryMb,
                    r.sceneMemoryPeakMb);
        std::printf("Render:      %.3f s  (%.1f million camera paths per second)\n", r.seconds, paths / r.seconds / 1e6);
        std::fflush(stdout);

        const fs::path outPath = fs::absolute(out);
        if (outPath.has_parent_path())
            fs::create_directories(outPath.parent_path());
        const std::string stem = (outPath.parent_path() / outPath.stem()).string();
        std::vector<float> rgba(size_t(r.width) * r.height * 4);
        for (size_t i = 0; i < size_t(r.width) * r.height; ++i)
        {
            rgba[i * 4 + 0] = r.beauty[i * 3 + 0];
            rgba[i * 4 + 1] = r.beauty[i * 3 + 1];
            rgba[i * 4 + 2] = r.beauty[i * 3 + 2];
            rgba[i * 4 + 3] = r.alpha[i];
        }
        writeExrRgba(outPath.string(), r.width, r.height, rgba);
        writeExrRgb(stem + ".albedo.exr", r.width, r.height, r.albedo);
        writeExrRgb(stem + ".normal.exr", r.width, r.height, r.normal);
        std::printf("Wrote %s (+ .albedo.exr, .normal.exr)\n", outPath.string().c_str());
        if (denoise)
        {
            std::vector<float> den;
            uint32_t dw = 0, dh = 0;
            const auto t0 = std::chrono::steady_clock::now();
            renderer.denoisedImage(den, dw, dh);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            writeExrRgba(stem + ".denoised.exr", dw, dh, den);
            std::printf("Denoised with %s in %.2f s -> %s.denoised.exr\n", renderer.denoiserUsed().c_str(), secs,
                        stem.c_str());
        }

        if (post.enabled)
        {
            std::vector<float> out;
            const auto t0 = std::chrono::steady_clock::now();
            renderer.postFx(post, rgba.data(), r.width, r.height, out, settings.motionRaw, settings.motionMax);
            std::printf("Post FX (GPU) in %.4f s -> %s.post.exr\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), stem.c_str());
            writeExrRgba(stem + ".post.exr", r.width, r.height, out);
        }
        if (!r.aovs.empty() || !r.crypto.empty())
        {
            std::vector<ExrLayer> layers{{"", 4, rgba.data()}};
            for (const AovImage& a : r.aovs)
                layers.push_back({a.info->exrLayer, a.info->channels, a.pixels.data()});
            std::vector<std::vector<float>> storage;
            std::vector<std::pair<std::string, std::string>> attributes;
            for (const CryptoImage& c : r.crypto)
            {
                for (const ExrLayer& l : c.exrLayers(storage))
                    layers.push_back(l);
                for (const auto& a : c.attributes())
                    attributes.push_back(a);
            }
            writeExrLayers(stem + ".aovs.exr", r.width, r.height, layers, true, true, attributes);
            if (std::getenv("BV_LIST_AOVS"))
                for (const AovImage& a : r.aovs)
                    std::printf("  AOV %s%s\n", a.info->key, a.info->light ? " (light)" : "");
            std::printf("Wrote %s.aovs.exr (%zu AOVs, %zu Cryptomatte)\n", stem.c_str(), r.aovs.size(),
                        r.crypto.size());

            // The light AOVs should add up to the beauty.
            size_t lightCount = 0;
            std::vector<double> sum(size_t(r.width) * r.height * 3, 0.0);
            for (const AovImage& a : r.aovs)
                if (a.info->light)
                {
                    ++lightCount;
                    for (size_t i = 0; i < sum.size(); ++i)
                        sum[i] += a.pixels[i];
                }
            const size_t lightPasses = size_t(std::count_if(aovList().begin(), aovList().end(), [](const AovInfo& a) { return a.light; }));
            if (lightCount == lightPasses)
            {
                double beautyTotal = 0, aovTotal = 0, worst = 0;
                for (size_t i = 0; i < sum.size(); ++i)
                {
                    beautyTotal += r.beauty[i];
                    aovTotal += sum[i];
                    worst = std::max(worst, std::abs(sum[i] - double(r.beauty[i])));
                }
                std::printf("Light AOVs add up to %.5f of the beauty (largest pixel difference %.6f)\n",
                            aovTotal / std::max(beautyTotal, 1e-12), worst);
            }
        }
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
