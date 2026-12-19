#include "RenderCommand.h"

#include "BrianVisionPlugin.h"
#include "Heartbeat.h"
#include "IprTracker.h"
#include "RenderSession.h"
#include "SceneTranslator.h"
#include "SwatchRender.h"
#include "bv/exr.h"
#include "bv/postfx.h"

#include <maya/M3dView.h>
#include <maya/MAnimControl.h>
#include <maya/MFnRenderLayer.h>
#include <maya/MArgDatabase.h>
#include <maya/MComputation.h>
#include <maya/MDagPath.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MGlobal.h>
#include <maya/MItDag.h>
#include <maya/MPlug.h>
#include <maya/MRenderView.h>
#include <maya/MSelectionList.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <vector>

const char* RenderCommand::name = "bvRender";
const char* RenderViewCommand::name = "bvRenderView";

namespace
{

const char* kCamera = "-cam";
const char* kCameraLong = "-camera";
const char* kWidth = "-w";
const char* kWidthLong = "-width";
const char* kHeight = "-h";
const char* kHeightLong = "-height";
const char* kSamples = "-s";
const char* kSamplesLong = "-samples";
const char* kOutput = "-o";
const char* kOutputLong = "-output";
const char* kVersion = "-ver";
const char* kVersionLong = "-version";

// Batch (mayabatch / Render.exe / the farm): a line straight to the console, for the farm manager to read.
void farmLine(const std::string& line)
{
    if (MGlobal::mayaState() == MGlobal::kInteractive)
        return;
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

// "out of memory" from CUDA, OUT_OF_MEMORY from OptiX.
bool outOfGpuMemory(const std::string& message)
{
    return message.find("out of memory") != std::string::npos || message.find("OUT_OF_MEMORY") != std::string::npos;
}

bool findCamera(const MString& name, MDagPath& path)
{
    if (name.length())
    {
        MSelectionList sel;
        if (!sel.add(name) || !sel.getDagPath(0, path))
            return false;
        if (path.hasFn(MFn::kTransform))
            path.extendToShape();
        return path.hasFn(MFn::kCamera);
    }
    // The active viewport's camera in the GUI, else the first renderable camera.
    if (MGlobal::mayaState() == MGlobal::kInteractive)
    {
        M3dView view = M3dView::active3dView();
        if (view.getCamera(path) && path.hasFn(MFn::kCamera))
            return true;
    }
    for (MItDag it(MItDag::kDepthFirst, MFn::kCamera); !it.isDone(); it.next())
    {
        MDagPath p;
        it.getPath(p);
        MFnDependencyNode fn(p.node());
        if (fn.findPlug("renderable", true).asBool())
        {
            path = p;
            return true;
        }
    }
    return false;
}

// Render size from Maya's Render Settings (defaultResolution).
void defaultResolution(uint32_t& w, uint32_t& h)
{
    MSelectionList sel;
    MObject node;
    if (sel.add("defaultResolution") && sel.getDependNode(0, node))
    {
        MFnDependencyNode fn(node);
        w = uint32_t(fn.findPlug("width", true).asInt());
        h = uint32_t(fn.findPlug("height", true).asInt());
    }
    if (!w || !h)
    {
        w = 1280;
        h = 720;
    }
}

// How often the Render View updates, from the bvRenderGlobals node (made by the Render Settings tab).
float previewSeconds()
{
    MSelectionList sel;
    MObject node;
    if (MGlobal::getSelectionListByName("bvRenderGlobals", sel) && sel.getDependNode(0, node))
    {
        MStatus st;
        const MPlug p = MFnDependencyNode(node).findPlug("previewUpdateSeconds", true, &st);
        if (st)
            return p.asFloat();
    }
    return 0.5f;
}

// Sends the image so far to the Render View (rows flipped: the Render View counts from the bottom).
// Sent as HDR: linear values where 1.0 is white (NOT 0..255, which is only for non-HDR pixels);
// Maya's colour management (e.g. ACES SDR-video view) then turns them into display colours.
void showInRenderView(const std::vector<float>& rgb, uint32_t w, uint32_t h)
{
    std::vector<RV_PIXEL> px(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y)
    {
        const float* src = &rgb[size_t(h - 1 - y) * w * 3];
        RV_PIXEL* dst = &px[size_t(y) * w];
        for (uint32_t x = 0; x < w; ++x)
            dst[x] = {src[x * 3], src[x * 3 + 1], src[x * 3 + 2], 1.0f};
    }
    MRenderView::updatePixels(0, w - 1, 0, h - 1, px.data(), true);
    MRenderView::refresh(0, w - 1, 0, h - 1);
}

} // namespace

MSyntax RenderCommand::newSyntax()
{
    MSyntax s;
    s.addFlag(kCamera, kCameraLong, MSyntax::kString);
    s.addFlag(kWidth, kWidthLong, MSyntax::kUnsigned);
    s.addFlag(kHeight, kHeightLong, MSyntax::kUnsigned);
    s.addFlag(kSamples, kSamplesLong, MSyntax::kUnsigned);
    s.addFlag(kOutput, kOutputLong, MSyntax::kString);
    s.addFlag(kVersion, kVersionLong);
    return s;
}

MStatus RenderCommand::doIt(const MArgList& args)
{
    MStatus status;
    MArgDatabase db(syntax(), args, &status);
    if (!status)
        return status;

    if (db.isFlagSet(kVersion))
    {
        // "BrianVision 0.1 build 2026-11-30 20:56" (bvRenderFrames prints it at the start of farm renders).
        setResult(MString(brianVisionVersion().c_str()));
        return MS::kSuccess;
    }
    MString cameraName, output;
    unsigned w = 0, h = 0, samples = 0;
    if (db.isFlagSet(kCamera))
        db.getFlagArgument(kCamera, 0, cameraName);
    if (db.isFlagSet(kWidth))
        db.getFlagArgument(kWidth, 0, w);
    if (db.isFlagSet(kHeight))
        db.getFlagArgument(kHeight, 0, h);
    if (db.isFlagSet(kSamples))
        db.getFlagArgument(kSamples, 0, samples);
    if (db.isFlagSet(kOutput))
        db.getFlagArgument(kOutput, 0, output);

    MDagPath camera;
    if (!findCamera(cameraName, camera))
    {
        displayError("bvRender: no camera to render through" + (cameraName.length() ? (" ('" + cameraName + "')") : MString("")));
        return MS::kFailure;
    }
    uint32_t width = w, height = h;
    if (!width || !height)
        defaultResolution(width, height);

    const double frame = MAnimControl::currentTime().as(MTime::uiUnit());
    try
    {
        renderSession().stop(); // the Render View window's render uses the same GPU renderer
        bv::Renderer& renderer = brianVisionRenderer(); // (made first: compiling GPU programs has its own progress lines)
        const auto t0 = std::chrono::steady_clock::now();
        auto building = std::make_unique<Heartbeat>("", "BrianVision: building the scene", 0.0, 30.0);
        TranslatedScene translated;
        if (!translateMayaScene(camera, width, height, translated))
        {
            displayError("bvRender: nothing to render (no visible meshes).");
            return MS::kFailure;
        }
        const auto tRead = std::chrono::steady_clock::now();
        applyRenderMode(translated, translated.output.bucketFinal); // Final Rendering mode
        if (samples)
            translated.settings.samples = samples;
        // Files get the AOVs when they're on, or on for batch renders only.
        const TranslatedScene::Output& opts = translated.output;
        translated.settings.aovMask = ((output.length() && opts.aovMode >= 1) ? opts.aovMask : 0u) |
                                      (output.length() && opts.postFxInFile ? opts.postMask : 0u);
        translated.settings.cryptoMask = (output.length() && opts.aovMode >= 1) ? opts.cryptoMask : 0u;
        for (const std::string& warning : translated.warnings)
            displayWarning(MString("BrianVision: ") + warning.c_str());

        renderer.setScene(translated.scene);
        for (const std::string& warning : renderer.warnings())
            displayWarning(MString("BrianVision: ") + warning.c_str());
        building.reset();
        const auto t1 = std::chrono::steady_clock::now();

        const bool toRenderView = output.length() == 0 && MRenderView::doesRenderEditorExist();
        if (toRenderView)
        {
            MRenderView::setCurrentCamera(camera);
            MRenderView::startRender(width, height, false, true);
        }

        MComputation computation;
        computation.beginComputation(false, true, false);
        const float every = previewSeconds();
        auto lastShown = std::chrono::steady_clock::now();
        std::vector<float> preview;
        bool stopped = false;
        // Batch (mayabatch / Render.exe / farm): progress lines on the console ("NN% done").
        const bool batch = MGlobal::mayaState() != MGlobal::kInteractive;
        int lastPercent = -1;
        bv::RenderResult result = renderer.render(translated.settings, [&](uint32_t done, uint32_t total) {
            if (computation.isInterruptRequested())
            {
                stopped = true;
                return false;
            }
            if (batch && total)
            {
                const int percent = int(100.0 * done / total);
                if (percent / 5 != lastPercent / 5)
                {
                    std::printf("BrianVision: %d%% done\n", percent);
                    std::fflush(stdout);
                    lastPercent = percent;
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (toRenderView && std::chrono::duration<double>(now - lastShown).count() >= every)
            {
                renderer.currentBeauty(preview);
                showInRenderView(preview, width, height);
                lastShown = now;
            }
            return true;
        });
        computation.endComputation();

        if (toRenderView)
        {
            showInRenderView(result.beauty, width, height);
            MRenderView::endRender();
        }
        if (output.length())
        {
            namespace fs = std::filesystem;
            const fs::path out(output.asChar());
            if (out.has_parent_path())
                fs::create_directories(out.parent_path());
            std::vector<float> rgba(size_t(result.width) * result.height * 4);
            for (size_t i = 0; i < size_t(result.width) * result.height; ++i)
            {
                rgba[i * 4 + 0] = result.beauty[i * 3 + 0];
                rgba[i * 4 + 1] = result.beauty[i * 3 + 1];
                rgba[i * 4 + 2] = result.beauty[i * 3 + 2];
                rgba[i * 4 + 3] = result.alpha[i];
            }
            std::vector<float> noisy;
            if (opts.denoise)
            {
                // Denoised beauty (OptiX, guided by albedo and normals); the noisy one is kept as
                // the "noisy" layer of the same file.
                std::vector<float> denoised;
                uint32_t dw = 0, dh = 0;
                renderer.denoisedImage(denoised, dw, dh);
                if (dw == result.width && dh == result.height && !denoised.empty())
                {
                    noisy.swap(rgba);
                    rgba.swap(denoised);
                }
            }
            // Post FX into the saved beauty (when on and asked); the image without it is kept as "nopost".
            std::vector<float> noPost;
            const bv::PostFxSettings post = bv::parsePostFx(opts.postFx);
            std::vector<float> withPost;
            if (post.enabled && opts.postFxInFile &&
                renderer.postFx(post, rgba.data(), result.width, result.height, withPost, translated.settings.motionRaw,
                                translated.settings.motionMax))
            {
                noPost.swap(rgba);
                rgba.swap(withPost);
            }
            // Depth AOV as Redshift's Depth Mode: normalized between Min and Max (or that inverted); the
            // background white (far) unless inverted or set to black. Mode Z: centimetres, as rendered.
            for (bv::AovImage& a : result.aovs)
                if (std::string(a.info->key) == "depth" && opts.depthMode != 0)
                {
                    const float span = std::max(opts.depthMax - opts.depthMin, 1e-6f);
                    const float bg = (opts.depthMode == 2 || opts.depthEnvBlack) ? 0.0f : 1.0f;
                    const size_t pixels = result.alpha.size();
                    const size_t per = pixels ? a.pixels.size() / pixels : 0;
                    for (size_t i = 0; i < a.pixels.size(); ++i)
                    {
                        float& v = a.pixels[i];
                        // A pixel partly on an object: the object's own depth (the stored value is averaged with
                        // the background's 0), then that share of its value and the rest background.
                        float share = v > 0.0f ? 1.0f : 0.0f;
                        if (per && per * pixels == a.pixels.size() && v > 0.0f)
                            share = std::clamp(result.alpha[i / per], 0.0f, 1.0f);
                        const float d = share > 0.01f ? v / share : v;
                        float t = v > 0.0f ? std::clamp((d - opts.depthMin) / span, 0.0f, 1.0f) : 1.0f;
                        if (opts.depthMode == 2)
                            t = 1.0f - t;
                        v = share * t + (1.0f - share) * bg;
                    }
                }
            // Clamp Colour AOVs: light passes only (they then no longer add up to the beauty exactly).
            if (opts.aovClamp > 0.0f)
                for (bv::AovImage& a : result.aovs)
                    if (a.info->light || std::string(a.info->key) == "sss_scatter")
                        for (float& v : a.pixels)
                            v = std::min(v, opts.aovClamp);
            // Header: what made the file (the farm manager reads it: which build, which PC's GPU, how long).
            std::vector<std::pair<std::string, std::string>> info;
            // (BV_NO_EXR_INFO=1 leaves it out: the tests compare files byte for byte, and render times differ.)
            if (!std::getenv("BV_NO_EXR_INFO"))
            {
                char buf[64];
                info.push_back({"software", brianVisionVersion()});
                std::snprintf(buf, sizeof(buf), "%g", frame);
                info.push_back({"bv/frame", buf});
                MStatus ls;
                MObject layerObj = MFnRenderLayer::currentLayer(&ls);
                if (ls && !layerObj.isNull())
                    info.push_back({"bv/renderLayer", MFnDependencyNode(layerObj).name().asChar()});
                info.push_back({"bv/camera", camera.partialPathName().asChar()});
                info.push_back({"bv/samples", std::to_string(translated.settings.samples)});
                std::snprintf(buf, sizeof(buf), "%.1f", result.averageSamples);
                info.push_back({"bv/averageSamples", buf});
                std::snprintf(buf, sizeof(buf), "%.2f", result.seconds);
                info.push_back({"bv/renderSeconds", buf});
                std::snprintf(buf, sizeof(buf), "%.2f", std::chrono::duration<double>(t1 - t0).count());
                info.push_back({"bv/sceneSeconds", buf});
                info.push_back({"bv/gpu", renderer.gpuInfo().name});
                std::snprintf(buf, sizeof(buf), "%.0f", result.gpuPeakMb);
                info.push_back({"bv/gpuMemoryPeakMB", buf});
                if (const char* host = std::getenv("COMPUTERNAME"))
                    info.push_back({"bv/hostname", host});
            }
            std::vector<bv::ExrLayer> layers{{"", 4, rgba.data()}};
            if (!noisy.empty())
                layers.push_back({"noisy", 4, noisy.data()});
            if (!noPost.empty())
                layers.push_back({"nopost", 4, noPost.data()});
            std::vector<std::vector<float>> storage;
            std::vector<std::pair<std::string, std::string>> attributes = info;
            if (opts.multilayer)
            {
                for (const bv::AovImage& a : result.aovs)
                    if (opts.aovMask & (1u << a.info->id)) // (Post FX's own passes only when ticked)
                        layers.push_back({a.layer(), a.info->channels, a.pixels.data()});
                for (const bv::CryptoImage& c : result.crypto)
                {
                    for (const bv::ExrLayer& l : c.exrLayers(storage))
                        layers.push_back(l);
                    for (const auto& a : c.attributes())
                        attributes.push_back(a);
                }
            }
            bv::writeExrLayers(out.string(), result.width, result.height, layers, opts.halfFloat, opts.zip,
                               attributes);
            if (!opts.multilayer)
                for (const bv::AovImage& a : result.aovs)
                {
                    if (!(opts.aovMask & (1u << a.info->id)))
                        continue;
                    // One file per AOV in a folder named after it (<folder>/<AOV>/<same file name>),
                    // so frame sequences stay sequences. Depth is channel Z, the others R G B.
                    const fs::path folder = out.parent_path() / a.layer();
                    fs::create_directories(folder);
                    const bv::ExrLayer layer{a.info->channels == 1 ? "Z" : "", a.info->channels, a.pixels.data()};
                    const std::string file = (folder / out.filename()).generic_string();
                    bv::writeExrLayers(file, result.width, result.height, {layer}, opts.halfFloat, opts.zip, info);
                    farmLine(std::string("Saved pass '") + a.layer() + "' '" + file + "'");
                }
            if (!opts.multilayer)
                for (const bv::CryptoImage& c : result.crypto)
                {
                    // Each Cryptomatte type in its own file and folder, e.g. CryptoObject/<name>.exr.
                    const fs::path folder = out.parent_path() / c.info->layer;
                    fs::create_directories(folder);
                    std::vector<std::vector<float>> cryptoStorage;
                    std::vector<std::pair<std::string, std::string>> cryptoAttributes = info;
                    for (const auto& a : c.attributes())
                        cryptoAttributes.push_back(a);
                    const std::string file = (folder / out.filename()).generic_string();
                    bv::writeExrLayers(file, result.width, result.height, c.exrLayers(cryptoStorage), opts.halfFloat,
                                       opts.zip, cryptoAttributes);
                    farmLine(std::string("Saved pass '") + c.info->layer + "' '" + file + "'");
                }
            if (opts.writeGuides)
            {
                // Denoiser guides for compositing-side denoisers (float, uncompressed; ~33 MB each at 1080p, so only
                // when asked for, and in their own folder).
                const fs::path folder = out.parent_path() / "_guides";
                fs::create_directories(folder);
                const std::string base = (folder / out.stem()).generic_string();
                bv::writeExrRgb(base + ".albedo.exr", result.width, result.height, result.albedo);
                farmLine("Saved pass 'albedo' '" + base + ".albedo.exr'");
                bv::writeExrRgb(base + ".normal.exr", result.width, result.height, result.normal);
                farmLine("Saved pass 'normal' '" + base + ".normal.exr'");
            }
        }

        const double prep = std::chrono::duration<double>(t1 - t0).count();
        MString msg = MString("BrianVision: ") + translated.meshCount + " meshes, " + translated.triangleCount +
                      " triangles, " + unsigned(translated.scene.lights.size()) + " lights. Scene " + prep +
                      " s (read from Maya " + std::chrono::duration<double>(tRead - t0).count() + " s, to the GPU " +
                      std::chrono::duration<double>(t1 - tRead).count() + " s), render " + result.seconds + " s (" + width + "x" + height + ", " +
                      translated.settings.samples + " samples, average used " + result.averageSamples + ")" + (stopped ? ", stopped early" : "") + ". GPU memory for the scene " +
                      unsigned(result.sceneMemoryMb + 0.5) + " MB (peak " + unsigned(result.sceneMemoryPeakMb + 0.5) + " MB).";
        if (output.length())
            msg += " Wrote " + output;
        displayInfo(msg);
        {
            // One fixed-format line per frame for the farm manager (it learns each layer's GPU memory needs).
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "BrianVision: stats frame=%g seconds=%.1f gpu_mb_peak=%.0f triangles=%llu lights=%u "
                          "scene_seconds=%.1f render_seconds=%.1f average_samples=%.0f",
                          frame, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                          result.gpuPeakMb, (unsigned long long)translated.triangleCount,
                          unsigned(translated.scene.lights.size()), prep, result.seconds, result.averageSamples);
            farmLine(buf);
        }
        setResult(output.length() ? output : MString("done"));
    }
    catch (const std::exception& e)
    {
        if (outOfGpuMemory(e.what()))
        {
            // Its own line (no "CUDA error" in it): the farm hands the frame to a PC with a bigger card instead of
            // failing the scene. "needs" = what BrianVision held when it ran out (the real need is more).
            double needs = 0, has = 0;
            try
            {
                bv::Renderer& renderer = brianVisionRenderer();
                needs = renderer.gpuMemoryPeakMb();
                has = double(renderer.gpuInfo().memoryBytes) / (1024.0 * 1024.0);
            }
            catch (...)
            {
            }
            char buf[160];
            std::snprintf(buf, sizeof(buf), "BrianVision: GPU out of memory (needs ~%.0f MB, has %.0f MB)", needs, has);
            displayError(buf);
            return MS::kFailure;
        }
        displayError(MString("BrianVision: ") + e.what());
        return MS::kFailure;
    }
    return MS::kSuccess;
}

// --- bvRenderView ---------------------------------------------------------------------------

namespace
{

const char* kStart = "-st";
const char* kStartLong = "-start";
const char* kStop = "-sp";
const char* kStopLong = "-stop";
const char* kStatus = "-sts";
const char* kStatusLong = "-status";
const char* kFrame = "-fr";
const char* kFrameLong = "-frame";
const char* kChannel = "-ch";
const char* kChannelLong = "-channel";
const char* kExposure = "-ex";
const char* kExposureLong = "-exposure";
const char* kSrgb = "-sr";
const char* kSrgbLong = "-srgb";
const char* kSince = "-sn";
const char* kSinceLong = "-since";
const char* kPixel = "-px";
const char* kPixelLong = "-pixel";
const char* kSave = "-sv";
const char* kSaveLong = "-save";
const char* kSwatch = "-sw";
const char* kSwatchLong = "-swatch";
const char* kIpr = "-ipr";
const char* kIprLong = "-interactive";
const char* kLockGeometry = "-lg";
const char* kLockGeometryLong = "-lockGeometry";
const char* kUpdate = "-up";
const char* kUpdateLong = "-update";
const char* kDenoise = "-dn";
const char* kDenoiseLong = "-denoise";
const char* kRegion = "-rg";
const char* kRegionLong = "-region";
const char* kAov = "-aov";
const char* kAovLong = "-showAov";
const char* kAovPixel = "-ap";
const char* kAovPixelLong = "-aovPixel";
const char* kPostFx = "-pfx";
const char* kPostFxLong = "-postFx";
const char* kDenoiseEngine = "-den";
const char* kDenoiseEngineLong = "-denoiseEngine";
const char* kLoadImage = "-li";
const char* kLoadImageLong = "-loadImage";
const char* kMarkObjects = "-mo";
const char* kMarkObjectsLong = "-markObjects";
const char* kAloneObjects = "-ao";
const char* kAloneObjectsLong = "-aloneObjects";
const char* kObjectAt = "-oa";
const char* kObjectAtLong = "-objectAt";
const char* kMatteNames = "-mn";
const char* kMatteNamesLong = "-matteNames";

// What the last full render used, so IPR updates and restarts read the scene the same way.
struct LastRender
{
    MDagPath camera;
    uint32_t width = 0, height = 0; // 0 = Render Settings resolution
    uint32_t samples = 0;           // 0 = Render Settings samples
    std::vector<MObjectHandle> materialNodes;
    std::vector<MDagPath> instancePaths; // the object each instance came from (IPR: moving objects)
    std::vector<std::pair<MObjectHandle, uint64_t>> meshHashes; // each mesh and its shape hash when read
    bool motionBlur = false;
    bool cameraFacingParticles = false;
    bool particleMaterialOverrides = false;
    bool clipGeometry = false;
    bool valid = false;
    bool iprWanted = false; // the render being started is for IPR
} g_last;

// Why the last -start / -ipr / -update failed ("" = it didn't). The window reads it from -status:
// a failed command only gives Python a bare "kFailure", and the window's status line is
// otherwise rewritten ten times a second.
std::string g_commandError;
static uint32_t g_emptyAovs = 0; // AOVs nothing in the last-read scene can make (status "aovsEmpty")

void commandFailed(const MString& message)
{
    MGlobal::displayError(message);
    g_commandError = message.asChar();
}

void showWarnings(const std::vector<std::string>& warnings)
{
    for (const std::string& warning : warnings)
        MGlobal::displayWarning(MString("BrianVision: ") + warning.c_str());
}

void renderSize(uint32_t& width, uint32_t& height)
{
    width = g_last.width;
    height = g_last.height;
    if (!width || !height)
        defaultResolution(width, height);
}

// Reads the whole scene and starts rendering it. False (with an error shown) if there's nothing to render.
bool startFull(RenderSession& session)
{
    uint32_t width, height;
    renderSize(width, height);
    session.stop(); // before reading the scene: the renderer is busy until then
    TranslatedScene translated;
    if (!translateMayaScene(g_last.camera, width, height, translated, true, true))
    {
        commandFailed("BrianVision: nothing to render (no visible meshes in the current render layer).");
        return false;
    }
    // Render View: the Render button makes the real render (Final Rendering mode, bucket by
    // default, the same as batch / farm); IPR is always a progressive preview.
    applyRenderMode(translated, translated.output.bucketFinal && !g_last.iprWanted && !ipr::active());
    if (g_last.samples)
        translated.settings.samples = g_last.samples;
    showWarnings(translated.warnings);
    session.setViewTransform(translated.output.viewTransform, translated.output.viewLut);
    session.setPostFx(translated.output.postFx);
    g_emptyAovs = translated.output.emptyAovs;
    g_last.motionBlur = translated.scene.motionBlur;
    g_last.cameraFacingParticles = translated.cameraFacingParticles;
    g_last.particleMaterialOverrides = translated.particleMaterialOverrides;
    g_last.clipGeometry = translated.clipGeometry;
    session.start(translated, RenderSession::Upload::Full); // (takes translated.scene; the GPU upload runs on the render thread)
    g_last.materialNodes = translated.materialNodes;
    g_last.instancePaths = translated.instancePaths;
    g_last.meshHashes = translated.meshHashes;
    g_commandError.clear();
    return true;
}

// IPR: applies what changed since the last update with the smallest upload. Returns what was
// done ("" = nothing changed).
std::string iprUpdate(RenderSession& session)
{
    // While the render thread is still uploading the last full update, leave the changes collected:
    // handling them now would wait for that upload (Maya frozen) and then read the scene again anyway.
    // A drag-and-drop of a shading group arrives as several changes in a row; they are now handled together.
    if (session.preparing())
        return "";
    unsigned changes = ipr::takeChanges();
    std::vector<MObjectHandle> dirtyMeshes;
    bool otherGeometry = false;
    ipr::takeDirtyMeshes(dirtyMeshes, otherGeometry);
    if (!changes || !g_last.valid)
        return "";
    if ((changes & ipr::Geometry) && !otherGeometry && !dirtyMeshes.empty())
    {
        // Only meshes were marked as changed. Maya does that to a mesh with construction history
        // whenever it is moved; if their points are what was read, the objects only moved.
        bool reshaped = false;
        for (const MObjectHandle& mesh : dirtyMeshes)
        {
            uint64_t was = 0;
            for (const auto& [handle, hash] : g_last.meshHashes)
                if (handle == mesh)
                    was = hash;
            if (!mesh.isValid() || !was || meshShapeHash(mesh.object()) != was)
            {
                reshaped = true;
                break;
            }
        }
        if (!reshaped)
        {
            changes = (changes & ~unsigned(ipr::Geometry)) | ipr::Moved;
            ipr::takeGeometryCause();
        }
    }
    if (!g_last.camera.isValid())
    {
        ipr::stop();
        MGlobal::displayWarning("BrianVision IPR stopped: its camera is gone.");
        return "stopped";
    }

    if (g_last.cameraFacingParticles && (changes & (ipr::Camera | ipr::Moved | ipr::Settings)))
        changes |= ipr::Geometry;
    if (g_last.particleMaterialOverrides && (changes & (ipr::Shading | ipr::Moved)))
        changes |= ipr::Geometry;
    if (g_last.clipGeometry && (changes & (ipr::Shading | ipr::Moved)))
        changes |= ipr::Geometry;

    std::string done;
    if (changes & ipr::Geometry)
    {
        const std::string cause = ipr::takeGeometryCause();
        if (!cause.empty())
            MGlobal::displayInfo(MString("BrianVision IPR: full update (") + cause.c_str() + " changed)");
        if (!startFull(session))
            return "";
        done = "full";
    }
    else
    {
        uint32_t width, height;
        renderSize(width, height);
        TranslatedScene quick; // lights, camera and settings; no meshes
        translateMayaScene(g_last.camera, width, height, quick, false, true);
        if (g_last.samples)
            quick.settings.samples = g_last.samples;
        RenderSession::Upload upload = RenderSession::Upload::None;
        done = "settings";
        if (changes & ipr::Camera)
        {
            upload = RenderSession::Upload::Camera;
            done = "camera";
        }
        // Objects moved: their new places only (the meshes on the GPU are kept). With motion blur
        // on, or when an object is gone, everything is read again.
        const bool moved = (changes & ipr::Moved) != 0;
        if (moved && (g_last.motionBlur || !instanceTransforms(g_last.instancePaths, quick.transforms)))
        {
            if (!startFull(session))
                return "";
            if (changes & ipr::Rewatch)
                ipr::rewatch();
            return "full";
        }
        if ((changes & ipr::Shading) || moved)
        {
            // Re-read each material the geometry uses, in the same order.
            bool ok = true;
            for (const MObjectHandle& h : g_last.materialNodes)
            {
                if (h.object().isNull() && !h.isValid())
                {
                    quick.scene.materials.push_back(bv::Material{});
                    continue;
                }
                if (!h.isAlive() || !h.isValid())
                {
                    ok = false;
                    break;
                }
                quick.scene.materials.push_back(translateMaterial(h.object(), quick)); // its nodes go into quick
            }
            upload = moved ? RenderSession::Upload::Moved : RenderSession::Upload::Shading;
            done = moved ? "moved" : "shading";
            if (quick.needsFullRead)
                ok = false;
            if (!ok)
            {
                if (!startFull(session))
                    return "";
                done = "full";
            }
        }
        if (done != "full")
        {
            try
            {
                session.start(quick, upload);
            }
            catch (const std::exception& e)
            {
                // e.g. the number of materials changed: fall back to everything.
                MGlobal::displayInfo(MString("BrianVision IPR: full update (") + e.what() + ")");
                if (!startFull(session))
                    return "";
                done = "full";
            }
        }
    }
    if (done == "full" || (changes & ipr::Rewatch))
        ipr::rewatch();
    return done;
}

// The window's copy of the image. Lives here so its address stays valid until the next -frame.
std::vector<uint8_t> g_displayPixels;
std::vector<uint8_t> g_loadedPixels; // -loadImage's result (the window copies it right away)

std::string jsonString(const std::string& s)
{
    std::string out = "\"";
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            out += '\\';
        if (c == '\n' || c == '\r')
        {
            out += ' ';
            continue;
        }
        out += c;
    }
    return out + "\"";
}

} // namespace

MSyntax RenderViewCommand::newSyntax()
{
    MSyntax s;
    s.addFlag(kStart, kStartLong);
    s.addFlag(kStop, kStopLong);
    s.addFlag(kStatus, kStatusLong);
    s.addFlag(kFrame, kFrameLong);
    s.addFlag(kChannel, kChannelLong, MSyntax::kString);
    s.addFlag(kExposure, kExposureLong, MSyntax::kDouble);
    s.addFlag(kSrgb, kSrgbLong, MSyntax::kBoolean);
    s.addFlag(kSince, kSinceLong, MSyntax::kLong);
    s.addFlag(kPixel, kPixelLong, MSyntax::kUnsigned, MSyntax::kUnsigned);
    s.addFlag(kSave, kSaveLong, MSyntax::kString);
    s.addFlag(kSwatch, kSwatchLong, MSyntax::kString);
    s.addFlag(kIpr, kIprLong, MSyntax::kBoolean);
    s.addFlag(kLockGeometry, kLockGeometryLong, MSyntax::kBoolean);
    s.addFlag(kUpdate, kUpdateLong);
    s.addFlag(kDenoise, kDenoiseLong, MSyntax::kBoolean);
    s.addFlag(kPostFx, kPostFxLong, MSyntax::kString);
    s.addFlag(kAovPixel, kAovPixelLong, MSyntax::kString, MSyntax::kUnsigned, MSyntax::kUnsigned);
    s.addFlag(kDenoiseEngine, kDenoiseEngineLong, MSyntax::kLong);
    s.addFlag(kRegion, kRegionLong, MSyntax::kUnsigned, MSyntax::kUnsigned, MSyntax::kUnsigned, MSyntax::kUnsigned);
    s.addFlag(kAov, kAovLong, MSyntax::kString);
    s.addFlag(kMatteNames, kMatteNamesLong, MSyntax::kUnsigned, MSyntax::kUnsigned);
    s.addFlag(kObjectAt, kObjectAtLong, MSyntax::kUnsigned, MSyntax::kUnsigned);
    s.addFlag(kMarkObjects, kMarkObjectsLong, MSyntax::kString);
    s.addFlag(kAloneObjects, kAloneObjectsLong, MSyntax::kString);
    s.addFlag(kLoadImage, kLoadImageLong, MSyntax::kString);
    s.addFlag(kCamera, kCameraLong, MSyntax::kString);
    s.addFlag(kWidth, kWidthLong, MSyntax::kUnsigned);
    s.addFlag(kHeight, kHeightLong, MSyntax::kUnsigned);
    s.addFlag(kSamples, kSamplesLong, MSyntax::kUnsigned);
    return s;
}

MStatus RenderViewCommand::doIt(const MArgList& args)
{
    MStatus status;
    MArgDatabase db(syntax(), args, &status);
    if (!status)
        return status;
    RenderSession& session = renderSession();

    try
    {
        if (db.isFlagSet(kStop))
        {
            ipr::stop();
            session.stop();
            return MS::kSuccess;
        }

        if (db.isFlagSet(kLockGeometry))
        {
            bool locked = false;
            db.getFlagArgument(kLockGeometry, 0, locked);
            ipr::setLockGeometry(locked);
            if (!locked && ipr::active())
                ipr::rewatch();
        }

        if (db.isFlagSet(kAovPixel))
        {
            // One pixel of a pass (e.g. -aovPixel depth x y: the depth under the cursor, to focus on).
            MString key;
            unsigned x = 0, y = 0;
            db.getFlagArgument(kAovPixel, 0, key);
            db.getFlagArgument(kAovPixel, 1, x);
            db.getFlagArgument(kAovPixel, 2, y);
            const bv::AovInfo* a = bv::findAov(key.asChar());
            float v[4];
            clearResult();
            if (a && !session.busy() && brianVisionRenderer().aovPixel(a->id, x, y, v))
                for (int k = 0; k < 4; ++k)
                    appendToResult(double(v[k]));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kPostFx))
        {
            // Post FX settings, live (the Render View's panel; also saved on bvRenderGlobals.postFx).
            MString text;
            db.getFlagArgument(kPostFx, 0, text);
            session.setPostFx(text.asChar());
            return MS::kSuccess;
        }

        if (db.isFlagSet(kDenoiseEngine))
        {
            int engine = 4;
            db.getFlagArgument(kDenoiseEngine, 0, engine);
            // The denoisers' own settings, as they are on the Render Settings node now.
            int quality = 2, radius = 5;
            double luma = 15.0, chroma = 25.0;
            MSelectionList sel;
            MObject node;
            if (MGlobal::getSelectionListByName("bvRenderGlobals", sel) && sel.getDependNode(0, node))
            {
                MFnDependencyNode fn(node);
                MStatus st;
                MPlug p = fn.findPlug("denoiseOIDNQuality", true, &st);
                if (st) quality = p.asInt();
                p = fn.findPlug("denoiseNlmLuma", true, &st);
                if (st) luma = p.asDouble();
                p = fn.findPlug("denoiseNlmChroma", true, &st);
                if (st) chroma = p.asDouble();
                p = fn.findPlug("denoiseNlmRadius", true, &st);
                if (st) radius = p.asInt();
            }
            session.setDenoiseEngine(engine, quality, float(luma), float(chroma), radius);
            return MS::kSuccess;
        }

        if (db.isFlagSet(kDenoise))
        {
            bool on = false;
            db.getFlagArgument(kDenoise, 0, on);
            session.setDenoise(on);
            return MS::kSuccess;
        }

        if (db.isFlagSet(kAov))
        {
            MString key;
            db.getFlagArgument(kAov, 0, key);
            session.setReliefView(key == "bump_relief"); // (temporary look-at: shown from Normals (No Bump))
            if (key == "bump_relief")
                key = "normals_smooth";
            const bv::AovInfo* info = bv::findAov(key.asChar());
            const bv::CryptoInfo* crypto = bv::findCrypto(key.asChar());
            if (!info && !crypto && key.length() && key != "beauty")
            {
                displayError("bvRenderView: no AOV called " + key);
                return MS::kFailure;
            }
            session.setAov(info     ? info->id
                           : crypto ? RenderSession::kCryptoBase + crypto->id
                                    : RenderSession::kBeauty);
            return MS::kSuccess;
        }

        if (db.isFlagSet(kMarkObjects) || db.isFlagSet(kAloneObjects))
        {
            // Objects (names separated by spaces; "" = none) tinted in the view, or shown alone.
            const bool alone = db.isFlagSet(kAloneObjects);
            MString text;
            db.getFlagArgument(alone ? kAloneObjects : kMarkObjects, 0, text);
            MStringArray parts;
            text.split(' ', parts);
            std::vector<std::string> names;
            for (unsigned i = 0; i < parts.length(); ++i)
                if (parts[i].length())
                    names.push_back(parts[i].asChar());
            session.setMarked(names, alone);
            return MS::kSuccess;
        }

        if (db.isFlagSet(kObjectAt))
        {
            // The object under a pixel of the last render (Post FX groups pick with it).
            unsigned x = 0, y = 0;
            db.getFlagArgument(kObjectAt, 0, x);
            db.getFlagArgument(kObjectAt, 1, y);
            setResult(MString(session.busy() ? "" : brianVisionRenderer().objectAt(x, y).c_str()));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kMatteNames))
        {
            // Names under a pixel for the Cryptomatte type shown: "name", coverage, "name", coverage...
            unsigned x = 0, y = 0;
            db.getFlagArgument(kMatteNames, 0, x);
            db.getFlagArgument(kMatteNames, 1, y);
            clearResult();
            const uint32_t shown = session.aov();
            if (shown != RenderSession::kBeauty && shown >= RenderSession::kCryptoBase && !session.status().running)
                for (const auto& [matte, coverage] :
                     brianVisionRenderer().cryptoNamesAt(shown - RenderSession::kCryptoBase, x, y))
                    appendToResult(MString(matte.c_str()) + " " + MString() + int(coverage * 100.0f + 0.5f) + "%");
            return MS::kSuccess;
        }

        if (db.isFlagSet(kRegion))
        {
            unsigned r[4] = {0, 0, 0, 0};
            for (unsigned i = 0; i < 4; ++i)
                db.getFlagArgument(kRegion, i, r[i]);
            session.setRegion(r[0], r[1], r[2], r[3]);
            session.restart();
            return MS::kSuccess;
        }

        if (db.isFlagSet(kUpdate))
        {
            setResult(MString(ipr::active() ? iprUpdate(session).c_str() : ""));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kIpr))
        {
            bool on = false;
            db.getFlagArgument(kIpr, 0, on);
            if (!on)
            {
                ipr::stop();
                return MS::kSuccess;
            }
            // Fall through to -start below when a camera etc. is given or nothing rendered yet;
            // otherwise watch the camera of the last render.
            const bool newSettings = db.isFlagSet(kCamera) || db.isFlagSet(kWidth) || db.isFlagSet(kHeight) ||
                                     db.isFlagSet(kSamples);
            if (!db.isFlagSet(kStart) && !newSettings && g_last.valid && g_last.camera.isValid())
            {
                g_last.iprWanted = true;
                ipr::start(g_last.camera);
                startFull(session); // the scene may have changed since
                return MS::kSuccess;
            }
        }

        if (db.isFlagSet(kStart) || db.isFlagSet(kIpr))
        {
            MString cameraName;
            unsigned w = 0, h = 0, samples = 0;
            if (db.isFlagSet(kCamera))
                db.getFlagArgument(kCamera, 0, cameraName);
            if (db.isFlagSet(kWidth))
                db.getFlagArgument(kWidth, 0, w);
            if (db.isFlagSet(kHeight))
                db.getFlagArgument(kHeight, 0, h);
            if (db.isFlagSet(kSamples))
                db.getFlagArgument(kSamples, 0, samples);

            MDagPath camera;
            if (!findCamera(cameraName, camera))
            {
                commandFailed("bvRenderView: no camera to render through" +
                              (cameraName.length() ? (" ('" + cameraName + "')") : MString("")));
                return MS::kFailure;
            }
            g_last.camera = camera;
            g_last.width = w;
            g_last.height = h;
            g_last.samples = samples;
            g_last.valid = true;
            g_last.iprWanted = db.isFlagSet(kIpr) || ipr::active();
            if (!startFull(session))
                return MS::kFailure;
            if (db.isFlagSet(kIpr))
                ipr::start(camera);
            else if (ipr::active())
                ipr::start(camera); // IPR stays on, now watching this camera
            MFnDependencyNode camFn(camera.transform());
            setResult(camFn.name());
            return MS::kSuccess;
        }

        if (db.isFlagSet(kStatus))
        {
            const RenderSession::Status st = session.status();
            showWarnings(session.takeWarnings()); // (from a scene upload that ran on the render thread)
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "{\"preparing\": %s, \"denoising\": %s, \"running\": %s, \"samples\": %u, \"total\": %u, \"seconds\": %.3f, "
                          "\"version\": %llu, \"width\": %u, \"height\": %u, \"ipr\": %s, "
                          "\"lockGeometry\": %s, \"denoise\": %s, \"denoised\": %s, "
                          "\"region\": [%u, %u, %u, %u], \"error\": ",
                          session.preparing() ? "true" : "false", session.denoising() ? "true" : "false",
                          st.running ? "true" : "false", st.samplesDone,
                          st.samplesTotal, st.seconds,
                          (unsigned long long)st.version, st.width, st.height, ipr::active() ? "true" : "false",
                          ipr::lockGeometry() ? "true" : "false", st.denoise ? "true" : "false",
                          st.denoised ? "true" : "false", st.region[0], st.region[1], st.region[2], st.region[3]);
            // AOVs being rendered ([key, label] pairs) and the one shown ("beauty" or a key).
            std::string aovs = ", \"aovs\": [";
            std::string shown = "beauty";
            bool first = true;
            for (const bv::AovInfo& a : bv::aovList())
            {
                if (!(session.aovsRendered() & (1u << a.id)))
                    continue;
                aovs += std::string(first ? "" : ", ") + "[" + jsonString(a.key) + ", " + jsonString(a.label) + "]";
                first = false;
                if (session.aov() == a.id)
                    shown = a.key;
            }
            for (const bv::CryptoInfo& c : bv::cryptoList())
            {
                if (!(session.cryptoRendered() & (1u << c.id)))
                    continue;
                aovs += std::string(first ? "" : ", ") + "[" + jsonString(c.key) + ", " + jsonString(c.label) + "]";
                first = false;
                if (session.aov() == RenderSession::kCryptoBase + c.id)
                    shown = c.key;
            }
            aovs += "], \"aov\": " + jsonString(shown) + ", \"view\": " + jsonString(session.viewTransform()) +
                    ", \"denoiser\": " + jsonString(session.denoiserName()) +
                    ", \"commandError\": " + jsonString(g_commandError);
            // AOVs nothing in the scene can make (as of the last scene read).
            aovs += ", \"aovsEmpty\": [";
            {
                bool firstEmpty = true;
                for (const bv::AovInfo& a : bv::aovList())
                    if (g_emptyAovs & (1u << a.id))
                    {
                        aovs += std::string(firstEmpty ? "" : ", ") + jsonString(a.key);
                        firstEmpty = false;
                    }
            }
            aovs += "]";
            aovs += std::string(", \"post\": ") + (session.postEnabled() ? "true" : "false") + ", \"postMissing\": [";
            {
                const std::vector<std::string> missing = session.postMissing();
                for (size_t i = 0; i < missing.size(); ++i)
                    aovs += (i ? ", " : "") + jsonString(missing[i]);
            }
            aovs += "]";
            // Bucket rendering: the buckets being worked on, for the window to outline.
            aovs += std::string(", \"bucketMode\": ") + (session.bucketMode() ? "true" : "false") + ", \"buckets\": [";
            const std::vector<uint32_t> boxes = session.buckets();
            for (size_t i = 0; i + 3 < boxes.size(); i += 4)
                aovs += (i ? ", [" : "[") + std::to_string(boxes[i]) + ", " + std::to_string(boxes[i + 1]) + ", " +
                        std::to_string(boxes[i + 2]) + ", " + std::to_string(boxes[i + 3]) + "]";
            aovs += "]";
            setResult(MString(buf) + jsonString(st.error).c_str() + aovs.c_str() + "}");
            return MS::kSuccess;
        }

        if (db.isFlagSet(kLoadImage))
        {
            // An EXR to compare with (e.g. Redshift's render), shown exactly like the render:
            // same view transform and exposure. Hands back an 8-bit copy as -frame does.
            MString path, channel = "rgb";
            double exposure = 0.0;
            bool srgb = true;
            db.getFlagArgument(kLoadImage, 0, path);
            if (db.isFlagSet(kChannel))
                db.getFlagArgument(kChannel, 0, channel);
            if (db.isFlagSet(kExposure))
                db.getFlagArgument(kExposure, 0, exposure);
            if (db.isFlagSet(kSrgb))
                db.getFlagArgument(kSrgb, 0, srgb);
            std::vector<float> rgba;
            uint32_t w = 0, h = 0;
            bv::readExrRgba(path.asChar(), w, h, rgba);
            session.displayImage(rgba, w, h, channel.asChar(), float(exposure), srgb, g_loadedPixels);
            char buf[256];
            std::snprintf(buf, sizeof(buf), "{\"address\": %llu, \"width\": %u, \"height\": %u}",
                          (unsigned long long)(uintptr_t)g_loadedPixels.data(), w, h);
            setResult(MString(buf));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kFrame))
        {
            MString channel = "rgb";
            double exposure = 0.0;
            bool srgb = true;
            int since = -1;
            if (db.isFlagSet(kChannel))
                db.getFlagArgument(kChannel, 0, channel);
            if (db.isFlagSet(kExposure))
                db.getFlagArgument(kExposure, 0, exposure);
            if (db.isFlagSet(kSrgb))
                db.getFlagArgument(kSrgb, 0, srgb);
            if (db.isFlagSet(kSince))
                db.getFlagArgument(kSince, 0, since);
            const RenderSession::Status st = session.status();
            if (since >= 0 && st.version <= uint64_t(since))
            {
                setResult(MString(""));
                return MS::kSuccess;
            }
            uint32_t w = 0, h = 0;
            uint64_t version = 0;
            if (!session.display(channel.asChar(), float(exposure), srgb, g_displayPixels, w, h, version))
            {
                setResult(MString(""));
                return MS::kSuccess;
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf), "{\"address\": %llu, \"width\": %u, \"height\": %u, \"version\": %llu}",
                          (unsigned long long)(uintptr_t)g_displayPixels.data(), w, h, (unsigned long long)version);
            setResult(MString(buf));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kPixel))
        {
            unsigned x = 0, y = 0;
            db.getFlagArgument(kPixel, 0, x);
            db.getFlagArgument(kPixel, 1, y);
            float rgba[4];
            clearResult();
            if (session.pixel(x, y, rgba))
                for (float v : rgba)
                    appendToResult(double(v));
            return MS::kSuccess;
        }

        if (db.isFlagSet(kSwatch) && db.isFlagSet(kSave))
        {
            // Testing aid: a material's swatch, as Maya would get it, written to an EXR.
            MString material, path;
            db.getFlagArgument(kSwatch, 0, material);
            db.getFlagArgument(kSave, 0, path);
            MSelectionList sel;
            MObject node;
            if (!sel.add(material) || !sel.getDependNode(0, node))
            {
                displayError("bvRenderView: no node called " + material);
                return MS::kFailure;
            }
            unsigned res = 128;
            if (db.isFlagSet(kWidth))
                db.getFlagArgument(kWidth, 0, res);
            std::vector<float> rgb;
            renderMaterialPreview(node, int(res), rgb);
            bv::writeExrRgb(path.asChar(), res, res, rgb);
            setResult(path);
            return MS::kSuccess;
        }

        if (db.isFlagSet(kSave))
        {
            MString path;
            db.getFlagArgument(kSave, 0, path);
            namespace fs = std::filesystem;
            const fs::path out(path.asChar());
            if (out.has_parent_path())
                fs::create_directories(out.parent_path());
            session.saveExr(out.string());
            setResult(path);
            return MS::kSuccess;
        }
    }
    catch (const std::exception& e)
    {
        const MString message = MString("BrianVision: ") + e.what();
        if (db.isFlagSet(kStart) || db.isFlagSet(kIpr) || db.isFlagSet(kUpdate))
            commandFailed(message);
        else
            displayError(message);
        return MS::kFailure;
    }
    catch (...)
    {
        commandFailed("BrianVision: the render failed with an unknown error.");
        return MS::kFailure;
    }
    if (db.isFlagSet(kLockGeometry))
        return MS::kSuccess;
    displayError("bvRenderView: give one of -start, -ipr, -update, -stop, -status, -frame, -pixel, -save, "
                 "-denoise, -region, -aov, -lockGeometry.");
    return MS::kFailure;
}
