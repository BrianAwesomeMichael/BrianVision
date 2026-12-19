#include "MaterialViewer.h"

#include "BrianVisionPlugin.h"
#include "SceneTranslator.h"
#include "bv/renderer.h"

#include <maya/MFloatArray.h>
#include <maya/MFloatPointArray.h>
#include <maya/MFloatVectorArray.h>
#include <maya/MFnCamera.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnMesh.h>
#include <maya/MGlobal.h>
#include <maya/MIntArray.h>
#include <maya/MMatrix.h>
#include <maya/MObjectHandle.h>
#include <maya/MPlug.h>
#include <maya/MPlugArray.h>
#include <maya/MUuid.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

const char* MaterialViewer::name = "BrianVision";

namespace
{

// Its own renderer (like the swatches'), so the viewer can render while the Render View is busy.
bv::Renderer* g_viewRenderer = nullptr;
std::mutex g_viewRendererMutex; // the render thread uses g_viewRenderer under this lock

bool logCalls()
{
#pragma warning(suppress : 4996)
    static const bool on = std::getenv("BV_MATVIEW_LOG") != nullptr;
    return on;
}

std::string key(const MUuid& id)
{
    return id.asString().asChar();
}

void note(const std::string& text)
{
    // From any thread: Maya runs it on its main thread when it is idle.
    std::string quoted;
    for (char c : text)
    {
        if (c == '"' || c == '\\')
            quoted += '\\';
        quoted += c;
    }
    MGlobal::executeCommandOnIdle(MString("print \"BrianVision Material Viewer: ") + quoted.c_str() + "\\n\"");
}

void logCall(const std::string& text)
{
    if (logCalls())
        note(text);
}

bv::Transform toTransform(const MMatrix& m)
{
    return {float(m[0][0]), float(m[1][0]), float(m[2][0]), float(m[3][0]),
            float(m[0][1]), float(m[1][1]), float(m[2][1]), float(m[3][1]),
            float(m[0][2]), float(m[1][2]), float(m[2][2]), float(m[3][2])};
}

// A mesh as one triangle list: every triangle corner its own vertex (preview shapes are small).
bv::Mesh readMesh(const MObject& node)
{
    bv::Mesh mesh;
    MFnMesh fn(node);
    MFloatPointArray points;
    fn.getPoints(points);
    MFloatVectorArray normals;
    fn.getNormals(normals);
    MIntArray normalCounts, normalIds;
    fn.getNormalIds(normalCounts, normalIds);
    MString uvSet = fn.currentUVSetName();
    MFloatArray us, vs;
    MIntArray uvCounts, uvIds;
    const bool uvs = uvSet.length() > 0 && fn.getUVs(us, vs, &uvSet) == MS::kSuccess && us.length() > 0 &&
                     fn.getAssignedUVs(uvCounts, uvIds, &uvSet) == MS::kSuccess;
    MIntArray counts, vertexList;
    fn.getVertices(counts, vertexList);
    // uv ids are listed only for faces that have uvs: map each face-vertex to its uv id.
    std::vector<int> uvOfCorner(vertexList.length(), -1);
    if (uvs)
    {
        unsigned corner = 0, uvAt = 0;
        for (unsigned f = 0; f < counts.length(); ++f)
        {
            const bool has = f < uvCounts.length() && uvCounts[f] > 0;
            for (int k = 0; k < counts[f]; ++k, ++corner)
                if (has && uvAt < uvIds.length())
                    uvOfCorner[corner] = uvIds[uvAt++];
        }
    }
    MIntArray triCounts, triCorners;
    fn.getTriangleOffsets(triCounts, triCorners); // each triangle corner as an index into the face-vertex list
    mesh.positions.reserve(triCorners.length());
    mesh.normals.reserve(triCorners.length());
    if (uvs)
        mesh.uvs.reserve(triCorners.length());
    for (unsigned i = 0; i < triCorners.length(); ++i)
    {
        const int c = triCorners[i];
        const MFloatPoint& p = points[vertexList[c]];
        mesh.positions.push_back({p.x, p.y, p.z});
        const MFloatVector& n = normals[normalIds[c]];
        mesh.normals.push_back({n.x, n.y, n.z});
        if (uvs)
        {
            const int uv = uvOfCorner[size_t(c)];
            mesh.uvs.push_back(uv >= 0 ? bv::Vec2{us[uv], vs[uv]} : bv::Vec2{0.0f, 0.0f});
        }
        mesh.indices.push_back(i);
    }
    return mesh;
}

struct ViewCamera
{
    float focalMm = 35.0f;
    float apertureMm = 36.0f;
    float orthoWidth = 0.0f;
};

struct ViewLight
{
    bv::Light light; // without its transform
};

} // namespace

struct MaterialViewer::Impl
{
    // Scene as Maya handed it over (main thread only).
    std::map<std::string, bv::Mesh> meshes;
    std::map<std::string, ViewCamera> cameras;
    std::map<std::string, ViewLight> lights;
    std::map<std::string, MObjectHandle> shaders;
    std::map<std::string, std::string> assigned; // object id -> shader id
    struct Placement
    {
        std::string child;
        MMatrix matrix;
    };
    std::multimap<std::string, Placement> transforms; // transform id -> its children
    std::map<std::string, std::string> environments; // id -> HDRI path ("" = none)
    std::map<std::string, std::map<std::string, float>> numbers; // id -> float / int / bool properties
    std::string cameraId;
    std::string lastShader;
    unsigned width = 256, height = 256;

    // Handed to the render thread.
    std::mutex mutex;
    std::condition_variable wake;
    bv::Scene scene;
    unsigned sceneWidth = 256, sceneHeight = 256;
    uint64_t sceneVersion = 0;
    bool haveScene = false;
    std::atomic<bool> running{false};
    std::atomic<bool> rendering{false};
    std::atomic<uint64_t> wanted{0}; // newest scene version (a render of an older one stops)
    std::thread thread;
    std::string error; // last render error (reported on the main thread)

    MaterialViewer* owner = nullptr;

    void buildScene();
    void renderLoop();
    void send(const std::vector<float>& rgba, uint32_t w, uint32_t h);
};

void* MaterialViewer::creator()
{
    return new MaterialViewer();
}

MaterialViewer::MaterialViewer() : impl_(new Impl)
{
    impl_->owner = this;
}

MaterialViewer::~MaterialViewer()
{
    stopAsync();
    delete impl_;
}

MStatus MaterialViewer::startAsync(const JobParams& params)
{
    logCall("startAsync camera " + key(params.cameraId));
    if (params.cameraId.valid())
        impl_->cameraId = key(params.cameraId);
    if (impl_->running)
        return MS::kSuccess;
    impl_->running = true;
    impl_->thread = std::thread([this] { impl_->renderLoop(); });
    return MS::kSuccess;
}

MStatus MaterialViewer::stopAsync()
{
    logCall("stopAsync");
    if (!impl_->running)
        return MS::kSuccess;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->running = false;
    }
    impl_->wake.notify_all();
    if (impl_->thread.joinable())
        impl_->thread.join();
    return MS::kSuccess;
}

bool MaterialViewer::isRunningAsync()
{
    return impl_->running;
}

MStatus MaterialViewer::beginSceneUpdate()
{
    logCall("beginSceneUpdate");
    // The running render stops at its next launch (a few milliseconds) when the new scene arrives.
    return MS::kSuccess;
}

MStatus MaterialViewer::translateMesh(const MUuid& id, const MObject& node)
{
    logCall("translateMesh " + key(id) + " " + MFnDependencyNode(node).name().asChar());
    impl_->meshes[key(id)] = readMesh(node);
    return MS::kSuccess;
}

MStatus MaterialViewer::translateLightSource(const MUuid& id, const MObject& node)
{
    MFnDependencyNode fn(node);
    const std::string type = fn.typeName().asChar();
    logCall("translateLightSource " + key(id) + " " + fn.name().asChar() + " (" + type + ")");
    bv::Light l;
    l.name = fn.name().asChar();
    MStatus s;
    MPlug c = fn.findPlug("color", true, &s);
    if (s)
        l.color = {c.child(0).asFloat(), c.child(1).asFloat(), c.child(2).asFloat()};
    MPlug in = fn.findPlug("intensity", true, &s);
    l.intensity = s ? in.asFloat() : 1.0f;
    constexpr float kMayaLightScale = 10000.0f; // as SceneTranslator: Maya's units to "1 m away receives"
    if (type == "directionalLight")
        l.type = bv::LightType::Directional;
    else if (type == "pointLight")
    {
        l.type = bv::LightType::Point;
        l.intensity *= kMayaLightScale;
    }
    else if (type == "spotLight")
    {
        l.type = bv::LightType::Spot;
        l.intensity *= kMayaLightScale;
        MPlug cone = fn.findPlug("coneAngle", true, &s);
        l.coneAngle = s ? cone.asFloat() * 57.2957795f : 40.0f;
        MPlug pen = fn.findPlug("penumbraAngle", true, &s);
        l.penumbraAngle = s ? std::fabs(pen.asFloat()) * 57.2957795f : 0.0f;
    }
    else if (type == "areaLight")
    {
        l.type = bv::LightType::Rect;
        l.intensity *= kMayaLightScale;
    }
    else
    {
        // An ambient light or anything else: a soft white dome instead (so the ball isn't black).
        l.type = bv::LightType::Dome;
        l.visibleToCamera = false;
    }
    impl_->lights[key(id)] = {l};
    return MS::kSuccess;
}

MStatus MaterialViewer::translateCamera(const MUuid& id, const MObject& node)
{
    MFnCamera fn(node);
    logCall("translateCamera " + key(id) + " " + fn.name().asChar());
    ViewCamera c;
    c.focalMm = float(fn.focalLength());
    c.apertureMm = float(fn.horizontalFilmAperture() * 25.4);
    if (fn.isOrtho())
        c.orthoWidth = float(fn.orthoWidth());
    impl_->cameras[key(id)] = c;
    return MS::kSuccess;
}

MStatus MaterialViewer::translateEnvironment(const MUuid& id, EnvironmentType)
{
    logCall("translateEnvironment " + key(id));
    impl_->environments.emplace(key(id), std::string());
    return MS::kSuccess;
}

MStatus MaterialViewer::translateTransform(const MUuid& id, const MUuid& childId, const MMatrix& matrix)
{
    logCall("translateTransform " + key(id) + " -> " + key(childId));
    auto range = impl_->transforms.equal_range(key(id));
    for (auto it = range.first; it != range.second; ++it)
        if (it->second.child == key(childId))
        {
            it->second.matrix = matrix;
            return MS::kSuccess;
        }
    impl_->transforms.emplace(key(id), Impl::Placement{key(childId), matrix});
    return MS::kSuccess;
}

MStatus MaterialViewer::translateShader(const MUuid& id, const MObject& node)
{
    MObject shader = node;
    MFnDependencyNode fn(node);
    // A shading group: the material in its Surface Shader slot.
    if (fn.typeName() == "shadingEngine")
    {
        MPlugArray from;
        MStatus s;
        MPlug surface = fn.findPlug("surfaceShader", true, &s);
        if (s && surface.connectedTo(from, true, false) && from.length() > 0)
            shader = from[0].node();
    }
    logCall("translateShader " + key(id) + " " + MFnDependencyNode(shader).name().asChar() + " (" +
            MFnDependencyNode(shader).typeName().asChar() + ")");
    impl_->shaders[key(id)] = MObjectHandle(shader);
    impl_->lastShader = key(id);
    return MS::kSuccess;
}

MStatus MaterialViewer::setProperty(const MUuid& id, const MString& prop, bool value)
{
    logCall("setProperty " + key(id) + " " + prop.asChar() + " = " + (value ? "true" : "false"));
    impl_->numbers[key(id)][prop.asChar()] = value ? 1.0f : 0.0f;
    return MS::kSuccess;
}

MStatus MaterialViewer::setProperty(const MUuid& id, const MString& prop, int value)
{
    logCall("setProperty " + key(id) + " " + prop.asChar() + " = " + std::to_string(value));
    impl_->numbers[key(id)][prop.asChar()] = float(value);
    return MS::kSuccess;
}

MStatus MaterialViewer::setProperty(const MUuid& id, const MString& prop, float value)
{
    logCall("setProperty " + key(id) + " " + prop.asChar() + " = " + std::to_string(value));
    impl_->numbers[key(id)][prop.asChar()] = value;
    return MS::kSuccess;
}

MStatus MaterialViewer::setProperty(const MUuid& id, const MString& prop, const MString& value)
{
    logCall("setProperty " + key(id) + " " + prop.asChar() + " = '" + value.asChar() + "'");
    // The environment's image (the documented name isn't given: take any image path sent to an environment,
    // or to anything when no environment was named yet).
    std::string v = value.asChar();
    std::string lower = v;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    const bool image = lower.size() > 4 && (lower.rfind(".exr") == lower.size() - 4 || lower.rfind(".hdr") == lower.size() - 4 ||
                                            lower.rfind(".tif") == lower.size() - 4 || lower.rfind(".tiff") == lower.size() - 5 ||
                                            lower.rfind(".png") == lower.size() - 4 || lower.rfind(".jpg") == lower.size() - 4);
    if (image || impl_->environments.count(key(id)))
        impl_->environments[key(id)] = image ? v : std::string();
    return MS::kSuccess;
}

MStatus MaterialViewer::setShader(const MUuid& id, const MUuid& shaderId)
{
    logCall("setShader " + key(id) + " <- " + key(shaderId));
    impl_->assigned[key(id)] = key(shaderId);
    return MS::kSuccess;
}

MStatus MaterialViewer::setResolution(unsigned int width, unsigned int height)
{
    logCall("setResolution " + std::to_string(width) + " x " + std::to_string(height));
    impl_->width = std::max(width, 8u);
    impl_->height = std::max(height, 8u);
    return MS::kSuccess;
}

MStatus MaterialViewer::endSceneUpdate()
{
    logCall("endSceneUpdate");
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (!impl_->error.empty())
        {
            MGlobal::displayWarning(MString("BrianVision Material Viewer: ") + impl_->error.c_str());
            impl_->error.clear();
        }
    }
    try
    {
        impl_->buildScene();
    }
    catch (const std::exception& e)
    {
        MGlobal::displayWarning(MString("BrianVision Material Viewer: ") + e.what());
    }
    return MS::kSuccess;
}

MStatus MaterialViewer::destroyScene()
{
    logCall("destroyScene");
    stopAsync();
    impl_->meshes.clear();
    impl_->cameras.clear();
    impl_->lights.clear();
    impl_->shaders.clear();
    impl_->assigned.clear();
    impl_->transforms.clear();
    impl_->environments.clear();
    impl_->numbers.clear();
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->scene = bv::Scene();
        impl_->haveScene = false;
    }
    ProgressParams p;
    p.description = "BrianVision";
    p.progress = -1.0f;
    progress(p);
    return MS::kSuccess;
}

bool MaterialViewer::isSafeToUnload()
{
    return !impl_->running;
}

// Maya's preview scene -> a BrianVision scene (main thread: reads the material nodes).
void MaterialViewer::Impl::buildScene()
{
    bv::Scene s;
    TranslatedScene scratch;
    std::map<std::string, uint32_t> materialOf; // shader id -> index in the materials
    std::vector<std::pair<std::string, bv::Material>> translated;
    for (const auto& [id, handle] : shaders)
    {
        if (!handle.isValid() || !handle.isAlive())
            continue;
        bv::Material m = translateMaterial(handle.object(), scratch);
        translated.push_back({id, m});
    }
    for (const std::string& w : scratch.warnings)
        logCall("warning: " + w);
    s.materials = scratch.scene.materials; // material blenders' layers (referred to by number)
    s.shaderNodes = scratch.scene.shaderNodes;
    s.mnodes = scratch.scene.mnodes;
    for (auto& [id, m] : translated)
    {
        materialOf[id] = uint32_t(s.materials.size());
        s.materials.push_back(m);
    }
    bv::Material grey;
    grey.name = "material viewer default";
    grey.baseColor = {0.5f, 0.5f, 0.5f};
    const uint32_t greyId = uint32_t(s.materials.size());
    s.materials.push_back(grey);

    auto shaderFor = [&](const std::string& transformId, const std::string& shapeId) -> uint32_t {
        for (const std::string* id : {&shapeId, &transformId})
        {
            auto a = assigned.find(*id);
            if (a != assigned.end())
            {
                auto m = materialOf.find(a->second);
                if (m != materialOf.end())
                    return m->second;
            }
        }
        // Nothing assigned: the material being previewed (the last one Maya sent).
        auto m = materialOf.find(lastShader);
        return m != materialOf.end() ? m->second : greyId;
    };

    bool haveCamera = false;
    for (const auto& [transformId, place] : transforms)
    {
        const MMatrix& m = place.matrix;
        if (auto mesh = meshes.find(place.child); mesh != meshes.end())
        {
            bv::Mesh copy = mesh->second;
            copy.materialId = shaderFor(transformId, place.child);
            s.meshes.push_back(std::move(copy));
            bv::Instance inst;
            inst.geometry = uint32_t(s.meshes.size() - 1);
            inst.transform = toTransform(m);
            s.instances.push_back(inst);
        }
        else if (auto light = lights.find(place.child); light != lights.end())
        {
            bv::Light l = light->second.light;
            l.transform = toTransform(m);
            s.lights.push_back(l);
        }
        else if (auto cam = cameras.find(place.child); cam != cameras.end())
        {
            if (haveCamera && transformId != cameraId)
                continue;
            haveCamera = true;
            const bv::Vec3 pos{float(m[3][0]), float(m[3][1]), float(m[3][2])};
            const bv::Vec3 back{float(m[2][0]), float(m[2][1]), float(m[2][2])};
            s.camera.position = pos;
            s.camera.target = {pos.x - back.x, pos.y - back.y, pos.z - back.z};
            s.camera.up = {float(m[1][0]), float(m[1][1]), float(m[1][2])};
            s.camera.focalLengthMm = cam->second.focalMm;
            s.camera.horizontalFilmApertureMm = cam->second.apertureMm;
            s.camera.orthographicWidth = cam->second.orthoWidth;
        }
    }
    // The studio environment (Maya's IBL presets).
    for (const auto& [id, path] : environments)
    {
        if (path.empty())
            continue;
        bv::Light dome;
        dome.name = "material viewer environment";
        dome.type = bv::LightType::Dome;
        dome.texture.path = path;
        dome.texture.colorSpace = bv::ColorSpace::Linear;
        dome.visibleToCamera = true;
        auto num = numbers.find(id);
        if (num != numbers.end())
        {
            for (const char* n : {"intensity", "exposure"})
                if (auto it = num->second.find(n); it != num->second.end())
                    dome.intensity *= std::string(n) == "exposure" ? std::exp2(it->second) : it->second;
            for (const char* n : {"visibility", "visible", "backgroundVisible"})
                if (auto it = num->second.find(n); it != num->second.end())
                    dome.visibleToCamera = it->second != 0.0f;
        }
        s.lights.push_back(dome);
        break;
    }
    // Nothing lights the preview (environment Off, no lights): a soft grey sky, so materials still read.
    if (s.lights.empty())
    {
        bv::Light sky;
        sky.name = "material viewer sky";
        sky.type = bv::LightType::Dome;
        sky.color = {1, 1, 1};
        sky.intensity = 0.8f;
        sky.visibleToCamera = false;
        s.lights.push_back(sky);
    }
    // Colour management as the scene (textures converted to ACEScg when that's the rendering space).
    int cmOn = 0;
    MGlobal::executeCommand("colorManagementPrefs -q -cmEnabled", cmOn);
    if (cmOn)
    {
        MString space;
        MGlobal::executeCommand("colorManagementPrefs -q -renderingSpaceName", space);
        s.renderInAcescg = std::string(space.asChar()).find("ACEScg") != std::string::npos;
    }
    if (s.instances.empty())
        return; // nothing to show yet
    {
        std::lock_guard<std::mutex> lock(mutex);
        scene = std::move(s);
        sceneWidth = width;
        sceneHeight = height;
        haveScene = true;
        wanted = ++sceneVersion;
    }
    wake.notify_all();
}

void MaterialViewer::Impl::send(const std::vector<float>& rgba, uint32_t w, uint32_t h)
{
    if (rgba.size() < size_t(w) * h * 4)
        return;
    // Maya's image rows run bottom to top; ours top to bottom.
    std::vector<float> flipped(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y)
        std::copy_n(&rgba[size_t(h - 1 - y) * w * 4], size_t(w) * 4, &flipped[size_t(y) * w * 4]);
    RefreshParams p;
    p.width = w;
    p.height = h;
    p.left = 0;
    p.right = w - 1;
    p.bottom = 0;
    p.top = h - 1;
    p.channels = 4;
    p.bytesPerChannel = 4;
    p.data = flipped.data();
    owner->refresh(p);
}

void MaterialViewer::Impl::renderLoop()
{
    uint64_t done = 0;
    while (true)
    {
        bv::Scene work;
        unsigned w = 0, h = 0;
        uint64_t version = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [&] { return !running || (haveScene && sceneVersion != done); });
            if (!running)
                return;
            work = scene;
            w = sceneWidth;
            h = sceneHeight;
            version = sceneVersion;
        }
        rendering = true;
        try
        {
            std::lock_guard<std::mutex> gpu(g_viewRendererMutex);
            if (!g_viewRenderer)
                g_viewRenderer = new bv::Renderer(brianVisionPluginFolder());
            g_viewRenderer->setScene(work);
            bv::RenderSettings settings;
            settings.width = w;
            settings.height = h;
            settings.samples = 512;
            settings.samplesPerLaunch = 4;
            auto last = std::chrono::steady_clock::now() - std::chrono::seconds(1);
            bool stopped = false;
            g_viewRenderer->render(settings, [&](uint32_t samplesDone, uint32_t total) {
                if (!running || wanted != version)
                {
                    stopped = true;
                    return false;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - last > std::chrono::milliseconds(100))
                {
                    last = now;
                    std::vector<float> rgba;
                    uint32_t iw = 0, ih = 0;
                    g_viewRenderer->currentImage(rgba, iw, ih);
                    send(rgba, iw, ih);
                    ProgressParams p;
                    p.description = "BrianVision";
                    p.progress = float(samplesDone) / float(std::max(total, 1u));
                    owner->progress(p);
                }
                return true;
            });
            if (!stopped)
            {
                std::vector<float> rgba;
                uint32_t iw = 0, ih = 0;
                g_viewRenderer->currentImage(rgba, iw, ih);
                send(rgba, iw, ih);
                ProgressParams p;
                p.description = "BrianVision";
                p.progress = 1.0f;
                owner->progress(p);
            }
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::mutex> lock(mutex);
            error = e.what();
            note(std::string("render failed: ") + e.what());
        }
        rendering = false;
        done = version;
    }
}

void releaseMaterialViewerRenderer()
{
    std::lock_guard<std::mutex> gpu(g_viewRendererMutex);
    delete g_viewRenderer;
    g_viewRenderer = nullptr;
}
