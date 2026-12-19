// BrianVision for Maya: registers the nodes, the bvRender command and the renderer.

#include <cstdlib>
#include <algorithm>
#include "BrianVisionPlugin.h"
#include "FurNode.h"
#include "LightNodes.h"
#include "ObjectSettingsNode.h"
#include "IprTracker.h"
#include "RenderCommand.h"
#include "RenderGlobalsNode.h"
#include "RenderSession.h"
#include "ShaderNodes.h"
#include "StandardMaterialNode.h"
#include "ViewportLook.h"
#include "MaterialViewer.h"
#include "PlacementNode.h"
#include "SwatchRender.h"
#include "VolumeNodes.h"

#include <maya/MDrawRegistry.h>
#include <maya/MFnPlugin.h>
#include <maya/MGlobal.h>
#include <maya/MMessage.h>
#include <maya/MSceneMessage.h>
#include <maya/MSwatchRenderRegister.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>

#include "Heartbeat.h"

namespace
{
// A plain pointer on purpose: it's released explicitly (Maya exiting, or the plugin unloading),
// never by a static destructor. Static destructors run while the process is being torn down,
// when the CUDA driver may already be shutting down; GPU cleanup at that point can hang and
// leave a dead Maya process behind holding files open.
bv::Renderer* g_renderer = nullptr;
std::string g_pluginFolder;
MCallbackId g_exitCallback = 0;

void releaseRenderer()
{
    ipr::stop();            // Maya callbacks first
    releaseRenderSession(); // then the Render View window's render thread, which uses g_renderer
    releaseSwatchRenderer();
    releaseMaterialViewerRenderer();
    delete g_renderer; // waits for GPU work, frees GPU memory, closes OptiX and CUDA objects
    g_renderer = nullptr;
}

void onMayaExiting(void*)
{
    releaseRenderer();
}
} // namespace

bv::Renderer& brianVisionRenderer()
{
    if (!g_renderer)
    {
        // BV_GPU: which NVIDIA GPU (0 = first); the render farm sets it per slot.
        int device = 0;
        if (const char* gpu = std::getenv("BV_GPU"))
            device = std::max(0, std::atoi(gpu));
        {
            // The first render after an update compiles the GPU programs (minutes on some cards): say so on the farm.
            Heartbeat beat("BrianVision: compiling GPU programs (first render after an update)",
                           "BrianVision: still compiling GPU programs");
            g_renderer = new bv::Renderer(g_pluginFolder, device);
        }
        if (MGlobal::mayaState() != MGlobal::kInteractive)
        {
            const bv::GpuInfo gpu = g_renderer->gpuInfo();
            std::printf("BrianVision: GPU %d: %s (%.0f MB)\n", device, gpu.name.c_str(),
                        double(gpu.memoryBytes) / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }
    return *g_renderer;
}

const std::string& brianVisionPluginFolder() { return g_pluginFolder; }

const std::string& brianVisionVersion()
{
    static std::string version;
    if (version.empty())
    {
        version = "BrianVision 0.1";
        std::error_code ec;
        const auto when = std::filesystem::last_write_time(std::filesystem::path(g_pluginFolder) / "BrianVision.mll", ec);
        if (!ec)
        {
            const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::clock_cast<std::chrono::system_clock>(when));
            std::tm local{};
            localtime_s(&local, &t);
            char buf[32];
            std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &local);
            version += std::string(" build ") + buf;
        }
    }
    return version;
}

PLUGIN_EXPORT MStatus initializePlugin(MObject obj)
{
    MFnPlugin plugin(obj, "BrianVision", "0.1", "Any");
    g_pluginFolder = plugin.loadPath().asChar();
    g_exitCallback = MSceneMessage::addCallback(MSceneMessage::kMayaExiting, onMayaExiting);
    if (MGlobal::mayaState() != MGlobal::kInteractive)
    {
        std::printf("%s\n", brianVisionVersion().c_str());
        std::fflush(stdout);
    }

    MStatus s = plugin.registerNode(StandardMaterialNode::typeName, StandardMaterialNode::id,
                                    StandardMaterialNode::creator, StandardMaterialNode::initialize,
                                    MPxNode::kDependNode, &StandardMaterialNode::classification);
    if (!s)
        return s;
    for (const MString* db : {&StandardMaterialNode::drawDbClassification, &MaterialViewOverride::drawDbClassification})
        MHWRender::MDrawRegistry::registerSurfaceShadingNodeOverrideCreator(*db, MaterialViewOverride::registrantId,
                                                                            MaterialViewOverride::creator);
    MHWRender::MDrawRegistry::registerShadingNodeOverrideCreator(TextureViewOverride::drawDbClassification,
                                                                 MaterialViewOverride::registrantId, TextureViewOverride::creator);
    // The Hypershade's Material Viewer: BrianVision in its renderer menu.
    if (MGlobal::mayaState() == MGlobal::kInteractive)
        plugin.registerRenderer(MaterialViewer::name, MaterialViewer::creator);

    s = plugin.registerNode(DomeLightNode::typeName, DomeLightNode::id, DomeLightNode::creator,
                            DomeLightNode::initialize, MPxNode::kLocatorNode, &DomeLightNode::classification);
    if (!s)
        return s;
    s = plugin.registerNode(PhysicalLightNode::typeName, PhysicalLightNode::id, PhysicalLightNode::creator,
                            PhysicalLightNode::initialize, MPxNode::kLocatorNode, &PhysicalLightNode::classification);
    if (!s)
        return s;
    for (const MString* db : {&DomeLightNode::drawDbClassification, &PhysicalLightNode::drawDbClassification})
        MHWRender::MDrawRegistry::registerDrawOverrideCreator(*db, LightDrawOverride::registrantId,
                                                              LightDrawOverride::creator);
    s = plugin.registerNode(VolumeShapeNode::typeName, VolumeShapeNode::id, VolumeShapeNode::creator,
                            VolumeShapeNode::initialize, MPxNode::kLocatorNode, &VolumeShapeNode::classification);
    if (!s)
        return s;
    MHWRender::MDrawRegistry::registerDrawOverrideCreator(VolumeShapeNode::drawDbClassification, VolumeDrawOverride::registrantId,
                                                          VolumeDrawOverride::creator);
    s = plugin.registerNode(PlacementNode::typeName, PlacementNode::id, PlacementNode::creator, PlacementNode::initialize,
                            MPxNode::kLocatorNode, &PlacementNode::classification);
    if (!s)
        return s;
    MHWRender::MDrawRegistry::registerDrawOverrideCreator(PlacementNode::drawDbClassification, PlacementDrawOverride::registrantId,
                                                          PlacementDrawOverride::creator);
    s = plugin.registerNode(PlacementManip::typeName, PlacementManip::id, PlacementManip::creator, PlacementManip::initialize,
                            MPxNode::kManipContainer);
    if (!s)
        return s;
    s = plugin.registerNode(FurNode::typeName, FurNode::id, FurNode::creator, FurNode::initialize, MPxNode::kLocatorNode,
                            &FurNode::classification);
    if (!s)
        return s;
    MHWRender::MDrawRegistry::registerDrawOverrideCreator(FurNode::drawDbClassification, FurDrawOverride::registrantId,
                                                          FurDrawOverride::creator);
    s = plugin.registerNode(RenderGlobalsNode::typeName, RenderGlobalsNode::id, RenderGlobalsNode::creator,
                            RenderGlobalsNode::initialize);
    if (!s)
        return s;
    s = registerShaderNodes(plugin);
    if (!s)
        return s;
    s = plugin.registerNode(ObjectSettingsNode::typeName, ObjectSettingsNode::id, ObjectSettingsNode::creator,
                            ObjectSettingsNode::initialize, MPxNode::kObjectSet);
    if (!s)
        return s;
    s = plugin.registerCommand(RenderCommand::name, RenderCommand::creator, RenderCommand::newSyntax);
    if (!s)
        return s;
    s = plugin.registerCommand(RenderViewCommand::name, RenderViewCommand::creator, RenderViewCommand::newSyntax);
    if (!s)
        return s;
    if (MGlobal::mayaState() != MGlobal::kBatch)
        MSwatchRenderRegister::registerSwatchRender(SwatchRender::name, SwatchRender::creator);

    // Renderer registration, menu and UI live in scripts/brianVision.mel.
    MGlobal::executeCommand("source \"brianVision.mel\"; bvOnPluginLoad();", false, false);
    return MS::kSuccess;
}

PLUGIN_EXPORT MStatus uninitializePlugin(MObject obj)
{
    MFnPlugin plugin(obj);
    MGlobal::executeCommand("if (`exists bvOnPluginUnload`) bvOnPluginUnload();", false, false);
    if (g_exitCallback)
        MMessage::removeCallback(g_exitCallback);
    g_exitCallback = 0;
    releaseRenderer();
    if (MGlobal::mayaState() != MGlobal::kBatch)
        MSwatchRenderRegister::unregisterSwatchRender(SwatchRender::name);
    plugin.deregisterCommand(RenderViewCommand::name);
    plugin.deregisterCommand(RenderCommand::name);
    plugin.deregisterNode(ObjectSettingsNode::id);
    deregisterShaderNodes(plugin);
    plugin.deregisterNode(RenderGlobalsNode::id);
    MHWRender::MDrawRegistry::deregisterDrawOverrideCreator(FurNode::drawDbClassification, FurDrawOverride::registrantId);
    plugin.deregisterNode(FurNode::id);
    plugin.deregisterNode(PlacementManip::id);
    MHWRender::MDrawRegistry::deregisterDrawOverrideCreator(PlacementNode::drawDbClassification, PlacementDrawOverride::registrantId);
    plugin.deregisterNode(PlacementNode::id);
    MHWRender::MDrawRegistry::deregisterDrawOverrideCreator(VolumeShapeNode::drawDbClassification, VolumeDrawOverride::registrantId);
    plugin.deregisterNode(VolumeShapeNode::id);
    for (const MString* db : {&DomeLightNode::drawDbClassification, &PhysicalLightNode::drawDbClassification})
        MHWRender::MDrawRegistry::deregisterDrawOverrideCreator(*db, LightDrawOverride::registrantId);
    plugin.deregisterNode(PhysicalLightNode::id);
    plugin.deregisterNode(DomeLightNode::id);
    for (const MString* db : {&StandardMaterialNode::drawDbClassification, &MaterialViewOverride::drawDbClassification})
        MHWRender::MDrawRegistry::deregisterSurfaceShadingNodeOverrideCreator(*db, MaterialViewOverride::registrantId);
    MHWRender::MDrawRegistry::deregisterShadingNodeOverrideCreator(TextureViewOverride::drawDbClassification,
                                                                   MaterialViewOverride::registrantId);
    if (MGlobal::mayaState() == MGlobal::kInteractive)
        plugin.deregisterRenderer(MaterialViewer::name);
    releaseMaterialViewerRenderer();
    plugin.deregisterNode(StandardMaterialNode::id);
    return MS::kSuccess;
}
