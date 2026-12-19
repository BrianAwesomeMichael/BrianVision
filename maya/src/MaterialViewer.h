#pragma once

// BrianVision in the Hypershade's Material Viewer (its renderer menu: Hardware / Arnold / BrianVision).
// Maya hands over its preview scene (shader ball or other shape, camera, lights, the studio HDRI) and the
// material shown; this renders it with BrianVision on its own small renderer, progressively, and sends
// the picture back as it fills in. Maya's API: MPxRenderer (only used for the Material Viewer).
//
// BV_MATVIEW_LOG=1 prints every call Maya makes to the Script Editor's output window (the property names
// Maya sends aren't documented).

#include <maya/MPxRenderer.h>

class MaterialViewer : public MPxRenderer
{
public:
    static void* creator();
    static const char* name; // "BrianVision" (what the Material Viewer's menu shows)

    MaterialViewer();
    ~MaterialViewer() override;

    MStatus startAsync(const JobParams& params) override;
    MStatus stopAsync() override;
    bool isRunningAsync() override;

    MStatus beginSceneUpdate() override;
    MStatus translateMesh(const MUuid& id, const MObject& node) override;
    MStatus translateLightSource(const MUuid& id, const MObject& node) override;
    MStatus translateCamera(const MUuid& id, const MObject& node) override;
    MStatus translateEnvironment(const MUuid& id, EnvironmentType type) override;
    MStatus translateTransform(const MUuid& id, const MUuid& childId, const MMatrix& matrix) override;
    MStatus translateShader(const MUuid& id, const MObject& node) override;
    MStatus setProperty(const MUuid& id, const MString& name, bool value) override;
    MStatus setProperty(const MUuid& id, const MString& name, int value) override;
    MStatus setProperty(const MUuid& id, const MString& name, float value) override;
    MStatus setProperty(const MUuid& id, const MString& name, const MString& value) override;
    MStatus setShader(const MUuid& id, const MUuid& shaderId) override;
    MStatus setResolution(unsigned int width, unsigned int height) override;
    MStatus endSceneUpdate() override;
    MStatus destroyScene() override;
    bool isSafeToUnload() override;

    struct Impl;

private:
    Impl* impl_;
};

// Frees the Material Viewer's GPU renderer (Maya exiting, plugin unloading).
void releaseMaterialViewerRenderer();
