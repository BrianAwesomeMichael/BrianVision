#pragma once

#include <maya/MDagPath.h>
#include <maya/MIntArray.h>
#include <maya/MObject.h>
#include <maya/MObjectArray.h>

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// A cut face of an open-hole cutter (Cut Faces None, Cut the Mesh mode): its per-face slot; not rendered.
constexpr int kClipOpenFace = -1000;

class ClipGeometry
{
public:
    void read();
    bool active() const { return !rules_.empty(); }
    // Edge Radius only rounds edges whose faces turn by at least this much (degrees; the smallest of the
    // Clip Geo nodes' Min Edge Angle; 0 = every edge).
    float minEdgeAngle() const { return minEdgeAngle_; }
    // A cutter of any rule (mesh cut or render time): not rendered as an ordinary object.
    bool isCutter(const MDagPath& path) const;

    // --- render-time clipping (Clip Mode "Render Time"): the renderer leaves out what the cutters cut ---
    struct RenderReceiver
    {
        uint32_t bit = 0;   // this receiver's bit (0: not a render-time receiver)
        uint32_t cutBy = 0; // bits of the cutters that cut it
        float radius = 0.0f;
    };
    // Gives the receiver its bit on first asking (at most 32 receivers; warns past that).
    RenderReceiver renderReceiver(const MDagPath& path, std::vector<std::string>& warnings);
    struct RenderCutter
    {
        MDagPath path;
        uint32_t caps = 0;          // receivers it cuts (bits), filled in by renderReceiver
        bool cutterMaterial = true; // cut faces in the cutter's own material (else each receiver's)
        bool open = false;          // no cut faces: an open hole into the receiver
        float radius = 0.0f;
    };
    const std::vector<RenderCutter>& renderCutters() const { return renderCutters_; }
    struct Result
    {
        MObject data;
        MObject mesh;
        float radius = 0.0f;
        bool fullyCut = false;
        // Shading-group slots from here on (appended to sgs) belong to the cut faces only: their own
        // material copies, so the cut faces render as separate pieces and Edge Radius knows the cut edge.
        int capSlotStart = -1;
    };
    // sgs / faceMaterials: the receiver's shading groups and per-face slots (as getConnectedShaders gives
    // them); the cut faces' slots are appended to sgs.
    Result cut(const MDagPath& path, MObjectArray& sgs, MIntArray& faceMaterials, std::vector<std::string>& warnings) const;

private:
    struct Rule
    {
        std::vector<std::string> receivers;
        std::vector<MDagPath> cutters;
        float radius = 0.0f;
        bool arnold = false;
        bool inclusive = true;
        bool cutterMaterial = true; // cut faces take the cutter's material (else the receiver's)
        bool open = false;          // Cut Faces None: an open hole (no cut faces)
        bool renderTime = false;    // cut while rendering (else Maya's boolean before)
        std::string traceSet;
    };
    std::vector<Rule> rules_;
    float minEdgeAngle_ = 0.0f;
    std::vector<RenderCutter> renderCutters_;
    std::map<std::string, RenderReceiver> renderReceivers_;
};
