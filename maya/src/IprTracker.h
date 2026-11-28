#pragma once

// IPR: while it's on, watches the Maya scene and notes what changed, so the render can restart
// with the smallest update: camera moved -> new camera only; material, texture or light edited
// -> materials and lights only; geometry, assignments, added/removed objects, frame change
// -> everything. The Render View window asks for pending changes ~10 times a second
// (bvRenderView -update), so a burst of edits (dragging a slider) becomes one update per tick.

#include <maya/MDagPath.h>
#include <maya/MObjectHandle.h>

#include <string>
#include <vector>

namespace ipr
{

enum Change : unsigned
{
    None = 0,
    Settings = 1, // render settings or resolution
    Camera = 2,
    Shading = 4,  // materials, textures, lights
    Geometry = 8, // meshes, transforms, assignments, new/removed objects
    Rewatch = 16, // nodes were added or connected: watch the new ones too
    Moved = 32    // objects were moved (their transforms only): no need to read the meshes again
};

void start(const MDagPath& camera); // camera: the one rendered through
void stop();
bool active();
const MDagPath& camera();

// Lock Geometry: ignore geometry changes (only camera, lights and materials update). Faster
// with heavy scenes; deforming or moving objects then don't update until it's turned off.
void setLockGeometry(bool locked);
bool lockGeometry();

// What changed since the last call (Change bits), and clears it.
unsigned takeChanges();

// The plug whose change last asked for a full update ("" = none or not from a plug), and clears it.
std::string takeGeometryCause();

// The meshes Maya marked as changed since the last call, and whether anything else asked for a full
// update (new objects, assignments, the hierarchy, time...). Clears both. Maya marks a mesh with
// construction history as changed whenever its transform moves; if none of them really changed
// shape (see meshShapeHash) and nothing else happened, the objects only moved.
void takeDirtyMeshes(std::vector<MObjectHandle>& meshes, bool& otherGeometry);

// Watches the scene's nodes again (after nodes were added or connected).
void rewatch();

} // namespace ipr
