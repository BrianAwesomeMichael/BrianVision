#pragma once

// BrianVision texture and utility nodes (ambient occlusion, Fresnel, noise, colour correction,
// colour layers, user data, vertex colours, jitter, curvature, tri-planar). Each copies the
// attribute names and defaults of the Redshift node of the same kind (Redshift 2026, dumped in
// mayapy), so the translator reads ours and Redshift's the same way, and settings carry over.
//
// The nodes only hold settings; BrianVision renders them (SceneTranslator turns them into
// bv::ShaderNode graphs). In Maya's own viewport / software renderer they give a flat colour.

#include <maya/MApiNamespace.h>
#include <maya/MStatus.h>

MStatus registerShaderNodes(MFnPlugin& plugin);
void deregisterShaderNodes(MFnPlugin& plugin);
