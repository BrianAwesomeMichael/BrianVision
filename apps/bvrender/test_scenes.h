#pragma once

// Built-in test scenes for bvrender, so the renderer can be checked without Maya.

#include "bv/scene.h"

#include <string>
#include <vector>

namespace bv
{

// Names of the scenes makeTestScene knows.
std::vector<std::string> testSceneNames();

// Builds a scene by name. textureFolder: where tests/textures lives. False if unknown.
bool makeTestScene(const std::string& name, const std::string& textureFolder, Scene& out);

} // namespace bv
