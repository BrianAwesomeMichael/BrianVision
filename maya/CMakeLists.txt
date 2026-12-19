# BrianVision for Maya 2026: BrianVision.mll plus its MEL/Python scripts, laid out as a Maya
# module in the build folder:
#   <build>/maya/BrianVision.mod
#   <build>/maya/BrianVision/plug-ins/BrianVision.mll + pathtracer.optixir
#   <build>/maya/BrianVision/scripts/*.mel, *.py

set(BV_MAYA_MODULE "${CMAKE_BINARY_DIR}/maya/BrianVision")

add_library(BrianVisionMaya SHARED
    src/plugin.cpp
    src/StandardMaterialNode.cpp
    src/ViewportLook.cpp
    src/LightNodes.cpp
    src/RenderGlobalsNode.cpp
    src/SceneTranslator.cpp
    src/ClipGeometry.cpp
    src/RenderCommand.cpp
    src/RenderSession.cpp
    src/IprTracker.cpp
    src/SwatchRender.cpp
    src/MaterialViewer.cpp
    src/PlacementNode.cpp
    src/ShaderNodes.cpp
    src/ObjectSettingsNode.cpp
    src/XGenReader.cpp
    src/VolumeNodes.cpp
    src/FurNode.cpp
)
set_target_properties(BrianVisionMaya PROPERTIES
    OUTPUT_NAME BrianVision
    SUFFIX ".mll"
    RUNTIME_OUTPUT_DIRECTORY "${BV_MAYA_MODULE}/plug-ins"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${BV_MAYA_MODULE}/plug-ins"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${BV_MAYA_MODULE}/plug-ins"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${BV_MAYA_MODULE}/plug-ins"
)
target_include_directories(BrianVisionMaya PRIVATE "${BV_MAYA_DEVKIT}/include")
target_compile_definitions(BrianVisionMaya PRIVATE NT_PLUGIN REQUIRE_IOSTREAM _BOOL)
target_link_directories(BrianVisionMaya PRIVATE "${BV_MAYA_DEVKIT}/lib")
target_link_libraries(BrianVisionMaya PRIVATE bv_core Foundation OpenMaya OpenMayaAnim OpenMayaFX OpenMayaRender OpenMayaUI)
bv_add_optix_programs(BrianVisionMaya)

# XGen hair: Maya's XGen SDK (headers + AdskXGen.lib in Maya's own plug-ins/xgen). AdskXGen.dll is loaded only
# when XGen hair is read (delay-loaded), so the plugin still loads where XGen isn't installed or loaded.
set(BV_MAYA_XGEN "C:/Program Files/Autodesk/Maya2026/plug-ins/xgen" CACHE PATH "Maya's XGen folder (include, lib)")
if(EXISTS "${BV_MAYA_XGEN}/include/xgen/src/xgsculptcore/api/XgSplineAPI.h" AND EXISTS "${BV_MAYA_XGEN}/lib/AdskXGen.lib")
    target_include_directories(BrianVisionMaya PRIVATE "${BV_MAYA_XGEN}/include")
    target_compile_definitions(BrianVisionMaya PRIVATE BV_HAS_XGEN)
    target_link_libraries(BrianVisionMaya PRIVATE "${BV_MAYA_XGEN}/lib/AdskXGen.lib" delayimp)
    target_link_options(BrianVisionMaya PRIVATE "/DELAYLOAD:AdskXGen.dll")
else()
    message(STATUS "Maya XGen SDK not found at ${BV_MAYA_XGEN}: XGen hair won't be read")
endif()

# Building while Maya has the plugin loaded: move the locked .mll aside first.
add_custom_command(TARGET BrianVisionMaya PRE_LINK
    COMMAND "${CMAKE_COMMAND}" -DMLL=$<TARGET_FILE:BrianVisionMaya>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/MoveAsideLoadedPlugin.cmake"
    VERBATIM
)

# Scripts (MEL, and the Python package brianvision/) and icons, copied on every build so
# script-only edits get there too. The module adds scripts/ to the script and Python paths and
# icons/ to the icon path.
add_custom_target(BrianVisionMayaScripts ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/scripts" "${BV_MAYA_MODULE}/scripts"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/icons" "${BV_MAYA_MODULE}/icons"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/rendererDesc" "${BV_MAYA_MODULE}/rendererDesc"
    COMMENT "Copying BrianVision Maya scripts and icons"
    VERBATIM
)
add_dependencies(BrianVisionMaya BrianVisionMayaScripts)
# rendererDesc/: lets Render.exe -r brianvision work.
file(WRITE "${CMAKE_BINARY_DIR}/maya/BrianVision.mod"
    "+ MAYAVERSION:2026 BrianVision 0.1 ${BV_MAYA_MODULE}\nMAYA_RENDER_DESC_PATH +:= rendererDesc\nMAYA_CUSTOM_TEMPLATE_PATH +:= scripts/NETemplates\n")
