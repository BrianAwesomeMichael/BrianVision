cmake_minimum_required(VERSION 3.24)
project(BrianVision LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA version decides the oldest graphics driver that can run our GPU programs: every render PC's
# driver must support at least this CUDA version. 13.0 needs driver R580 or newer. Don't raise it
# without checking the farm's drivers. CUDAToolkit_ROOT is set in CMakePresets.json.
find_package(CUDAToolkit 13.0 EXACT REQUIRED)

set(BV_OPTIX_ROOT "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0" CACHE PATH "OptiX SDK folder")
if(NOT EXISTS "${BV_OPTIX_ROOT}/include/optix.h")
    message(FATAL_ERROR "OptiX SDK not found at ${BV_OPTIX_ROOT}. Set BV_OPTIX_ROOT.")
endif()

# Lowest GPU the GPU programs are built for. compute_75 = Turing (RTX 20xx), the farm's oldest cards.
# The driver turns this into native code for newer cards when it loads the programs.
set(BV_CUDA_ARCH "compute_75" CACHE STRING "Lowest GPU architecture (compute_75 = RTX 20xx)")

if(MSVC)
    # 4324: padding from alignas, expected in SBT records. (C++ only: nvcc takes its own options.)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
                        $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/wd4324>)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# --- third-party code, fetched at pinned versions ----------------------------------------------
# stb_image (public domain / MIT): PNG, JPG, TGA, BMP, HDR loading, and the zlib tinyexr uses.
# tinyexr (BSD-3): OpenEXR loading.  MikkTSpace (zlib licence): the standard tangent space that
# Maya, Substance and other bakers use, so baked normal maps line up.
include(FetchContent)
# SOURCE_SUBDIR points nowhere so only the files are fetched; none of their own build scripts run.
FetchContent_Declare(stb SOURCE_SUBDIR none
    URL https://github.com/nothings/stb/archive/6b5799bae8a1fe3792691ef4b72ae26434c3e799.tar.gz)
FetchContent_Declare(tinyexr SOURCE_SUBDIR none
    URL https://github.com/syoyo/tinyexr/archive/9b565f64599fe25accf6ba41245c07587c4fa7f4.tar.gz) # v3.4.0
FetchContent_Declare(mikktspace SOURCE_SUBDIR none
    URL https://github.com/mmikk/MikkTSpace/archive/3e895b49d05ea07e4c2133156cfa94369e19e409.tar.gz)
# LZ4 (BSD-2): unpacks Blosc-compressed OpenVDB grids (core/src/vdb_reader.cpp).
FetchContent_Declare(lz4 SOURCE_SUBDIR none
    URL https://github.com/lz4/lz4/archive/refs/tags/v1.9.4.tar.gz)
FetchContent_MakeAvailable(stb tinyexr mikktspace lz4)

add_library(bv_third_party STATIC
    core/src/third_party.cpp
    "${mikktspace_SOURCE_DIR}/mikktspace.c"
    "${lz4_SOURCE_DIR}/lib/lz4.c"
)
target_include_directories(bv_third_party PUBLIC "${stb_SOURCE_DIR}" "${tinyexr_SOURCE_DIR}" "${mikktspace_SOURCE_DIR}"
    "${lz4_SOURCE_DIR}/lib")
if(MSVC)
    target_compile_options(bv_third_party PRIVATE /W0)
endif()

# --- core library -----------------------------------------------------------------------------
set(BV_MNODE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../MNode" CACHE PATH "MNode source tree")
add_subdirectory("${BV_MNODE_DIR}" mnode EXCLUDE_FROM_ALL)
add_library(bv_core STATIC
    core/src/mnode_load.cpp
    core/src/renderer.cpp
    core/src/shader_compiler.cpp
    core/src/textures.cpp
    core/src/tiff.cpp
    core/src/exr.cpp
    core/src/oidn_denoise.cpp
    core/src/image_denoise.cpp
    core/src/postfx.cpp
    core/src/vdb_reader.cpp
    core/src/volumes.cpp
    core/src/fur.cpp
)
target_include_directories(bv_core
    PUBLIC core/include
    PRIVATE core/shared "${BV_OPTIX_ROOT}/include"
)
target_link_libraries(bv_core PRIVATE bv_third_party mnode mnode_miniz)

# Intel Open Image Denoise 2.x (Apache 2.0), the second denoiser. Taken from the user's After Effects
# plug-in project; its DLLs are copied into an "oidn" folder next to each program and loaded at run
# time (no link dependency; without it the OIDN engine reports itself missing).
set(BV_OIDN_DIR "${CMAKE_SOURCE_DIR}/../../AfterEffects/DEV/ThirdParty/oidn-2.5.1.x64.windows"
    CACHE PATH "Intel Open Image Denoise 2.x Windows package")
if(EXISTS "${BV_OIDN_DIR}/include/OpenImageDenoise/oidn.h")
    target_include_directories(bv_core PRIVATE "${BV_OIDN_DIR}/include")
    target_compile_definitions(bv_core PRIVATE BV_HAVE_OIDN)
    set(BV_OIDN_RUNTIME
        "${BV_OIDN_DIR}/bin/OpenImageDenoise.dll" "${BV_OIDN_DIR}/bin/OpenImageDenoise_core.dll"
        "${BV_OIDN_DIR}/bin/OpenImageDenoise_device_cpu.dll" "${BV_OIDN_DIR}/bin/OpenImageDenoise_device_cuda.dll"
        "${BV_OIDN_DIR}/bin/tbb12.dll" "${BV_OIDN_DIR}/doc/LICENSE.txt")
else()
    message(STATUS "Open Image Denoise not found at ${BV_OIDN_DIR}: OIDN denoising disabled")
endif()

# The user's AE Denoiser's image filters (AI models through ONNX Runtime, non-local means): its code is
# copied into core/src/briansfx; the ONNX Runtime headers and the models come from the AE project.
# At run time our own onnxruntime.dll (DirectML) is used, else After Effects' (see core/src/image_denoise.cpp).
set(BV_ONNX_HEADERS "${CMAKE_SOURCE_DIR}/../../AfterEffects/DEV/ThirdParty/onnxruntime-1.17.1-headers"
    CACHE PATH "ONNX Runtime 1.17 C/C++ API headers")
set(BV_DENOISE_MODELS "${CMAKE_SOURCE_DIR}/../../AfterEffects/DEV/ThirdParty/denoise_models"
    CACHE PATH "ONNX denoise models (SCUNet, NAFNet)")
if(EXISTS "${BV_ONNX_HEADERS}/onnxruntime_cxx_api.h")
    target_sources(bv_core PRIVATE core/src/briansfx/AiRuntime.cpp core/src/briansfx/AiDenoise.cpp)
    target_include_directories(bv_core PRIVATE "${BV_ONNX_HEADERS}" core/src/briansfx)
    target_compile_definitions(bv_core PRIVATE BV_HAVE_ONNX NOMINMAX)
    target_link_libraries(bv_core PRIVATE dxgi)
    file(GLOB BV_DENOISE_MODEL_FILES "${BV_DENOISE_MODELS}/*.onnx")
    # Our own ONNX Runtime with DirectML (Microsoft, MIT; DirectML redistributable), so the AI denoisers work
    # on PCs without After Effects. Copied into an "onnxruntime" folder next to each program. Fetched by
    # tools/get_onnxruntime.py (not in git: ~33 MB).
    set(BV_ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-directml" CACHE PATH "ONNX Runtime (DirectML) DLLs")
    if(EXISTS "${BV_ORT_DIR}/onnxruntime.dll")
        file(GLOB BV_ORT_RUNTIME "${BV_ORT_DIR}/*")
    else()
        message(STATUS "ONNX Runtime DLLs not at ${BV_ORT_DIR} (tools/get_onnxruntime.py): AI denoise needs After Effects")
    endif()
else()
    message(STATUS "ONNX Runtime headers not found at ${BV_ONNX_HEADERS}: AI denoising disabled")
endif()
target_link_libraries(bv_core PUBLIC CUDA::cudart_static)
if(MSVC)
    # cudart_static asks for the static C runtime; we use the DLL one like everything else.
    target_link_options(bv_core INTERFACE /NODEFAULTLIB:LIBCMT)
endif()

# --- Post FX kernels (plain CUDA): compiled by nvcc to an object file linked into bv_core (the
# Visual Studio CUDA integration isn't needed). Same CUDA 13.0 and lowest GPU as the OptiX programs.
set(BV_POSTFX_OBJ "${CMAKE_BINARY_DIR}/cuda/postfx_gpu.obj")
add_custom_command(
    OUTPUT "${BV_POSTFX_OBJ}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/cuda"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -c -O3 -std=c++17 -use_fast_math
            -gencode arch=compute_75,code=compute_75 -gencode arch=compute_75,code=sm_75
            -ccbin "${CMAKE_CXX_COMPILER}" -Xcompiler "/MD /EHsc /utf-8" -DNOMINMAX
            -I "${CMAKE_SOURCE_DIR}/core/include" -I "${CMAKE_SOURCE_DIR}/core/src"
            -o "${BV_POSTFX_OBJ}" "${CMAKE_SOURCE_DIR}/core/src/postfx_gpu.cu"
    DEPENDS "${CMAKE_SOURCE_DIR}/core/src/postfx_gpu.cu" "${CMAKE_SOURCE_DIR}/core/src/postfx_gpu.h"
            "${CMAKE_SOURCE_DIR}/core/include/bv/postfx.h"
    COMMENT "Compiling Post FX kernels (postfx_gpu.cu)"
    VERBATIM
)
set_source_files_properties("${BV_POSTFX_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(bv_core PRIVATE "${BV_POSTFX_OBJ}")

# --- GPU programs: compiled once to OptiX-IR, then copied next to each program that uses them ---
# v1 has no sampler callback. Adapt only the picture read in a build-local copy.
# Keep the VM and its projection / interpolation maths supplied by MNode.
set(MN_INCLUDE "${BV_MNODE_DIR}/include/mnode")
file(GLOB MN_HEADERS CONFIGURE_DEPENDS "${MN_INCLUDE}/*.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${MN_HEADERS})
file(READ "${MN_INCLUDE}/run.h" MN_RUN)
set(MN_READ "return sample(prog.numbers + pic.offset, int(pic.size), int(pic.components), u, v);")
string(FIND "${MN_RUN}" "${MN_READ}" MN_FOUND)
if(MN_FOUND EQUAL -1)
    message(FATAL_ERROR "MNode sampler changed. Check the CUDA texture adapter.")
endif()
string(REPLACE "${MN_READ}" "#ifdef __CUDA_ARCH__\n        return bvPicture(prog, pic, u, v);\n#else\n        ${MN_READ}\n#endif" MN_RUN "${MN_RUN}")
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/cuda/mnode_run.h" CONTENT "@MN_RUN@" @ONLY)

# Ship the same evaluator inside bv_core for NVRTC. The renderer needs no
# include paths, source checkout or compiler executable on the render machine.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS core/shared/mnode_gpu.h)
file(READ "${MN_INCLUDE}/program.h" MN_PROGRAM)
file(READ "${MN_INCLUDE}/kinds.h" MN_KINDS)
file(READ "${CMAKE_SOURCE_DIR}/core/shared/mnode_gpu.h" MN_GPU)
file(READ "${MN_INCLUDE}/run.h" MN_CODE)
string(REPLACE "#include \"kinds.h\"" "${MN_KINDS}" MN_CODE "${MN_CODE}")
set(MN_CODE "using uint32_t = unsigned;\n${MN_PROGRAM}\n${MN_GPU}\n${MN_CODE}")
string(REGEX REPLACE "#(include [^\n]+|pragma once)" "" MN_CODE "${MN_CODE}")
string(REPLACE "MN_FN Vec3 plain(uint op," "template<unsigned op, int noise, int fractal> __device__ __noinline__ Vec3 plain(" MN_CODE "${MN_CODE}")
string(REPLACE "ns.type = int(param[8]);" "ns.type = noise;" MN_CODE "${MN_CODE}")
string(REPLACE "ns.fractal = int(param[9]);" "ns.fractal = fractal;" MN_CODE "${MN_CODE}")
# MSVC limits individual string literals to 16 KiB.
set(MN_EMBED "")
string(LENGTH "${MN_CODE}" MN_LENGTH)
foreach(offset RANGE 0 ${MN_LENGTH} 12000)
    string(SUBSTRING "${MN_CODE}" ${offset} 12000 chunk)
    string(APPEND MN_EMBED "R\"mn(${chunk})mn\",\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/cuda/mnode_source.inc" CONTENT "@MN_EMBED@" @ONLY)
target_include_directories(bv_core PRIVATE "${CMAKE_BINARY_DIR}/cuda")
target_sources(bv_core PRIVATE core/src/mnode_jit.cpp)
target_link_libraries(bv_core PRIVATE CUDA::nvrtc delayimp)
target_link_options(bv_core INTERFACE "/DELAYLOAD:nvrtc64_130_0.dll")
set(MN_IR "${CMAKE_BINARY_DIR}/optix/mnode.optixir")
set(MN_FLAGS -std=c++20 --fmad=false -arch=${BV_CUDA_ARCH} -ccbin "${CMAKE_CXX_COMPILER}"
    -I "${BV_MNODE_DIR}/include" -I "${MN_INCLUDE}" -I "${CMAKE_BINARY_DIR}/cuda" -I "${CMAKE_SOURCE_DIR}/core/shared")
add_custom_command(OUTPUT "${MN_IR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/optix"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --optix-ir -rdc=true ${MN_FLAGS}
        -o "${MN_IR}" "${CMAKE_SOURCE_DIR}/core/device/mnode.cu"
    DEPENDS core/device/mnode.cu core/shared/mnode_gpu.h "${CMAKE_BINARY_DIR}/cuda/mnode_run.h" ${MN_HEADERS}
    VERBATIM)
set(BV_OPTIX_IR "${CMAKE_BINARY_DIR}/optix/pathtracer.optixir")
file(GLOB BV_SHARED_HEADERS "${CMAKE_SOURCE_DIR}/core/shared/*.h" "${CMAKE_SOURCE_DIR}/core/device/*.h"
     "${CMAKE_SOURCE_DIR}/core/include/bv/shader_ops.h")
add_custom_command(
    OUTPUT "${BV_OPTIX_IR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/optix"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --optix-ir -rdc=true -arch=${BV_CUDA_ARCH} -use_fast_math -lineinfo -std=c++17
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${BV_MNODE_DIR}/include" -I "${BV_OPTIX_ROOT}/include" -I "${CMAKE_SOURCE_DIR}/core/shared" -I "${CMAKE_SOURCE_DIR}/core/include"
            -o "${BV_OPTIX_IR}" "${CMAKE_SOURCE_DIR}/core/device/pathtracer.cu"
    DEPENDS "${CMAKE_SOURCE_DIR}/core/device/pathtracer.cu" ${BV_SHARED_HEADERS}
    COMMENT "Compiling GPU programs (pathtracer.cu -> pathtracer.optixir)"
    VERBATIM
)
add_custom_target(bv_optix_programs ALL DEPENDS "${BV_OPTIX_IR}" "${MN_IR}")

file(GLOB BV_NVRTC_RUNTIME "${CUDAToolkit_BIN_DIR}/nvrtc64_130_0.dll" "${CUDAToolkit_BIN_DIR}/nvrtc-builtins64_130.dll"
     "${CUDAToolkit_BIN_DIR}/x64/nvrtc64_130_0.dll" "${CUDAToolkit_BIN_DIR}/x64/nvrtc-builtins64_130.dll")
if(NOT BV_NVRTC_RUNTIME)
    message(WARNING "NVRTC DLLs not found in ${CUDAToolkit_BIN_DIR}: MNode networks will run in the slower VM.")
endif()

function(bv_add_optix_programs target)
    add_dependencies(${target} bv_optix_programs)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${MN_IR}" "$<TARGET_FILE_DIR:${target}>/mnode.optixir"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${BV_OPTIX_IR}" "$<TARGET_FILE_DIR:${target}>/pathtracer.optixir"
        VERBATIM
    )
    if(BV_DENOISE_MODEL_FILES)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/models"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BV_DENOISE_MODEL_FILES} "$<TARGET_FILE_DIR:${target}>/models/"
            VERBATIM
        )
    endif()
    if(BV_ORT_RUNTIME)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/onnxruntime"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BV_ORT_RUNTIME} "$<TARGET_FILE_DIR:${target}>/onnxruntime/"
            VERBATIM
        )
    endif()
    if(BV_OIDN_RUNTIME)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/oidn"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BV_OIDN_RUNTIME} "$<TARGET_FILE_DIR:${target}>/oidn/"
            VERBATIM
        )
    endif()
    # NVRTC (CUDA's run-time compiler, compiles MNode networks to fast GPU code; without it they run slower in the
    # MNode VM): its DLLs in an "nvrtc" folder next to each program (core/src/mnode_jit.cpp loads them from there).
    if(BV_NVRTC_RUNTIME)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/nvrtc"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BV_NVRTC_RUNTIME} "$<TARGET_FILE_DIR:${target}>/nvrtc/"
            VERBATIM
        )
    endif()
endfunction()

# --- Maya plugin (built when the Maya devkit is found) -----------------------------------------
set(BV_MAYA_DEVKIT "E:/Dropbox (Personal)/Art_Misc/scripts/Maya/Dev/DevKits/Maya2026/devkitBase" CACHE PATH "Maya devkit (devkitBase)")
if(EXISTS "${BV_MAYA_DEVKIT}/include/maya/MFnPlugin.h")
    add_subdirectory(maya)
else()
    message(STATUS "Maya devkit not found at ${BV_MAYA_DEVKIT}: skipping the Maya plugin")
endif()

# --- standalone renderer ----------------------------------------------------------------------
add_executable(bvrender apps/bvrender/main.cpp apps/bvrender/test_scenes.cpp)
target_link_libraries(bvrender PRIVATE bv_core)
target_compile_definitions(bvrender PRIVATE BV_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
bv_add_optix_programs(bvrender)

# --- fur generator tests (no GPU needed): exit code 0 = all passed ------------------------------
add_executable(fur_tests tests/fur_tests.cpp)
target_link_libraries(fur_tests PRIVATE bv_core)
