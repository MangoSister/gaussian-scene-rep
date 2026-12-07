# The core of the gsr build: the CPU and GPU renderers, the interactive viewer, the ks subset they use, and their
# dependencies. The top-level CMakeLists.txt calls project(), includes this file and calls gsr_add_executable().
# This file ships unchanged in the public release.

include(CheckLanguage)
check_language(CUDA)

# Make OptiX_INSTALL_DIR a configurable cache variable
set(OptiX_INSTALL_DIR "" CACHE PATH "Path to OptiX SDK installation directory")

# Provide helpful error if not set
if(NOT OptiX_INSTALL_DIR)
    message(FATAL_ERROR
        "OptiX_INSTALL_DIR not set. Please specify the OptiX SDK path:\n"
        "  cmake -DOptiX_INSTALL_DIR=/path/to/optix ..\n"
        "Or set the environment variable OptiX_INSTALL_DIR")
endif()

# Verify the path exists and contains OptiX
if(NOT EXISTS "${OptiX_INSTALL_DIR}/include/optix.h")
    message(FATAL_ERROR
        "OptiX SDK not found at: ${OptiX_INSTALL_DIR}\n"
        "Please verify the path points to a valid OptiX SDK installation")
endif()

set(CMAKE_MODULE_PATH
"${OptiX_INSTALL_DIR}/SDK/CMake"
${CMAKE_MODULE_PATH})
message("CMAKE_MODULE_PATH = " "${CMAKE_MODULE_PATH}")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(TBB CONFIG REQUIRED)
find_package(embree 3.0 REQUIRED)
find_package(lz4 CONFIG REQUIRED)

find_package(Vulkan)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanUtilityLibraries CONFIG REQUIRED)
# Still need this for driver API...
find_package(CUDAToolkit)

# Slang: a pinned release, downloaded at configure time into the build folder.
include(FetchContent)
FetchContent_Declare(slang_release
  URL https://github.com/shader-slang/slang/releases/download/v2026.16/slang-2026.16-windows-x86_64.zip
  URL_HASH SHA256=7fa1e69d68706ed18cc679270bc3a2e4a3f7400d9f7bf393564fad3b3bc03e25
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(slang_release)
find_package(slang 2026.16 REQUIRED PATHS ${slang_release_SOURCE_DIR}/cmake NO_DEFAULT_PATH)
find_package(tinyply CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)

find_package(OptiX REQUIRED)

##############################################################################

set(GSR_CORE_INCLUDE_DIRS
  src/ks/deps/cxxopts/include
  src/ks/deps/stb
  src/ks/deps/tinyexr
  src/ks/deps/tinygltf
  src/ks/deps/tomlplusplus
  src/ks/deps/spdlog/include
  src/ks/deps/imgui/
  src/ks/deps/
  "${OptiX_INCLUDE}"
)

set(KS_SHADER_DIR ${CMAKE_SOURCE_DIR}/src/ks/gpu/shaders)
set(GSR_SHADER_DIR ${CMAKE_SOURCE_DIR}/src/shaders)

set(GSR_COMPILE_DEFS
  -DVK_NO_PROTOTYPES
  -DPPK_ASSERT_ENABLED=1
  -DDATA_DIR=\"${CMAKE_SOURCE_DIR}/data/\"
  -DKS_SHADER_DIR=\"${KS_SHADER_DIR}\"
  -DSHADER_DIR=\"${GSR_SHADER_DIR}\"
)

set(GSR_CORE_LIBS
  Eigen3::Eigen
  TBB::tbb
  embree
  lz4::lz4
  Vulkan::Vulkan
  GPUOpen::VulkanMemoryAllocator
  glfw
  volk::volk_headers
  Vulkan::UtilityHeaders
  tinyply
  slang::slang
  nlohmann_json::nlohmann_json
  CUDA::cuda_driver # Still need to explicitly link to driver API...
)

set(KS_CORE_SRC
  src/ks/assertion.h
  src/ks/assertion.cpp
  src/ks/maths.h
  src/ks/aabb.h
  src/ks/barray.h
  src/ks/basic_assets.h
  src/ks/basic_assets.cpp
  src/ks/bsdf.h
  src/ks/bsdf.cpp
  src/ks/principled_bsdf.h
  src/ks/principled_bsdf.cpp
  src/ks/camera.h
  src/ks/camera.cpp
  src/ks/config.h
  src/ks/config.cpp
  src/ks/distrib.h
  src/ks/distrib.cpp
  src/ks/embree_util.h
  src/ks/embree_util.cpp
  src/ks/file_util.h
  src/ks/geometry.h
  src/ks/geometry.cpp
  src/ks/hash.h
  src/ks/keyframe.h
  src/ks/keyframe.cpp
  src/ks/light.h
  src/ks/light.cpp
  src/ks/log_util.h
  src/ks/log_util.cpp
  src/ks/memory_util.h
  src/ks/memory_util.cpp
  src/ks/nee.h
  src/ks/normal_map.h
  src/ks/normal_map.cpp
  src/ks/parallel.h
  src/ks/parallel.cpp
  src/ks/render_target.h
  src/ks/render_target.cpp
  src/ks/tonemap.h
  src/ks/tonemap.cpp
  src/ks/texture.h
  src/ks/texture.cpp
  src/ks/ray.h
  src/ks/ray.cpp
  src/ks/rng.h
  src/ks/image_util.h
  src/ks/image_util.cpp
  src/ks/sobol.h
  src/ks/sobol.cpp
  src/ks/sat.h
  #
  src/ks/gpu/ksvk.h
  src/ks/gpu/ksvk.cpp
  src/ks/gpu/light.h
  src/ks/gpu/light.cpp
  src/ks/gpu/vk_cuda_interop.h
  src/ks/gpu/vk_cuda_interop.cpp
  src/ks/cuda/api_error.h
  src/ks/cuda/basic.cuh
  src/ks/cuda/vecmath.cuh
  src/ks/cuda/vecmath.cu
  src/ks/cuda/aabb.cuh
  src/ks/cuda/memory_low_level.h
  src/ks/cuda/memory_low_level.cpp
)

set(IMGUI_SRC
  src/ks/deps/imgui/imconfig.h
  src/ks/deps/imgui/imgui.h
  src/ks/deps/imgui/imgui.cpp
  src/ks/deps/imgui/imgui_demo.cpp
  src/ks/deps/imgui/imgui_draw.cpp
  src/ks/deps/imgui/imgui_internal.h
  src/ks/deps/imgui/imgui_tables.cpp
  src/ks/deps/imgui/imgui_widgets.cpp
  src/ks/deps/imgui/backends/imgui_impl_glfw.h
  src/ks/deps/imgui/backends/imgui_impl_glfw.cpp
  src/ks/deps/imgui/backends/imgui_impl_vulkan.h
  src/ks/deps/imgui/backends/imgui_impl_vulkan.cpp
)

set(GSR_CORE_SRC
  src/main.cpp
  src/tasks.h
  src/core_tasks.cpp
  src/extra_tasks.cpp # extra tasks; an empty stub in the public release
  src/gpu_runtime.h
  src/gpu_runtime.cpp
  src/gaussian.h
  src/gaussian.cpp
  src/gaussian_decode_stats.h
  src/gaussian_render_profile.h
  src/sggx.h
  src/sggx.cpp
  src/gaussian_material.h
  src/gaussian_material.cpp
  src/gaussian_compress.h
  src/gaussian_compress.cpp
  src/gaussian_gpu.h
  src/gaussian_gpu.cpp
  src/gaussian_gpu_interactive.cpp
  src/hybrid_kd_tree.h
  src/hybrid_kd_tree.cu
  src/optix_denoiser.h
  src/optix_function_table.cpp
  src/offline_denoiser_wrapper.h
  src/offline_denoiser_wrapper.cpp
)

# Adds the gsr executable with the core sources, include directories, options and libraries. The caller can add more
# sources and libraries to it.
function(gsr_add_executable target)
  add_executable(${target})
  target_sources(${target} PRIVATE ${KS_CORE_SRC} ${IMGUI_SRC} ${GSR_CORE_SRC})

  target_compile_features(${target} PRIVATE cxx_std_20)
  target_include_directories(${target} PRIVATE ${GSR_CORE_INCLUDE_DIRS})

  # NOTE: for CUDA debugger in debug. This will affect performance for debug build.
  # target_compile_options(${target} PRIVATE "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
  if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP /bigobj>)
    # The static CUDA runtime (cudart_static.lib, cudadevrt.lib) asks for the static CRT, but everything else uses
    # the DLL CRT (/MD). Don't link both (LNK4098).
    target_link_options(${target} PRIVATE /NODEFAULTLIB:libcmt.lib)
  endif()
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${GSR_COMPILE_DEFS}>)
  # Allow device lambdas
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

  target_link_libraries(${target} PRIVATE ${GSR_CORE_LIBS})
  set_target_properties(${target} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )

  # Windows: manually copy dlls to executable folder
  if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    # slang: slang.dll loads the compiler from slang-compiler.dll
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${slang_release_SOURCE_DIR}/bin/slang.dll
        ${slang_release_SOURCE_DIR}/bin/slang-compiler.dll
        $<TARGET_FILE_DIR:${target}>
    )
  endif()
endfunction()
