cmake_minimum_required(VERSION 3.18)
project(terrain_kinodynamic_planning VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TKP_BUILD_TESTS "Build unit tests" ON)
option(TKP_BUILD_STUDIO "Build Qt5/OpenGL Point Cloud Studio (tkp_studio)" ON)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(OpenMP)
find_package(nanoflann QUIET)
find_package(Threads REQUIRED)

add_library(tkp_core STATIC
  src/io/point_cloud_io.cpp
  src/terrain/terrain_map.cpp
  src/vehicle/vehicle_model.cpp
  src/vehicle/vehicle_library.cpp
  src/traversability/traversability_evaluator.cpp
  src/planning/kinodynamic_planner.cpp
  src/planning/hybrid_astar.cpp
)

target_include_directories(tkp_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_options(tkp_core
  PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

target_link_libraries(tkp_core
  PUBLIC
    Eigen3::Eigen
    yaml-cpp::yaml-cpp
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(tkp_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(TARGET nanoflann::nanoflann)
  target_link_libraries(tkp_core PUBLIC nanoflann::nanoflann)
  target_compile_definitions(tkp_core PUBLIC TKP_HAS_NANOFLANN=1)
endif()

# Out-of-core LOD Octree store (.tkoc)
add_library(tkp_octree STATIC
  src/octree/octree_store.cpp
)
target_link_libraries(tkp_octree PUBLIC tkp_core Threads::Threads)
target_compile_options(tkp_octree PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)

# Pure C++17 Point Cloud Processing, Orthographic BEV & Synthetic City Engine (Zero PCL / Zero OpenCV)
add_library(tkp_proc STATIC
  src/proc/point_cloud_ops.cpp
  src/proc/ortho_bev.cpp
  src/proc/synthetic_city.cpp
  src/proc/rising_plane_ground.cpp
  src/proc/swept_volume_audit.cpp
  src/proc/recipe_campaign.cpp
)
target_link_libraries(tkp_proc PUBLIC tkp_octree)
target_compile_options(tkp_proc PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)

# Headless CLI Planner
add_executable(tkp_cli src/main.cpp)
target_link_libraries(tkp_cli PRIVATE tkp_core)
target_compile_options(tkp_cli PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
set_target_properties(tkp_cli PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Native C++17 PLY -> TKOC Out-of-Core Octree Indexer
add_executable(tkp_ply_to_tkoc src/octree/ply_to_tkoc_main.cpp)
target_link_libraries(tkp_ply_to_tkoc PRIVATE tkp_octree)
target_compile_options(tkp_ply_to_tkoc PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
set_target_properties(tkp_ply_to_tkoc PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Scale-Space Rising Rigid Support Plane CLI Benchmark & Semantic Evaluator
add_executable(tkp_rising_plane_bench src/proc/rising_plane_bench_main.cpp)
target_link_libraries(tkp_rising_plane_bench PRIVATE tkp_proc)
target_compile_options(tkp_rising_plane_bench PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
set_target_properties(tkp_rising_plane_bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Real-Map 5-Core-Vehicle Kinodynamic Planning Benchmark
add_executable(tkp_vehicle_plan_bench src/planning/vehicle_plan_bench_main.cpp)
target_link_libraries(tkp_vehicle_plan_bench PRIVATE tkp_proc)
target_compile_options(tkp_vehicle_plan_bench PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
set_target_properties(tkp_vehicle_plan_bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Interactive Qt5 + OpenGL 3.3 Core Point Cloud Studio
if(TKP_BUILD_STUDIO)
  find_package(Qt5 COMPONENTS Widgets OpenGL QUIET)
  find_package(OpenGL QUIET)
  if(Qt5_FOUND AND OpenGL_FOUND)
    get_filename_component(TKP_PROJECT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    add_executable(tkp_studio
      include/tkp/studio/point_cloud_viewport.hpp
      include/tkp/studio/bev_inspector.hpp
      include/tkp/studio/main_window.hpp
      include/tkp/studio/pipeline_recipe_dialog.hpp
      include/tkp/studio/preset_store.hpp
      include/tkp/studio/scene_layer_tree.hpp
      include/tkp/studio/studio_session.hpp
      include/tkp/studio/vehicle_studio_dialog.hpp
      src/studio/point_cloud_viewport.cpp
      src/studio/bev_inspector.cpp
      src/studio/pipeline_recipe_dialog.cpp
      src/studio/preset_store.cpp
      src/studio/studio_session.cpp
      src/studio/vehicle_studio_dialog.cpp
      src/studio/main_window.cpp
      src/studio/studio_main.cpp
    )
    set_target_properties(tkp_studio PROPERTIES
      AUTOMOC ON
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    target_link_libraries(tkp_studio
      PRIVATE
        tkp_proc
        Qt5::Widgets
        Qt5::OpenGL
        OpenGL::GL
    )
    target_compile_options(tkp_studio PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
    target_compile_definitions(tkp_studio
      PRIVATE
        TKP_PROJECT_ROOT="${TKP_PROJECT_ROOT_DIR}"
    )

    # Headless Qt5 + OpenGL 3.3 Core Multi-Recipe Campaign & Studio-Quality Screenshot Runner
    add_executable(tkp_recipe_campaign
      include/tkp/studio/point_cloud_viewport.hpp
      src/studio/point_cloud_viewport.cpp
      src/studio/recipe_campaign_main.cpp
    )
    set_target_properties(tkp_recipe_campaign PROPERTIES
      AUTOMOC ON
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    target_link_libraries(tkp_recipe_campaign
      PRIVATE
        tkp_proc
        Qt5::Widgets
        Qt5::OpenGL
        OpenGL::GL
    )
    target_compile_options(tkp_recipe_campaign PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
    message(STATUS "Building tkp_studio and tkp_recipe_campaign with Qt5 ${Qt5_VERSION} and OpenGL")
  else()
    message(WARNING "Qt5 Widgets/OpenGL not found; skipping tkp_studio.")
  endif()
endif()

if(TKP_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(tkp_tests
    tests/test_core.cpp
    src/studio/preset_store.cpp
    src/studio/studio_session.cpp
  )
  target_link_libraries(tkp_tests
    PRIVATE
      tkp_proc
      GTest::gtest
      GTest::gtest_main
  )
  target_compile_options(tkp_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(tkp_tests
    PRIVATE
      TKP_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config"
  )
  set_target_properties(tkp_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  include(GoogleTest)
  gtest_discover_tests(tkp_tests)

  if(TKP_BUILD_STUDIO AND Qt5_FOUND AND OpenGL_FOUND)
    add_executable(tkp_studio_tests
      include/tkp/studio/point_cloud_viewport.hpp
      include/tkp/studio/pipeline_recipe_dialog.hpp
      include/tkp/studio/scene_layer_tree.hpp
      include/tkp/studio/vehicle_studio_dialog.hpp
      src/studio/point_cloud_viewport.cpp
      src/studio/pipeline_recipe_dialog.cpp
      src/studio/preset_store.cpp
      src/studio/studio_session.cpp
      src/studio/vehicle_studio_dialog.cpp
      tests/test_studio_viewport.cpp
    )
    set_target_properties(tkp_studio_tests PROPERTIES
      AUTOMOC ON
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    target_link_libraries(tkp_studio_tests
      PRIVATE
        tkp_proc
        Qt5::Widgets
        Qt5::OpenGL
        OpenGL::GL
        GTest::gtest
    )
    target_compile_options(tkp_studio_tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME StudioViewportOffscreenTest COMMAND tkp_studio_tests)
    set_tests_properties(StudioViewportOffscreenTest PROPERTIES
      ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
    )
  endif()
endif()
