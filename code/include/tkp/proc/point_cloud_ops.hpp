#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/terrain/terrain_map.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tkp {

struct TriangleMesh {
  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3f> normals;
  std::vector<Eigen::Vector3f> colors;  // RGB in [0, 1]
  std::vector<std::uint32_t> indices;   // 3 indices per triangle
};

enum class VoxelMode {
  Centroid,
  LowestZ
};

// 1. Fast spatial-hash 3D voxel downsampling (pure C++17, zero PCL).
std::vector<OctreeVertex> voxelDownsample(
    const std::vector<OctreeVertex>& input,
    float voxel_size_m,
    VoxelMode mode = VoxelMode::Centroid);

// 2. OpenMP-parallel 3D surface normal estimation (PCA or robust LMedS+PCA) via spatial hashing.
//    Stores packed snorm8 normals into vertices and writes local curvature/roughness to scalar.
void estimateNormals3D(
    std::vector<OctreeVertex>& vertices,
    float search_radius_m = 0.60f,
    bool robust_lmeds = true,
    const std::function<void(float)>& progress_cb = nullptr);

// 3a. Geometric ground / canopy / vertical-obstacle / roof segmentation using TerrainMap.
//     Writes class into v.cls (1=Ground, 4=Overhang/Canopy, 6=VerticalObstacle/Roof) and slope (deg) to v.scalar.
void segmentGroundAndObstacles(
    std::vector<OctreeVertex>& vertices,
    double grid_resolution_m = 0.50,
    bool filter_disconnected_roofs = true,
    const std::function<void(float)>& progress_cb = nullptr);

// 3b. Iterative multi-plane RANSAC segmentation (assigns plane IDs 1..max_planes to v.cls & v.scalar).
int segmentRansacPlanes(
    std::vector<OctreeVertex>& vertices,
    float distance_threshold_m = 0.12f,
    int max_planes = 8,
    int iterations_per_plane = 400,
    std::size_t min_inliers = 250);

// 3c. Spatial-hash Euclidean obstacle/object clustering (assigns cluster IDs to v.cls & v.scalar).
int segmentEuclideanClusters(
    std::vector<OctreeVertex>& vertices,
    float cluster_tolerance_m = 0.60f,
    std::size_t min_cluster_size = 50,
    bool only_obstacles = false);

// 4a. Fast 2.5D terrain triangle mesh from TerrainMap (excludes vertical walls/roofs).
TriangleMesh reconstructTerrainMesh25D(
    const TerrainMap& terrain,
    double max_edge_jump_m = 0.80);

// 4b. Pure C++17 Screened Poisson Surface Reconstruction (Kazhdan & Hoppe 2013):
//     Solves sparse SPD system (-Delta + alpha * M) chi = +div(V) via Eigen::ConjugateGradient
//     on an active narrow band around oriented points, then extracts triangle mesh via Marching Cubes.
TriangleMesh reconstructPoissonMesh3D(
    const std::vector<OctreeVertex>& oriented_vertices,
    int max_grid_dim = 64,
    float screening_alpha = 2.0f,
    int band_voxels = 4,
    const std::function<void(float)>& progress_cb = nullptr);

// Saves a TriangleMesh to standard Wavefront .obj format.
bool saveMeshObj(const TriangleMesh& mesh, const std::string& obj_path);

// ============================================================================
// 5. Virtual Construction Cone Gravity Drop & Seeded Surfel Region Growing
// ============================================================================

struct ConeDropOptions {
  float cone_radius_m = 0.65f;
  float vertical_band_m = 0.40f;
  float min_clearance_z_m = 0.35f;
  float max_clearance_z_m = 5.0f;
  std::size_t min_support_points = 5;
  bool snap_to_lowest_ground = true;  // Drops through tree canopy to ground below click
};

struct ConeLandingResult {
  bool landed = false;
  Eigen::Vector3f position = Eigen::Vector3f::Zero();
  Eigen::Vector3f normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  float slope_deg = 0.0f;
  float roughness_m = 0.0f;
  float overhead_clearance_m = std::numeric_limits<float>::infinity();
  std::size_t support_points = 0;
};

// Drops a virtual construction cone vertically at (click_x, click_y) onto the local ground plane
// estimated via robust LMedS+PCA over a cylindrical support column.
ConeLandingResult dropConstructionCone(
    const std::vector<OctreeVertex>& points,
    float click_x,
    float click_y,
    float click_z,
    const ConeDropOptions& opts = ConeDropOptions{});

// Fast out-of-core variant querying only the narrow vertical column from a .tkoc OctreeStore.
ConeLandingResult dropConstructionConeOnOctree(
    const OctreeStore& store,
    float click_x,
    float click_y,
    float click_z,
    const ConeDropOptions& opts = ConeDropOptions{});

struct GroundGrowOptions {
  float surfel_cell_m = 0.50f;
  float layer_z_gap_m = 1.20f;
  float max_step_m = 0.15f;           // Max tangent-plane deviation |n_p . (c_q - c_p)|
  float max_normal_diff_deg = 18.0f;  // Max angle between neighboring surfel normals
  float max_slope_deg = 25.0f;        // Max absolute surfel inclination
  float max_roughness_m = 0.08f;      // Max plane-fit RMS residual (rejects foliage/hedges)
  int gap_bridge_cells = 1;           // 1 = 8-neighbors, 2 = bridge 1-cell scan shadows
  std::size_t min_surfel_points = 3;
  bool export_surfel_mesh = true;
};

struct GroundGrowResult {
  std::size_t total_surfels = 0;
  std::size_t reachable_surfels = 0;
  std::size_t reachable_points = 0;
  bool goal_reached = false;
  float grown_area_m2 = 0.0f;
  TriangleMesh manifold_mesh;
};

// Multi-layer 3D surfel seeded region growing from Start (and optional Goal connectivity check).
// Labels vertices: cls=1 (reachable drivable ground), cls=4 (overhead canopy above reached ground),
// cls=6 (unreachable obstacle/wall/roof), and writes geodesic distance (m) into v.scalar.
GroundGrowResult growDrivableGroundFromSeeds(
    std::vector<OctreeVertex>& vertices,
    const std::vector<Eigen::Vector3f>& seeds,
    bool has_goal = false,
    const Eigen::Vector3f& goal_pos = Eigen::Vector3f::Zero(),
    const GroundGrowOptions& opts = GroundGrowOptions{},
    const std::function<void(float)>& progress_cb = nullptr);

}  // namespace tkp

