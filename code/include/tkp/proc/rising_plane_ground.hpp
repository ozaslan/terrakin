#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/point_cloud_ops.hpp"
#include "tkp/terrain/terrain_map.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <vector>

namespace tkp {

struct RisingPlaneOptions {
  // Finest-scale geometry (when num_scales > 1, coarse levels scale dyadically by 2^s):
  // Default 3-scale pyramid: (h=2.0m, L=16m) -> (h=1.0m, L=8m) -> (h=0.5m, L=4m) -> raw polish.
  int num_scales = 3;                     // 1 = single-scale, 2..4 = coarse-to-fine scale-space pyramid
  float tile_size_m = 4.0f;               // Finest-level tile side length L_0 (m)
  float overlap_ratio = 0.50f;            // Overlap between adjacent tiles in [0.0, 0.75]
  float subcell_size_m = 0.50f;           // Finest-level stratified voxel size h_0 (m)
  float subcell_cluster_band_m = 0.15f;   // Vertical clustering thickness inside each sub-cell (m)
  float subcell_sat_points = 3.0f;        // Point count saturating one sub-cell's support to 1.0
  float upward_lift_ratio = 0.25f;        // Upward pressure fraction p_up in (0.02, 0.48)
  float contact_stiffness_band_m = 0.04f; // Elastic contact ramp width delta_c (m)
  float max_slope_deg = 30.0f;            // Maximum rigid plane tilt angle (deg)
  int min_active_subcells = 6;            // Minimum occupied sub-cells for a valid tile plane
  int max_solver_iters = 60;              // Max damped force-torque equilibrium iterations per tile
  bool refine_inlier_plane = true;        // Zero-bias least-squares polish on contact support band

  // Scale-space coarse-to-fine propagation & final unvoxelized raw-point polish
  float pyramid_corridor_factor = 0.25f;  // Scale-adaptive capture band: factor * L_s * tan(theta_max) + 0.35m
  bool raw_point_polish = true;           // Final O(N) area-balanced raw-point least-squares polish (zero voxel bias)
  float raw_polish_band_m = 0.20f;        // Base |z - z_fine| band for raw points entering final polish
  bool recenter_ground_mode = true;       // Valley-guarded symmetric mode/mean recentering + local sigma_z estimation
  float max_recenter_shift_m = 0.35f;     // Maximum upward shift (m) from min-z anchor during ground mode recentering

  // Neighbor consistency pass to bridge tiles trapped entirely on dense canopy or flat roofs
  bool bridge_elevated_tiles = true;
  float max_tile_jump_m = 0.75f;          // Slope-invariant elevation jump threshold vs lower neighbors
  int tile_relax_iters = 4;

  // Overlapping tile blending & point classification thresholds
  float blend_lower_sigma_m = 0.25f;      // Gaussian lower-envelope gate across overlapping tiles
  float ground_band_m = 0.22f;            // Max height above ground z_g for Ground (cls=1)
  float below_ground_tol_m = 0.20f;       // Max depth below z_g for Ground; deeper -> Outlier (cls=0)
  float canopy_height_m = 2.00f;          // Height above ground separating Obstacle (cls=6) & Canopy (cls=4)
  bool write_ground_normals = true;       // Pack blended ground normal into ground vertices
  bool scalar_is_height = true;           // true: v.scalar = height_above_ground; false: slope_deg
};

// One support contact point in double precision (used internally and exposed for exact verification).
struct RisingSupportContact {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double weight = 1.0;        // Support resistance capacity w_i in (0, 1]
  std::uint32_t cell_id = 0;  // Active sub-cell index within the tile
};

struct RisingActiveCell {
  double x = 0.0;
  double y = 0.0;
  double lift_weight = 1.0;   // Maximum support capacity of this active sub-cell
};

// Converged rigid plane z(x, y) = c + a * (x - cx) + b * (y - cy) for one overlapping XY tile.
struct RisingTilePlane {
  int tx = 0;
  int ty = 0;
  bool valid = false;
  bool was_bridged = false;   // true if inherited from coarse prior or lower ground neighbors
  bool was_raw_polished = false;
  double cx = 0.0;            // Tile geometric center X (m)
  double cy = 0.0;            // Tile geometric center Y (m)
  double half_size = 2.0;     // L / 2 (m)
  double a = 0.0;             // dz/dx
  double b = 0.0;             // dz/dy
  double c = 0.0;             // Plane height at (cx, cy) (m)
  float slope_deg = 0.0f;
  float contact_rms_m = 0.0f;
  float ground_sigma_m = 0.03f;       // Local robust vertical noise std (m) of the recentered ground slab
  float ground_upper_90_m = 0.05f;    // Local 90th-percentile upper ground noise extent above plane (m)
  float support_ratio = 0.0f;
  int active_subcells = 0;
  int inlier_subcells = 0;
  int solver_iters = 0;
  float active_xmin = 0.0f;
  float active_xmax = 0.0f;
  float active_ymin = 0.0f;
  float active_ymax = 0.0f;

  double evalZ(double x, double y) const {
    return c + a * (x - cx) + b * (y - cy);
  }

  Eigen::Vector3d normal() const {
    return Eigen::Vector3d(-a, -b, 1.0).normalized();
  }
};

struct RisingPlaneLevelSummary {
  int scale_idx = 0;          // 0 = finest, num_scales-1 = coarsest
  float tile_size_m = 4.0f;
  float subcell_size_m = 0.5f;
  float corridor_up_m = 0.0f;
  int tiles_x = 0;
  int tiles_y = 0;
  std::size_t valid_tiles = 0;
  std::size_t bridged_tiles = 0;
  std::size_t gated_points = 0;
  double total_ms = 0.0;
};

struct RisingPlaneResult {
  RisingPlaneOptions options;
  double grid_x0 = 0.0;       // Origin (left-bottom) of finest tile (0, 0)
  double grid_y0 = 0.0;
  double tile_size_m = 4.0;
  double stride_m = 2.0;
  int tiles_x = 0;
  int tiles_y = 0;
  std::vector<RisingTilePlane> tiles;  // Row-major: ty * tiles_x + tx
  std::vector<RisingPlaneLevelSummary> pyramid_levels;

  std::size_t total_points = 0;
  std::size_t ground_points = 0;
  std::size_t obstacle_points = 0;
  std::size_t canopy_points = 0;
  std::size_t underground_points = 0;
  std::size_t uncovered_points = 0;
  std::size_t valid_tiles = 0;
  std::size_t bridged_tiles = 0;
  std::size_t raw_polished_tiles = 0;
  double mean_slope_deg = 0.0;
  double max_slope_deg = 0.0;
  double mean_contact_rms_m = 0.0;
  double mean_ground_sigma_m = 0.0;
  double binning_ms = 0.0;
  double solve_ms = 0.0;
  double raw_polish_ms = 0.0;
  double classify_ms = 0.0;

  // Evaluates the C1-blended continuous ground elevation and unit normal at (x, y).
  // Returns false if no valid tile covers (x, y).
  bool evaluateGround(double x, double y, double& out_z, Eigen::Vector3d& out_normal) const;

  // Evaluates C1-blended ground elevation, normal, local vertical ground-slab noise std (sigma_z),
  // 90th-percentile upper noise envelope (upper_noise_m), and whether the location lies on a bridged interior.
  bool evaluateGroundWithUncertainty(
      double x,
      double y,
      double& out_z,
      Eigen::Vector3d& out_normal,
      double& out_sigma_z,
      double& out_upper_noise_m,
      bool* out_is_bridged = nullptr) const;
};

// Solves the exact rising rigid support plane force+torque equilibrium for a single tile
// in double precision. Exposed for mathematical precision unit tests (residual < 1e-15).
RisingTilePlane solveSingleRisingTile(
    double tile_cx,
    double tile_cy,
    double half_size,
    const std::vector<RisingActiveCell>& active_cells,
    const std::vector<RisingSupportContact>& contacts,
    const RisingPlaneOptions& opts = RisingPlaneOptions{},
    bool has_warm_start = false,
    double warm_c_at_center = 0.0,
    double warm_a = 0.0,
    double warm_b = 0.0);

// Classifies an arbitrary point cloud using an already-solved RisingPlaneResult.
void classifyPointsWithRisingPlanes(
    const RisingPlaneResult& result,
    std::vector<OctreeVertex>& vertices,
    std::size_t* out_ground = nullptr,
    std::size_t* out_obstacle = nullptr,
    std::size_t* out_canopy = nullptr,
    std::size_t* out_underground = nullptr,
    std::size_t* out_uncovered = nullptr);

// Options for filtering points by signed height relative to a fitted ground surface.
struct HeightBandFilterOptions {
  float min_height_m = 0.30f;          // Lower height threshold above ground surface (m), e.g. 0.30 m = 30 cm
  float max_height_m = 2.30f;          // Upper height threshold above ground surface (m), e.g. 2.30 m = 230 cm
  bool invert = false;                 // false: keep points inside [min, max]; true: keep points outside
  bool use_normal_distance = false;    // false: vertical dz = z - z_g(x,y); true: perpendicular clearance dz * n_g.z
  bool write_height_scalar = true;     // Store exact signed height above surface (m) in v.scalar
};

struct HeightBandFilterStats {
  std::size_t input_points = 0;
  std::size_t kept_points = 0;
  std::size_t below_points = 0;
  std::size_t above_points = 0;
  std::size_t uncovered_points = 0;
  double elapsed_ms = 0.0;
};

// Filters a point cloud by signed height relative to a converged RisingPlaneResult surface.
// OpenMP-parallel, deterministic order-preserving, zero external dependencies.
std::vector<OctreeVertex> filterPointsByHeightAboveSurface(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const HeightBandFilterOptions& opts = HeightBandFilterOptions{},
    HeightBandFilterStats* out_stats = nullptr);

// Runs Multi-Scale Scale-Space Rising Rigid Support Planes (+ optional raw-point polish)
// on an in-memory point cloud (OpenMP parallel).
// Classifies each vertex: cls=1 (Ground), cls=6 (Obstacle), cls=4 (Canopy), cls=0 (Underground/Uncovered).
RisingPlaneResult segmentRisingRigidPlanes(
    std::vector<OctreeVertex>& vertices,
    const RisingPlaneOptions& opts = RisingPlaneOptions{},
    const std::function<void(float)>& progress_cb = nullptr);

// Streaming out-of-core variant that fits the multi-scale tile planes (+ raw polish) over ALL
// points in an OctreeStore without keeping full 24-byte OctreeVertex duplicates in memory.
RisingPlaneResult fitRisingRigidPlanesOnOctree(
    const OctreeStore& store,
    const RisingPlaneOptions& opts = RisingPlaneOptions{},
    const std::function<void(float)>& progress_cb = nullptr);

// Builds a 3D TriangleMesh displaying each converged rigid tile plane as a slightly inset
// tilted quad colored by local slope angle (emerald -> amber -> crimson; bridged tiles in cyan).
TriangleMesh buildRisingTilePlanesMesh(
    const RisingPlaneResult& result,
    float inset_ratio = 0.06f);

// Builds a seamless C1 continuous blended ground surface TriangleMesh on a regular XY grid.
TriangleMesh buildRisingBlendedGroundMesh(
    const RisingPlaneResult& result,
    float grid_step_m = 0.80f,
    float max_edge_jump_m = 1.20f);

// Per-cell traversability / No-Go classification derived from a recentered RisingPlaneResult.
enum class NoGoCellState : std::uint8_t {
  Unknown = 0,       // Outside surface coverage
  Traversable = 1,   // Clear drivable ground
  Obstacle = 2,      // Verified 3D collision obstacle in vehicle height corridor
  SteepSlope = 3,    // Ground slope exceeds max_traversable_slope_deg
  Occluded = 4,      // Unobserved bridged interior (building interior / opaque bush)
  Inflated = 5       // Within robot_inflation_radius_m safety halo of a No-Go cell
};

struct NoGoZoneOptions {
  float cell_size_m = 0.25f;                // 2D No-Go grid resolution (m)
  float min_obstacle_height_m = 0.30f;      // Base obstacle corridor floor above ground (m)
  float max_obstacle_height_m = 2.30f;      // Vehicle roof clearance ceiling above ground (m)
  bool use_normal_distance = false;         // false: vertical dz; true: perpendicular clearance dz * n_g.z
  bool use_adaptive_noise_floor = true;     // Lift obstacle floor above local ground-slab noise envelope
  float noise_floor_scale = 1.25f;          // Adaptive floor = max(min_h, scale * ground_upper_90 + 0.05 m)
  float min_vertical_span_m = 0.20f;        // Min vertical obstacle rise/span above floor (rejects flat road tails)
  int min_points_per_cell = 3;              // Min corridor points per 2D cell
  int min_cluster_cells = 3;                // Prune isolated obstacle flecks smaller than N connected cells
  int morph_close_radius = 1;               // Fill tiny 1-cell shadow pinholes inside dense obstacles
  float max_traversable_slope_deg = 24.0f;  // Steep-slope No-Go limit (deg)
  bool mark_bridged_occluded = false;       // Mark unobserved bridged interiors as Occluded No-Go
  float robot_inflation_radius_m = 0.60f;   // Vehicle safety inflation halo radius (m, 0 = disabled)
};

struct NoGoZoneMap {
  NoGoZoneOptions options;
  double origin_x = 0.0;
  double origin_y = 0.0;
  double cell_size_m = 0.25;
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> state;          // NoGoCellState per cell (row-major gy * width + gx)
  std::vector<float> ground_z;              // Ground elevation at cell center (m)
  std::vector<float> ground_sigma;          // Local ground noise sigma_z (m)
  std::vector<float> obstacle_top_h;        // Max verified obstacle height above ground (m)
  std::vector<float> clearance_edt_m;       // Exact Euclidean distance to nearest hard No-Go cell (m)

  std::size_t traversable_cells = 0;
  std::size_t obstacle_cells = 0;
  std::size_t steep_cells = 0;
  std::size_t occluded_cells = 0;
  std::size_t inflated_cells = 0;
  std::size_t verified_obstacle_points = 0;
  double traversable_area_m2 = 0.0;
  double nogo_area_m2 = 0.0;
  double elapsed_ms = 0.0;

  bool worldToGrid(double wx, double wy, int& gx, int& gy) const;
  NoGoCellState stateAt(int gx, int gy) const;
};

// Builds a thickness-aware, vertically verified 2D/3D No-Go Zone & Obstacle Map from a converged
// RisingPlaneResult and point cloud. Optionally outputs the surviving verified obstacle point cloud.
NoGoZoneMap buildNoGoZoneMap(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const NoGoZoneOptions& opts = NoGoZoneOptions{},
    std::vector<OctreeVertex>* out_verified_obstacle_cloud = nullptr);

// Builds a 3D TriangleMesh draping the No-Go zones conformally over the ground surface:
//   Crimson = Verified Obstacle, Orange = Steep Slope, Violet = Occluded, Amber = Safety Halo.
TriangleMesh buildNoGoZoneMesh(
    const NoGoZoneMap& nogo,
    bool include_inflated = true,
    bool include_traversable = false,
    float z_lift_m = 0.06f);

struct RisingTerrainMapOptions {
  double resolution_m = 0.50;             // Output TerrainMap grid resolution (m)
  double min_obstacle_height_m = 0.25;    // Base obstacle corridor floor above ground (m)
  double vertical_obstacle_max_m = 2.00;  // Vertical obstacle upper bound; higher points are canopy (m)
  double max_overhead_check_m = 5.00;     // Overhead canopy clearance inspection ceiling (m)
  bool use_adaptive_noise_floor = true;   // Lift obstacle floor using local ground_upper_90 + 0.05 m
  double noise_floor_scale = 1.25;        // Multiplier on local ground_upper_90
  double min_vertical_span_m = 0.18;      // Min vertical obstacle rise/span inside corridor (m)
  std::uint32_t min_obstacle_points = 3;  // Min corridor points per cell to verify an obstacle
  std::uint32_t min_canopy_points = 2;    // Min overhead points per cell to establish canopy ceiling
  int min_obstacle_cluster_cells = 2;     // Prune isolated obstacle flecks smaller than N cells
  bool mark_bridged_as_obstacle = true;   // Mark unobserved bridged interiors (buildings/dense bush) as obstacles
  bool compensate_sensor_noise = true;    // Quadrature-deconvolve scan-wide LiDAR Z-jitter from physical cell roughness
};

// Bridges a converged RisingPlaneResult (+ point cloud + optional precomputed NoGoZoneMap)
// directly into a kinodynamic-ready TerrainMap carrying C1 elevation, exact surface normals,
// local ground-slab noise roughness (sigma_z), slope-compensated step height, verified vertical
// obstacles, and per-cell overhead canopy clearance for heterogeneous vehicle heights.
TerrainMap buildTerrainMapFromRisingSurface(
    const RisingPlaneResult& surface,
    const std::vector<OctreeVertex>& vertices,
    const RisingTerrainMapOptions& opts = RisingTerrainMapOptions{},
    const NoGoZoneMap* optional_nogo = nullptr);

}  // namespace tkp
