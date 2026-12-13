#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/point_cloud_ops.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tkp {

enum class BevChannel : int {
  Rgb = 0,
  GroundElevation = 1,
  TopElevation = 2,
  OverheadClearance = 3,
  SurfaceNormal = 4,
  SlopeDeg = 5,
  Roughness = 6,
  DepthEdge = 7,
  NormalEdge = 8,
  CombinedEdge = 9,
  EdtClearance = 10,
  DrivableMask = 11,
  Count = 12
};

std::string bevChannelName(BevChannel ch);

struct OrthoBevOptions {
  float gsd_m = 0.25f;                  // Metric pixel resolution (m/pixel)
  int max_grid_dim = 1600;              // Safety cap on max(width, height)
  int hole_fill_iters = 2;              // Masked 3x3 hole-filling iterations (invalid pixels only)
  bool bilateral_smooth = true;         // Edge-preserving bilateral filter on Z_ground
  float bilateral_sigma_z = 0.08f;      // Vertical range sigma (m) preserving curbs >= 10 cm
  float depth_edge_thresh_m = 0.12f;    // Tangent-plane step discontinuity threshold (m)
  float normal_edge_thresh_deg = 18.0f; // Angular normal discontinuity threshold (deg)
  float max_slope_deg = 25.0f;          // Absolute slope barrier threshold (deg)
  float max_roughness_m = 0.08f;        // Local roughness barrier threshold (m)
  int morph_close_radius = 1;           // Morphological closing radius on barrier mask (0..3 px)
  int morph_open_radius = 0;            // Morphological opening radius on barrier mask (0..2 px)
  int road_close_radius = 2;            // Geometry-gated morphological closing on drivable road mask (0..5 px)
  float max_enclosed_hole_area_m2 = 4.0f;  // Max enclosed interior road hole area to fill safely (m^2, 0=off)
  float road_close_max_dz_m = 0.12f;    // Elevation continuity safety gate (m) protecting curbs/islands
  float vehicle_clearance_m = 1.0f;     // Reference half-width for corridor highlighting in EDT
};

struct OrthoBevStack {
  int width = 0;
  int height = 0;
  float gsd_m = 0.25f;
  float origin_x = 0.0f;   // World X of pixel (0, 0) left edge
  float origin_y = 0.0f;   // World Y of pixel (0, 0) bottom edge (row 0 = south, row H-1 = north)
  float z_min = 0.0f;
  float z_max = 1.0f;
  float max_edt_m = 1.0f;

  // Per-pixel flat arrays of size (width * height), index = iy * width + ix
  std::vector<std::uint8_t> orig_valid;
  std::vector<std::uint8_t> raw_valid;          // Pre-closing valid mask (preserved for fast re-seeding)
  std::vector<std::uint8_t> valid;
  std::vector<std::uint8_t> solid_vertical_obs;
  std::vector<std::uint8_t> rgb;                // 3 * W * H
  std::vector<float> z_ground;                  // float32 meters
  std::vector<float> z_top;                     // float32 meters
  std::vector<float> overhead_clearance;        // float32 meters (+inf = open sky)
  std::vector<float> normal_xyz;                // 3 * W * H unit upward normals
  std::vector<float> slope_deg;                 // float32 degrees
  std::vector<float> roughness;                 // float32 meters
  std::vector<float> depth_edge;                // float32 tangent-plane step jump (m)
  std::vector<float> normal_edge;               // float32 max neighbor normal angle (deg)
  std::vector<float> combined_edge;             // float32 normalized edge score [0, 1+]
  std::vector<std::uint8_t> raw_barrier_mask;   // Pre-closing barrier mask (preserved for fast re-seeding)
  std::vector<std::uint8_t> barrier_mask;       // 1 = barrier / edge / wall / invalid (updated after road closing)
  std::vector<float> edt_clearance;             // Exact Euclidean distance to nearest barrier (m)
  std::vector<std::uint8_t> drivable_mask;      // 0 = barrier, 1 = disconnected flat/roof, 2 = reachable road
  std::vector<float> wave_dist_m;               // 2D geodesic wave distance from start seed (m)

  // Persisted road-closing configuration (reused automatically during interactive 2D re-seeding)
  int road_close_radius = 2;
  float max_enclosed_hole_area_m2 = 4.0f;
  float road_close_max_dz_m = 0.12f;
  float max_slope_deg = 25.0f;

  // Summary statistics
  bool has_start_seed = false;
  Eigen::Vector2f start_xy = Eigen::Vector2f::Zero();
  bool has_goal = false;
  Eigen::Vector2f goal_xy = Eigen::Vector2f::Zero();
  bool goal_reached = false;
  float reachable_area_m2 = 0.0f;
  std::size_t reachable_pixels = 0;
  std::size_t closed_hole_pixels = 0;
  bool edt_modified_by_close = false;

  bool empty() const { return width <= 0 || height <= 0; }
  std::size_t size() const { return static_cast<std::size_t>(width) * static_cast<std::size_t>(height); }
  bool inBounds(int ix, int iy) const { return ix >= 0 && ix < width && iy >= 0 && iy < height; }
  bool worldToPixel(float wx, float wy, int& ix, int& iy) const;
  Eigen::Vector2f pixelToWorld(int ix, int iy) const;
};

// Builds the full float32 multi-channel orthographic BEV image stack from a 3D point cloud
// and executes masked hole-fill, bilateral smoothing, GPU-equivalent orthographic normals,
// tangent-plane depth edges, normal angular edges, morphological filtering, exact O(H*W) EDT,
// and optional 2D seeded flood-fill from Start (checking Goal reachability).
OrthoBevStack buildOrthoBevStack(
    const std::vector<OctreeVertex>& vertices,
    const OrthoBevOptions& opts = OrthoBevOptions{},
    bool has_start = false,
    const Eigen::Vector2f& start_xy = Eigen::Vector2f::Zero(),
    bool has_goal = false,
    const Eigen::Vector2f& goal_xy = Eigen::Vector2f::Zero(),
    const std::function<void(float)>& progress_cb = nullptr);

// Fast re-run of ONLY the 2D seeded flood-fill (< 5 ms) when user clicks a new Start/Goal on the 2D BEV.
void runBevSeededFloodFill(
    OrthoBevStack& bev,
    bool has_start,
    const Eigen::Vector2f& start_xy,
    bool has_goal = false,
    const Eigen::Vector2f& goal_xy = Eigen::Vector2f::Zero());

// Projects 2D BEV image-processing results back onto the 3D point cloud:
//   cls = 1 (reachable drivable road), cls = 4 (overhead canopy above road), cls = 6 (barrier/roof)
//   scalar = EDT clearance (m) if scalar_is_edt else combined_edge strength.
void projectBevToPointCloud(
    const OrthoBevStack& bev,
    std::vector<OctreeVertex>& vertices,
    bool scalar_is_edt = true);

// Reconstructs a clean 3D triangle mesh from ONLY the 2D-segmented reachable drivable road pixels.
TriangleMesh extractBevDrivableMesh(
    const OrthoBevStack& bev,
    bool only_reachable_if_seeded = true,
    float max_edge_jump_m = 0.50f);

// Renders any BEV channel into an 8-bit RGB buffer (top-down row 0 = north for direct QImage display).
void renderBevChannelRgb8(
    const OrthoBevStack& bev,
    BevChannel channel,
    std::vector<std::uint8_t>& out_rgb,
    bool overlay_markers = true);

}  // namespace tkp

