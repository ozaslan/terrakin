#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tkp {

enum class SurfaceClass : std::uint8_t {
  Unknown = 0,
  Asphalt = 1,
  Gravel = 2,
  Soil = 3,
  LowVegetation = 4,
  Rock = 5,
  Obstacle = 6
};

std::string toString(SurfaceClass surface);
SurfaceClass surfaceClassFromString(const std::string& name);

struct TerrainPoint {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  SurfaceClass surface = SurfaceClass::Unknown;
  bool is_last_return = true;
};

struct TerrainCell {
  double elevation = 0.0;
  Eigen::Vector3d normal = Eigen::Vector3d(0.0, 0.0, 1.0);
  double slope_rad = 0.0;
  double roughness = 0.0;
  double step_height = 0.0;
  double uncertainty = 1.0;
  double obstacle_height = 0.0;
  double overhead_clearance = std::numeric_limits<double>::infinity();
  bool has_vertical_obstacle = false;
  std::uint32_t point_count = 0;
  SurfaceClass surface = SurfaceClass::Unknown;
  bool valid = false;
};

struct TerrainBuildOptions {
  double resolution = 0.25;
  double patch_radius = 0.75;
  std::uint32_t min_points_for_plane = 5;
  int irls_iterations = 2;
  double outlier_mad_scale = 3.0;
  std::size_t max_patch_points = 96;

  // Real 3D UAV-LiDAR ground/canopy/building separation options.
  // Keep false by default for clean single-surface synthetic tests.
  bool filter_canopy_and_obstacles = false;
  double ground_band_height = 0.45;
  double obstacle_min_z = 0.30;
  double vertical_obstacle_max_z = 1.90;
  double max_check_height = 4.50;
  std::uint32_t min_obstacle_points = 3;

  // Filters elevated disconnected roof islands via step-continuous BFS from ground.
  bool filter_disconnected_roofs = false;
  double roof_step_connectivity_m = 0.65;
  double roof_drop_threshold_m = 2.0;
};

class TerrainMap {
 public:
  TerrainMap() = default;
  TerrainMap(int width, int height, double resolution, double origin_x, double origin_y);

  static TerrainMap buildFromPointCloud(
      const std::vector<TerrainPoint>& points,
      const TerrainBuildOptions& options = TerrainBuildOptions{});

  int width() const { return width_; }
  int height() const { return height_; }
  double resolution() const { return resolution_; }
  double originX() const { return origin_x_; }
  double originY() const { return origin_y_; }

  bool inBounds(int ix, int iy) const {
    return ix >= 0 && ix < width_ && iy >= 0 && iy < height_;
  }
  bool worldToGrid(double x, double y, int& ix, int& iy) const;
  Eigen::Vector2d gridToWorld(int ix, int iy) const;

  TerrainCell& at(int ix, int iy) {
    return cells_[static_cast<std::size_t>(iy) * static_cast<std::size_t>(width_) +
                  static_cast<std::size_t>(ix)];
  }
  const TerrainCell& at(int ix, int iy) const {
    return cells_[static_cast<std::size_t>(iy) * static_cast<std::size_t>(width_) +
                  static_cast<std::size_t>(ix)];
  }

  const std::vector<TerrainCell>& cells() const { return cells_; }

 private:
  int width_ = 0;
  int height_ = 0;
  double resolution_ = 0.25;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  std::vector<TerrainCell> cells_;
};

}  // namespace tkp
