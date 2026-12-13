#pragma once

#include "tkp/octree/octree_store.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <vector>

namespace tkp {

struct SyntheticCityConfig {
  std::uint32_t seed = 42;
  float size_x_m = 160.0f;           // City extent along X (m)
  float size_y_m = 160.0f;           // City extent along Y (m)
  float max_hill_slope_deg = 10.0f;  // Rolling terrain hill slope (0..18 deg)
  int grid_blocks_x = 3;             // City block columns along X (2..6)
  int grid_blocks_y = 3;             // City block rows along Y (2..6)
  float boulevard_width_m = 7.5f;    // Wide arterial street width (m)
  float street_width_m = 5.0f;       // Secondary street width (m)
  float alley_width_m = 2.8f;        // Narrow service alley width (m)
  float sidewalk_width_m = 1.8f;     // Raised sidewalk border width (m)
  float curb_height_m = 0.16f;       // Vertical step from road to sidewalk (m)
  float speed_bump_height_m = 0.16f; // Convex road ridge height (m) for belly-clearance tests
  float bridge_clearance_m = 2.40f;  // Overhead pedestrian bridge clearance (m)
  float building_density = 0.78f;    // Fraction of city parcels occupied by buildings (0..1)
  int tree_count = 45;               // Street-side trees with overhanging canopies
  int parked_car_count = 24;         // Parked vehicles along street margins
  float point_density_m2 = 50.0f;    // Surface LiDAR sampling density (pts/m^2)
  float lidar_noise_std_m = 0.015f;  // Gaussian range/Z noise std-dev (m)
  float canopy_penetration = 0.45f;  // Fraction of ground returns penetrating tree canopy
  int shadow_hole_count = 8;         // Small LiDAR occlusion shadow voids
  float outlier_ratio = 0.001f;      // Stray underground/sky LiDAR noise ratio
  bool include_roundabout = true;    // Central roundabout plaza
};

struct SyntheticCityStats {
  std::size_t total_points = 0;
  std::size_t road_points = 0;
  std::size_t sidewalk_points = 0;
  std::size_t building_points = 0;
  std::size_t canopy_bridge_points = 0;
  std::size_t car_trunk_points = 0;
  int buildings_placed = 0;
  int trees_placed = 0;
  int cars_placed = 0;
  int bridges_placed = 0;
  Eigen::Vector3f suggested_start = Eigen::Vector3f::Zero();
  Eigen::Vector3f suggested_goal = Eigen::Vector3f::Zero();
};

// Generates a realistic procedural 3D rolling-terrain city + road network + sidewalks/curbs +
// buildings/roofs + trees/canopies + skybridges + parked cars sampled with realistic LiDAR noise.
// Ground-truth semantic labels are stored in v.cls:
//   1 = Asphalt / Road, 2 = Sidewalk / Plaza, 3 = Soil / Grass, 4 = Tree Canopy / Bridge Overhang,
//   6 = Building Wall / Roof / Curb Wall / Trunk / Parked Car / Outlier.
std::vector<OctreeVertex> generateSyntheticCity(
    const SyntheticCityConfig& cfg,
    SyntheticCityStats* out_stats = nullptr,
    const std::function<void(float)>& progress_cb = nullptr);

}  // namespace tkp

