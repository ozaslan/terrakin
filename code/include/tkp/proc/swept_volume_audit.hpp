#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/point_cloud_ops.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tkp {

// One 3D vehicle placement pose anchored on the terrain surface.
struct VehiclePose3D {
  Eigen::Vector3f ground_pos = Eigen::Vector3f::Zero();
  Eigen::Vector3f ground_normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  float yaw_rad = 0.0f;
};

struct SweptVolumeAuditOptions {
  // 3D occupancy voxel edge length (meters) used for non-double-counted volume integration
  // and exposed-face volumetric hull generation.
  double voxel_size_m = 0.15;
  // Maximum arc-length (m) and yaw (deg) gap between consecutively stamped vehicle OBBs.
  double pose_step_m = 0.25;
  double yaw_step_deg = 5.0;
  // If true, chassis volume spans [vehicle.ground_clearance, vehicle.height] in local Z
  // (excluding tire-ground contact at z=0). If false, spans [0, vehicle.height].
  bool use_ground_clearance = true;
  // Optional extra bottom offset (m) added to z_min when use_ground_clearance is true.
  double bottom_clearance_margin_m = 0.0;
  // Optional uniform body inflation margin (m) on length, width, and roof height.
  double body_padding_m = 0.0;
  // If true, skips cloud points classified as ground (v.cls == 1) during intrusion testing.
  // Default false so even misclassified ground bumps penetrating the chassis are caught.
  bool ignore_ground_class = false;
  // Whether to construct the exposed-face 3D triangle mesh of occupied (and colliding) voxels.
  bool build_volume_mesh = true;
  // Base RGB color for collision-free occupied voxels (in [0, 1]).
  Eigen::Vector3f free_voxel_color = Eigen::Vector3f(0.14f, 0.84f, 0.56f);
  // Highlight RGB color for voxels that intersect one or more point-cloud points.
  Eigen::Vector3f hit_voxel_color = Eigen::Vector3f(1.00f, 0.20f, 0.12f);
};

struct SweptVolumeAuditResult {
  std::string label;
  std::size_t dense_pose_count = 0;
  double path_length_m = 0.0;
  double voxel_size_m = 0.15;
  double z_min_local_m = 0.0;
  double z_max_local_m = 0.0;

  // Non-double-counted 3D swept occupied volume (union of all placed vehicle OBBs).
  std::size_t occupied_voxel_count = 0;
  double occupied_volume_m3 = 0.0;

  // Point-cloud intersection analysis against the exact continuous OBB union.
  bool intersects = false;
  std::size_t intruding_point_count = 0;
  std::size_t colliding_voxel_count = 0;
  double intersected_volume_m3 = 0.0;
  double intersection_ratio_pct = 0.0;  // 100 * intersected_volume_m3 / occupied_volume_m3

  // Penetration depth and along-path localization telemetry.
  double max_penetration_m = 0.0;
  double mean_penetration_m = 0.0;
  std::size_t affected_pose_count = 0;
  double affected_pose_ratio_pct = 0.0;

  // Semantic class breakdown of intruding points (from input OctreeVertex::cls):
  //   cls == 6 : Hard Obstacle (trunks, boulders, poles, walls, curbs, vehicles)
  //   cls == 4 : Canopy & Bush (tree crown, forest, bush, hedge, scenery vegetation)
  //   cls == 2 : Low Vegetation (low/high grass, moss, crops, tree roots)
  //   cls == 1 : Bare Terrain (asphalt, gravel, soil, sidewalk, snow, cobble)
  //   cls == 0 : Unlabeled / Void
  std::size_t intruding_ground_cls = 0;     // cls == 1 (Bare Terrain)
  std::size_t intruding_low_veg_cls = 0;    // cls == 2 (Low Vegetation)
  std::size_t intruding_canopy_cls = 0;     // cls == 4 (Canopy & Bush)
  std::size_t intruding_obstacle_cls = 0;   // cls == 6 (Hard Obstacle)
  std::size_t intruding_unlabeled_cls = 0;  // cls == 0 (or unmapped non-{1,2,4,6})
  std::size_t intruding_other_cls = 0;      // backward-compatible sum: low_veg + unlabeled

  // Highlighted point cloud containing every intruding point:
  // RGB colored vividly by penetration depth, scalar = penetration depth (m), cls = original cls.
  std::vector<OctreeVertex> intruding_points;

  // Exposed-face-culled 3D voxel hull mesh of the occupied volume
  // (free_voxel_color for clean voxels, hit_voxel_color for colliding voxels).
  TriangleMesh occupied_volume_mesh;

  // Optional mesh containing only the colliding voxels (subset of occupied_volume_mesh).
  TriangleMesh intersection_volume_mesh;
};

// Computes the exact 3D swept volume occupied by placing `vehicle` densely along `poses`,
// tests every point in `cloud` for exact tilted-OBB inclusion (zero voxel quantization error
// on point membership), measures the intersected 3D volume, and builds high-contrast 3D mesh
// and intruding-point visual outputs.
SweptVolumeAuditResult analyzeRouteSweptVolume(
    const VehicleModel& vehicle,
    const std::vector<VehiclePose3D>& poses,
    const std::vector<OctreeVertex>& cloud,
    const SweptVolumeAuditOptions& options = SweptVolumeAuditOptions{},
    const std::string& label = "");

}  // namespace tkp
