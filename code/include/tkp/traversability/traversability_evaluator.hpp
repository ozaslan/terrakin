#pragma once

#include "tkp/terrain/terrain_map.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tkp {

enum class LimitingFactor : std::uint8_t {
  None = 0,
  InvalidTerrain = 1,
  ObstacleSurface = 2,
  SlopeExceeded = 3,
  StepExceeded = 4,
  RoughnessExceeded = 5,
  SurfaceForbidden = 6,
  VerticalObstacle = 7,
  OverheadClearanceExceeded = 8,
  PitchExceeded = 9,
  RollExceeded = 10,
  BellyClearanceExceeded = 11
};

std::string toString(LimitingFactor factor);

struct TraversabilityCell {
  double cost = std::numeric_limits<double>::infinity();
  bool feasible = false;
  LimitingFactor limiting_factor = LimitingFactor::InvalidTerrain;
};

struct PoseTraversability {
  bool feasible = false;
  double cost = std::numeric_limits<double>::infinity();
  double pitch_rad = 0.0;
  double roll_rad = 0.0;
  double max_step = 0.0;
  double max_roughness = 0.0;
  double min_belly_clearance = std::numeric_limits<double>::infinity();
  double min_overhead_clearance = std::numeric_limits<double>::infinity();
  LimitingFactor limiting_factor = LimitingFactor::InvalidTerrain;
};

struct TraversabilityWeights {
  TraversabilityWeights(
      double slope_w = 2.0,
      double rough_w = 3.0,
      double step_w = 2.5,
      double unc_w = 0.5,
      double belly_w = 1.5,
      double forbidden_thresh = 50.0)
      : slope_weight(slope_w),
        roughness_weight(rough_w),
        step_weight(step_w),
        uncertainty_weight(unc_w),
        belly_clearance_weight(belly_w),
        forbidden_surface_threshold(forbidden_thresh) {}

  double slope_weight = 2.0;
  double roughness_weight = 3.0;
  double step_weight = 2.5;
  double uncertainty_weight = 0.5;
  double belly_clearance_weight = 1.5;
  double forbidden_surface_threshold = 50.0;
};

struct ReferenceIsotropicOptions {
  // Baseline 2 (Thoresen et al., IEEE RA-L 2021) vehicle-independent traversability parameters.
  double c_max = 6.0;
  double ref_max_slope_deg = 22.0;
  double ref_max_step_m = 0.25;
  double ref_max_roughness_m = 0.12;
  double inflation_radius_m = 1.0;
};

class TraversabilityMap {
 public:
  TraversabilityMap() = default;
  TraversabilityMap(int width, int height, double resolution, double origin_x, double origin_y);

  int width() const { return width_; }
  int height() const { return height_; }
  double resolution() const { return resolution_; }
  double originX() const { return origin_x_; }
  double originY() const { return origin_y_; }

  bool inBounds(int ix, int iy) const {
    return ix >= 0 && ix < width_ && iy >= 0 && iy < height_;
  }
  bool worldToGrid(double x, double y, int& ix, int& iy) const;
  TraversabilityCell& at(int ix, int iy) {
    return cells_[static_cast<std::size_t>(iy) * static_cast<std::size_t>(width_) +
                  static_cast<std::size_t>(ix)];
  }
  const TraversabilityCell& at(int ix, int iy) const {
    return cells_[static_cast<std::size_t>(iy) * static_cast<std::size_t>(width_) +
                  static_cast<std::size_t>(ix)];
  }

  std::size_t feasibleCount() const;
  double meanFeasibleCost() const;

 private:
  int width_ = 0;
  int height_ = 0;
  double resolution_ = 0.25;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  std::vector<TraversabilityCell> cells_;
};

class TraversabilityEvaluator {
 public:
  explicit TraversabilityEvaluator(TraversabilityWeights weights = TraversabilityWeights{});

  // 2D isotropic vehicle-parameterized traversability (cell-level).
  TraversabilityMap evaluate(const TerrainMap& terrain, const VehicleModel& vehicle) const;

  // Baseline 1 (Dolgov et al., 2008): binary obstacle-only map with uniform inflation.
  TraversabilityMap evaluateBinaryObstacle(
      const TerrainMap& terrain, double inflation_radius_m) const;

  // Baseline 2 (Thoresen et al., 2021): vehicle-independent isotropic traversability map.
  TraversabilityMap evaluateReferenceIsotropic(
      const TerrainMap& terrain,
      const ReferenceIsotropicOptions& options = ReferenceIsotropicOptions{}) const;

  // Baseline 3: vehicle-scaled isotropic traversability map (0.5 * W_v EDT + scalar limits + H_v canopy).
  TraversabilityMap evaluateVehicleScaledIsotropic(
      const TerrainMap& terrain,
      const VehicleModel& vehicle,
      double inflation_radius_m) const;

  // Baseline 4 (Xu et al. 2023 / SEB-Naver style): oriented SE(2) single-ellipse least-squares plane
  // without 4-wheel support-plane belly decoupling or 3D overhead canopy clearance.
  PoseTraversability evaluateSinglePlanePose(
      const TerrainMap& terrain,
      const VehicleModel& vehicle,
      double x,
      double y,
      double yaw) const;

  // Computes resolution-matched body sample counts (n_l in [3, 29], n_w in [3, 13]) so sample
  // spacing satisfies dl, dw <= res_m / sqrt(2) across all rigid vehicle classes up to 9.20+ m.
  static void computeFootprintLattice(
      double length,
      double width,
      double res_m,
      int& out_nl,
      int& out_nw,
      double& out_dl,
      double& out_dw);

  // TerraKin SE(2): orientation-dependent pitch/roll, full oriented rectangular footprint,
  // overhead clearance, and 4-corner wheel-plane undercarriage belly clearance evaluation.
  PoseTraversability evaluatePose(
      const TerrainMap& terrain,
      const VehicleModel& vehicle,
      double x,
      double y,
      double yaw,
      bool check_belly_clearance = true,
      bool check_overhead_clearance = true) const;

 private:
  TraversabilityWeights weights_;
};

}  // namespace tkp
