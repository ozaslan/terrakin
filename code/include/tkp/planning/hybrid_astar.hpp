#pragma once

#include "tkp/planning/kinodynamic_planner.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace tkp {

enum class HybridAStarMode {
  // Baseline 1 (Dolgov et al., 2010): binary obstacle-only map with 0.5 * W_v EDT inflation.
  StandardBinary,
  // Baseline 2 (Thoresen et al., 2021): vehicle-independent isotropic traversability + 1.0 m EDT.
  IsotropicTraversability,
  // Baseline 3: vehicle-scaled isotropic traversability (0.5 * W_v EDT + scalar limits + H_v canopy).
  VehicleScaledIsotropic,
  // Baseline 4 (Xu et al. 2023 / SEB-Naver style): oriented SE(2) single-ellipse plane without
  // 4-wheel support/belly decoupling or 3D overhead canopy clearance.
  SinglePlaneSE2,
  // Proposed TerraKin: vehicle-parameterized orientation-dependent SE(2) 3D chassis-envelope search.
  TerraKinSE2
};

std::string toString(HybridAStarMode mode);
HybridAStarMode hybridAStarModeFromString(const std::string& name);

struct HybridAStarOptions {
  HybridAStarMode mode = HybridAStarMode::TerraKinSE2;
  double xy_resolution = 0.50;
  int yaw_bins = 72;
  double step_length = 1.50;
  int collision_substeps = 4;
  bool allow_reverse = true;
  double reverse_penalty = 1.8;
  double direction_switch_penalty = 1.5;
  double steer_change_penalty = 0.15;
  double goal_xy_tolerance = 1.5;
  double goal_yaw_tolerance_deg = 30.0;
  // When true, terminates as soon as ||p - p_g||_2 <= goal_xy_tolerance at any collision-free
  // heading psi, and validates goal (x_g, y_g) by requiring at least one feasible heading bin.
  bool goal_ignore_yaw = true;
  std::size_t max_expansions = 150000;
  // When true, computes a planner-independent common node budget:
  //   clamp(45000 + static_cast<size_t>(750.0 * d_2D), 45000, 150000).
  bool distance_scaled_budget = false;
  double heuristic_weight = 1.0;
  // Factorial ablation switches for TerraKinSE2 (all true in full TerraKin):
  bool check_belly_clearance = true;     // False -> A1_NoBelly
  bool check_overhead_clearance = true;  // False -> A2_NoCanopy
  bool use_anisotropic_heuristic = true; // False -> A3_EuclidHeuristic (allow_reverse=false -> A4)
  // Lateral and longitudinal chassis safety margin applied during planning checks ONLY
  // (post-plan trajectory audit and 3D swept-volume audit still use the true vehicle body).
  double footprint_margin_m = 0.0;
  // When true, disables wall-clock early exit inside the A* loop so search terminates strictly
  // by max_expansions for 100% bit-for-bit reproducible trajectories across CPU loads.
  bool deterministic_budget_only = false;
  ReferenceIsotropicOptions reference_options{};
  TraversabilityWeights traversability_weights{};
};

struct TrajectoryAudit {
  std::size_t total_poses = 0;
  std::size_t feasible_poses = 0;
  std::size_t infeasible_poses = 0;
  double feasible_ratio = 0.0;
  double path_length_m = 0.0;
  double aol_rad_per_m = 0.0;  // Angle-over-Length smoothness metric.
  double max_abs_pitch_deg = 0.0;
  double rms_pitch_deg = 0.0;
  double max_abs_roll_deg = 0.0;
  double rms_roll_deg = 0.0;
  double max_step_m = 0.0;
  double max_roughness_m = 0.0;
  double min_belly_clearance_m = 0.0;
  double integrated_true_cost = 0.0;
  std::array<std::size_t, 12> limiting_counts{};
};

// Evaluates any trajectory on the ground-truth vehicle-parameterized 3D/SE(2) physical model.
TrajectoryAudit auditTrajectory(
    const TerrainMap& terrain,
    const VehicleModel& vehicle,
    const TraversabilityEvaluator& evaluator,
    const std::vector<StateSE2>& trajectory,
    double sample_spacing_m = 0.25);

class HybridAStarPlanner : public KinodynamicPlanner {
 public:
  explicit HybridAStarPlanner(HybridAStarOptions options = HybridAStarOptions{});

  std::string name() const override;

  PlanResult plan(
      const TerrainMap& terrain,
      const TraversabilityMap& traversability,
      const VehicleModel& vehicle,
      const PlanRequest& request) const override;

  std::size_t lastExpandedNodes() const { return last_expanded_nodes_; }
  std::size_t lastEffectiveMaxExpansions() const { return last_effective_max_expansions_; }

  // Exposes the exact Proposition 1 lower-bound grid and continuous C^0 admissible heuristic field
  // h(x, y) used by plan() so unit tests can verify admissibility & edge consistency directly.
  TraversabilityMap buildLowerBoundGrid(
      const TerrainMap& terrain,
      const VehicleModel& vehicle) const;

  std::vector<double> evaluateHeuristicBatch(
      const TerrainMap& terrain,
      const VehicleModel& vehicle,
      const PlanRequest& request,
      const std::vector<std::pair<double, double>>& query_xy) const;

  static double computeNeutralCorridorDistance2D(
      const TerrainMap& terrain,
      double start_x,
      double start_y,
      double goal_x,
      double goal_y);

 private:
  HybridAStarOptions options_;
  mutable std::size_t last_expanded_nodes_ = 0;
  mutable std::size_t last_effective_max_expansions_ = 0;
};

}  // namespace tkp
