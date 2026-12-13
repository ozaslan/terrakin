#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/planning/kinodynamic_planner.hpp"
#include "tkp/proc/rising_plane_ground.hpp"
#include "tkp/proc/swept_volume_audit.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tkp {

enum class DistanceTier : int {
  Medium = 0,
  Far = 1,
  VeryFar = 2
};

std::string toString(DistanceTier tier);
DistanceTier distanceTierFromString(const std::string& s);

struct CampaignRecipeSpec {
  std::string id;
  std::string family;
  std::string notes;

  // Stage 1: Optional 3D voxel downsampling (<= 0 disables voxelization)
  float voxel_size_m = 0.15f;

  // Stage 2: Ground estimation (Rising Rigid Support Planes vs raw TerrainMap baseline)
  bool use_rising_planes = true;
  int rp_scales = 3;
  float rp_tile_m = 4.0f;
  float rp_overlap = 0.50f;
  float rp_subcell_m = 0.50f;
  float rp_lift = 0.25f;
  float rp_max_slope_deg = 30.0f;
  float rp_gband_m = 0.22f;
  float rp_canopy_m = 2.00f;
  bool rp_raw_polish = true;
  bool rp_recenter = true;
  bool rp_bridge = true;

  // Stage 3: Adaptive thickness-aware No-Go Zone map
  bool use_nogo = true;
  float nogo_min_z_m = 0.22f;
  float nogo_max_z_m = 2.20f;
  float nogo_cell_m = 0.25f;
  float nogo_vspan_m = 0.20f;
  int nogo_min_pts = 3;
  int nogo_min_cluster = 3;
  float nogo_max_slope_deg = 24.0f;
  float nogo_inflate_m = 0.00f;
  bool nogo_adaptive = true;
  bool nogo_occluded = false;

  // Stage 4: TerrainMap + Hybrid A* grid settings
  double plan_res_m = 0.50;
  bool plan_sep_canopy = true;
  bool plan_filter_roofs = true;

  std::string compactSummary() const;
};

struct PlannerProfileSpec {
  std::string id = "P1_tight_08cm";
  std::string label = "TerraKin SE2 (Tight 8cm Margin)";
  HybridAStarMode mode = HybridAStarMode::TerraKinSE2;

  double footprint_margin_m = 0.08;
  double goal_xy_tolerance = 0.75;
  double goal_yaw_tolerance_deg = 15.0;
  bool goal_ignore_yaw = false;
  double heuristic_weight = 1.08;
  double uncertainty_weight = 0.5;
  double step_scale = 1.0;          // Multiplier on nominal vehicle step length
  int collision_substeps = 8;
  int yaw_bins = 72;
  bool allow_reverse = true;
  bool check_belly_clearance = true;
  bool check_overhead_clearance = true;
  bool use_anisotropic_heuristic = true;
  bool distance_scaled_budget = false;
  double reverse_penalty = 1.65;
  double direction_switch_penalty = 1.25;
  double steer_change_penalty = 0.15;
  std::size_t max_expansions = 45000u;
  bool deterministic_budget_only = true;

  HybridAStarOptions toHybridAStarOptions(double plan_res_m, const VehicleModel& veh) const;
  std::string compactSummary() const;
};

struct PointGraphAStarResult {
  bool reachable = false;
  double path_length_m = 0.0;
  double start_tangent_yaw = 0.0;
  double goal_tangent_yaw = 0.0;
  std::vector<Eigen::Vector3f> path_xyz;
};

struct CampaignQuery {
  int query_id = 0;
  DistanceTier tier = DistanceTier::Medium;
  StateSE2 start{};
  StateSE2 goal{};
  float start_z = 0.0f;
  float goal_z = 0.0f;
  double euclidean_dist_m = 0.0;
  double geodesic_dist_m = 0.0;   // Plain 2D point-robot A* length on green drivability graph
  double tortuosity = 1.0;
  int ref_feasible_vehicles = 0;  // Optional diagnostic count (NOT used to filter green-graph queries)
  bool green_graph_verified = true;
  std::vector<Eigen::Vector3f> astar_path_xyz;  // Optional 2D point-robot green A* path for rendering
};

struct QueryBankOptions {
  int queries_per_tier = 15;
  std::uint64_t seed = 42ull;
  // Geodesic tier bounds (m). If <= 0, auto-calibrated from the green graph's geodesic diameter.
  double medium_min_m = 0.0;
  double medium_max_m = 0.0;
  double far_min_m = 0.0;
  double far_max_m = 0.0;
  double very_far_min_m = 0.0;
  double very_far_max_m = 0.0;
  double candidate_stride_m = 3.0;
};

struct CampaignTrialRow {
  std::string map_name;
  std::string recipe_id;
  std::string recipe_family;
  std::string planner_id = "P1_tight_08cm";
  std::string planner_mode = "terrakin_se2_hybrid_astar";
  double footprint_margin_m = 0.08;
  int query_id = 0;
  DistanceTier tier = DistanceTier::Medium;
  std::string vehicle_name;

  double euclidean_dist_m = 0.0;
  double geodesic_dist_m = 0.0;
  bool green_graph_reachable = true;
  double recipe_astar_dist_m = 0.0;

  bool plan_success = false;
  std::string status_tag = "NoPath";
  double perception_ms = 0.0;
  double plan_time_ms = 0.0;
  std::size_t expanded_nodes = 0;
  std::size_t effective_max_expansions = 45000u;
  bool phys_sg_valid = true;

  double path_length_m = 0.0;
  double detour_ratio = 0.0;
  double aol_rad_per_m = 0.0;
  double feas_pct = 0.0;
  double max_pitch_deg = 0.0;
  double max_roll_deg = 0.0;
  double min_belly_m = 0.0;

  // 3D swept-volume occupancy & raw-cloud intrusion metrics (zero data leakage)
  double occupied_volume_m3 = 0.0;
  std::size_t occupied_voxels = 0;
  bool intersects = false;
  std::size_t intruding_points = 0;
  double intruding_pts_per_m = 0.0;
  std::size_t colliding_voxels = 0;
  double intersected_volume_m3 = 0.0;
  double intersection_ratio_pct = 0.0;
  double max_penetration_m = 0.0;
  double mean_penetration_m = 0.0;
  double affected_pose_ratio_pct = 0.0;

  std::size_t intruding_ground_cls = 0;
  std::size_t intruding_low_veg_cls = 0;
  std::size_t intruding_canopy_cls = 0;
  std::size_t intruding_obstacle_cls = 0;
  std::size_t intruding_unlabeled_cls = 0;
  std::size_t intruding_other_cls = 0;

  bool collision_free_strict = false;
  bool safe_success = false;

  std::string run_id;
  std::string traj_hash;
};

struct RecipeAggregateSummary {
  std::string recipe_id;
  std::string recipe_family;
  std::string planner_id;
  std::string planner_mode;
  double footprint_margin_m = 0.0;
  std::string group_key;  // Optional secondary grouping (vehicle name or tier name)
  std::size_t total_trials = 0;
  std::size_t phys_sg_valid_trials = 0;
  std::size_t green_reachable_trials = 0;
  std::size_t succeeded_trials = 0;
  std::size_t strict_ok_trials = 0;
  std::size_t collision_free_trials = 0;
  std::size_t safe_success_trials = 0;

  double success_rate_pct = 0.0;
  double sr_given_sg_pct = 0.0;               // SR% conditioned on planner-independent phys_sg_valid
  double cond_success_rate_pct = 0.0;         // SR% conditioned on recipe green-graph reachability
  double collision_free_rate_pct = 0.0;       // Among succeeded routes
  double safe_success_rate_pct = 0.0;         // Among ALL trials (cannot be gamed!)

  double mean_occupied_vol_m3 = 0.0;
  double mean_intersected_vol_m3 = 0.0;
  double mean_intersection_ratio_pct = 0.0;
  double mean_intruding_pts = 0.0;
  double mean_intruding_pts_per_m = 0.0;
  double mean_max_penetration_cm = 0.0;
  double worst_penetration_cm = 0.0;
  std::size_t total_intruding_pts = 0;
  std::size_t total_obstacle_cls_pts = 0;
  std::size_t total_canopy_cls_pts = 0;
  std::size_t total_low_veg_cls_pts = 0;
  std::size_t total_ground_cls_pts = 0;
  std::size_t total_unlabeled_cls_pts = 0;

  double mean_detour_ratio = 0.0;
  double mean_aol_rad_per_m = 0.0;
  double mean_feas_pct = 0.0;
  double mean_expanded_nodes = 0.0;
  double mean_plan_ms = 0.0;
  double perception_ms = 0.0;
  bool pareto_optimal = false;
};

// Self-contained single-run reproduction card: allows bit-for-bit identical replay of ANY run.
struct SingleRunReproSpec {
  std::string run_id;
  std::string map_name;
  std::string map_path;
  std::uint64_t map_file_bytes = 0;
  std::string git_commit;
  std::uint64_t seed = 42ull;
  double audit_voxel_m = 0.15;
  double safe_pen_cm = 5.0;

  CampaignRecipeSpec recipe;
  PlannerProfileSpec planner;
  CampaignQuery query;
  std::string vehicle_name;

  // Recorded reference metrics for automatic bit-exact verification on replay.
  bool has_expected = false;
  bool expected_plan_success = false;
  std::size_t expected_expanded_nodes = 0;
  double expected_path_length_m = 0.0;
  double expected_occupied_vol_m3 = 0.0;
  double expected_intersected_vol_m3 = 0.0;
  std::size_t expected_intruding_pts = 0;
  double expected_max_pen_cm = 0.0;
  bool expected_safe_success = false;
  std::string expected_traj_hash;
};

// Generates a structured suite of up to 30 non-redundant perception recipes.
std::vector<CampaignRecipeSpec> makeStructuredRecipeSuite(std::size_t count = 24u);

bool saveRecipesYaml(const std::vector<CampaignRecipeSpec>& recipes, const std::string& path);
bool loadRecipesYaml(const std::string& path, std::vector<CampaignRecipeSpec>& out_recipes);

// Generates the 7 paper planner profiles: Tight 0cm/8cm/20cm, Weighted Fast w=1.5,
// Forward-Only (No Reverse), plus Dolgov 2008 (StandardBinary) & Thoresen 2021 (Isotropic).
std::vector<PlannerProfileSpec> makePaperPlannerSuite();

// Generates the 9 locked ISIE 2027 conference planner profiles (w_h = 1.0, w_u = 0.0, 0 cm physical
// envelope, heading-free goal disk, distance-scaled common node budget):
//   TerraKin, B1_Binary_VehicleEDT, B2_Iso_FixedHalo, B3_Iso_VehicleScaled, B4_SE2_SinglePlane,
//   A1_NoBelly, A2_NoCanopy, A3_EuclidHeuristic, A4_ForwardOnly.
std::vector<PlannerProfileSpec> makeIsie2027ConferencePlannerSuite();

bool savePlannerProfilesYaml(const std::vector<PlannerProfileSpec>& profiles, const std::string& path);
bool loadPlannerProfilesYaml(const std::string& path, std::vector<PlannerProfileSpec>& out_profiles);

// Plain 2D point-robot A* (8-connected, no corner cutting, ZERO vehicle size constraint)
// directly on the GREEN cells (NoGoCellState::Traversable) of a drivability mesh.
PointGraphAStarResult runPlainPointRobotAStar(
    const NoGoZoneMap& green_nogo,
    double start_x, double start_y,
    double goal_x, double goal_y,
    const RisingPlaneResult* ref_surface = nullptr);

// Fallback plain 2D point-robot A* on TerrainMap (for raw-cloud baselines without NoGoZoneMap).
PointGraphAStarResult runPlainPointRobotAStarOnTerrain(
    const TerrainMap& terrain,
    double start_x, double start_y,
    double goal_x, double goal_y,
    double max_slope_deg = 24.0);

// Builds a deterministic, geodesic-stratified Query Bank STRICTLY from GREEN cells
// (NoGoCellState::Traversable) reachable by plain 2D point-robot A* without ANY vehicle-size constraint.
std::vector<CampaignQuery> generateGreenGraphQueryBank(
    const NoGoZoneMap& green_nogo,
    const QueryBankOptions& opts = QueryBankOptions{},
    const RisingPlaneResult* ref_surface = nullptr);

// Builds a planner-independent, deterministic (seed=42), geodesic-stratified (D_1, D_2, D_3)
// 45-query bank on the neutral green drivability corridor while snapping Start (oriented) and
// Goal (heading-free) onto physically valid multi-vehicle poses to eliminate point-robot spawn bias.
std::vector<CampaignQuery> generateEndpointValidConferenceQueryBank(
    const NoGoZoneMap& green_nogo,
    const TerrainMap& ref_terrain,
    const std::vector<VehicleModel>& vehicles,
    const QueryBankOptions& opts = QueryBankOptions{},
    const RisingPlaneResult* ref_surface = nullptr);

// Legacy terrain-based generator retained for backward compatibility with unit tests.
std::vector<CampaignQuery> generateGeodesicQueryBank(
    const TerrainMap& ref_terrain,
    const std::vector<VehicleModel>& vehicles,
    const QueryBankOptions& opts = QueryBankOptions{},
    const RisingPlaneResult* ref_surface = nullptr);

bool saveQueryBankYaml(const std::vector<CampaignQuery>& queries, const std::string& path);
bool loadQueryBankYaml(const std::string& path, std::vector<CampaignQuery>& out_queries);
bool saveQueryBankCsv(const std::vector<CampaignQuery>& queries, const std::string& path);

std::string computeTrajectoryFingerprint(
    const std::vector<StateSE2>& traj,
    std::size_t expanded_nodes,
    std::size_t intruding_pts,
    std::size_t colliding_voxels,
    double occupied_vol_m3);

bool saveSingleRunReproYaml(const SingleRunReproSpec& spec, const std::string& path);
bool loadSingleRunReproYaml(const std::string& path, SingleRunReproSpec& out_spec);

std::string campaignResultsCsvHeader();
std::string formatCampaignTrialCsvRow(const CampaignTrialRow& row);
bool loadCampaignResultsCsv(const std::string& path, std::vector<CampaignTrialRow>& out_rows);

// Aggregates trial rows:
//   group_mode 0 = by (recipe_id, planner_id)
//   group_mode 1 = by (recipe_id, planner_id, vehicle)
//   group_mode 2 = by (recipe_id, planner_id, tier)
//   group_mode 3 = by planner_id (aggregated across all recipes)
//   group_mode 4 = by vehicle (aggregated across all recipes & planners)
std::vector<RecipeAggregateSummary> computeRecipeSummaries(
    const std::vector<CampaignTrialRow>& rows,
    int group_mode = 0);

bool saveSummaryCsv(
    const std::vector<RecipeAggregateSummary>& summaries,
    const std::string& path,
    const std::string& group_col_name = "");

}  // namespace tkp
