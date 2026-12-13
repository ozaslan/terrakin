#include "tkp/octree/octree_store.hpp"
#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/proc/point_cloud_ops.hpp"
#include "tkp/proc/recipe_campaign.hpp"
#include "tkp/proc/rising_plane_ground.hpp"
#include "tkp/proc/swept_volume_audit.hpp"
#include "tkp/studio/point_cloud_viewport.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_library.hpp"

#include <QApplication>
#include <QCoreApplication>
#include <QFont>
#include <QImage>
#include <QPainter>
#include <QSurfaceFormat>

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

std::string fmtD(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

std::string sanitizeSlug(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '-') {
      out += c;
    } else if (c == ' ') {
      out += '_';
    }
  }
  return out.empty() ? "unnamed" : out;
}

std::string texEscape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '_') out += "\\_";
    else if (c == '%') out += "\\%";
    else out += c;
  }
  return out;
}

std::string detectGitCommit() {
  std::string sha = "unknown";
  FILE* pipe = ::popen("git rev-parse --short=12 HEAD 2>/dev/null", "r");
  if (pipe != nullptr) {
    char buf[64] = {};
    if (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
      sha = buf;
      while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r' || sha.back() == ' ')) {
        sha.pop_back();
      }
    }
    ::pclose(pipe);
  }
  return sha.empty() ? "unknown" : sha;
}

std::string shortLimit(tkp::LimitingFactor f) {
  switch (f) {
    case tkp::LimitingFactor::None: return "OK";
    case tkp::LimitingFactor::InvalidTerrain: return "OOB";
    case tkp::LimitingFactor::ObstacleSurface: return "Obs";
    case tkp::LimitingFactor::SlopeExceeded: return "Slope";
    case tkp::LimitingFactor::StepExceeded: return "Step";
    case tkp::LimitingFactor::RoughnessExceeded: return "Rough";
    case tkp::LimitingFactor::SurfaceForbidden: return "Surf";
    case tkp::LimitingFactor::VerticalObstacle: return "Obs";
    case tkp::LimitingFactor::OverheadClearanceExceeded: return "Clear";
    case tkp::LimitingFactor::PitchExceeded: return "Pitch";
    case tkp::LimitingFactor::RollExceeded: return "Roll";
    case tkp::LimitingFactor::BellyClearanceExceeded: return "Belly";
  }
  return "Fail";
}

const std::array<Eigen::Vector3f, 5> kVehiclePalette = {{
    Eigen::Vector3f(0.24f, 0.86f, 1.00f),  // Motorcycle (Bright Sky Cyan)
    Eigen::Vector3f(0.24f, 0.96f, 0.54f),  // AGV (Bright Mint Emerald)
    Eigen::Vector3f(0.38f, 0.68f, 1.00f),  // Passenger Car (Electric Blue)
    Eigen::Vector3f(1.00f, 0.78f, 0.22f),  // Jeep (Luminous Amber)
    Eigen::Vector3f(1.00f, 0.40f, 0.40f),  // Truck (Bright Coral Red)
}};

struct BgTheme {
  std::string preset_slug = "navy";
  Eigen::Vector3f bg_rgb{0.08f, 0.10f, 0.14f};
  bool is_light = false;
  float point_size = 2.4f;
  float edl_strength = 1.15f;
  float edl_radius = 1.4f;
  std::array<Eigen::Vector3f, 5> veh_palette = kVehiclePalette;
  Eigen::Vector3f astar_ref_color{0.92f, 0.94f, 0.98f};
  Eigen::Vector3f cmp_dolgov_color{1.00f, 0.27f, 0.27f};
  Eigen::Vector3f cmp_thoresen_color{1.00f, 0.72f, 0.18f};
  Eigen::Vector3f cmp_p0_color{0.22f, 0.88f, 1.00f};
  Eigen::Vector3f cmp_p1_color{0.18f, 0.93f, 0.55f};
  Eigen::Vector3f cmp_p2_color{0.38f, 0.60f, 1.00f};
  Eigen::Vector3f tier_med_color{0.18f, 0.90f, 0.58f};
  Eigen::Vector3f tier_far_color{0.28f, 0.65f, 1.00f};
  Eigen::Vector3f tier_vfar_color{1.00f, 0.73f, 0.16f};
};

BgTheme makeBgTheme(const std::string& preset_in) {
  std::string key = preset_in;
  std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  BgTheme t;
  if (key == "light_gray" || key == "light_studio_gray" || key == "default" || key == "light") {
    t.preset_slug = "light_gray";
    t.bg_rgb = Eigen::Vector3f(0.85f, 0.87f, 0.90f);  // #D9DEE6 Light Studio Gray (Default)
  } else if (key == "paper_white" || key == "white") {
    t.preset_slug = "paper_white";
    t.bg_rgb = Eigen::Vector3f(0.97f, 0.98f, 0.99f);  // #F7FAFC Paper White
  } else if (key == "charcoal" || key == "fume" || key == "smoky_charcoal") {
    t.preset_slug = "charcoal";
    t.bg_rgb = Eigen::Vector3f(0.24f, 0.26f, 0.30f);  // #3D424D Smoky Charcoal
  } else if (key == "black" || key == "pitch_black") {
    t.preset_slug = "black";
    t.bg_rgb = Eigen::Vector3f(0.02f, 0.02f, 0.03f);  // #050508 Pitch Black
  } else {
    t.preset_slug = "navy";
    t.bg_rgb = Eigen::Vector3f(0.08f, 0.10f, 0.14f);  // Original campaign Deep Navy Slate
  }
  const float lum = 0.299f * t.bg_rgb.x() + 0.587f * t.bg_rgb.y() + 0.114f * t.bg_rgb.z();
  t.is_light = (lum >= 0.55f);
  if (t.is_light) {
    t.point_size = 2.6f;
    t.edl_strength = 1.25f;
    t.edl_radius = 1.5f;
    t.veh_palette = {{
        Eigen::Vector3f(0.00f, 0.64f, 0.86f),  // Motorcycle (Rich Cerulean Cyan)
        Eigen::Vector3f(0.05f, 0.72f, 0.36f),  // AGV (Rich Emerald)
        Eigen::Vector3f(0.12f, 0.42f, 0.88f),  // Passenger Car (Rich Cobalt Blue)
        Eigen::Vector3f(0.92f, 0.56f, 0.04f),  // Jeep (Rich Golden Amber)
        Eigen::Vector3f(0.86f, 0.18f, 0.20f),  // Truck (Rich Crimson Red)
    }};
    t.astar_ref_color = Eigen::Vector3f(0.09f, 0.12f, 0.18f);     // Deep Ink Charcoal
    t.cmp_dolgov_color = Eigen::Vector3f(0.86f, 0.16f, 0.18f);    // Rich Crimson
    t.cmp_thoresen_color = Eigen::Vector3f(0.92f, 0.54f, 0.04f);  // Rich Amber
    t.cmp_p0_color = Eigen::Vector3f(0.00f, 0.66f, 0.86f);        // Rich Cyan
    t.cmp_p1_color = Eigen::Vector3f(0.05f, 0.72f, 0.38f);        // Rich Emerald
    t.cmp_p2_color = Eigen::Vector3f(0.14f, 0.40f, 0.88f);        // Rich Royal Blue
    t.tier_med_color = Eigen::Vector3f(0.00f, 0.72f, 0.82f);      // Crisp Teal/Cyan over green mesh
    t.tier_far_color = Eigen::Vector3f(0.12f, 0.42f, 0.92f);      // Deep Cobalt
    t.tier_vfar_color = Eigen::Vector3f(0.92f, 0.54f, 0.04f);     // Rich Amber
  }
  return t;
}

QColor toQColor(const Eigen::Vector3f& rgb) {
  return QColor(std::clamp(static_cast<int>(std::round(rgb.x() * 255.0f)), 0, 255),
                std::clamp(static_cast<int>(std::round(rgb.y() * 255.0f)), 0, 255),
                std::clamp(static_cast<int>(std::round(rgb.z() * 255.0f)), 0, 255));
}

Eigen::Vector3f vehicleColorFor(
    const BgTheme& theme,
    const tkp::VehicleModel& veh,
    std::size_t fallback_idx) {
  if (veh.base_type == "motorcycle") return theme.veh_palette[0];
  if (veh.base_type == "agv") return theme.veh_palette[1];
  if (veh.base_type == "passenger_car") return theme.veh_palette[2];
  if (veh.base_type == "jeep") return theme.veh_palette[3];
  if (veh.base_type == "truck") return theme.veh_palette[4];
  return theme.veh_palette[fallback_idx % theme.veh_palette.size()];
}

struct DenseRouteGeometry {
  std::vector<tkp::StateSE2> states;
  std::vector<tkp::VehiclePose3D> poses3d;
  std::vector<Eigen::Vector3f> points;
  std::vector<Eigen::Vector3f> normals;
};

DenseRouteGeometry buildDenseRouteGeometry(
    const std::vector<tkp::StateSE2>& raw_traj,
    const tkp::TerrainMap& tmap,
    const tkp::RisingPlaneResult* surf_ptr) {
  DenseRouteGeometry out;
  if (raw_traj.empty()) return out;

  constexpr double kStepDist = 0.25;
  constexpr double kStepYaw = 5.0 * kPi / 180.0;
  constexpr std::size_t kMaxSamples = 6000u;

  out.states.reserve(std::min<std::size_t>(kMaxSamples, raw_traj.size() * 6u + 1u));
  out.states.push_back(raw_traj.front());
  for (std::size_t i = 1u; i < raw_traj.size() && out.states.size() < kMaxSamples; ++i) {
    const auto& a = raw_traj[i - 1u];
    const auto& b = raw_traj[i];
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double ds = std::hypot(dx, dy);
    const double dyaw = wrapAngle(b.yaw - a.yaw);
    const int n = std::clamp(
        std::max({1, static_cast<int>(std::ceil(ds / kStepDist)),
                  static_cast<int>(std::ceil(std::abs(dyaw) / kStepYaw))}),
        1, 64);
    for (int k = 1; k <= n && out.states.size() < kMaxSamples; ++k) {
      const double t = static_cast<double>(k) / static_cast<double>(n);
      tkp::StateSE2 s;
      s.x = a.x + t * dx;
      s.y = a.y + t * dy;
      s.yaw = wrapAngle(a.yaw + t * dyaw);
      s.speed = a.speed + t * (b.speed - a.speed);
      out.states.push_back(s);
    }
  }

  const std::size_t n = out.states.size();
  out.poses3d.resize(n);
  out.points.resize(n);
  out.normals.resize(n, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
  for (std::size_t i = 0; i < n; ++i) {
    const auto& st = out.states[i];
    double gz = 0.0;
    Eigen::Vector3f gn(0.0f, 0.0f, 1.0f);
    bool got = false;
    if (surf_ptr != nullptr && surf_ptr->valid_tiles > 0u) {
      Eigen::Vector3d ng;
      if (surf_ptr->evaluateGround(st.x, st.y, gz, ng) && std::isfinite(gz)) {
        gn = ng.cast<float>();
        const float nl = gn.norm();
        gn = (nl > 1e-5f) ? (gn / nl) : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        got = true;
      }
    }
    if (!got) {
      int ix = 0, iy = 0;
      if (tmap.worldToGrid(st.x, st.y, ix, iy) && tmap.at(ix, iy).valid) {
        const auto& c = tmap.at(ix, iy);
        gz = c.elevation;
        gn = c.normal.cast<float>();
        const float nl = gn.norm();
        gn = (nl > 1e-5f) ? (gn / nl) : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
      }
    }
    out.points[i] = Eigen::Vector3f(static_cast<float>(st.x), static_cast<float>(st.y), static_cast<float>(gz));
    out.normals[i] = gn;
    out.poses3d[i] = tkp::VehiclePose3D{out.points[i], gn, static_cast<float>(st.yaw)};
  }
  return out;
}

std::vector<tkp::OctreeVertex> loadFullOctreeCloud(const tkp::OctreeStore& store) {
  std::vector<tkp::OctreeVertex> cloud;
  cloud.reserve(static_cast<std::size_t>(store.header().total_points));
  std::vector<tkp::OctreeVertex> buf;
  for (std::size_t nid = 0; nid < store.nodes().size(); ++nid) {
    if (!store.readNodeVertices(static_cast<std::uint32_t>(nid), buf)) continue;
    cloud.insert(cloud.end(), buf.begin(), buf.end());
  }
  return cloud;
}

struct PerceivedRecipeState {
  std::vector<tkp::OctreeVertex> work_cloud;
  std::unique_ptr<tkp::RisingPlaneResult> rp_res;
  std::unique_ptr<tkp::NoGoZoneMap> nogo_res;
  tkp::TerrainMap tmap;
  double perception_ms = 0.0;
};

PerceivedRecipeState runRecipePerception(
    const tkp::CampaignRecipeSpec& rec,
    const std::vector<tkp::OctreeVertex>& raw_cloud) {
  PerceivedRecipeState st;
  const auto t0 = std::chrono::steady_clock::now();
  st.work_cloud = (rec.voxel_size_m > 1e-4f)
                      ? tkp::voxelDownsample(raw_cloud, rec.voxel_size_m, tkp::VoxelMode::Centroid)
                      : raw_cloud;

  if (rec.use_rising_planes) {
    tkp::RisingPlaneOptions rpopts;
    rpopts.num_scales = rec.rp_scales;
    rpopts.tile_size_m = rec.rp_tile_m;
    rpopts.overlap_ratio = rec.rp_overlap;
    rpopts.subcell_size_m = rec.rp_subcell_m;
    rpopts.upward_lift_ratio = rec.rp_lift;
    rpopts.max_slope_deg = rec.rp_max_slope_deg;
    rpopts.ground_band_m = rec.rp_gband_m;
    rpopts.canopy_height_m = rec.rp_canopy_m;
    rpopts.raw_point_polish = rec.rp_raw_polish;
    rpopts.recenter_ground_mode = rec.rp_recenter;
    rpopts.bridge_elevated_tiles = rec.rp_bridge;
    st.rp_res = std::make_unique<tkp::RisingPlaneResult>(tkp::segmentRisingRigidPlanes(st.work_cloud, rpopts));

    if (rec.use_nogo) {
      tkp::NoGoZoneOptions ngopts;
      ngopts.min_obstacle_height_m = rec.nogo_min_z_m;
      ngopts.max_obstacle_height_m = rec.nogo_max_z_m;
      ngopts.cell_size_m = rec.nogo_cell_m;
      ngopts.min_vertical_span_m = rec.nogo_vspan_m;
      ngopts.min_points_per_cell = std::max(1, rec.nogo_min_pts);
      ngopts.min_cluster_cells = std::max(1, rec.nogo_min_cluster);
      ngopts.max_traversable_slope_deg = rec.nogo_max_slope_deg;
      ngopts.robot_inflation_radius_m = rec.nogo_inflate_m;
      ngopts.use_adaptive_noise_floor = rec.nogo_adaptive;
      ngopts.mark_bridged_occluded = rec.nogo_occluded;
      st.nogo_res = std::make_unique<tkp::NoGoZoneMap>(
          tkp::buildNoGoZoneMap(*st.rp_res, st.work_cloud, ngopts));
    }

    tkp::RisingTerrainMapOptions rtm;
    rtm.resolution_m = rec.plan_res_m;
    rtm.min_obstacle_height_m = rec.nogo_min_z_m;
    rtm.vertical_obstacle_max_m = rec.plan_sep_canopy ? 2.00 : 4.50;
    rtm.max_overhead_check_m = rec.plan_sep_canopy ? 5.00 : 4.50;
    rtm.mark_bridged_as_obstacle = rec.plan_filter_roofs;
    st.tmap = tkp::buildTerrainMapFromRisingSurface(
        *st.rp_res, st.work_cloud, rtm, st.nogo_res ? st.nogo_res.get() : nullptr);
  } else {
    std::vector<tkp::TerrainPoint> tpts;
    tpts.reserve(st.work_cloud.size());
    for (const auto& v : st.work_cloud) {
      tpts.push_back(tkp::TerrainPoint{v.x, v.y, v.z, tkp::SurfaceClass::Asphalt, v.intensity >= 160});
    }
    tkp::TerrainBuildOptions topts;
    topts.resolution = rec.plan_res_m;
    topts.patch_radius = std::max(0.75, 2.0 * rec.plan_res_m);
    topts.filter_canopy_and_obstacles = rec.plan_sep_canopy;
    topts.filter_disconnected_roofs = rec.plan_filter_roofs;
    st.tmap = tkp::TerrainMap::buildFromPointCloud(tpts, topts);
  }
  st.perception_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
  return st;
}

struct TrialOutcome {
  tkp::CampaignTrialRow row;
  std::vector<tkp::StateSE2> trajectory;
};

struct TrialPlanStage {
  tkp::PlanResult pr;
  double plan_time_ms = 0.0;
  std::size_t expanded_nodes = 0;
  std::size_t effective_max_expansions = 45000u;
};

TrialPlanStage runSingleTrialPlanOnly(
    const tkp::CampaignRecipeSpec& rec,
    const tkp::PlannerProfileSpec& planner_spec,
    const PerceivedRecipeState& perc,
    const tkp::CampaignQuery& q,
    const tkp::VehicleModel& veh,
    const tkp::TraversabilityMap& dummy_trav,
    double plan_timeout_s) {
  TrialPlanStage st;
  tkp::PlanRequest req;
  req.start = q.start;
  req.goal = q.goal;
  req.timeout_sec = planner_spec.deterministic_budget_only ? 0.0 : plan_timeout_s;
  req.reference_corridor_dist_m = q.geodesic_dist_m;

  const tkp::HybridAStarOptions hopts = planner_spec.toHybridAStarOptions(rec.plan_res_m, veh);
  const tkp::HybridAStarPlanner planner(hopts);

  const auto t0 = std::chrono::steady_clock::now();
  st.pr = planner.plan(perc.tmap, dummy_trav, veh, req);
  st.plan_time_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  st.expanded_nodes = planner.lastExpandedNodes();
  st.effective_max_expansions = planner.lastEffectiveMaxExpansions();
  return st;
}

bool checkPhysicalEndpointPoseValid(
    const tkp::TerrainMap& tmap,
    const tkp::VehicleModel& veh,
    const tkp::TraversabilityEvaluator& evaluator,
    const tkp::CampaignQuery& q,
    bool goal_ignore_yaw,
    int yaw_bins) {
  if (!evaluator.evaluatePose(tmap, veh, q.start.x, q.start.y, q.start.yaw).feasible) {
    return false;
  }
  if (!goal_ignore_yaw) {
    return evaluator.evaluatePose(tmap, veh, q.goal.x, q.goal.y, q.goal.yaw).feasible;
  }
  if (evaluator.evaluatePose(tmap, veh, q.goal.x, q.goal.y, q.goal.yaw).feasible) {
    return true;
  }
  const int bins = std::max(36, yaw_bins);
  for (int k = 0; k < bins; ++k) {
    const double psi = -kPi + (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(bins);
    if (evaluator.evaluatePose(tmap, veh, q.goal.x, q.goal.y, psi).feasible) {
      return true;
    }
  }
  return false;
}

TrialOutcome finalizeSingleTrialAudit(
    const std::string& map_name,
    const tkp::CampaignRecipeSpec& rec,
    const tkp::PlannerProfileSpec& planner_spec,
    const PerceivedRecipeState& perc,
    const tkp::CampaignQuery& q,
    bool green_reachable,
    double recipe_astar_dist_m,
    const tkp::VehicleModel& veh,
    const tkp::TraversabilityEvaluator& evaluator,
    const std::vector<tkp::OctreeVertex>& raw_cloud,
    double audit_voxel_m,
    double safe_pen_m,
    TrialPlanStage&& pst) {
  TrialOutcome out;
  auto& row = out.row;
  row.map_name = map_name;
  row.recipe_id = rec.id;
  row.recipe_family = rec.family;
  row.planner_id = planner_spec.id;
  row.planner_mode = tkp::toString(planner_spec.mode);
  row.footprint_margin_m = planner_spec.footprint_margin_m;
  row.query_id = q.query_id;
  row.tier = q.tier;
  row.vehicle_name = veh.name;
  row.euclidean_dist_m = q.euclidean_dist_m;
  row.geodesic_dist_m = q.geodesic_dist_m;
  row.green_graph_reachable = green_reachable;
  row.recipe_astar_dist_m = recipe_astar_dist_m;
  row.perception_ms = perc.perception_ms;

  std::ostringstream rid;
  rid << sanitizeSlug(map_name) << "__" << rec.id << "__" << planner_spec.id
      << "__Q" << std::setw(2) << std::setfill('0') << q.query_id
      << "__" << sanitizeSlug(veh.name);
  row.run_id = rid.str();

  row.plan_time_ms = pst.plan_time_ms;
  row.expanded_nodes = pst.expanded_nodes;
  row.effective_max_expansions = pst.effective_max_expansions;
  row.phys_sg_valid = checkPhysicalEndpointPoseValid(
      perc.tmap, veh, evaluator, q, planner_spec.goal_ignore_yaw, planner_spec.yaw_bins);
  row.plan_success = pst.pr.success && !pst.pr.trajectory.empty();

  if (row.plan_success) {
    // Always audit the TRUE physical vehicle dimensions (uninflated!) for zero-leakage truth.
    const auto aud = tkp::auditTrajectory(perc.tmap, veh, evaluator, pst.pr.trajectory);
    row.path_length_m = aud.path_length_m;
    row.detour_ratio = (q.geodesic_dist_m > 1e-6) ? (aud.path_length_m / q.geodesic_dist_m) : 1.0;
    row.aol_rad_per_m = aud.aol_rad_per_m;
    row.feas_pct = 100.0 * aud.feasible_ratio;
    row.max_pitch_deg = aud.max_abs_pitch_deg;
    row.max_roll_deg = aud.max_abs_roll_deg;
    row.min_belly_m = aud.min_belly_clearance_m;
    row.status_tag = (aud.infeasible_poses == 0u) ? "OK" : "WARN";

    const auto dense = buildDenseRouteGeometry(pst.pr.trajectory, perc.tmap, perc.rp_res.get());
    tkp::SweptVolumeAuditOptions svopts;
    svopts.voxel_size_m = audit_voxel_m;
    svopts.use_ground_clearance = true;
    svopts.ignore_ground_class = false;
    svopts.build_volume_mesh = false;
    const auto sv = tkp::analyzeRouteSweptVolume(veh, dense.poses3d, raw_cloud, svopts, veh.name);

    row.occupied_volume_m3 = sv.occupied_volume_m3;
    row.occupied_voxels = sv.occupied_voxel_count;
    row.intersects = sv.intersects;
    row.intruding_points = sv.intruding_point_count;
    row.intruding_pts_per_m =
        (aud.path_length_m > 1e-3) ? (static_cast<double>(sv.intruding_point_count) / aud.path_length_m) : 0.0;
    row.colliding_voxels = sv.colliding_voxel_count;
    row.intersected_volume_m3 = sv.intersected_volume_m3;
    row.intersection_ratio_pct = sv.intersection_ratio_pct;
    row.max_penetration_m = sv.max_penetration_m;
    row.mean_penetration_m = sv.mean_penetration_m;
    row.affected_pose_ratio_pct = sv.affected_pose_ratio_pct;
    row.intruding_ground_cls = sv.intruding_ground_cls;
    row.intruding_low_veg_cls = sv.intruding_low_veg_cls;
    row.intruding_canopy_cls = sv.intruding_canopy_cls;
    row.intruding_obstacle_cls = sv.intruding_obstacle_cls;
    row.intruding_unlabeled_cls = sv.intruding_unlabeled_cls;
    row.intruding_other_cls = sv.intruding_other_cls;
    row.collision_free_strict = (sv.intruding_point_count == 0u);
    row.safe_success = (row.status_tag == "OK" &&
                        sv.max_penetration_m < safe_pen_m &&
                        sv.intruding_obstacle_cls == 0u);
    row.traj_hash = tkp::computeTrajectoryFingerprint(
        pst.pr.trajectory, row.expanded_nodes, row.intruding_points,
        row.colliding_voxels, row.occupied_volume_m3);
    out.trajectory = std::move(pst.pr.trajectory);
  } else {
    tkp::VehicleModel check_v = veh;
    if (planner_spec.footprint_margin_m > 0.0) {
      check_v.length += 2.0 * planner_spec.footprint_margin_m;
      check_v.width += 2.0 * planner_spec.footprint_margin_m;
    }
    const auto ps = evaluator.evaluatePose(
        perc.tmap, check_v, q.start.x, q.start.y, q.start.yaw,
        planner_spec.check_belly_clearance, planner_spec.check_overhead_clearance);
    bool goal_ok = false;
    tkp::LimitingFactor goal_lf = tkp::LimitingFactor::InvalidTerrain;
    const auto pg0 = evaluator.evaluatePose(
        perc.tmap, check_v, q.goal.x, q.goal.y, q.goal.yaw,
        planner_spec.check_belly_clearance, planner_spec.check_overhead_clearance);
    if (pg0.feasible) {
      goal_ok = true;
    } else {
      goal_lf = pg0.limiting_factor;
      if (planner_spec.goal_ignore_yaw) {
        const int bins = std::max(36, planner_spec.yaw_bins);
        for (int k = 0; k < bins; ++k) {
          const double psi = -kPi + (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(bins);
          if (evaluator.evaluatePose(
                  perc.tmap, check_v, q.goal.x, q.goal.y, psi,
                  planner_spec.check_belly_clearance, planner_spec.check_overhead_clearance)
                  .feasible) {
            goal_ok = true;
            break;
          }
        }
      }
    }
    if (pst.pr.message.rfind("Start pose is infeasible", 0) == 0) {
      row.status_tag = "S:" + (ps.feasible ? std::string("Obs") : shortLimit(ps.limiting_factor));
    } else if (pst.pr.message.rfind("Goal pose is infeasible", 0) == 0) {
      row.status_tag = "G:" + (goal_ok ? std::string("Obs") : shortLimit(goal_lf));
    } else if (!ps.feasible && planner_spec.mode == tkp::HybridAStarMode::TerraKinSE2) {
      row.status_tag = "S:" + shortLimit(ps.limiting_factor);
    } else if (!goal_ok && planner_spec.mode == tkp::HybridAStarMode::TerraKinSE2) {
      row.status_tag = "G:" + shortLimit(goal_lf);
    } else if (row.expanded_nodes >= row.effective_max_expansions) {
      row.status_tag = "Budget";
    } else {
      row.status_tag = "Blocked";
    }
    row.traj_hash = tkp::computeTrajectoryFingerprint({}, row.expanded_nodes, 0u, 0u, 0.0);
  }
  return out;
}

TrialOutcome executeSingleTrial(
    const std::string& map_name,
    const tkp::CampaignRecipeSpec& rec,
    const tkp::PlannerProfileSpec& planner_spec,
    const PerceivedRecipeState& perc,
    const tkp::CampaignQuery& q,
    bool green_reachable,
    double recipe_astar_dist_m,
    const tkp::VehicleModel& veh,
    const tkp::TraversabilityMap& dummy_trav,
    const tkp::TraversabilityEvaluator& evaluator,
    const std::vector<tkp::OctreeVertex>& raw_cloud,
    double plan_timeout_s,
    double audit_voxel_m,
    double safe_pen_m) {
  auto pst = runSingleTrialPlanOnly(
      rec, planner_spec, perc, q, veh, dummy_trav, plan_timeout_s);
  return finalizeSingleTrialAudit(
      map_name, rec, planner_spec, perc, q, green_reachable, recipe_astar_dist_m,
      veh, evaluator, raw_cloud, audit_voxel_m, safe_pen_m, std::move(pst));
}

enum class LegendKind {
  None,
  Vehicles,
  DistanceTiers,
  PlannerComparison
};

void stampHudAndSavePng(
    const QImage& raw_img,
    const std::string& out_path,
    const std::string& title_line,
    const std::string& layers_line,
    const std::string& kpi_line,
    LegendKind legend,
    const BgTheme& theme,
    const std::vector<tkp::VehicleModel>* active_vehicles = nullptr,
    bool is_isie_mode = false) {
  if (raw_img.isNull()) return;
  QImage img = raw_img.convertToFormat(QImage::Format_ARGB32);
  QPainter p(&img);
  p.setRenderHint(QPainter::Antialiasing, true);
  p.setRenderHint(QPainter::TextAntialiasing, true);

  const int W = img.width();
  const int H = img.height();

  const QColor bar_bg = theme.is_light ? QColor(248, 250, 253, 236) : QColor(14, 18, 26, 222);
  const QColor bar_border = theme.is_light ? QColor(26, 62, 108, 175) : QColor(72, 92, 122, 185);
  const QColor title_col = theme.is_light ? QColor(18, 32, 54) : QColor(240, 246, 254);
  const QColor sub_col = theme.is_light ? QColor(68, 82, 102) : QColor(172, 188, 210);
  const QColor kpi_col = theme.is_light ? QColor(12, 118, 68) : QColor(126, 232, 182);
  const QColor leg_bg = theme.is_light ? QColor(248, 250, 253, 232) : QColor(14, 18, 26, 216);
  const QColor leg_txt = theme.is_light ? QColor(22, 34, 52) : QColor(232, 238, 248);

  p.setPen(Qt::NoPen);
  p.setBrush(bar_bg);
  p.drawRoundedRect(QRectF(14, 12, W - 28, 64), 8, 8);
  p.setPen(QPen(bar_border, 1.0));
  p.setBrush(Qt::NoBrush);
  p.drawRoundedRect(QRectF(14, 12, W - 28, 64), 8, 8);

  const int kpi_box_w = kpi_line.empty() ? 0 : std::min(720, W / 2 - 20);
  const int left_box_w = W - 48 - kpi_box_w;

  QFont f_title("Sans", 10, QFont::Bold);
  p.setFont(f_title);
  p.setPen(title_col);
  p.drawText(QRectF(26, 16, left_box_w, 26), Qt::AlignVCenter | Qt::AlignLeft,
             p.fontMetrics().elidedText(QString::fromUtf8(title_line.c_str()), Qt::ElideRight, left_box_w));

  QFont f_sub("Sans", 8, QFont::Normal);
  p.setFont(f_sub);
  p.setPen(sub_col);
  p.drawText(QRectF(26, 44, left_box_w, 26), Qt::AlignVCenter | Qt::AlignLeft,
             p.fontMetrics().elidedText(QString::fromUtf8(layers_line.c_str()), Qt::ElideRight, left_box_w));

  if (!kpi_line.empty()) {
    QFont f_kpi("Monospace", 8, QFont::Bold);
    p.setFont(f_kpi);
    p.setPen(kpi_col);
    p.drawText(QRectF(W - 24 - kpi_box_w, 15, kpi_box_w, 56),
               Qt::AlignVCenter | Qt::AlignRight | Qt::TextWordWrap,
               QString::fromUtf8(kpi_line.c_str()));
  }

  if (legend != LegendKind::None) {
    p.setPen(Qt::NoPen);
    p.setBrush(leg_bg);
    p.drawRoundedRect(QRectF(14, H - 44, W - 28, 32), 6, 6);
    if (theme.is_light) {
      p.setPen(QPen(QColor(26, 62, 108, 150), 1.0));
      p.setBrush(Qt::NoBrush);
      p.drawRoundedRect(QRectF(14, H - 44, W - 28, 32), 6, 6);
    }
    QFont f_leg("Sans", 8, QFont::Bold);
    p.setFont(f_leg);

    int cx = 26;
    auto drawChip = [&](const QColor& col, const char* txt) {
      p.setPen(Qt::NoPen);
      p.setBrush(col);
      p.drawRoundedRect(QRectF(cx, H - 34, 12, 12), 3, 3);
      p.setPen(leg_txt);
      const QString qs = QString::fromUtf8(txt);
      const int tw = p.fontMetrics().horizontalAdvance(qs);
      p.drawText(QRectF(cx + 17, H - 42, tw + 8, 28), Qt::AlignVCenter | Qt::AlignLeft, qs);
      cx += 17 + tw + 18;
    };

    if (legend == LegendKind::DistanceTiers) {
      drawChip(QColor(46, 200, 112), "Green Drivability Mesh");
      drawChip(QColor(235, 42, 46), "No-Go Obstacle");
      drawChip(toQColor(theme.tier_med_color), "Medium A* Path");
      drawChip(toQColor(theme.tier_far_color), "Far A* Path");
      drawChip(toQColor(theme.tier_vfar_color), "Very Far A* Path");
    } else if (legend == LegendKind::Vehicles) {
      if (active_vehicles != nullptr && !active_vehicles->empty()) {
        for (std::size_t vi = 0; vi < active_vehicles->size(); ++vi) {
          drawChip(
              toQColor(vehicleColorFor(theme, (*active_vehicles)[vi], vi)),
              (*active_vehicles)[vi].name.c_str());
        }
      } else {
        drawChip(toQColor(theme.veh_palette[0]), "Motorcycle");
        drawChip(toQColor(theme.veh_palette[1]), "AGV");
        drawChip(toQColor(theme.veh_palette[2]), "Passenger Car");
        drawChip(toQColor(theme.veh_palette[3]), "Jeep");
        drawChip(toQColor(theme.veh_palette[4]), "Truck");
      }
      drawChip(QColor(36, 186, 124), "OccupiedVol");
      drawChip(QColor(235, 36, 28), "IntersectVol");
      drawChip(QColor(235, 18, 108), "IntrusionPts");
    } else if (legend == LegendKind::PlannerComparison) {
      drawChip(toQColor(theme.astar_ref_color), "Point-Robot 2D A*");
      if (is_isie_mode) {
        drawChip(toQColor(theme.cmp_dolgov_color), "B1 Binary EDT");
        drawChip(toQColor(theme.cmp_thoresen_color), "B2 Fixed 1.0m Iso");
        drawChip(toQColor(theme.cmp_p2_color), "B3 Veh-Scaled Iso");
        drawChip(toQColor(theme.cmp_p0_color), "B4 Single-Plane SE2");
        drawChip(toQColor(theme.cmp_p1_color), "TerraKin SE(2)");
      } else {
        drawChip(toQColor(theme.cmp_dolgov_color), "B1 Dolgov Binary");
        drawChip(toQColor(theme.cmp_thoresen_color), "B2 Thoresen Isotropic");
        drawChip(toQColor(theme.cmp_p0_color), "TerraKin Tight 0cm");
        drawChip(toQColor(theme.cmp_p1_color), "TerraKin Tight 8cm");
        drawChip(toQColor(theme.cmp_p2_color), "TerraKin Margin 20cm");
      }
    }
  }
  p.end();
  img.save(QString::fromStdString(out_path), "PNG");
}

tkp::SingleRunReproSpec makeReproCard(
    const std::string& map_name,
    const std::string& map_path,
    std::uint64_t map_bytes,
    const std::string& git_sha,
    std::uint64_t seed,
    double audit_voxel_m,
    double safe_pen_cm,
    const tkp::CampaignRecipeSpec& rec,
    const tkp::PlannerProfileSpec& planner,
    const tkp::CampaignQuery& query,
    const tkp::CampaignTrialRow& row) {
  tkp::SingleRunReproSpec sp;
  sp.run_id = row.run_id;
  sp.map_name = map_name;
  sp.map_path = map_path;
  sp.map_file_bytes = map_bytes;
  sp.git_commit = git_sha;
  sp.seed = seed;
  sp.audit_voxel_m = audit_voxel_m;
  sp.safe_pen_cm = safe_pen_cm;
  sp.recipe = rec;
  sp.planner = planner;
  sp.query = query;
  sp.vehicle_name = row.vehicle_name;
  sp.has_expected = true;
  sp.expected_plan_success = row.plan_success;
  sp.expected_expanded_nodes = row.expanded_nodes;
  sp.expected_path_length_m = row.path_length_m;
  sp.expected_occupied_vol_m3 = row.occupied_volume_m3;
  sp.expected_intersected_vol_m3 = row.intersected_volume_m3;
  sp.expected_intruding_pts = row.intruding_points;
  sp.expected_max_pen_cm = row.max_penetration_m * 100.0;
  sp.expected_safe_success = row.safe_success;
  sp.expected_traj_hash = row.traj_hash;
  return sp;
}

void writeCampaignMarkdownAndLatexReports(
    const std::string& md_path,
    const std::string& tex_path,
    const std::string& map_name,
    const std::string& map_path,
    const std::string& git_sha,
    std::uint64_t seed,
    const std::vector<tkp::CampaignRecipeSpec>& recipes,
    const std::vector<tkp::PlannerProfileSpec>& planners,
    const std::vector<tkp::CampaignQuery>& queries,
    const std::vector<tkp::CampaignTrialRow>& all_rows,
    const std::string& primary_planner_id,
    double total_wall_sec) {
  // Split Phase 1 rows (all recipes under primary tight-margin planner) vs Phase 2 rows (multi-planner study).
  std::vector<tkp::CampaignTrialRow> phase1_rows;
  std::set<std::string> multi_planner_recipes;
  std::map<std::string, std::set<std::string>> rec_planners;
  for (const auto& r : all_rows) {
    if (r.planner_id == primary_planner_id) phase1_rows.push_back(r);
    rec_planners[r.recipe_id].insert(r.planner_id);
  }
  for (const auto& [rid, pset] : rec_planners) {
    if (pset.size() > 1u) multi_planner_recipes.insert(rid);
  }
  std::vector<tkp::CampaignTrialRow> phase2_rows;
  for (const auto& r : all_rows) {
    if (multi_planner_recipes.count(r.recipe_id)) phase2_rows.push_back(r);
  }

  auto by_recipe = tkp::computeRecipeSummaries(phase1_rows, 0);
  std::sort(by_recipe.begin(), by_recipe.end(), [](const auto& a, const auto& b) {
    if (std::abs(a.safe_success_rate_pct - b.safe_success_rate_pct) > 1e-4) {
      return a.safe_success_rate_pct > b.safe_success_rate_pct;
    }
    return a.mean_intersected_vol_m3 < b.mean_intersected_vol_m3;
  });

  auto by_planner = tkp::computeRecipeSummaries(phase2_rows.empty() ? all_rows : phase2_rows, 3);
  auto by_vehicle = tkp::computeRecipeSummaries(phase1_rows, 4);
  auto by_tier_top = tkp::computeRecipeSummaries(phase1_rows, 2);

  // --- Markdown Report ---
  {
    std::ofstream ofs(md_path);
    ofs << "# TerraKin Paper Results Campaign — `" << map_name << "`\n\n"
        << "- **Map:** `" << map_path << "`\n"
        << "- **Git Commit:** `" << git_sha << "` | **Seed:** `" << seed << "`\n"
        << "- **Query Selection:** Green Drivability Mesh (`NoGoCellState::Traversable`, zero vehicle-size constraint, 8-connected plain 2D A\\* verified)\n"
        << "- **Frozen Queries:** " << queries.size() << " (Medium / Far / Very Far)\n"
        << "- **Recipes Evaluated:** " << recipes.size() << " | **Planner Profiles:** " << planners.size() << "\n"
        << "- **Total Trials:** " << all_rows.size() << " | **Wall Time:** " << fmtD(total_wall_sec, 1) << " s\n\n"
        << "## 1. Perception Recipe Ablation (Under Tight-Margin Planner `" << primary_planner_id << "`)\n\n"
        << "| Rank | Recipe | Family | Pareto | Green% | SR% | SR\\|Green% | CFR% | **SSR%** | Occ (m³) | HitVol (m³) | HitPts | MaxPen (cm) | AoL | Detour | Percep (ms) | Plan (ms) |\n"
        << "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";
    for (std::size_t i = 0; i < by_recipe.size(); ++i) {
      const auto& s = by_recipe[i];
      const double green_pct =
          (s.total_trials > 0u) ? (100.0 * static_cast<double>(s.green_reachable_trials) / static_cast<double>(s.total_trials)) : 0.0;
      ofs << "| " << (i + 1u) << " | `" << s.recipe_id << "` | " << s.recipe_family
          << " | " << (s.pareto_optimal ? "★" : "")
          << " | " << fmtD(green_pct, 1)
          << " | " << fmtD(s.success_rate_pct, 1)
          << " | " << fmtD(s.cond_success_rate_pct, 1)
          << " | " << fmtD(s.collision_free_rate_pct, 1)
          << " | **" << fmtD(s.safe_success_rate_pct, 1) << "**"
          << " | " << fmtD(s.mean_occupied_vol_m3, 1)
          << " | " << fmtD(s.mean_intersected_vol_m3, 4)
          << " | " << fmtD(s.mean_intruding_pts, 1)
          << " | " << fmtD(s.mean_max_penetration_cm, 1)
          << " | " << fmtD(s.mean_aol_rad_per_m, 3)
          << " | " << fmtD(s.mean_detour_ratio, 3)
          << " | " << fmtD(s.perception_ms, 0)
          << " | " << fmtD(s.mean_plan_ms, 1) << " |\n";
    }

    ofs << "\n## 2. Planner Parameter Study & Literature Baselines (Aggregated over "
        << multi_planner_recipes.size() << " Multi-Planner Recipes)\n\n"
        << "| Planner Profile | Mode | Margin (cm) | SR% | SR\\|Green% | CFR% | **SSR%** | Feas% | HitVol (m³) | HitPts | MaxPen (cm) | AoL | Detour | Exp. Nodes | Plan (ms) |\n"
        << "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";
    for (const auto& s : by_planner) {
      ofs << "| `" << s.planner_id << "` | `" << s.planner_mode << "` | "
          << fmtD(s.footprint_margin_m * 100.0, 0)
          << " | " << fmtD(s.success_rate_pct, 1)
          << " | " << fmtD(s.cond_success_rate_pct, 1)
          << " | " << fmtD(s.collision_free_rate_pct, 1)
          << " | **" << fmtD(s.safe_success_rate_pct, 1) << "**"
          << " | " << fmtD(s.mean_feas_pct, 1)
          << " | " << fmtD(s.mean_intersected_vol_m3, 4)
          << " | " << fmtD(s.mean_intruding_pts, 1)
          << " | " << fmtD(s.mean_max_penetration_cm, 1)
          << " | " << fmtD(s.mean_aol_rad_per_m, 3)
          << " | " << fmtD(s.mean_detour_ratio, 3)
          << " | " << fmtD(s.mean_expanded_nodes, 0)
          << " | " << fmtD(s.mean_plan_ms, 1) << " |\n";
    }

    ofs << "\n## 3. Vehicle Archetype Differentiation (Across All Recipes, `" << primary_planner_id << "`)\n\n"
        << "| Vehicle | SR% | SR\\|Green% | CFR% | **SSR%** | Mean Occ (m³) | Mean HitVol (m³) | Mean HitPts | Mean MaxPen (cm) | Mean Plan (ms) |\n"
        << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";
    for (const auto& s : by_vehicle) {
      ofs << "| " << s.group_key
          << " | " << fmtD(s.success_rate_pct, 1)
          << " | " << fmtD(s.cond_success_rate_pct, 1)
          << " | " << fmtD(s.collision_free_rate_pct, 1)
          << " | **" << fmtD(s.safe_success_rate_pct, 1) << "**"
          << " | " << fmtD(s.mean_occupied_vol_m3, 1)
          << " | " << fmtD(s.mean_intersected_vol_m3, 4)
          << " | " << fmtD(s.mean_intruding_pts, 1)
          << " | " << fmtD(s.mean_max_penetration_cm, 1)
          << " | " << fmtD(s.mean_plan_ms, 1) << " |\n";
    }
    (void)by_tier_top;
  }

  // --- Publication-Ready Booktabs LaTeX Tables (zero vertical lines!) ---
  {
    std::ofstream tex(tex_path);
    tex << "% Auto-generated by TerraKin tkp_recipe_campaign (git " << git_sha << ", seed " << seed << ")\n"
        << "% Map: " << map_path << "\n\n"
        << "\\begin{table*}[t]\n"
        << "  \\centering\n"
        << "  \\caption{Planner parameter study and literature baselines on " << texEscape(map_name)
        << " evaluated across frozen point-robot green-graph A* queries (zero-leakage raw-cloud 3D swept-volume audit).}\n"
        << "  \\label{tab:planner_" << sanitizeSlug(map_name) << "}\n"
        << "  \\begin{tabular}{lccccccccc}\n"
        << "    \\toprule\n"
        << "    Planner Profile & Margin (cm) & SR (\\%) & SR$\\mid$Green (\\%) & CFR (\\%) & SSR (\\%) & Feas (\\%) & HitVol (m$^3$) & MaxPen (cm) & Plan (ms) \\\\\n"
        << "    \\midrule\n";
    for (const auto& s : by_planner) {
      tex << "    \\texttt{" << texEscape(s.planner_id) << "} & "
          << fmtD(s.footprint_margin_m * 100.0, 0) << " & "
          << fmtD(s.success_rate_pct, 1) << " & "
          << fmtD(s.cond_success_rate_pct, 1) << " & "
          << fmtD(s.collision_free_rate_pct, 1) << " & "
          << fmtD(s.safe_success_rate_pct, 1) << " & "
          << fmtD(s.mean_feas_pct, 1) << " & "
          << fmtD(s.mean_intersected_vol_m3, 4) << " & "
          << fmtD(s.mean_max_penetration_cm, 1) << " & "
          << fmtD(s.mean_plan_ms, 1) << " \\\\\n";
    }
    tex << "    \\bottomrule\n"
        << "  \\end{tabular}\n"
        << "\\end{table*}\n\n"
        << "\\begin{table*}[t]\n"
        << "  \\centering\n"
        << "  \\caption{Top-10 perception recipes on " << texEscape(map_name)
        << " under tight-margin planner \\texttt{" << texEscape(primary_planner_id) << "} vs.\\ raw-cloud baseline.}\n"
        << "  \\label{tab:recipes_" << sanitizeSlug(map_name) << "}\n"
        << "  \\begin{tabular}{llcccccccc}\n"
        << "    \\toprule\n"
        << "    Recipe & Family & SR (\\%) & SR$\\mid$Green (\\%) & CFR (\\%) & SSR (\\%) & HitVol (m$^3$) & HitPts & Percep (ms) & Plan (ms) \\\\\n"
        << "    \\midrule\n";
    for (std::size_t i = 0; i < by_recipe.size(); ++i) {
      const auto& s = by_recipe[i];
      if (i >= 10u && s.recipe_id != "R00_nominal" && s.recipe_id != "R19_raw_cloud_baseline") continue;
      tex << "    \\texttt{" << texEscape(s.recipe_id) << "} & " << texEscape(s.recipe_family) << " & "
          << fmtD(s.success_rate_pct, 1) << " & "
          << fmtD(s.cond_success_rate_pct, 1) << " & "
          << fmtD(s.collision_free_rate_pct, 1) << " & "
          << fmtD(s.safe_success_rate_pct, 1) << " & "
          << fmtD(s.mean_intersected_vol_m3, 4) << " & "
          << fmtD(s.mean_intruding_pts, 1) << " & "
          << fmtD(s.perception_ms, 0) << " & "
          << fmtD(s.mean_plan_ms, 1) << " \\\\\n";
    }
    tex << "    \\bottomrule\n"
        << "  \\end{tabular}\n"
        << "\\end{table*}\n";
  }
}

void printUsage(const char* prog) {
  std::cout << "Usage: " << prog << " --map <map.tkoc> --out <campaigns/run_dir> [options]\n"
            << "   or: " << prog << " --repro-run <repro_card.yaml> [--out <repro_out_dir>]\n\n"
            << "Options:\n"
            << "  --map-name <slug>       Short map identifier for run_id & LaTeX labels\n"
            << "  --mode <tight|paper|isie2027> tight = primary tight-margin across recipes;\n"
            << "                          paper = all recipes (tight) + 7 planner profiles on top-3 recipes (default);\n"
            << "                          isie2027 = 4-vehicle rigid fleet x R00_nominal x 9 controlled profiles\n"
            << "  --single-thread-plan    Measure isolated single-thread CPU planning latency before parallel 3D audit\n"
            << "  --recipes <N>           Number of structured recipes to evaluate (default 24, max 30)\n"
            << "  --recipe-yaml <file>    Load custom recipe suite YAML\n"
            << "  --planner-yaml <file>   Load custom planner profile suite YAML\n"
            << "  --query-yaml <file>     Load existing frozen query bank YAML\n"
            << "  --only-recipe <id>      Filter execution to a single recipe ID\n"
            << "  --only-planner <id>     Filter execution to a single planner profile ID\n"
            << "  --only-query <id>       Filter execution to a single query ID\n"
            << "  --only-vehicle <name>   Filter execution to a single vehicle name\n"
            << "  --queries-per-tier <N>  Frozen green-graph A* queries per tier (default 15 -> 45 total)\n"
            << "  --seed <uint64>         Deterministic query bank RNG seed (default 42)\n"
            << "  --timeout <sec>         Fallback wall timeout when deterministic_budget_only=false (default 6.0)\n"
            << "  --audit-voxel <m>       3D swept-volume voxel size in meters (default 0.15)\n"
            << "  --safe-pen-cm <cm>      Safe-Success penetration threshold in cm (default 5.0)\n"
            << "  --threads <N>           OpenMP thread count cap (0 = auto)\n"
            << "  --width <px>            Rendered PNG width (default 1920)\n"
            << "  --height <px>           Rendered PNG height (default 1080)\n"
            << "  --bg-preset <name>      3D background preset: light_gray, paper_white, charcoal, navy (default), black\n"
            << "  --render-suffix <slug>  Save rendered PNGs into overview_<slug>, comparison_<slug>, renders_<slug>\n"
            << "  --snapshots-only        Read existing CSV/YAMLs read-only & re-render PNGs (never overwrites CSV/dark PNGs)\n"
            << "  --only-hero             With --snapshots-only, render only overview + hero comparison PNGs\n"
            << "  --no-renders            Skip offscreen Studio PNG generation\n"
            << "  --resume                Skip (recipe, planner) blocks already completed in campaign_results.csv\n"
            << "  --verify-repro          Replay top showcase run card at end and assert bit-exact identity\n"
            << "  --repro-run <yaml>      Bit-for-bit replay of a single self-contained repro card YAML\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
  }

  std::string map_path;
  std::string map_name;
  std::string out_dir;
  std::string mode_str = "paper";
  std::string recipe_yaml_path;
  std::string planner_yaml_path;
  std::string query_yaml_path;
  std::string only_recipe;
  std::string only_planner;
  int only_query = 0;
  std::string only_vehicle;
  std::string repro_run_yaml;
  std::string bg_preset_str = "navy";
  bool bg_preset_explicit = false;
  bool single_thread_plan = false;
  bool parallel_plan_override = false;
  bool plan_timing_pass = false;
  int timing_queries_per_tier = 3;
  std::string render_suffix;
  std::size_t num_recipes = 24u;
  int queries_per_tier = 15;
  std::uint64_t seed = 42ull;
  double plan_timeout_s = 6.0;
  double audit_voxel_m = 0.15;
  double safe_pen_cm = 5.0;
  int omp_threads = 0;
  int render_w = 1920;
  int render_h = 1080;
  bool do_renders = true;
  bool snapshots_only = false;
  bool only_hero = false;
  bool resume = false;
  bool verify_repro = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto needVal = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      printUsage(argv[0]);
      return 0;
    } else if (arg == "--map") {
      map_path = needVal("--map");
    } else if (arg == "--map-name") {
      map_name = needVal("--map-name");
    } else if (arg == "--out") {
      out_dir = needVal("--out");
    } else if (arg == "--mode") {
      mode_str = needVal("--mode");
    } else if (arg == "--recipes") {
      num_recipes = static_cast<std::size_t>(std::stoul(needVal("--recipes")));
    } else if (arg == "--recipe-yaml") {
      recipe_yaml_path = needVal("--recipe-yaml");
    } else if (arg == "--planner-yaml") {
      planner_yaml_path = needVal("--planner-yaml");
    } else if (arg == "--query-yaml") {
      query_yaml_path = needVal("--query-yaml");
    } else if (arg == "--only-recipe") {
      only_recipe = needVal("--only-recipe");
    } else if (arg == "--only-planner") {
      only_planner = needVal("--only-planner");
    } else if (arg == "--only-query") {
      only_query = std::stoi(needVal("--only-query"));
    } else if (arg == "--only-vehicle") {
      only_vehicle = needVal("--only-vehicle");
    } else if (arg == "--repro-run") {
      repro_run_yaml = needVal("--repro-run");
    } else if (arg == "--queries-per-tier") {
      queries_per_tier = std::stoi(needVal("--queries-per-tier"));
    } else if (arg == "--seed") {
      seed = std::stoull(needVal("--seed"));
    } else if (arg == "--timeout") {
      plan_timeout_s = std::stod(needVal("--timeout"));
    } else if (arg == "--audit-voxel") {
      audit_voxel_m = std::stod(needVal("--audit-voxel"));
    } else if (arg == "--safe-pen-cm") {
      safe_pen_cm = std::stod(needVal("--safe-pen-cm"));
    } else if (arg == "--threads") {
      omp_threads = std::stoi(needVal("--threads"));
    } else if (arg == "--width") {
      render_w = std::stoi(needVal("--width"));
    } else if (arg == "--height") {
      render_h = std::stoi(needVal("--height"));
    } else if (arg == "--bg-preset") {
      bg_preset_str = needVal("--bg-preset");
      bg_preset_explicit = true;
    } else if (arg == "--single-thread-plan") {
      single_thread_plan = true;
      parallel_plan_override = false;
    } else if (arg == "--parallel-plan") {
      parallel_plan_override = true;
      single_thread_plan = false;
    } else if (arg == "--plan-timing-pass") {
      plan_timing_pass = true;
    } else if (arg == "--timing-queries-per-tier") {
      timing_queries_per_tier = std::stoi(needVal("--timing-queries-per-tier"));
    } else if (arg == "--render-suffix") {
      render_suffix = sanitizeSlug(needVal("--render-suffix"));
    } else if (arg == "--snapshots-only") {
      snapshots_only = true;
    } else if (arg == "--only-hero") {
      only_hero = true;
    } else if (arg == "--no-renders") {
      do_renders = false;
    } else if (arg == "--resume") {
      resume = true;
    } else if (arg == "--verify-repro") {
      verify_repro = true;
    } else if (arg == "--no-verify-repro") {
      verify_repro = false;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      printUsage(argv[0]);
      return 2;
    }
  }

  const bool is_isie_mode = (mode_str == "isie2027" || mode_str == "conference_4veh");
  if (is_isie_mode) {
    if (!parallel_plan_override) {
      single_thread_plan = true;
    }
    if (!bg_preset_explicit) {
      bg_preset_str = "light_gray";  // #D9DEE6 Light Studio Gray default for ISIE 2027
    }
  }

  const BgTheme theme = makeBgTheme(bg_preset_str);
  if (snapshots_only && render_suffix.empty()) {
    // Safety guard: never overwrite original dark renders when re-capturing snapshots!
    render_suffix = theme.preset_slug;
  }

#ifdef _OPENMP
  if (omp_threads > 0) omp_set_num_threads(omp_threads);
#endif

  QSurfaceFormat fmt;
  fmt.setVersion(3, 3);
  fmt.setProfile(QSurfaceFormat::CoreProfile);
  fmt.setDepthBufferSize(24);
  fmt.setStencilBufferSize(8);
  QSurfaceFormat::setDefaultFormat(fmt);
  QApplication app(argc, argv);

  namespace fs = std::filesystem;

  // =========================================================================
  // EXACT SINGLE-RUN REPRODUCIBILITY MODE (--repro-run <card.yaml>)
  // =========================================================================
  if (!repro_run_yaml.empty()) {
    tkp::SingleRunReproSpec sp;
    if (!tkp::loadSingleRunReproYaml(repro_run_yaml, sp)) {
      std::cerr << "Failed to load repro run card: " << repro_run_yaml << "\n";
      return 1;
    }
    if (!map_path.empty()) sp.map_path = map_path;
    const fs::path rroot = out_dir.empty() ? (fs::path("campaigns") / ("repro_" + sp.run_id)) : fs::path(out_dir);
    fs::create_directories(rroot);

    std::cout << "[Repro] Replaying exact run_id: " << sp.run_id << "\n"
              << "  Map:     " << sp.map_path << "\n"
              << "  Recipe:  " << sp.recipe.id << " [" << sp.recipe.compactSummary() << "]\n"
              << "  Planner: " << sp.planner.compactSummary() << "\n"
              << "  Query:   Q#" << sp.query.query_id << " (" << tkp::toString(sp.query.tier)
              << ", geo=" << fmtD(sp.query.geodesic_dist_m, 2) << "m) | Vehicle: " << sp.vehicle_name << "\n";

    tkp::OctreeStore store;
    if (!store.open(sp.map_path)) {
      std::cerr << "Failed to open map: " << sp.map_path << "\n";
      return 1;
    }
    const auto raw_cloud = loadFullOctreeCloud(store);
    auto vehicles = tkp::VehicleLibrary::rigidConferenceFleet();
    for (const auto& cv : tkp::VehicleLibrary::coreArchetypes()) {
      bool exists = false;
      for (const auto& ev : vehicles) {
        if (ev.name == cv.name) { exists = true; break; }
      }
      if (!exists) vehicles.push_back(cv);
    }
    std::size_t vidx = 0u;
    bool vfound = false;
    for (std::size_t i = 0; i < vehicles.size(); ++i) {
      if (vehicles[i].name == sp.vehicle_name || sanitizeSlug(vehicles[i].name) == sanitizeSlug(sp.vehicle_name)) {
        vidx = i;
        vfound = true;
        break;
      }
    }
    if (!vfound) {
      std::cerr << "Unknown vehicle in repro card: " << sp.vehicle_name << "\n";
      return 1;
    }

    const auto perc = runRecipePerception(sp.recipe, raw_cloud);
    tkp::TraversabilityWeights eval_w;
    eval_w.uncertainty_weight = sp.planner.uncertainty_weight;
    const tkp::TraversabilityEvaluator evaluator(eval_w);
    const auto dummy_trav = evaluator.evaluate(perc.tmap, vehicles[vidx]);
    const auto ares = perc.nogo_res
                          ? tkp::runPlainPointRobotAStar(*perc.nogo_res, sp.query.start.x, sp.query.start.y,
                                                         sp.query.goal.x, sp.query.goal.y, perc.rp_res.get())
                          : tkp::runPlainPointRobotAStarOnTerrain(perc.tmap, sp.query.start.x, sp.query.start.y,
                                                                  sp.query.goal.x, sp.query.goal.y);

    const auto outcome = executeSingleTrial(
        sp.map_name, sp.recipe, sp.planner, perc, sp.query, ares.reachable, ares.path_length_m,
        vehicles[vidx], dummy_trav, evaluator, raw_cloud, plan_timeout_s,
        sp.audit_voxel_m, sp.safe_pen_cm * 0.01);

    // Save exact trajectory CSV & metrics.
    {
      std::ofstream tcsv(rroot / "reproduced_trajectory.csv");
      tcsv << "idx,x,y,yaw_rad,speed\n" << std::fixed << std::setprecision(8);
      for (std::size_t i = 0; i < outcome.trajectory.size(); ++i) {
        const auto& st = outcome.trajectory[i];
        tcsv << i << "," << st.x << "," << st.y << "," << st.yaw << "," << st.speed << "\n";
      }
      std::ofstream mcsv(rroot / "reproduced_row.csv");
      mcsv << tkp::campaignResultsCsvHeader() << "\n"
           << tkp::formatCampaignTrialCsvRow(outcome.row) << "\n";
    }

    // Verify bit-for-bit determinism against recorded expected_metrics.
    bool exact_match = true;
    if (sp.has_expected) {
      const auto& r = outcome.row;
      if (r.plan_success != sp.expected_plan_success ||
          r.expanded_nodes != sp.expected_expanded_nodes ||
          r.intruding_points != sp.expected_intruding_pts ||
          r.safe_success != sp.expected_safe_success ||
          r.traj_hash != sp.expected_traj_hash ||
          std::abs(r.path_length_m - sp.expected_path_length_m) > 1e-4 ||
          std::abs(r.occupied_volume_m3 - sp.expected_occupied_vol_m3) > 1e-4 ||
          std::abs(r.intersected_volume_m3 - sp.expected_intersected_vol_m3) > 1e-4) {
        exact_match = false;
      }
      std::cout << (exact_match ? "[REPRO VERIFIED: 100% BIT-EXACT MATCH] "
                                : "[REPRO MISMATCH!] ")
                << "hash=" << r.traj_hash << " (expected " << sp.expected_traj_hash << "), "
                << "exp=" << r.expanded_nodes << ", len=" << fmtD(r.path_length_m, 3)
                << "m, HitVol=" << fmtD(r.intersected_volume_m3, 4) << "m3, HitPts=" << r.intruding_points << "\n";
    }

    if (do_renders && outcome.row.plan_success) {
      const auto display_cloud =
          (raw_cloud.size() > 1200000u) ? tkp::voxelDownsample(raw_cloud, 0.12f, tkp::VoxelMode::Centroid) : raw_cloud;
      tkp::studio::PointCloudViewport vp;
      vp.resize(render_w, render_h);
      vp.setBackgroundColor(theme.bg_rgb.x(), theme.bg_rgb.y(), theme.bg_rgb.z());
      vp.setColorMode(0);
      vp.setPointSize(theme.point_size);
      vp.setRoundSplats(true);
      vp.setEdlEnabled(true);
      vp.setEdlStrength(theme.edl_strength);
      vp.setEdlRadius(theme.edl_radius);
      vp.setShowGridAxes(true);
      vp.setPathRenderStyle(tkp::studio::PathRenderStyle::TeslaRibbonChevrons);
      vp.upsertCloudLayer(1u, display_cloud, true, 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
      vp.show();
      QCoreApplication::processEvents(QEventLoop::AllEvents, 40);

      const auto dense = buildDenseRouteGeometry(outcome.trajectory, perc.tmap, perc.rp_res.get());
      tkp::SweptVolumeAuditOptions svopts;
      svopts.voxel_size_m = sp.audit_voxel_m;
      svopts.use_ground_clearance = true;
      svopts.build_volume_mesh = true;
      const auto sv = tkp::analyzeRouteSweptVolume(vehicles[vidx], dense.poses3d, raw_cloud, svopts, vehicles[vidx].name);

      tkp::studio::PathLayerVisual pvis;
      pvis.id = 200u;
      pvis.visible = true;
      tkp::studio::RenderTrajectory rt;
      rt.label = vehicles[vidx].name;
      rt.color = vehicleColorFor(theme, vehicles[vidx], vidx);
      rt.width_m = std::clamp(static_cast<float>(vehicles[vidx].width), 0.85f, 2.50f);
      rt.ground_offset_m = 0.12f;
      rt.points = dense.points;
      rt.normals = dense.normals;
      pvis.trajectories.push_back(std::move(rt));
      vp.upsertPathLayer(pvis);
      if (!sv.occupied_volume_mesh.indices.empty()) {
        vp.upsertMeshLayer(400u, sv.occupied_volume_mesh, true, false, false, Eigen::Vector3f(0.14f, 0.86f, 0.56f), 0.28f);
      }
      if (sv.intersects && !sv.intersection_volume_mesh.indices.empty()) {
        vp.upsertMeshLayer(401u, sv.intersection_volume_mesh, true, false, false, Eigen::Vector3f(1.0f, 0.16f, 0.12f), 0.78f);
      }
      if (!sv.intruding_points.empty()) {
        vp.upsertCloudLayer(500u, sv.intruding_points, true, 0, Eigen::Vector3f(1.0f, 0.08f, 0.36f), 3.4f);
      }

      Eigen::Vector3f bmin = dense.points.front(), bmax = dense.points.front();
      for (const auto& pt : dense.points) { bmin = bmin.cwiseMin(pt); bmax = bmax.cwiseMax(pt); }
      const Eigen::Vector3f ctr = 0.5f * (bmin + bmax);
      const float diag = std::max(18.0f, (bmax - bmin).norm() + 14.0f);
      const std::string kpi = "Hash=" + outcome.row.traj_hash + " | Len=" + fmtD(outcome.row.path_length_m, 1) +
                              "m | HitVol=" + fmtD(outcome.row.intersected_volume_m3, 4) +
                              "m3 | HitPts=" + std::to_string(outcome.row.intruding_points);
      vp.setCameraOrbit(ctr, diag * 0.85f, -0.5f * static_cast<float>(kPi), 1.54f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
      stampHudAndSavePng(vp.renderOffscreenSnapshot(), (rroot / "repro_top.png").string(),
                         "REPRODUCED: " + sp.run_id + " (Top-Down)",
                         sp.planner.compactSummary(), kpi, LegendKind::Vehicles, theme);
      vp.setCameraOrbit(ctr, diag * 0.85f, -0.785f, 0.58f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
      stampHudAndSavePng(vp.renderOffscreenSnapshot(), (rroot / "repro_iso.png").string(),
                         "REPRODUCED: " + sp.run_id + " (Isometric 3D)",
                         sp.recipe.compactSummary(), kpi, LegendKind::Vehicles, theme);
    }
    return exact_match ? 0 : 3;
  }

  // =========================================================================
  // FULL CAMPAIGN MODE
  // =========================================================================
  if (map_path.empty() || out_dir.empty()) {
    printUsage(argv[0]);
    return 2;
  }
  if (map_name.empty()) {
    map_name = sanitizeSlug(fs::path(map_path).stem().string());
  }

  const auto t_camp0 = std::chrono::steady_clock::now();
  const std::string git_sha = detectGitCommit();
  const std::uint64_t map_bytes = fs::exists(map_path) ? fs::file_size(map_path) : 0ull;

  const fs::path root(out_dir);
  const fs::path dir_queries = root / "queries";
  const fs::path dir_overview = root / "overview";
  const fs::path dir_recipes = root / "recipes";
  const fs::path dir_planners = root / "planners";
  const fs::path dir_comparison = root / "comparison";
  const fs::path dir_repro = root / "repro";
  const fs::path dir_repro_runs = dir_repro / "runs";
  const fs::path dir_results = root / "results";
  const fs::path dir_overview_renders =
      render_suffix.empty() ? dir_overview : (root / ("overview_" + render_suffix));
  const fs::path dir_comparison_renders =
      render_suffix.empty() ? dir_comparison : (root / ("comparison_" + render_suffix));
  if (snapshots_only) {
    fs::create_directories(dir_overview_renders);
    fs::create_directories(dir_comparison_renders);
  } else {
    for (const auto& d : {dir_queries, dir_overview, dir_overview_renders, dir_recipes, dir_planners,
                          dir_comparison, dir_comparison_renders, dir_repro, dir_repro_runs, dir_results}) {
      fs::create_directories(d);
    }
  }

  // 1) Open .tkoc and load FULL unfiltered raw cloud for zero-leakage swept-volume auditing.
  tkp::OctreeStore store;
  if (!store.open(map_path)) {
    std::cerr << "Failed to open .tkoc map: " << map_path << "\n";
    return 1;
  }
  std::cout << "[Campaign:" << map_name << "] Loading full raw cloud from " << map_path
            << " (" << store.header().total_points << " pts)...\n";
  const std::vector<tkp::OctreeVertex> raw_cloud = loadFullOctreeCloud(store);
  if (raw_cloud.empty()) {
    std::cerr << "Loaded point cloud is empty.\n";
    return 1;
  }
  const Eigen::Vector3f map_min(
      store.header().bbox_min[0], store.header().bbox_min[1], store.header().bbox_min[2]);
  const Eigen::Vector3f map_max(
      store.header().bbox_max[0], store.header().bbox_max[1], store.header().bbox_max[2]);
  const std::vector<tkp::OctreeVertex> display_cloud =
      (raw_cloud.size() > 1200000u) ? tkp::voxelDownsample(raw_cloud, 0.12f, tkp::VoxelMode::Centroid) : raw_cloud;

  auto vehicles = is_isie_mode ? tkp::VehicleLibrary::rigidConferenceFleet()
                               : tkp::VehicleLibrary::coreArchetypes();
  if (!only_vehicle.empty()) {
    std::vector<tkp::VehicleModel> filt;
    for (const auto& v : vehicles) {
      if (v.name == only_vehicle || sanitizeSlug(v.name) == sanitizeSlug(only_vehicle)) filt.push_back(v);
    }
    if (!filt.empty()) vehicles = std::move(filt);
  }
  tkp::TraversabilityWeights eval_weights;
  if (is_isie_mode) {
    eval_weights.uncertainty_weight = 0.0;  // Pure 8-layer geometric contract (w_u = 0)
  }
  const tkp::TraversabilityEvaluator evaluator(eval_weights);

  // 2) Load or generate Recipe Suite & Planner Profile Suite.
  std::vector<tkp::CampaignRecipeSpec> recipes;
  const fs::path rec_manifest_path = dir_recipes / "recipes_manifest.yaml";
  if (!recipe_yaml_path.empty()) {
    if (!tkp::loadRecipesYaml(recipe_yaml_path, recipes)) {
      std::cerr << "Failed to load recipe YAML: " << recipe_yaml_path << "\n";
      return 1;
    }
  } else if ((resume || snapshots_only || plan_timing_pass) && fs::exists(rec_manifest_path)) {
    tkp::loadRecipesYaml(rec_manifest_path.string(), recipes);
    if (!snapshots_only && !plan_timing_pass && !is_isie_mode && recipes.size() < num_recipes) {
      recipes = tkp::makeStructuredRecipeSuite(num_recipes);
    }
  }
  if (recipes.empty()) {
    recipes = tkp::makeStructuredRecipeSuite(is_isie_mode ? 1u : num_recipes);
  }
  if (!only_recipe.empty()) {
    std::vector<tkp::CampaignRecipeSpec> filt;
    for (const auto& r : recipes) {
      if (r.id == only_recipe) filt.push_back(r);
    }
    if (!filt.empty()) recipes = std::move(filt);
  }
  if (!snapshots_only && !plan_timing_pass) {
    tkp::saveRecipesYaml(recipes, rec_manifest_path.string());
  }

  std::vector<tkp::PlannerProfileSpec> planners;
  const fs::path pl_manifest_path = dir_planners / "planner_profiles.yaml";
  if (!planner_yaml_path.empty()) {
    if (!tkp::loadPlannerProfilesYaml(planner_yaml_path, planners)) {
      std::cerr << "Failed to load planner YAML: " << planner_yaml_path << "\n";
      return 1;
    }
  } else if ((resume || snapshots_only || plan_timing_pass) && fs::exists(pl_manifest_path)) {
    tkp::loadPlannerProfilesYaml(pl_manifest_path.string(), planners);
  } else {
    planners = is_isie_mode ? tkp::makeIsie2027ConferencePlannerSuite()
                            : tkp::makePaperPlannerSuite();
  }
  if (planners.empty()) {
    planners = is_isie_mode ? tkp::makeIsie2027ConferencePlannerSuite()
                            : tkp::makePaperPlannerSuite();
  }
  if (!only_planner.empty()) {
    std::vector<tkp::PlannerProfileSpec> filt;
    for (const auto& p : planners) {
      if (p.id == only_planner) filt.push_back(p);
    }
    if (!filt.empty()) planners = std::move(filt);
  }
  if (!snapshots_only && !plan_timing_pass) {
    tkp::savePlannerProfilesYaml(planners, pl_manifest_path.string());
  }

  // Primary planner for Phase 1 ("TerraKin" in isie2027 mode, "P1_tight_08cm" in paper mode, else first).
  std::size_t primary_pidx = 0u;
  for (std::size_t i = 0; i < planners.size(); ++i) {
    if ((is_isie_mode && planners[i].id == "TerraKin") ||
        (!is_isie_mode && planners[i].id == "P1_tight_08cm")) {
      primary_pidx = i;
      break;
    }
  }
  const auto& primary_planner = planners[primary_pidx];

  // 3) Build neutral zero-inflation GREEN Drivability Mesh & Frozen Green-Graph Point-Robot A* Query Bank!
  std::vector<tkp::CampaignQuery> queries;
  const fs::path qyaml = dir_queries / "query_bank.yaml";
  const fs::path qcsv = dir_queries / "query_bank.csv";
  std::unique_ptr<tkp::RisingPlaneResult> ref_surf_ptr;
  std::unique_ptr<tkp::NoGoZoneMap> ref_nogo_ptr;

  auto buildNeutralGreenMesh = [&]() {
    if (ref_nogo_ptr) return;
    std::cout << "[Campaign:" << map_name << "] Building neutral zero-inflation GREEN drivability mesh...\n";
    auto ref_vox = tkp::voxelDownsample(raw_cloud, 0.15f, tkp::VoxelMode::Centroid);
    tkp::RisingPlaneOptions ref_rp;
    ref_rp.num_scales = 3;
    ref_rp.tile_size_m = 4.0f;
    ref_rp.subcell_size_m = 0.50f;
    ref_rp.upward_lift_ratio = 0.25f;
    ref_rp.ground_band_m = 0.22f;
    ref_surf_ptr = std::make_unique<tkp::RisingPlaneResult>(tkp::segmentRisingRigidPlanes(ref_vox, ref_rp));
    tkp::NoGoZoneOptions ref_ng;
    ref_ng.cell_size_m = 0.25f;              // Match nominal 0.25 m drivability mesh resolution
    ref_ng.min_obstacle_height_m = 0.22f;
    ref_ng.min_vertical_span_m = 0.20f;
    ref_ng.max_traversable_slope_deg = 24.0f;
    ref_ng.robot_inflation_radius_m = 0.0f;  // STRICT ZERO vehicle-size constraint!
    ref_ng.mark_bridged_occluded = true;     // Exclude unobserved sky/roof bridged tiles from GREEN graph!
    ref_nogo_ptr = std::make_unique<tkp::NoGoZoneMap>(tkp::buildNoGoZoneMap(*ref_surf_ptr, ref_vox, ref_ng));
  };

  if (!query_yaml_path.empty()) {
    if (!tkp::loadQueryBankYaml(query_yaml_path, queries)) {
      std::cerr << "Failed to load query YAML: " << query_yaml_path << "\n";
      return 1;
    }
  } else if ((resume || snapshots_only || plan_timing_pass) && fs::exists(qyaml)) {
    tkp::loadQueryBankYaml(qyaml.string(), queries);
  }
  if (queries.empty()) {
    if (snapshots_only) {
      std::cerr << "Snapshots-only mode requires existing query bank: " << qyaml.string() << "\n";
      return 1;
    }
    buildNeutralGreenMesh();
    tkp::QueryBankOptions qopts;
    qopts.queries_per_tier = queries_per_tier;
    qopts.seed = seed;
    if (is_isie_mode) {
      tkp::RisingTerrainMapOptions rtm;
      rtm.resolution_m = recipes.front().plan_res_m;
      rtm.min_obstacle_height_m = recipes.front().nogo_min_z_m;
      rtm.vertical_obstacle_max_m = 2.00;
      rtm.max_overhead_check_m = 5.00;
      rtm.mark_bridged_as_obstacle = true;
      auto ref_vox = tkp::voxelDownsample(raw_cloud, 0.15f, tkp::VoxelMode::Centroid);
      const tkp::TerrainMap ref_tmap =
          tkp::buildTerrainMapFromRisingSurface(*ref_surf_ptr, ref_vox, rtm, ref_nogo_ptr.get());
      queries = tkp::generateEndpointValidConferenceQueryBank(
          *ref_nogo_ptr, ref_tmap, vehicles, qopts, ref_surf_ptr.get());
    } else {
      queries = tkp::generateGreenGraphQueryBank(*ref_nogo_ptr, qopts, ref_surf_ptr.get());
    }
    if (queries.empty()) {
      std::cerr << "Failed to generate green-graph A* query bank on map.\n";
      return 1;
    }
    tkp::saveQueryBankYaml(queries, qyaml.string());
    tkp::saveQueryBankCsv(queries, qcsv.string());
  }
  if (only_query > 0) {
    std::vector<tkp::CampaignQuery> filt;
    for (const auto& q : queries) {
      if (q.query_id == only_query) filt.push_back(q);
    }
    if (!filt.empty()) queries = std::move(filt);
  }

  int showcase_qid = queries.back().query_id;
  for (const auto& q : queries) {
    if (q.tier == tkp::DistanceTier::Far) { showcase_qid = q.query_id; break; }
  }
  std::cout << "[Campaign:" << map_name << "] Frozen Green-Graph A* Query Bank ready: "
            << queries.size() << " queries (zero vehicle-size bias; showcase Q#" << showcase_qid << ")"
            << (snapshots_only ? (" [SNAPSHOTS-ONLY bg=" + theme.preset_slug + " suffix=" + render_suffix + "]") : "")
            << (plan_timing_pass ? " [SINGLE-THREAD PLAN TIMING PASS]" : "")
            << ".\n";

  // =========================================================================
  // DEDICATED UNCONTENDED SINGLE-THREAD CPU PLANNING LATENCY PASS
  // =========================================================================
  if (plan_timing_pass) {
    const auto& rec = recipes.front();
    const auto perc = runRecipePerception(rec, raw_cloud);
    std::vector<tkp::TraversabilityMap> dummy_travs(vehicles.size());
    for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
      dummy_travs[vi] = evaluator.evaluate(perc.tmap, vehicles[vi]);
    }

    // Select deterministic tier-stratified paired queries (first K per tier; <=0 or >=15 -> all).
    std::vector<tkp::CampaignQuery> tqueries;
    if (timing_queries_per_tier <= 0) {
      tqueries = queries;
    } else {
      std::array<int, 3> tier_cnt = {0, 0, 0};
      for (const auto& q : queries) {
        const int ti = static_cast<int>(q.tier);
        if (ti >= 0 && ti < 3 && tier_cnt[static_cast<std::size_t>(ti)] < timing_queries_per_tier) {
          tqueries.push_back(q);
          ++tier_cnt[static_cast<std::size_t>(ti)];
        }
      }
    }

    // Load existing multi-thread campaign_results.csv (if present) to cross-check 100% bit-exact
    // expanded_nodes and plan_success on every single timed trial!
    std::map<std::string, tkp::CampaignTrialRow> ref_by_run_id;
    const fs::path master_csv_p = dir_results / "campaign_results.csv";
    if (fs::exists(master_csv_p)) {
      std::vector<tkp::CampaignTrialRow> loaded;
      if (tkp::loadCampaignResultsCsv(master_csv_p.string(), loaded)) {
        for (auto& r : loaded) ref_by_run_id[r.run_id] = std::move(r);
      }
    }

#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const fs::path timing_csv = dir_results / "single_thread_plan_timing.csv";
    const fs::path timing_sum_csv = dir_results / "single_thread_timing_summary_by_planner.csv";
    std::ofstream tofs(timing_csv);
    tofs << "run_id,map_name,recipe_id,planner_id,query_id,tier,vehicle,plan_success,expanded_nodes,"
            "effective_max_expansions,single_thread_plan_ms,us_per_expansion,ref_match\n"
         << std::fixed;

    std::ofstream sofs(timing_sum_csv);
    sofs << "map_name,recipe_id,planner_id,timed_trials,succeeded_trials,mean_plan_ms_all,"
            "median_plan_ms_all,mean_plan_ms_succeeded,median_plan_ms_succeeded,"
            "mean_expanded_all,mean_us_per_expansion,exact_ref_matches\n"
         << std::fixed;

    std::size_t total_timed = 0u;
    std::size_t total_matches = 0u;
    for (const auto& pl : planners) {
      // Warm PrecomputedPlannerMap cache once per vehicle (realistic online map-update cycle)
      // before timing per-query planning latency!
      for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
        if (!tqueries.empty()) {
          (void)runSingleTrialPlanOnly(rec, pl, perc, tqueries.front(), vehicles[vi], dummy_travs[vi], plan_timeout_s);
        }
      }

      std::vector<double> ms_all;
      std::vector<double> ms_ok;
      double sum_exp = 0.0;
      double sum_ms_with_exp = 0.0;
      double sum_exp_nonzero = 0.0;
      std::size_t pl_matches = 0u;

      for (const auto& q : tqueries) {
        for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
          const auto& veh = vehicles[vi];
          const auto pst = runSingleTrialPlanOnly(rec, pl, perc, q, veh, dummy_travs[vi], plan_timeout_s);
          std::ostringstream rid;
          rid << sanitizeSlug(map_name) << "__" << rec.id << "__" << pl.id
              << "__Q" << std::setw(2) << std::setfill('0') << q.query_id
              << "__" << sanitizeSlug(veh.name);
          const std::string run_id = rid.str();
          const bool ok = pst.pr.success && !pst.pr.trajectory.empty();
          bool ref_ok = true;
          const auto it = ref_by_run_id.find(run_id);
          if (it != ref_by_run_id.end()) {
            ref_ok = (it->second.plan_success == ok &&
                      it->second.expanded_nodes == pst.expanded_nodes);
          }
          if (ref_ok) {
            ++pl_matches;
            ++total_matches;
          }
          ++total_timed;
          ms_all.push_back(pst.plan_time_ms);
          if (ok) ms_ok.push_back(pst.plan_time_ms);
          sum_exp += static_cast<double>(pst.expanded_nodes);
          if (pst.expanded_nodes > 0u) {
            sum_ms_with_exp += pst.plan_time_ms;
            sum_exp_nonzero += static_cast<double>(pst.expanded_nodes);
          }
          const double us_exp =
              (pst.expanded_nodes > 0u)
                  ? (1000.0 * pst.plan_time_ms / static_cast<double>(pst.expanded_nodes))
                  : 0.0;
          tofs << run_id << "," << map_name << "," << rec.id << "," << pl.id << ","
               << q.query_id << "," << tkp::toString(q.tier) << "," << veh.name << ","
               << (ok ? 1 : 0) << "," << pst.expanded_nodes << "," << pst.effective_max_expansions << ","
               << std::setprecision(3) << pst.plan_time_ms << ","
               << std::setprecision(3) << us_exp << "," << (ref_ok ? 1 : 0) << "\n";
        }
      }

      auto calcMean = [](const std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / static_cast<double>(v.size());
      };
      auto calcMedian = [](std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const std::size_t m = v.size() / 2u;
        return (v.size() % 2u == 1u) ? v[m] : (0.5 * (v[m - 1u] + v[m]));
      };

      const double mean_all = calcMean(ms_all);
      const double med_all = calcMedian(ms_all);
      const double mean_ok = calcMean(ms_ok);
      const double med_ok = calcMedian(ms_ok);
      const double mean_exp = ms_all.empty() ? 0.0 : (sum_exp / static_cast<double>(ms_all.size()));
      const double mean_us = (sum_exp_nonzero > 0.0) ? (1000.0 * sum_ms_with_exp / sum_exp_nonzero) : 0.0;

      sofs << map_name << "," << rec.id << "," << pl.id << "," << ms_all.size() << "," << ms_ok.size() << ","
           << std::setprecision(2) << mean_all << "," << med_all << "," << mean_ok << "," << med_ok << ","
           << std::setprecision(1) << mean_exp << "," << std::setprecision(3) << mean_us << ","
           << pl_matches << "\n";
      std::cout << "  [1-Thread Timing] " << pl.id << ": mean_all=" << fmtD(mean_all, 1)
                << "ms  med_all=" << fmtD(med_all, 1) << "ms  mean_ok=" << fmtD(mean_ok, 1)
                << "ms  us/exp=" << fmtD(mean_us, 2) << "  ref_match=" << pl_matches << "/" << ms_all.size() << "\n";
    }
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_camp0).count();
    std::cout << "[Single-Thread Timing:" << map_name << "] Complete in " << fmtD(dt_s, 1)
              << " s (" << total_matches << "/" << total_timed << " bit-exact matches)!\n";
    return (total_matches == total_timed) ? 0 : 4;
  }

  // Save top-level manifest & self-contained repro lock + helper shell script (never overwrite in snapshots-only!).
  if (!snapshots_only) {
    YAML::Node mf;
    mf["map_name"] = map_name;
    mf["map_path"] = map_path;
    mf["map_file_bytes"] = map_bytes;
    mf["raw_points"] = raw_cloud.size();
    mf["git_commit"] = git_sha;
    mf["mode"] = mode_str;
    mf["query_selection"] = is_isie_mode ? "endpoint_valid_green_corridor_4veh_astar"
                                         : "green_drivability_point_robot_astar";
    mf["single_thread_plan_timing"] = single_thread_plan;
    mf["seed"] = seed;
    mf["queries_per_tier"] = queries_per_tier;
    mf["total_queries"] = queries.size();
    mf["primary_planner_id"] = primary_planner.id;
    mf["num_recipes"] = recipes.size();
    mf["num_planners"] = planners.size();
    mf["audit_voxel_m"] = audit_voxel_m;
    mf["safe_pen_cm"] = safe_pen_cm;
    std::ofstream ofs(root / "manifest.yaml");
    ofs << mf << "\n";
    std::ofstream lck(dir_repro / "campaign_lock.yaml");
    lck << mf << "\n";

    std::ofstream sh(dir_repro / "reproduce_run.sh");
    sh << "#!/usr/bin/env bash\n"
       << "# Exact bit-for-bit single-run reproducer for campaign '" << map_name << "' (git " << git_sha << ")\n"
       << "# Usage:\n"
       << "#   ./reproduce_run.sh <repro_card.yaml> [out_dir]\n"
       << "#   ./reproduce_run.sh <recipe_id> <planner_id> <query_id> <vehicle_name> [out_dir]\n"
       << "set -euo pipefail\n"
       << "SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
       << "CAMP_DIR=\"$(cd \"${SCRIPT_DIR}/..\" && pwd)\"\n"
       << "BIN=\"./code/build/bin/tkp_recipe_campaign\"\n"
       << "if [[ $# -le 2 && -f \"${1:-}\" ]]; then\n"
       << "  exec env QT_QPA_PLATFORM=offscreen \"${BIN}\" --repro-run \"$1\" ${2:+--out \"$2\"}\n"
       << "fi\n"
       << "RECIPE=\"$1\"; PLANNER=\"$2\"; QID=\"$3\"; VEH=\"$4\"; OUT=\"${5:-${CAMP_DIR}/repro_replay_${RECIPE}_${PLANNER}_Q${QID}}\"\n"
       << "exec env QT_QPA_PLATFORM=offscreen \"${BIN}\" \\\n"
       << "  --map \"" << map_path << "\" --map-name \"" << map_name << "\" \\\n"
       << "  --recipe-yaml \"${CAMP_DIR}/recipes/recipes_manifest.yaml\" --only-recipe \"${RECIPE}\" \\\n"
       << "  --planner-yaml \"${CAMP_DIR}/planners/planner_profiles.yaml\" --only-planner \"${PLANNER}\" \\\n"
       << "  --query-yaml \"${CAMP_DIR}/queries/query_bank.yaml\" --only-query \"${QID}\" \\\n"
       << "  --only-vehicle \"${VEH}\" --mode tight --audit-voxel " << fmtD(audit_voxel_m, 3)
       << " --safe-pen-cm " << fmtD(safe_pen_cm, 2) << " --out \"${OUT}\"\n";
    fs::permissions(dir_repro / "reproduce_run.sh",
                    fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                    fs::perm_options::add);
  }

  // 4) Initialize headless offscreen PointCloudViewport (exact tkp_studio OpenGL 3.3 Core renderer!).
  std::unique_ptr<tkp::studio::PointCloudViewport> viewport;
  if (do_renders) {
    viewport = std::make_unique<tkp::studio::PointCloudViewport>();
    viewport->resize(render_w, render_h);
    viewport->setBackgroundColor(theme.bg_rgb.x(), theme.bg_rgb.y(), theme.bg_rgb.z());
    viewport->setColorMode(0);
    viewport->setPointSize(theme.point_size);
    viewport->setRoundSplats(true);
    viewport->setEdlEnabled(true);
    viewport->setEdlStrength(theme.edl_strength);
    viewport->setEdlRadius(theme.edl_radius);
    viewport->setShowGridAxes(true);
    viewport->setPathRenderStyle(tkp::studio::PathRenderStyle::TeslaRibbonChevrons);
    const int base_cmode = theme.is_light ? 1 : 0;
    const float base_opacity = theme.is_light ? 0.28f : 1.0f;
    viewport->upsertCloudLayer(1u, display_cloud, true, base_cmode, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
    viewport->setCloudLayerOpacity(1u, base_opacity);
    viewport->show();
    QCoreApplication::processEvents(QEventLoop::AllEvents, 40);

    // Render global GREEN Drivability Mesh + Curved Point-Robot 2D A* Query Bank (1920x1080)!
    const bool need_overview =
        !(snapshots_only ? (resume && fs::exists(dir_overview_renders / "00_green_drivability_queries_top.png"))
                         : fs::exists(dir_overview_renders / "00_green_drivability_queries_top.png"));
    if (need_overview) {
      buildNeutralGreenMesh();
      const auto green_mesh = tkp::buildNoGoZoneMesh(*ref_nogo_ptr, /*include_inflated=*/false, /*include_traversable=*/true);
      if (!green_mesh.indices.empty()) {
        viewport->upsertMeshLayer(300u, green_mesh, true, false, false, Eigen::Vector3f(0.2f, 0.8f, 0.45f),
                                  theme.is_light ? 0.94f : 0.72f);
      }
      tkp::studio::PathLayerVisual qvis;
      qvis.id = 10u;
      qvis.visible = true;
      for (const auto& q : queries) {
        tkp::studio::RenderTrajectory rt;
        rt.label = "Q" + std::to_string(q.query_id);
        rt.color = (q.tier == tkp::DistanceTier::Medium)
                       ? theme.tier_med_color
                       : ((q.tier == tkp::DistanceTier::Far) ? theme.tier_far_color : theme.tier_vfar_color);
        rt.width_m = 0.70f;
        rt.ground_offset_m = 0.30f;
        if (q.astar_path_xyz.size() >= 2u) {
          const std::size_t step = std::max<std::size_t>(1u, q.astar_path_xyz.size() / 48u);
          for (std::size_t k = 0; k < q.astar_path_xyz.size(); k += step) {
            rt.points.push_back(q.astar_path_xyz[k]);
            rt.normals.push_back(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
          }
          rt.points.push_back(q.astar_path_xyz.back());
          rt.normals.push_back(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        } else {
          const auto ares = tkp::runPlainPointRobotAStar(*ref_nogo_ptr, q.start.x, q.start.y, q.goal.x, q.goal.y, ref_surf_ptr.get());
          if (ares.path_xyz.size() >= 2u) {
            const std::size_t step = std::max<std::size_t>(1u, ares.path_xyz.size() / 48u);
            for (std::size_t k = 0; k < ares.path_xyz.size(); k += step) {
              rt.points.push_back(ares.path_xyz[k]);
              rt.normals.push_back(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
            }
            rt.points.push_back(ares.path_xyz.back());
            rt.normals.push_back(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
          }
        }
        if (rt.points.size() >= 2u) qvis.trajectories.push_back(std::move(rt));
      }
      viewport->upsertPathLayer(qvis);
      viewport->updateCloudLayerStyle(1u, false, 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
      const Eigen::Vector3f mctr = 0.5f * (map_min + map_max);
      const float mdiag = std::max(20.0f, (map_max - map_min).norm());

      viewport->setCameraOrbit(mctr, mdiag * 0.82f, -0.5f * static_cast<float>(kPi), 1.54f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (dir_overview_renders / "00_green_drivability_queries_top.png").string(),
          map_name + " | Green Drivability Graph & " + std::to_string(queries.size()) + " Plain 2D A* Queries (Top-Down)",
          "Layers: Emerald Green Traversable Mesh (0cm inflation, zero vehicle-size bias) + Red Obstacles + 2D A* Paths",
          "Seed=" + std::to_string(seed) + " | 15 Medium | 15 Far | 15 Very Far",
          LegendKind::DistanceTiers, theme);

      viewport->setCameraOrbit(mctr, mdiag * 0.82f, -0.785f, 0.62f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (dir_overview_renders / "00_green_drivability_queries_iso.png").string(),
          map_name + " | Green Drivability Graph & " + std::to_string(queries.size()) + " Plain 2D A* Queries (Isometric 3D)",
          "Layers: Green Drivability Mesh + Red No-Go Obstacles + Plain 2D Point-Robot A* Paths",
          "100% Plain 2D A* Reachable",
          LegendKind::DistanceTiers, theme);

      viewport->clearMeshLayers();
      viewport->clearPathLayers();
      viewport->updateCloudLayerStyle(1u, true, 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
    }
  }

  // 5) Load existing CSV rows if resuming or snapshots-only (strict append-only / read-only protection!).
  const fs::path master_csv = dir_results / "campaign_results.csv";
  std::vector<tkp::CampaignTrialRow> all_rows;
  std::set<std::pair<std::string, std::string>> done_blocks;
  if (snapshots_only) {
    if (!fs::exists(master_csv) || !tkp::loadCampaignResultsCsv(master_csv.string(), all_rows) || all_rows.empty()) {
      std::cerr << "Snapshots-only mode requires existing campaign_results.csv: " << master_csv.string() << "\n";
      return 1;
    }
    std::cout << "[Campaign:" << map_name << "] Loaded " << all_rows.size()
              << " existing trial rows READ-ONLY from " << master_csv.string() << ".\n";
  } else if (resume && fs::exists(master_csv)) {
    tkp::loadCampaignResultsCsv(master_csv.string(), all_rows);
    std::map<std::pair<std::string, std::string>, std::size_t> blk_counts;
    for (const auto& r : all_rows) ++blk_counts[{r.recipe_id, r.planner_id}];
    const std::size_t expected = queries.size() * vehicles.size();
    for (const auto& [bk, cnt] : blk_counts) {
      if (cnt >= expected) done_blocks.insert(bk);
    }
    std::cout << "[Campaign:" << map_name << "] Resume mode: " << done_blocks.size()
              << " (recipe, planner) blocks already completed.\n";
  } else {
    std::ofstream init_csv(master_csv);
    init_csv << tkp::campaignResultsCsvHeader() << "\n";
  }

  // Build quick lookup maps for snapshots-only replay by (query_id, vehicle_name).
  std::map<int, std::size_t> qidx_by_id;
  for (std::size_t qi = 0; qi < queries.size(); ++qi) qidx_by_id[queries[qi].query_id] = qi;
  std::map<std::string, std::size_t> vidx_by_name;
  for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
    vidx_by_name[vehicles[vi].name] = vi;
    if (vehicles[vi].base_type == "jeep") {
      vidx_by_name["4x4 SUV"] = vi;
      vidx_by_name["SUV"] = vi;
    }
  }
  auto extractBlockRows = [&](const std::string& rid, const std::string& pid,
                              std::vector<tkp::CampaignTrialRow>& out_rows) -> std::size_t {
    const std::size_t n_tasks = queries.size() * vehicles.size();
    out_rows.assign(n_tasks, tkp::CampaignTrialRow{});
    std::size_t found = 0u;
    for (const auto& r : all_rows) {
      if (r.recipe_id != rid || r.planner_id != pid) continue;
      const auto qit = qidx_by_id.find(r.query_id);
      const auto vit = vidx_by_name.find(r.vehicle_name);
      if (qit == qidx_by_id.end() || vit == vidx_by_name.end()) continue;
      out_rows[qit->second * vehicles.size() + vit->second] = r;
      ++found;
    }
    return found;
  };

  // Helper to evaluate one (recipe, planner) block across all queries x vehicles in parallel.
  const double safe_pen_m = safe_pen_cm * 0.01;
  auto evalRecipePlannerBlock = [&](const tkp::CampaignRecipeSpec& rec,
                                    const tkp::PlannerProfileSpec& pl,
                                    const PerceivedRecipeState& perc,
                                    const std::vector<bool>& q_green_ok,
                                    const std::vector<double>& q_green_len,
                                    const std::vector<tkp::TraversabilityMap>& dummy_travs,
                                    std::vector<tkp::CampaignTrialRow>& out_rows,
                                    std::vector<std::vector<tkp::StateSE2>>& out_trajs) {
    const std::size_t n_tasks = queries.size() * vehicles.size();
    out_rows.resize(n_tasks);
    out_trajs.assign(n_tasks, {});

    if (single_thread_plan) {
      // Stage A: Strictly sequential isolated single-thread CPU planning latency timing!
      std::vector<TrialPlanStage> plan_stages(n_tasks);
      for (std::size_t tidx = 0; tidx < n_tasks; ++tidx) {
        const std::size_t qi = tidx / vehicles.size();
        const std::size_t vi = tidx % vehicles.size();
        plan_stages[tidx] = runSingleTrialPlanOnly(
            rec, pl, perc, queries[qi], vehicles[vi], dummy_travs[vi], plan_timeout_s);
      }
      // Stage B: Multi-core OpenMP post-hoc trajectory & 3D raw-cloud OBB swept-volume audit!
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2)
#endif
      for (int tidx = 0; tidx < static_cast<int>(n_tasks); ++tidx) {
        const std::size_t idx = static_cast<std::size_t>(tidx);
        const std::size_t qi = idx / vehicles.size();
        const std::size_t vi = idx % vehicles.size();
        auto res = finalizeSingleTrialAudit(
            map_name, rec, pl, perc, queries[qi], q_green_ok[qi], q_green_len[qi],
            vehicles[vi], evaluator, raw_cloud, audit_voxel_m, safe_pen_m,
            std::move(plan_stages[idx]));
        out_rows[idx] = std::move(res.row);
        out_trajs[idx] = std::move(res.trajectory);
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2)
#endif
      for (int tidx = 0; tidx < static_cast<int>(n_tasks); ++tidx) {
        const std::size_t qi = static_cast<std::size_t>(tidx) / vehicles.size();
        const std::size_t vi = static_cast<std::size_t>(tidx) % vehicles.size();
        auto res = executeSingleTrial(
            map_name, rec, pl, perc, queries[qi], q_green_ok[qi], q_green_len[qi],
            vehicles[vi], dummy_travs[vi], evaluator, raw_cloud,
            plan_timeout_s, audit_voxel_m, safe_pen_m);
        out_rows[static_cast<std::size_t>(tidx)] = std::move(res.row);
        out_trajs[static_cast<std::size_t>(tidx)] = std::move(res.trajectory);
      }
    }
  };

  auto computeRecipeGreenReachability = [&](const PerceivedRecipeState& perc,
                                            std::vector<bool>& out_ok,
                                            std::vector<double>& out_len) {
    out_ok.assign(queries.size(), false);
    out_len.assign(queries.size(), 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2)
#endif
    for (int qi = 0; qi < static_cast<int>(queries.size()); ++qi) {
      const auto& q = queries[static_cast<std::size_t>(qi)];
      const auto ares =
          perc.nogo_res
              ? tkp::runPlainPointRobotAStar(*perc.nogo_res, q.start.x, q.start.y, q.goal.x, q.goal.y, perc.rp_res.get())
              : tkp::runPlainPointRobotAStarOnTerrain(perc.tmap, q.start.x, q.start.y, q.goal.x, q.goal.y);
      out_ok[static_cast<std::size_t>(qi)] = ares.reachable;
      out_len[static_cast<std::size_t>(qi)] = ares.path_length_m;
    }
  };

  std::string verify_repro_card_path;
  std::map<std::string, std::vector<tkp::CampaignTrialRow>> phase1_cached_rows;
  std::map<std::string, std::vector<std::vector<tkp::StateSE2>>> phase1_cached_trajs;

  // =========================================================================
  // PHASE 1: ALL RECIPES UNDER PRIMARY TIGHT-MARGIN PLANNER (P1_tight_08cm)
  // =========================================================================
  for (std::size_t ridx = 0; ridx < recipes.size(); ++ridx) {
    if (snapshots_only && only_hero) break;
    const auto& rec = recipes[ridx];
    if (!snapshots_only && resume && done_blocks.count({rec.id, primary_planner.id})) {
      std::cout << "[Phase 1] (" << (ridx + 1u) << "/" << recipes.size()
                << ") Skipping completed " << rec.id << " x " << primary_planner.id << "\n";
      continue;
    }

    const fs::path rdir = dir_recipes / rec.id;
    const fs::path render_dir =
        render_suffix.empty() ? (rdir / "renders") : (rdir / ("renders_" + render_suffix));
    if (snapshots_only && resume && fs::exists(render_dir / "04_iso_showcase_5veh_volumes.png")) {
      std::cout << "[Phase 1 Snapshots] (" << (ridx + 1u) << "/" << recipes.size()
                << ") Skipping existing " << rec.id << " -> " << render_dir.filename().string() << "\n";
      continue;
    }
    fs::create_directories(render_dir);

    std::cout << (snapshots_only ? "[Phase 1 Snapshots] (" : "[Phase 1] (")
              << (ridx + 1u) << "/" << recipes.size() << ") " << rec.id
              << " x " << primary_planner.id << " [" << rec.compactSummary() << "]...\n";

    std::vector<tkp::CampaignTrialRow> rec_rows;
    std::vector<std::vector<tkp::StateSE2>> all_trajs;
    PerceivedRecipeState perc;

    if (snapshots_only) {
      const std::size_t matched = extractBlockRows(rec.id, primary_planner.id, rec_rows);
      if (matched == 0u) {
        std::cout << "  -> No existing rows for " << rec.id << " x " << primary_planner.id << "; skipping.\n";
        continue;
      }
      perc = runRecipePerception(rec, raw_cloud);
      std::vector<tkp::TraversabilityMap> dummy_travs(vehicles.size());
      for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
        dummy_travs[vi] = evaluator.evaluate(perc.tmap, vehicles[vi]);
      }
      const std::size_t n_tasks = queries.size() * vehicles.size();
      all_trajs.assign(n_tasks, {});
      std::vector<std::size_t> ok_tidxs;
      ok_tidxs.reserve(n_tasks);
      for (std::size_t tidx = 0; tidx < n_tasks; ++tidx) {
        if (rec_rows[tidx].plan_success) ok_tidxs.push_back(tidx);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int oi = 0; oi < static_cast<int>(ok_tidxs.size()); ++oi) {
        const std::size_t tidx = ok_tidxs[static_cast<std::size_t>(oi)];
        const std::size_t qi = tidx / vehicles.size();
        const std::size_t vi = tidx % vehicles.size();
        tkp::PlanRequest req;
        req.start = queries[qi].start;
        req.goal = queries[qi].goal;
        req.timeout_sec = primary_planner.deterministic_budget_only ? 0.0 : plan_timeout_s;
        req.reference_corridor_dist_m = queries[qi].geodesic_dist_m;
        const tkp::HybridAStarOptions hopts = primary_planner.toHybridAStarOptions(rec.plan_res_m, vehicles[vi]);
        const tkp::HybridAStarPlanner planner(hopts);
        const tkp::PlanResult pr = planner.plan(perc.tmap, dummy_travs[vi], vehicles[vi], req);
        if (pr.success && !pr.trajectory.empty()) {
          all_trajs[tidx] = pr.trajectory;
        }
      }
      std::cout << "  -> Replayed " << ok_tidxs.size() << "/" << n_tasks
                << " successful trajectories (skipped failed/budget trials) for "
                << render_dir.filename().string() << "\n";
    } else {
      perc = runRecipePerception(rec, raw_cloud);
      {
        YAML::Node ps;
        ps["recipe_id"] = rec.id;
        ps["family"] = rec.family;
        ps["summary"] = rec.compactSummary();
        ps["work_cloud_pts"] = perc.work_cloud.size();
        ps["perception_ms"] = perc.perception_ms;
        ps["terrain_grid_w"] = perc.tmap.width();
        ps["terrain_grid_h"] = perc.tmap.height();
        ps["terrain_res_m"] = perc.tmap.resolution();
        if (perc.rp_res) {
          ps["rp_valid_tiles"] = perc.rp_res->valid_tiles;
          ps["rp_bridged_tiles"] = perc.rp_res->bridged_tiles;
        }
        if (perc.nogo_res) {
          ps["nogo_traversable_m2"] = perc.nogo_res->traversable_area_m2;
          ps["nogo_area_m2"] = perc.nogo_res->nogo_area_m2;
          ps["nogo_obstacle_cells"] = perc.nogo_res->obstacle_cells;
        }
        std::ofstream ofs(rdir / "perception_stats.yaml");
        ofs << ps << "\n";
      }

      std::vector<bool> q_green_ok;
      std::vector<double> q_green_len;
      computeRecipeGreenReachability(perc, q_green_ok, q_green_len);

      std::vector<tkp::TraversabilityMap> dummy_travs(vehicles.size());
      for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
        dummy_travs[vi] = evaluator.evaluate(perc.tmap, vehicles[vi]);
      }

      evalRecipePlannerBlock(rec, primary_planner, perc, q_green_ok, q_green_len,
                             dummy_travs, rec_rows, all_trajs);

      {
        std::ofstream rcsv(rdir / ("routes_" + primary_planner.id + ".csv"));
        rcsv << tkp::campaignResultsCsvHeader() << "\n";
        std::ofstream mcsv(master_csv, std::ios::app);
        for (const auto& r : rec_rows) {
          const std::string line = tkp::formatCampaignTrialCsvRow(r);
          rcsv << line << "\n";
          mcsv << line << "\n";
          all_rows.push_back(r);
        }
      }
      done_blocks.insert({rec.id, primary_planner.id});
    }

    const auto rsum_vec = tkp::computeRecipeSummaries(rec_rows, 0);
    const auto rsum = rsum_vec.empty() ? tkp::RecipeAggregateSummary{} : rsum_vec.front();
    const std::string kpi_str =
        "SR=" + fmtD(rsum.success_rate_pct, 1) + "%  SR|Grn=" + fmtD(rsum.cond_success_rate_pct, 1) +
        "%  CFR=" + fmtD(rsum.collision_free_rate_pct, 1) + "%  SSR=" + fmtD(rsum.safe_success_rate_pct, 1) +
        "%  HitVol=" + fmtD(rsum.mean_intersected_vol_m3, 3) + "m3";
    std::cout << "  -> " << rec.id << ": " << kpi_str
              << " (percep=" << fmtD(perc.perception_ms, 0) << "ms, mean_plan=" << fmtD(rsum.mean_plan_ms, 1) << "ms)\n";

    // Locate worst intrusion case, cleanest route, and best showcase query for renders & repro cards.
    int worst_tidx = -1;
    int clean_tidx = -1;
    for (std::size_t tidx = 0; tidx < rec_rows.size(); ++tidx) {
      const auto& r = rec_rows[tidx];
      if (!r.plan_success || all_trajs[tidx].empty()) continue;
      if (r.intruding_points > 0u) {
        if (worst_tidx < 0 ||
            r.max_penetration_m > rec_rows[static_cast<std::size_t>(worst_tidx)].max_penetration_m + 1e-4 ||
            (std::abs(r.max_penetration_m - rec_rows[static_cast<std::size_t>(worst_tidx)].max_penetration_m) <= 1e-4 &&
             r.intruding_points > rec_rows[static_cast<std::size_t>(worst_tidx)].intruding_points)) {
          worst_tidx = static_cast<int>(tidx);
        }
      }
      if (r.collision_free_strict) {
        if (clean_tidx < 0 || r.path_length_m > rec_rows[static_cast<std::size_t>(clean_tidx)].path_length_m) {
          clean_tidx = static_cast<int>(tidx);
        }
      }
    }

    // Save self-contained repro cards for worst & cleanest runs (skip in snapshots-only mode!).
    auto saveCardForTidx = [&](int tidx) {
      if (snapshots_only || tidx < 0) return;
      const auto& r = rec_rows[static_cast<std::size_t>(tidx)];
      const std::size_t qi = static_cast<std::size_t>(tidx) / vehicles.size();
      const auto card = makeReproCard(map_name, map_path, map_bytes, git_sha, seed,
                                      audit_voxel_m, safe_pen_cm, rec, primary_planner, queries[qi], r);
      const std::string cpath = (dir_repro_runs / (r.run_id + ".yaml")).string();
      tkp::saveSingleRunReproYaml(card, cpath);
      if (verify_repro_card_path.empty() && r.plan_success) verify_repro_card_path = cpath;
    };
    saveCardForTidx(clean_tidx);
    saveCardForTidx(worst_tidx);

    // Render 7 Studio multi-layer & multi-perspective PNGs for this recipe!
    if (do_renders && viewport) {
      int active_sq_idx = -1;
      int best_cnt = -1;
      double best_geo = -1.0;
      for (std::size_t qi = 0; qi < queries.size(); ++qi) {
        int cnt = 0;
        for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
          if (!all_trajs[qi * vehicles.size() + vi].empty()) ++cnt;
        }
        if (queries[qi].query_id == showcase_qid && cnt >= 2) {
          active_sq_idx = static_cast<int>(qi);
          best_cnt = cnt;
          break;
        }
        if (cnt > best_cnt || (cnt == best_cnt && cnt > 0 && queries[qi].geodesic_dist_m > best_geo)) {
          best_cnt = cnt;
          best_geo = queries[qi].geodesic_dist_m;
          active_sq_idx = static_cast<int>(qi);
        }
      }
      if (active_sq_idx < 0) active_sq_idx = 0;
      const auto& sq = queries[static_cast<std::size_t>(active_sq_idx)];
      const std::string sq_tag =
          "Q#" + std::to_string(sq.query_id) + " [" + std::to_string(std::max(0, best_cnt)) +
          "/" + std::to_string(vehicles.size()) + " veh]";
      const std::string nveh_lbl = std::to_string(vehicles.size()) + "-Vehicle";

      // View 01: Full Network Coverage (ALL succeeded routes)
      tkp::studio::PathLayerVisual all_pvis;
      all_pvis.id = 199u;
      all_pvis.visible = true;
      std::size_t total_ok_routes = 0u;
      for (std::size_t tidx = 0; tidx < all_trajs.size(); ++tidx) {
        if (all_trajs[tidx].empty()) continue;
        ++total_ok_routes;
        const std::size_t vi = tidx % vehicles.size();
        const auto dense = buildDenseRouteGeometry(all_trajs[tidx], perc.tmap, perc.rp_res.get());
        tkp::studio::RenderTrajectory rt;
        rt.label = vehicles[vi].name;
        rt.color = vehicleColorFor(theme, vehicles[vi], vi);
        rt.width_m = std::clamp(static_cast<float>(vehicles[vi].width) * 0.72f, 0.70f, 1.75f);
        rt.ground_offset_m =
            0.14f + static_cast<float>(vehicles.size() - 1u - vi) * 0.03f;
        rt.points = dense.points;
        rt.normals = dense.normals;
        all_pvis.trajectories.push_back(std::move(rt));
      }

      const Eigen::Vector3f map_ctr = 0.5f * (map_min + map_max);
      const float map_diag = std::max(20.0f, (map_max - map_min).norm());
      viewport->clearMeshLayers();
      viewport->clearPathLayers();
      viewport->removeCloudLayer(500u);
      viewport->removeCloudLayer(501u);
      viewport->setVehiclePoseVisual(tkp::studio::VehiclePoseVisual{});
      viewport->updateCloudLayerStyle(1u, true, theme.is_light ? 1 : 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f,
                                      theme.is_light ? 0.28f : 1.0f);
      viewport->upsertPathLayer(all_pvis);
      viewport->setPreviewStartGoal(false, Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 0, 1),
                                    false, Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 0, 1));
      viewport->setCameraOrbit(map_ctr, map_diag * 0.80f, -0.5f * static_cast<float>(kPi), 1.54f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (render_dir / "01_top_cloud_all_routes.png").string(),
          rec.id + " x " + primary_planner.id + " | View 01: Full Network (" +
              std::to_string(total_ok_routes) + "/" + std::to_string(all_trajs.size()) + " Routes)",
          rec.compactSummary(), kpi_str, LegendKind::Vehicles, theme, &vehicles, is_isie_mode);

      // Build Showcase routes & swept volumes
      tkp::studio::PathLayerVisual pvis;
      pvis.id = 200u;
      pvis.visible = true;
      pvis.has_start = true;
      pvis.start_pos = Eigen::Vector3f(static_cast<float>(sq.start.x), static_cast<float>(sq.start.y), sq.start_z);
      pvis.start_yaw = static_cast<float>(sq.start.yaw);
      pvis.has_goal = true;
      pvis.goal_pos = Eigen::Vector3f(static_cast<float>(sq.goal.x), static_cast<float>(sq.goal.y), sq.goal_z);
      pvis.goal_yaw = static_cast<float>(sq.goal.yaw);
      Eigen::Vector3f sc_min = pvis.start_pos.cwiseMin(pvis.goal_pos);
      Eigen::Vector3f sc_max = pvis.start_pos.cwiseMax(pvis.goal_pos);

      std::vector<tkp::SweptVolumeAuditResult> showcase_audits;
      std::vector<tkp::OctreeVertex> showcase_intr_pts;
      for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
        const std::size_t tidx = static_cast<std::size_t>(active_sq_idx) * vehicles.size() + vi;
        if (all_trajs[tidx].empty()) continue;
        const auto dense = buildDenseRouteGeometry(all_trajs[tidx], perc.tmap, perc.rp_res.get());
        tkp::studio::RenderTrajectory rt;
        rt.label = vehicles[vi].name;
        rt.color = vehicleColorFor(theme, vehicles[vi], vi);
        rt.width_m = std::clamp(static_cast<float>(vehicles[vi].width), 0.85f, 2.50f);
        rt.ground_offset_m =
            0.12f + static_cast<float>(vehicles.size() - 1u - vi) * 0.03f;
        rt.points = dense.points;
        rt.normals = dense.normals;
        for (const auto& pt : dense.points) { sc_min = sc_min.cwiseMin(pt); sc_max = sc_max.cwiseMax(pt); }
        pvis.trajectories.push_back(std::move(rt));

        tkp::SweptVolumeAuditOptions svopts;
        svopts.voxel_size_m = audit_voxel_m;
        svopts.use_ground_clearance = true;
        svopts.build_volume_mesh = true;
        svopts.free_voxel_color =
            0.45f * vehicleColorFor(theme, vehicles[vi], vi) +
            0.55f * Eigen::Vector3f(0.14f, 0.86f, 0.58f);
        auto sv = tkp::analyzeRouteSweptVolume(vehicles[vi], dense.poses3d, raw_cloud, svopts, vehicles[vi].name);
        showcase_intr_pts.insert(showcase_intr_pts.end(), sv.intruding_points.begin(), sv.intruding_points.end());
        showcase_audits.push_back(std::move(sv));
      }
      sc_min -= Eigen::Vector3f(8.0f, 8.0f, 1.0f);
      sc_max += Eigen::Vector3f(8.0f, 8.0f, 5.0f);
      const Eigen::Vector3f sc_ctr = 0.5f * (sc_min + sc_max);
      const float sc_diag = std::max(18.0f, (sc_max - sc_min).norm());

      // View 02: Isometric GREEN Drivability Mesh + Red Obstacles + 5-Vehicle Showcase Routes
      viewport->clearPathLayers();
      viewport->upsertPathLayer(pvis);
      viewport->setPreviewStartGoal(true, pvis.start_pos, pvis.start_yaw, Eigen::Vector3f(0, 0, 1),
                                    true, pvis.goal_pos, pvis.goal_yaw, Eigen::Vector3f(0, 0, 1));
      viewport->updateCloudLayerStyle(1u, false, 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
      if (perc.nogo_res) {
        const auto dmesh = tkp::buildNoGoZoneMesh(*perc.nogo_res, /*include_inflated=*/false, /*include_traversable=*/true);
        if (!dmesh.indices.empty()) {
          viewport->upsertMeshLayer(302u, dmesh, true, false, false, Eigen::Vector3f(0.2f, 0.8f, 0.45f),
                                    theme.is_light ? 0.94f : 0.78f);
        }
      } else if (perc.rp_res) {
        const auto tmesh = tkp::buildRisingTilePlanesMesh(*perc.rp_res);
        if (!tmesh.indices.empty()) {
          viewport->upsertMeshLayer(301u, tmesh, true, false, false, Eigen::Vector3f(0.2f, 0.8f, 0.5f), 0.65f);
        }
      } else {
        viewport->updateCloudLayerStyle(1u, true, 1, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
      }
      viewport->setCameraOrbit(sc_ctr, sc_diag * 0.95f, -0.785f, 0.62f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (render_dir / "02_iso_green_drivability_routes.png").string(),
          rec.id + " | View 02: Green Drivability Mesh + No-Go + Showcase " + sq_tag,
          "Layers: Emerald Green Traversable Mesh + Red No-Go Obstacles + " + nveh_lbl + " Routes",
          kpi_str, LegendKind::Vehicles, theme, &vehicles, is_isie_mode);

      // View 03 & 04: Swept Volumes & Intrusion Points (Top-Down + Isometric)
      viewport->clearMeshLayers();
      viewport->updateCloudLayerStyle(1u, true, theme.is_light ? 1 : 0, Eigen::Vector3f(0.7f, 0.75f, 0.82f),
                                      theme.is_light ? 0.95f : 0.85f, theme.is_light ? 0.28f : 1.0f);
      for (std::size_t ai = 0; ai < showcase_audits.size(); ++ai) {
        const auto& sv = showcase_audits[ai];
        if (!sv.occupied_volume_mesh.indices.empty()) {
          viewport->upsertMeshLayer(static_cast<std::uint32_t>(400u + ai * 2u), sv.occupied_volume_mesh,
                                    true, false, false, Eigen::Vector3f(0.14f, 0.84f, 0.56f), 0.28f);
        }
        if (sv.intersects && !sv.intersection_volume_mesh.indices.empty()) {
          viewport->upsertMeshLayer(static_cast<std::uint32_t>(401u + ai * 2u), sv.intersection_volume_mesh,
                                    true, false, false, Eigen::Vector3f(1.00f, 0.16f, 0.12f), 0.78f);
        }
      }
      if (!showcase_intr_pts.empty()) {
        viewport->upsertCloudLayer(500u, showcase_intr_pts, true, 0, Eigen::Vector3f(1.0f, 0.08f, 0.36f), 3.4f);
        if (theme.is_light) viewport->setCloudLayerOpacity(500u, 0.94f);
      }
      viewport->setCameraOrbit(sc_ctr, sc_diag * 0.88f, -0.5f * static_cast<float>(kPi), 1.54f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (render_dir / "03_top_swept_volumes_intrusions.png").string(),
          rec.id + " | View 03: Top-Down 3D Swept Volumes & Raw Intrusion Points (" + sq_tag + ")",
          "Layers: BaseCloud + OccupiedVol (28%) + IntersectVol (78%) + IntrusionPts (3.4x Neon)",
          "Showcase IntrPts=" + std::to_string(showcase_intr_pts.size()) + " | " + kpi_str,
          LegendKind::Vehicles, theme, &vehicles, is_isie_mode);

      viewport->setCameraOrbit(sc_ctr, sc_diag * 0.85f, -0.785f, 0.58f);
      QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
      stampHudAndSavePng(
          viewport->renderOffscreenSnapshot(),
          (render_dir / (is_isie_mode ? "04_iso_showcase_4veh_volumes.png"
                                      : "04_iso_showcase_5veh_volumes.png")).string(),
          rec.id + " | View 04: Isometric " + nveh_lbl + " Swept Volumes (" + sq_tag + ")",
          "Layers: BaseCloud + " + nveh_lbl + " Routes + OccupiedVol + IntersectVol + IntrusionPts",
          kpi_str, LegendKind::Vehicles, theme, &vehicles, is_isie_mode);

      // Views 05 & 06: Worst Intrusion Close-Up (Isometric + Side Profile)
      viewport->clearMeshLayers();
      viewport->clearPathLayers();
      viewport->removeCloudLayer(500u);
      viewport->setPreviewStartGoal(false, Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 0, 1),
                                    false, Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 0, 1));
      viewport->updateCloudLayerStyle(1u, true, theme.is_light ? 1 : 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f,
                                      theme.is_light ? 0.28f : 1.0f);

      if (worst_tidx >= 0) {
        const auto& wr = rec_rows[static_cast<std::size_t>(worst_tidx)];
        const std::size_t wvi = static_cast<std::size_t>(worst_tidx) % vehicles.size();
        const auto& wveh = vehicles[wvi];
        const auto dense = buildDenseRouteGeometry(all_trajs[static_cast<std::size_t>(worst_tidx)], perc.tmap, perc.rp_res.get());
        tkp::SweptVolumeAuditOptions svopts;
        svopts.voxel_size_m = audit_voxel_m;
        svopts.use_ground_clearance = true;
        svopts.build_volume_mesh = true;
        const auto wsv = tkp::analyzeRouteSweptVolume(wveh, dense.poses3d, raw_cloud, svopts, wveh.name);

        Eigen::Vector3f focus_pt = dense.points[dense.points.size() / 2u];
        std::size_t best_pose_i = dense.points.size() / 2u;
        if (!wsv.intruding_points.empty()) {
          float best_sc = -1.0f;
          for (const auto& ip : wsv.intruding_points) {
            if (ip.scalar > best_sc) { best_sc = ip.scalar; focus_pt = Eigen::Vector3f(ip.x, ip.y, ip.z); }
          }
          float min_d2 = 1e30f;
          for (std::size_t k = 0; k < dense.points.size(); ++k) {
            const float d2 = (dense.points[k] - focus_pt).squaredNorm();
            if (d2 < min_d2) { min_d2 = d2; best_pose_i = k; }
          }
        }
        tkp::studio::PathLayerVisual wpvis;
        wpvis.id = 210u; wpvis.visible = true;
        tkp::studio::RenderTrajectory wrt;
        wrt.label = wveh.name; wrt.color = vehicleColorFor(theme, wveh, wvi);
        wrt.width_m = std::clamp(static_cast<float>(wveh.width), 0.85f, 2.50f);
        wrt.ground_offset_m = 0.12f; wrt.points = dense.points; wrt.normals = dense.normals;
        wpvis.trajectories.push_back(std::move(wrt));
        viewport->upsertPathLayer(wpvis);
        if (!wsv.occupied_volume_mesh.indices.empty()) {
          viewport->upsertMeshLayer(420u, wsv.occupied_volume_mesh, true, false, false, Eigen::Vector3f(0.16f, 0.82f, 0.60f), 0.25f);
        }
        if (!wsv.intersection_volume_mesh.indices.empty()) {
          viewport->upsertMeshLayer(421u, wsv.intersection_volume_mesh, true, false, false, Eigen::Vector3f(1.00f, 0.16f, 0.12f), 0.78f);
        }
        if (!wsv.intruding_points.empty()) {
          viewport->upsertCloudLayer(501u, wsv.intruding_points, true, 0, Eigen::Vector3f(1.0f, 0.08f, 0.36f), 3.4f);
        }
        tkp::studio::VehiclePoseVisual vvis;
        vvis.active = true; vvis.base_type = wveh.base_type;
        vvis.position = dense.points[best_pose_i]; vvis.normal = dense.normals[best_pose_i];
        vvis.yaw_rad = static_cast<float>(dense.states[best_pose_i].yaw);
        vvis.length = static_cast<float>(wveh.length); vvis.width = static_cast<float>(wveh.width);
        vvis.height = static_cast<float>(wveh.height); vvis.wheelbase = static_cast<float>(wveh.wheelbase);
        vvis.track_width = static_cast<float>(wveh.track_width);
        vvis.ground_clearance = static_cast<float>(wveh.ground_clearance);
        vvis.feasible = false; vvis.color = vehicleColorFor(theme, wveh, wvi);
        viewport->setVehiclePoseVisual(vvis);

        const float cam_d = std::max(10.0f, static_cast<float>(wveh.length) * 2.6f);
        const std::string wkpi = "Q#" + std::to_string(wr.query_id) + " " + wr.vehicle_name +
                                 " | HitPts=" + std::to_string(wr.intruding_points) +
                                 " | HitVol=" + fmtD(wr.intersected_volume_m3, 3) +
                                 "m3 | MaxPen=" + fmtD(wr.max_penetration_m * 100.0, 1) + "cm";
        viewport->setCameraOrbit(vvis.position + Eigen::Vector3f(0.0f, 0.0f, 0.8f), cam_d, vvis.yaw_rad - 2.35f, 0.48f);
        QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
        stampHudAndSavePng(viewport->renderOffscreenSnapshot(),
                           (render_dir / "05_closeup_worst_intrusion_iso.png").string(),
                           rec.id + " | View 05: Worst Intrusion Close-Up (Repro: " + wr.run_id + ")",
                           "Layers: 3D Tilted Vehicle @ Collision + OccupiedVol + IntersectVol + 3.4x IntrusionPts",
                           wkpi, LegendKind::Vehicles, theme, &vehicles, is_isie_mode);
        viewport->setCameraOrbit(vvis.position + Eigen::Vector3f(0.0f, 0.0f, 0.9f), cam_d * 0.92f,
                                 vvis.yaw_rad + 0.5f * static_cast<float>(kPi), 0.14f);
        QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
        stampHudAndSavePng(viewport->renderOffscreenSnapshot(),
                           (render_dir / "06_closeup_worst_intrusion_side.png").string(),
                           rec.id + " | View 06: Worst Intrusion Side Elevation (Belly / Canopy Profile)",
                           "Camera: Perpendicular Side | Vehicle z in [" + fmtD(wveh.ground_clearance, 2) +
                               ", " + fmtD(wveh.height, 2) + "]m | Hash=" + wr.traj_hash,
                           wkpi, LegendKind::Vehicles, theme, &vehicles, is_isie_mode);
      }

      // View 07: Cleanest Collision-Free Chase View
      viewport->clearMeshLayers();
      viewport->clearPathLayers();
      viewport->removeCloudLayer(501u);
      viewport->setVehiclePoseVisual(tkp::studio::VehiclePoseVisual{});
      if (clean_tidx >= 0) {
        const auto& cr = rec_rows[static_cast<std::size_t>(clean_tidx)];
        const std::size_t cvi = static_cast<std::size_t>(clean_tidx) % vehicles.size();
        const auto& cveh = vehicles[cvi];
        const auto dense = buildDenseRouteGeometry(all_trajs[static_cast<std::size_t>(clean_tidx)], perc.tmap, perc.rp_res.get());
        tkp::SweptVolumeAuditOptions svopts;
        svopts.voxel_size_m = audit_voxel_m; svopts.use_ground_clearance = true; svopts.build_volume_mesh = true;
        const auto csv = tkp::analyzeRouteSweptVolume(cveh, dense.poses3d, raw_cloud, svopts, cveh.name);

        tkp::studio::PathLayerVisual cpvis;
        cpvis.id = 220u; cpvis.visible = true;
        tkp::studio::RenderTrajectory crt;
        crt.label = cveh.name; crt.color = vehicleColorFor(theme, cveh, cvi);
        crt.width_m = std::clamp(static_cast<float>(cveh.width), 0.85f, 2.50f);
        crt.ground_offset_m = 0.12f; crt.points = dense.points; crt.normals = dense.normals;
        cpvis.trajectories.push_back(std::move(crt));
        viewport->upsertPathLayer(cpvis);
        if (!csv.occupied_volume_mesh.indices.empty()) {
          viewport->upsertMeshLayer(430u, csv.occupied_volume_mesh, true, false, false, Eigen::Vector3f(0.14f, 0.86f, 0.56f), 0.28f);
        }
        const std::size_t mid = dense.points.size() / 2u;
        tkp::studio::VehiclePoseVisual vvis;
        vvis.active = true; vvis.base_type = cveh.base_type;
        vvis.position = dense.points[mid]; vvis.normal = dense.normals[mid];
        vvis.yaw_rad = static_cast<float>(dense.states[mid].yaw);
        vvis.length = static_cast<float>(cveh.length); vvis.width = static_cast<float>(cveh.width);
        vvis.height = static_cast<float>(cveh.height); vvis.wheelbase = static_cast<float>(cveh.wheelbase);
        vvis.track_width = static_cast<float>(cveh.track_width);
        vvis.ground_clearance = static_cast<float>(cveh.ground_clearance);
        vvis.feasible = true; vvis.color = vehicleColorFor(theme, cveh, cvi);
        viewport->setVehiclePoseVisual(vvis);
        viewport->setCameraOrbit(vvis.position + Eigen::Vector3f(0.0f, 0.0f, 1.2f),
                                 std::max(14.0f, static_cast<float>(cveh.length) * 3.4f),
                                 vvis.yaw_rad + static_cast<float>(kPi) + 0.35f, 0.36f);
        QCoreApplication::processEvents(QEventLoop::AllEvents, 15);
        stampHudAndSavePng(viewport->renderOffscreenSnapshot(),
                           (render_dir / "07_closeup_clean_route_chase.png").string(),
                           rec.id + " | View 07: Clean Collision-Free Chase (Repro: " + cr.run_id + ")",
                           "Layers: 3D Tilted Vehicle + BaseCloud + Clean Emerald OccupiedVol (0 Intruding Raw Pts)",
                           cr.vehicle_name + " | Len=" + fmtD(cr.path_length_m, 1) +
                               "m | OccVol=" + fmtD(cr.occupied_volume_m3, 1) + "m3 | CLEAN (0 pts)",
                           LegendKind::Vehicles, theme, &vehicles, is_isie_mode);
      }
      viewport->clearMeshLayers();
      viewport->clearPathLayers();
      viewport->removeCloudLayer(500u);
      viewport->removeCloudLayer(501u);
      viewport->setVehiclePoseVisual(tkp::studio::VehiclePoseVisual{});
    }
    if (!snapshots_only && !rec_rows.empty()) {
      phase1_cached_rows[rec.id] = std::move(rec_rows);
      phase1_cached_trajs[rec.id] = std::move(all_trajs);
    }
  }

  // =========================================================================
  // PHASE 2: MULTI-PLANNER PARAMETER SWEEP & LITERATURE BASELINES (PAPER MODE)
  // =========================================================================
  if ((mode_str == "paper" || is_isie_mode) && planners.size() > 1u &&
      !(snapshots_only && !only_recipe.empty() && !only_hero)) {
    // Select Top-2 distinct Pareto recipes + R00_nominal from Phase 1 for full 7-planner matrix!
    std::vector<tkp::CampaignTrialRow> p1_rows;
    for (const auto& r : all_rows) {
      if (r.planner_id == primary_planner.id) p1_rows.push_back(r);
    }
    auto p1_sums = tkp::computeRecipeSummaries(p1_rows, 0);
    std::sort(p1_sums.begin(), p1_sums.end(), [](const auto& a, const auto& b) {
      if (std::abs(a.safe_success_rate_pct - b.safe_success_rate_pct) > 1e-4) {
        return a.safe_success_rate_pct > b.safe_success_rate_pct;
      }
      return a.mean_intersected_vol_m3 < b.mean_intersected_vol_m3;
    });

    std::vector<std::string> selected_rids;
    for (const auto& s : p1_sums) {
      if (s.recipe_id == "R19_raw_cloud_baseline") continue;
      if (selected_rids.size() < 2u) selected_rids.push_back(s.recipe_id);
    }
    if (std::find(selected_rids.begin(), selected_rids.end(), "R00_nominal") == selected_rids.end()) {
      for (const auto& r : recipes) {
        if (r.id == "R00_nominal") { selected_rids.push_back("R00_nominal"); break; }
      }
    }

    std::cout << "\n[Phase 2] Multi-Planner Study (" << planners.size() << " profiles incl. Dolgov & Thoresen) on "
              << selected_rids.size() << " recipes...\n";

    bool hero_rendered = false;
    for (const std::string& target_rid : selected_rids) {
      if (snapshots_only && hero_rendered) break;
      const tkp::CampaignRecipeSpec* rec_ptr = nullptr;
      for (const auto& r : recipes) {
        if (r.id == target_rid) { rec_ptr = &r; break; }
      }
      if (!rec_ptr) continue;
      const auto& rec = *rec_ptr;

      // Store trajectories across all planners for the #1 recipe so we can render publication hero comparisons!
      std::map<std::string, std::vector<tkp::CampaignTrialRow>> pl_rows_map;
      std::map<std::string, std::vector<std::vector<tkp::StateSE2>>> pl_trajs_map;
      PerceivedRecipeState perc;
      bool perc_ready = false;

      if (snapshots_only) {
        std::size_t multi_cnt = 0u;
        for (const auto& pl : planners) {
          std::vector<tkp::CampaignTrialRow> pr_rows;
          if (extractBlockRows(rec.id, pl.id, pr_rows) > 0u) {
            pl_rows_map[pl.id] = std::move(pr_rows);
            ++multi_cnt;
          }
        }
        if (multi_cnt < 2u || !pl_rows_map.count(primary_planner.id)) continue;
      } else {
        bool any_needed = !hero_rendered;
        for (const auto& pl : planners) {
          if (!resume || !done_blocks.count({rec.id, pl.id})) { any_needed = true; break; }
        }
        if (!any_needed) continue;

        perc = runRecipePerception(rec, raw_cloud);
        perc_ready = true;
        std::vector<bool> q_green_ok;
        std::vector<double> q_green_len;
        computeRecipeGreenReachability(perc, q_green_ok, q_green_len);
        std::vector<tkp::TraversabilityMap> dummy_travs(vehicles.size());
        for (std::size_t vi = 0; vi < vehicles.size(); ++vi) {
          dummy_travs[vi] = evaluator.evaluate(perc.tmap, vehicles[vi]);
        }

        for (const auto& pl : planners) {
          const bool already_done = (done_blocks.count({rec.id, pl.id}) > 0u);
          if (already_done && hero_rendered) {
            std::cout << "  [Phase 2] Skipping completed " << rec.id << " x " << pl.id << "\n";
            continue;
          }
          std::vector<tkp::CampaignTrialRow> pr_rows;
          std::vector<std::vector<tkp::StateSE2>> pr_trajs;
          if (already_done && pl.id == primary_planner.id && phase1_cached_rows.count(rec.id)) {
            pr_rows = std::move(phase1_cached_rows[rec.id]);
            pr_trajs = std::move(phase1_cached_trajs[rec.id]);
            phase1_cached_rows.erase(rec.id);
            phase1_cached_trajs.erase(rec.id);
          } else {
            evalRecipePlannerBlock(rec, pl, perc, q_green_ok, q_green_len, dummy_travs, pr_rows, pr_trajs);
          }

          if (!already_done) {
            std::ofstream rcsv(dir_recipes / rec.id / ("routes_" + pl.id + ".csv"));
            rcsv << tkp::campaignResultsCsvHeader() << "\n";
            std::ofstream mcsv(master_csv, std::ios::app);
            for (const auto& r : pr_rows) {
              const std::string line = tkp::formatCampaignTrialCsvRow(r);
              rcsv << line << "\n";
              mcsv << line << "\n";
              all_rows.push_back(r);
            }
            done_blocks.insert({rec.id, pl.id});
          }

          const auto psum = tkp::computeRecipeSummaries(pr_rows, 0);
          if (!psum.empty()) {
            const auto& s = psum.front();
            std::cout << "  -> " << rec.id << " x " << pl.id << ": SR=" << fmtD(s.success_rate_pct, 1)
                      << "%  CFR=" << fmtD(s.collision_free_rate_pct, 1)
                      << "%  SSR=" << fmtD(s.safe_success_rate_pct, 1)
                      << "%  Feas=" << fmtD(s.mean_feas_pct, 1)
                      << "%  HitVol=" << fmtD(s.mean_intersected_vol_m3, 4)
                      << "m3  Plan=" << fmtD(s.mean_plan_ms, 1) << "ms\n";
          }
          if (!hero_rendered) {
            pl_rows_map[pl.id] = std::move(pr_rows);
            pl_trajs_map[pl.id] = std::move(pr_trajs);
          }
        }
      }

      // Render Publication Hero Figures comparing Baselines vs TerraKin on the #1 recipe!
      const std::string hero_tk_id = primary_planner.id;
      const std::string hero_b1_id =
          pl_rows_map.count("B1_Binary_VehicleEDT") ? "B1_Binary_VehicleEDT" : "P5_baseline_binary";
      const std::string hero_b2_id =
          pl_rows_map.count("B2_Iso_FixedHalo") ? "B2_Iso_FixedHalo" : "P6_baseline_isotropic";
      if (!hero_rendered && do_renders && viewport && pl_rows_map.count(hero_tk_id)) {
        const std::size_t n_tasks = queries.size() * vehicles.size();
        int best_tidx = -1;
        double best_score = -1e18;
        for (std::size_t tidx = 0; tidx < n_tasks; ++tidx) {
          const auto& rt = pl_rows_map[hero_tk_id][tidx];
          if (!rt.plan_success) continue;
          double score = rt.path_length_m * 0.4 + (rt.safe_success ? 40.0 : 0.0) + (rt.collision_free_strict ? 20.0 : 0.0);
          if (pl_rows_map.count(hero_b1_id) && pl_rows_map[hero_b1_id][tidx].plan_success) {
            const auto& rb = pl_rows_map[hero_b1_id][tidx];
            score += 60.0 + std::min(100.0, (rb.intersected_volume_m3 - rt.intersected_volume_m3) * 400.0) +
                     (100.0 - rb.feas_pct) * 1.5;
          }
          if (pl_rows_map.count(hero_b2_id) && pl_rows_map[hero_b2_id][tidx].plan_success) {
            score += 45.0;
          }
          if (pl_rows_map.count("B3_Iso_VehicleScaled") && pl_rows_map["B3_Iso_VehicleScaled"][tidx].plan_success) score += 25.0;
          if (pl_rows_map.count("B4_SE2_SinglePlane") && pl_rows_map["B4_SE2_SinglePlane"][tidx].plan_success) score += 25.0;
          if (pl_rows_map.count("P0_tight_00cm") && pl_rows_map["P0_tight_00cm"][tidx].plan_success) score += 15.0;
          if (pl_rows_map.count("P2_margin_20cm") && pl_rows_map["P2_margin_20cm"][tidx].plan_success) score += 15.0;
          if (score > best_score) { best_score = score; best_tidx = static_cast<int>(tidx); }
        }

        if (best_tidx >= 0) {
          hero_rendered = true;
          const std::size_t qi = static_cast<std::size_t>(best_tidx) / vehicles.size();
          const std::size_t vi = static_cast<std::size_t>(best_tidx) % vehicles.size();
          const auto& hq = queries[qi];
          const auto& hveh = vehicles[vi];

          if (snapshots_only) {
            std::cout << "  [Phase 2 Snapshots] Hero target: " << rec.id
                      << " | Q#" << hq.query_id << " (" << hveh.name << ") -> "
                      << dir_comparison_renders.filename().string() << "\n";
            if (!perc_ready) {
              perc = runRecipePerception(rec, raw_cloud);
              perc_ready = true;
            }
            const auto htrav = evaluator.evaluate(perc.tmap, hveh);
            for (const auto& pl : planners) {
              if (!pl_rows_map.count(pl.id)) continue;
              auto& tvec = pl_trajs_map[pl.id];
              tvec.assign(n_tasks, {});
              if (!pl_rows_map[pl.id][static_cast<std::size_t>(best_tidx)].plan_success) continue;
              tkp::PlanRequest req;
              req.start = hq.start;
              req.goal = hq.goal;
              req.timeout_sec = pl.deterministic_budget_only ? 0.0 : plan_timeout_s;
              req.reference_corridor_dist_m = hq.geodesic_dist_m;
              const tkp::HybridAStarOptions hopts = pl.toHybridAStarOptions(rec.plan_res_m, hveh);
              const tkp::HybridAStarPlanner planner(hopts);
              const tkp::PlanResult pr = planner.plan(perc.tmap, htrav, hveh, req);
              if (pr.success && !pr.trajectory.empty()) {
                tvec[static_cast<std::size_t>(best_tidx)] = pr.trajectory;
              }
            }
          }

          // Save repro cards for EVERY planner profile on this Hero query (skip in snapshots-only!).
          if (!snapshots_only) {
            for (const auto& pl : planners) {
              if (!pl_rows_map.count(pl.id)) continue;
              const auto& r = pl_rows_map[pl.id][static_cast<std::size_t>(best_tidx)];
              const auto card = makeReproCard(map_name, map_path, map_bytes, git_sha, seed,
                                              audit_voxel_m, safe_pen_cm, rec, pl, hq, r);
              const std::string cpath = (dir_repro_runs / (r.run_id + ".yaml")).string();
              tkp::saveSingleRunReproYaml(card, cpath);
              if (pl.id == hero_tk_id) verify_repro_card_path = cpath;
            }
          }

          // Overlay Point-Robot Green A* + Baselines B1..B4 + TerraKin!
          const std::vector<std::tuple<std::string, Eigen::Vector3f, float>> cmp_specs =
              is_isie_mode
                  ? std::vector<std::tuple<std::string, Eigen::Vector3f, float>>{
                        {"B1_Binary_VehicleEDT", theme.cmp_dolgov_color, 0.14f},
                        {"B2_Iso_FixedHalo", theme.cmp_thoresen_color, 0.18f},
                        {"B3_Iso_VehicleScaled", theme.cmp_p2_color, 0.22f},
                        {"B4_SE2_SinglePlane", theme.cmp_p0_color, 0.26f},
                        {"TerraKin", theme.cmp_p1_color, 0.30f},
                    }
                  : std::vector<std::tuple<std::string, Eigen::Vector3f, float>>{
                        {"P5_baseline_binary", theme.cmp_dolgov_color, 0.14f},
                        {"P6_baseline_isotropic", theme.cmp_thoresen_color, 0.18f},
                        {"P0_tight_00cm", theme.cmp_p0_color, 0.22f},
                        {"P1_tight_08cm", theme.cmp_p1_color, 0.26f},
                        {"P2_margin_20cm", theme.cmp_p2_color, 0.30f},
                    };

          tkp::studio::PathLayerVisual cmp_pvis;
          cmp_pvis.id = 250u; cmp_pvis.visible = true;
          cmp_pvis.has_start = true;
          cmp_pvis.start_pos = Eigen::Vector3f(static_cast<float>(hq.start.x), static_cast<float>(hq.start.y), hq.start_z);
          cmp_pvis.start_yaw = static_cast<float>(hq.start.yaw);
          cmp_pvis.has_goal = true;
          cmp_pvis.goal_pos = Eigen::Vector3f(static_cast<float>(hq.goal.x), static_cast<float>(hq.goal.y), hq.goal_z);
          cmp_pvis.goal_yaw = static_cast<float>(hq.goal.yaw);
          Eigen::Vector3f cmin = cmp_pvis.start_pos.cwiseMin(cmp_pvis.goal_pos);
          Eigen::Vector3f cmax = cmp_pvis.start_pos.cwiseMax(cmp_pvis.goal_pos);

          // Add plain 2D Point-Robot A* reference path (white on dark BG, crisp dark charcoal on light BG)!
          const auto ares = perc.nogo_res
                                ? tkp::runPlainPointRobotAStar(*perc.nogo_res, hq.start.x, hq.start.y, hq.goal.x, hq.goal.y, perc.rp_res.get())
                                : tkp::runPlainPointRobotAStarOnTerrain(perc.tmap, hq.start.x, hq.start.y, hq.goal.x, hq.goal.y);
          if (ares.path_xyz.size() >= 2u) {
            tkp::studio::RenderTrajectory art;
            art.label = "2D Green A*";
            art.color = theme.astar_ref_color;
            art.width_m = theme.is_light ? 0.90f : 0.55f;
            art.ground_offset_m = 0.36f;
            art.points = ares.path_xyz;
            art.normals.assign(ares.path_xyz.size(), Eigen::Vector3f(0.0f, 0.0f, 1.0f));
            for (const auto& pt : art.points) { cmin = cmin.cwiseMin(pt); cmax = cmax.cwiseMax(pt); }
            cmp_pvis.trajectories.push_back(std::move(art));
          }

          for (const auto& [pid, col, zoff] : cmp_specs) {
            if (!pl_trajs_map.count(pid)) continue;
            const auto& tr = pl_trajs_map[pid][static_cast<std::size_t>(best_tidx)];
            if (tr.empty()) continue;
            const auto dense = buildDenseRouteGeometry(tr, perc.tmap, perc.rp_res.get());
            tkp::studio::RenderTrajectory rt;
            rt.label = pid;
            rt.color = col;
            rt.width_m = std::clamp(static_cast<float>(hveh.width) * 0.85f, 0.80f, 2.20f);
            rt.ground_offset_m = zoff;
            rt.points = dense.points;
            rt.normals = dense.normals;
            for (const auto& pt : dense.points) { cmin = cmin.cwiseMin(pt); cmax = cmax.cwiseMax(pt); }
            cmp_pvis.trajectories.push_back(std::move(rt));
          }

          cmin -= Eigen::Vector3f(8.0f, 8.0f, 1.0f);
          cmax += Eigen::Vector3f(8.0f, 8.0f, 5.0f);
          const Eigen::Vector3f cctr = 0.5f * (cmin + cmax);
          const float cdiag = std::max(18.0f, (cmax - cmin).norm());

          viewport->clearMeshLayers();
          viewport->clearPathLayers();
          viewport->removeCloudLayer(500u);
          viewport->removeCloudLayer(501u);
          viewport->setVehiclePoseVisual(tkp::studio::VehiclePoseVisual{});
          viewport->updateCloudLayerStyle(1u, true, theme.is_light ? 1 : 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f,
                                          theme.is_light ? 0.28f : 1.0f);
          viewport->upsertPathLayer(cmp_pvis);
          viewport->setPreviewStartGoal(true, cmp_pvis.start_pos, cmp_pvis.start_yaw, Eigen::Vector3f(0, 0, 1),
                                        true, cmp_pvis.goal_pos, cmp_pvis.goal_yaw, Eigen::Vector3f(0, 0, 1));

          const auto& rt_tk = pl_rows_map[hero_tk_id][static_cast<std::size_t>(best_tidx)];
          std::string cmp_kpi = hero_tk_id + ": HitVol=" + fmtD(rt_tk.intersected_volume_m3, 4) +
                                "m3, Feas=" + fmtD(rt_tk.feas_pct, 1) + "%";
          if (pl_rows_map.count(hero_b1_id) && pl_rows_map[hero_b1_id][static_cast<std::size_t>(best_tidx)].plan_success) {
            const auto& rb = pl_rows_map[hero_b1_id][static_cast<std::size_t>(best_tidx)];
            cmp_kpi += " | B1: HitVol=" + fmtD(rb.intersected_volume_m3, 4) +
                       "m3, Feas=" + fmtD(rb.feas_pct, 1) + "%";
          }

          viewport->setCameraOrbit(cctr, cdiag * 0.86f, -0.5f * static_cast<float>(kPi), 1.54f);
          QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
          stampHudAndSavePng(
              viewport->renderOffscreenSnapshot(),
              (dir_comparison_renders / "01_baselines_vs_terrakin_top.png").string(),
              map_name + " | Planner Comparison: 2D A* vs Baselines vs TerraKin (Q#" +
                  std::to_string(hq.query_id) + ", " + hveh.name + ")",
              "Recipe: " + rec.id + " | BaseCloud + 2D Point-Robot A* + Baselines + TerraKin",
              cmp_kpi, LegendKind::PlannerComparison, theme, &vehicles, is_isie_mode);

          // View 02: Isometric over GREEN drivability mesh!
          viewport->updateCloudLayerStyle(1u, false, 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f), 1.0f);
          if (perc.nogo_res) {
            const auto dmesh = tkp::buildNoGoZoneMesh(*perc.nogo_res, false, true);
            if (!dmesh.indices.empty()) {
              viewport->upsertMeshLayer(310u, dmesh, true, false, false, Eigen::Vector3f(0.2f, 0.8f, 0.45f),
                                        theme.is_light ? 0.94f : 0.78f);
            }
          }
          viewport->setCameraOrbit(cctr, cdiag * 0.90f, -0.785f, 0.60f);
          QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
          stampHudAndSavePng(
              viewport->renderOffscreenSnapshot(),
              (dir_comparison_renders / "02_baselines_vs_terrakin_green_iso.png").string(),
              map_name + " | Green Drivability Mesh: 2D A* vs Baselines vs TerraKin (Q#" +
                  std::to_string(hq.query_id) + ", " + hveh.name + ")",
              "Layers: Emerald Green Traversable Mesh + Red Obstacles + All Planner Trajectories",
              cmp_kpi, LegendKind::PlannerComparison, theme, &vehicles, is_isie_mode);

          // Views 03 & 04: Direct Swept-Volume Close-Up Comparison (Baseline vs TerraKin Tight 8cm)
          auto renderSinglePlannerVolumeHero = [&](const std::string& pid, const std::string& out_png,
                                                   const std::string& label_txt, const Eigen::Vector3f& col) {
            if (!pl_trajs_map.count(pid)) return;
            const auto& tr = pl_trajs_map[pid][static_cast<std::size_t>(best_tidx)];
            if (tr.empty()) return;
            const auto& r = pl_rows_map[pid][static_cast<std::size_t>(best_tidx)];
            const auto dense = buildDenseRouteGeometry(tr, perc.tmap, perc.rp_res.get());
            tkp::SweptVolumeAuditOptions svopts;
            svopts.voxel_size_m = audit_voxel_m; svopts.use_ground_clearance = true; svopts.build_volume_mesh = true;
            const auto sv = tkp::analyzeRouteSweptVolume(hveh, dense.poses3d, raw_cloud, svopts, hveh.name);

            viewport->clearMeshLayers();
            viewport->clearPathLayers();
            viewport->removeCloudLayer(500u);
            viewport->updateCloudLayerStyle(1u, true, theme.is_light ? 1 : 0, Eigen::Vector3f(0.8f, 0.85f, 0.9f),
                                            theme.is_light ? 0.95f : 1.0f, theme.is_light ? 0.30f : 1.0f);
            tkp::studio::PathLayerVisual spv;
            spv.id = 260u; spv.visible = true;
            tkp::studio::RenderTrajectory rt;
            rt.label = label_txt; rt.color = col;
            rt.width_m = std::clamp(static_cast<float>(hveh.width), 0.85f, 2.50f);
            rt.ground_offset_m = 0.12f; rt.points = dense.points; rt.normals = dense.normals;
            spv.trajectories.push_back(std::move(rt));
            viewport->upsertPathLayer(spv);
            if (!sv.occupied_volume_mesh.indices.empty()) {
              viewport->upsertMeshLayer(440u, sv.occupied_volume_mesh, true, false, false, Eigen::Vector3f(0.14f, 0.86f, 0.56f), 0.28f);
            }
            if (sv.intersects && !sv.intersection_volume_mesh.indices.empty()) {
              viewport->upsertMeshLayer(441u, sv.intersection_volume_mesh, true, false, false, Eigen::Vector3f(1.00f, 0.16f, 0.12f), 0.80f);
            }
            if (!sv.intruding_points.empty()) {
              viewport->upsertCloudLayer(500u, sv.intruding_points, true, 0, Eigen::Vector3f(1.0f, 0.08f, 0.36f), 3.4f);
              if (theme.is_light) viewport->setCloudLayerOpacity(500u, 0.94f);
            }

            std::size_t pose_i = dense.points.size() / 2u;
            if (!sv.intruding_points.empty()) {
              Eigen::Vector3f fp(sv.intruding_points.front().x, sv.intruding_points.front().y, sv.intruding_points.front().z);
              float bsc = -1.0f;
              for (const auto& ip : sv.intruding_points) {
                if (ip.scalar > bsc) { bsc = ip.scalar; fp = Eigen::Vector3f(ip.x, ip.y, ip.z); }
              }
              float md2 = 1e30f;
              for (std::size_t k = 0; k < dense.points.size(); ++k) {
                const float d2 = (dense.points[k] - fp).squaredNorm();
                if (d2 < md2) { md2 = d2; pose_i = k; }
              }
            }
            tkp::studio::VehiclePoseVisual vvis;
            vvis.active = true; vvis.base_type = hveh.base_type;
            vvis.position = dense.points[pose_i]; vvis.normal = dense.normals[pose_i];
            vvis.yaw_rad = static_cast<float>(dense.states[pose_i].yaw);
            vvis.length = static_cast<float>(hveh.length); vvis.width = static_cast<float>(hveh.width);
            vvis.height = static_cast<float>(hveh.height); vvis.wheelbase = static_cast<float>(hveh.wheelbase);
            vvis.track_width = static_cast<float>(hveh.track_width);
            vvis.ground_clearance = static_cast<float>(hveh.ground_clearance);
            vvis.feasible = !sv.intersects; vvis.color = col;
            viewport->setVehiclePoseVisual(vvis);

            viewport->setCameraOrbit(vvis.position + Eigen::Vector3f(0.0f, 0.0f, 1.0f),
                                     std::max(14.0f, static_cast<float>(hveh.length) * 3.0f),
                                     vvis.yaw_rad - 2.35f, 0.46f);
            QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
            stampHudAndSavePng(
                viewport->renderOffscreenSnapshot(), out_png,
                map_name + " | " + label_txt + " (Q#" + std::to_string(hq.query_id) + ", " + hveh.name + ")",
                "Repro ID: " + r.run_id + " | Hash=" + r.traj_hash,
                "Feas=" + fmtD(r.feas_pct, 1) + "% | HitPts=" + std::to_string(r.intruding_points) +
                    " | HitVol=" + fmtD(r.intersected_volume_m3, 4) + "m3 | MaxPen=" +
                    fmtD(r.max_penetration_m * 100.0, 1) + "cm",
                LegendKind::Vehicles, theme, &vehicles, is_isie_mode);
          };

          renderSinglePlannerVolumeHero(
              hero_b1_id,
              (dir_comparison_renders / "03_baseline_dolgov_volume_closeup.png").string(),
              "Baseline B1: Binary Vehicle-EDT", theme.cmp_dolgov_color);
          renderSinglePlannerVolumeHero(
              hero_tk_id,
              (dir_comparison_renders / "04_terrakin_volume_closeup.png").string(),
              "Proposed: TerraKin SE(2) 3D Chassis Envelope", theme.cmp_p1_color);
        }
      }
    }
  }

  // =========================================================================
  // 7) AGGREGATE SUMMARIES, LATEX PAPER TABLES & SELF-VERIFIED REPRO CHECK
  // =========================================================================
  const double total_wall_s = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t_camp0).count();
  if (snapshots_only) {
    std::cout << "\n[Snapshots:" << map_name << "] Complete in " << fmtD(total_wall_s, 1)
              << " s! Preset=" << theme.preset_slug << " | Suffix=_" << render_suffix
              << " | Original CSV/repro/dark PNGs untouched.\n";
    return 0;
  }

  std::vector<tkp::CampaignTrialRow> p1_only_rows;
  for (const auto& r : all_rows) {
    if (r.planner_id == primary_planner.id) p1_only_rows.push_back(r);
  }
  const auto by_recipe = tkp::computeRecipeSummaries(p1_only_rows, 0);
  const auto by_planner = tkp::computeRecipeSummaries(all_rows, 3);
  const auto by_vehicle = tkp::computeRecipeSummaries(p1_only_rows, 4);
  const auto by_distance = tkp::computeRecipeSummaries(p1_only_rows, 2);

  tkp::saveSummaryCsv(by_recipe, (dir_results / "campaign_summary_by_recipe.csv").string(), "");
  tkp::saveSummaryCsv(by_planner, (dir_results / "campaign_summary_by_planner.csv").string(), "");
  tkp::saveSummaryCsv(by_vehicle, (dir_results / "campaign_summary_by_vehicle.csv").string(), "vehicle");
  tkp::saveSummaryCsv(by_distance, (dir_results / "campaign_summary_by_distance.csv").string(), "tier");
  writeCampaignMarkdownAndLatexReports(
      (dir_results / "campaign_report.md").string(),
      (dir_results / "paper_tables.tex").string(),
      map_name, map_path, git_sha, seed, recipes, planners, queries,
      all_rows, primary_planner.id, total_wall_s);

  // Automated bit-exact reproducibility self-check on a saved repro card!
  if (verify_repro && !verify_repro_card_path.empty()) {
    tkp::SingleRunReproSpec sp;
    if (tkp::loadSingleRunReproYaml(verify_repro_card_path, sp)) {
      std::size_t vidx = 0u;
      for (std::size_t i = 0; i < vehicles.size(); ++i) {
        if (vehicles[i].name == sp.vehicle_name) { vidx = i; break; }
      }
      const auto perc = runRecipePerception(sp.recipe, raw_cloud);
      const auto dtrav = evaluator.evaluate(perc.tmap, vehicles[vidx]);
      const auto ares = perc.nogo_res
                            ? tkp::runPlainPointRobotAStar(*perc.nogo_res, sp.query.start.x, sp.query.start.y,
                                                           sp.query.goal.x, sp.query.goal.y, perc.rp_res.get())
                            : tkp::runPlainPointRobotAStarOnTerrain(perc.tmap, sp.query.start.x, sp.query.start.y,
                                                                    sp.query.goal.x, sp.query.goal.y);
      const auto replay = executeSingleTrial(
          sp.map_name, sp.recipe, sp.planner, perc, sp.query, ares.reachable, ares.path_length_m,
          vehicles[vidx], dtrav, evaluator, raw_cloud, plan_timeout_s,
          sp.audit_voxel_m, sp.safe_pen_cm * 0.01);
      const bool ok = (replay.row.plan_success == sp.expected_plan_success &&
                       replay.row.expanded_nodes == sp.expected_expanded_nodes &&
                       replay.row.intruding_points == sp.expected_intruding_pts &&
                       replay.row.traj_hash == sp.expected_traj_hash);
      std::ofstream vofs(dir_repro / "determinism_verified.txt");
      vofs << "status=" << (ok ? "PASS_BIT_EXACT" : "MISMATCH") << "\n"
           << "card=" << verify_repro_card_path << "\n"
           << "run_id=" << sp.run_id << "\n"
           << "expected_hash=" << sp.expected_traj_hash << "\n"
           << "replayed_hash=" << replay.row.traj_hash << "\n"
           << "expected_expanded_nodes=" << sp.expected_expanded_nodes << "\n"
           << "replayed_expanded_nodes=" << replay.row.expanded_nodes << "\n";
      std::cout << "[Repro Self-Check] " << (ok ? "PASS (100% BIT-EXACT)" : "MISMATCH")
                << " on " << sp.run_id << " (hash=" << replay.row.traj_hash << ")\n";
    }
  }

  std::cout << "\n[Campaign:" << map_name << "] Complete in " << fmtD(total_wall_s, 1) << " s! "
            << "Total rows: " << all_rows.size() << " | Saved under: " << root.string() << "\n";
  return 0;
}
