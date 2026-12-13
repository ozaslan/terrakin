#include "tkp/proc/recipe_campaign.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <queue>
#include <random>
#include <sstream>
#include <tuple>
#include <unordered_map>

namespace tkp {

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

std::string csvEscape(const std::string& s) {
  if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += "\"\"";
    else out += c;
  }
  out += "\"";
  return out;
}

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> fields;
  std::string cur;
  bool in_quotes = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (in_quotes) {
      if (c == '"' && i + 1u < line.size() && line[i + 1u] == '"') {
        cur += '"';
        ++i;
      } else if (c == '"') {
        in_quotes = false;
      } else {
        cur += c;
      }
    } else {
      if (c == '"') {
        in_quotes = true;
      } else if (c == ',') {
        fields.push_back(cur);
        cur.clear();
      } else if (c != '\r') {
        cur += c;
      }
    }
  }
  fields.push_back(cur);
  return fields;
}

HybridAStarMode plannerModeFromString(const std::string& s) {
  return hybridAStarModeFromString(s);
}

YAML::Node recipeToYamlNode(const CampaignRecipeSpec& r) {
  YAML::Node n;
  n["id"] = r.id;
  n["family"] = r.family;
  n["notes"] = r.notes;
  n["voxel_size_m"] = r.voxel_size_m;
  n["use_rising_planes"] = r.use_rising_planes;
  n["rp_scales"] = r.rp_scales;
  n["rp_tile_m"] = r.rp_tile_m;
  n["rp_overlap"] = r.rp_overlap;
  n["rp_subcell_m"] = r.rp_subcell_m;
  n["rp_lift"] = r.rp_lift;
  n["rp_max_slope_deg"] = r.rp_max_slope_deg;
  n["rp_gband_m"] = r.rp_gband_m;
  n["rp_canopy_m"] = r.rp_canopy_m;
  n["rp_raw_polish"] = r.rp_raw_polish;
  n["rp_recenter"] = r.rp_recenter;
  n["rp_bridge"] = r.rp_bridge;
  n["use_nogo"] = r.use_nogo;
  n["nogo_min_z_m"] = r.nogo_min_z_m;
  n["nogo_max_z_m"] = r.nogo_max_z_m;
  n["nogo_cell_m"] = r.nogo_cell_m;
  n["nogo_vspan_m"] = r.nogo_vspan_m;
  n["nogo_min_pts"] = r.nogo_min_pts;
  n["nogo_min_cluster"] = r.nogo_min_cluster;
  n["nogo_max_slope_deg"] = r.nogo_max_slope_deg;
  n["nogo_inflate_m"] = r.nogo_inflate_m;
  n["nogo_adaptive"] = r.nogo_adaptive;
  n["nogo_occluded"] = r.nogo_occluded;
  n["plan_res_m"] = r.plan_res_m;
  n["plan_sep_canopy"] = r.plan_sep_canopy;
  n["plan_filter_roofs"] = r.plan_filter_roofs;
  return n;
}

CampaignRecipeSpec recipeFromYamlNode(const YAML::Node& n) {
  CampaignRecipeSpec r;
  r.id = n["id"].as<std::string>("R_unnamed");
  r.family = n["family"].as<std::string>("custom");
  r.notes = n["notes"].as<std::string>("");
  r.voxel_size_m = n["voxel_size_m"].as<float>(r.voxel_size_m);
  r.use_rising_planes = n["use_rising_planes"].as<bool>(r.use_rising_planes);
  r.rp_scales = n["rp_scales"].as<int>(r.rp_scales);
  r.rp_tile_m = n["rp_tile_m"].as<float>(r.rp_tile_m);
  r.rp_overlap = n["rp_overlap"].as<float>(r.rp_overlap);
  r.rp_subcell_m = n["rp_subcell_m"].as<float>(r.rp_subcell_m);
  r.rp_lift = n["rp_lift"].as<float>(r.rp_lift);
  r.rp_max_slope_deg = n["rp_max_slope_deg"].as<float>(r.rp_max_slope_deg);
  r.rp_gband_m = n["rp_gband_m"].as<float>(r.rp_gband_m);
  r.rp_canopy_m = n["rp_canopy_m"].as<float>(r.rp_canopy_m);
  r.rp_raw_polish = n["rp_raw_polish"].as<bool>(r.rp_raw_polish);
  r.rp_recenter = n["rp_recenter"].as<bool>(r.rp_recenter);
  r.rp_bridge = n["rp_bridge"].as<bool>(r.rp_bridge);
  r.use_nogo = n["use_nogo"].as<bool>(r.use_nogo);
  r.nogo_min_z_m = n["nogo_min_z_m"].as<float>(r.nogo_min_z_m);
  r.nogo_max_z_m = n["nogo_max_z_m"].as<float>(r.nogo_max_z_m);
  r.nogo_cell_m = n["nogo_cell_m"].as<float>(r.nogo_cell_m);
  r.nogo_vspan_m = n["nogo_vspan_m"].as<float>(r.nogo_vspan_m);
  r.nogo_min_pts = n["nogo_min_pts"].as<int>(r.nogo_min_pts);
  r.nogo_min_cluster = n["nogo_min_cluster"].as<int>(r.nogo_min_cluster);
  r.nogo_max_slope_deg = n["nogo_max_slope_deg"].as<float>(r.nogo_max_slope_deg);
  r.nogo_inflate_m = n["nogo_inflate_m"].as<float>(r.nogo_inflate_m);
  r.nogo_adaptive = n["nogo_adaptive"].as<bool>(r.nogo_adaptive);
  r.nogo_occluded = n["nogo_occluded"].as<bool>(r.nogo_occluded);
  r.plan_res_m = n["plan_res_m"].as<double>(r.plan_res_m);
  r.plan_sep_canopy = n["plan_sep_canopy"].as<bool>(r.plan_sep_canopy);
  r.plan_filter_roofs = n["plan_filter_roofs"].as<bool>(r.plan_filter_roofs);
  return r;
}

YAML::Node plannerToYamlNode(const PlannerProfileSpec& p) {
  YAML::Node n;
  n["id"] = p.id;
  n["label"] = p.label;
  n["mode"] = toString(p.mode);
  n["footprint_margin_m"] = p.footprint_margin_m;
  n["goal_xy_tolerance"] = p.goal_xy_tolerance;
  n["goal_yaw_tolerance_deg"] = p.goal_yaw_tolerance_deg;
  n["goal_ignore_yaw"] = p.goal_ignore_yaw;
  n["heuristic_weight"] = p.heuristic_weight;
  n["uncertainty_weight"] = p.uncertainty_weight;
  n["step_scale"] = p.step_scale;
  n["collision_substeps"] = p.collision_substeps;
  n["yaw_bins"] = p.yaw_bins;
  n["allow_reverse"] = p.allow_reverse;
  n["check_belly_clearance"] = p.check_belly_clearance;
  n["check_overhead_clearance"] = p.check_overhead_clearance;
  n["use_anisotropic_heuristic"] = p.use_anisotropic_heuristic;
  n["distance_scaled_budget"] = p.distance_scaled_budget;
  n["reverse_penalty"] = p.reverse_penalty;
  n["direction_switch_penalty"] = p.direction_switch_penalty;
  n["steer_change_penalty"] = p.steer_change_penalty;
  n["max_expansions"] = p.max_expansions;
  n["deterministic_budget_only"] = p.deterministic_budget_only;
  return n;
}

PlannerProfileSpec plannerFromYamlNode(const YAML::Node& n) {
  PlannerProfileSpec p;
  p.id = n["id"].as<std::string>(p.id);
  p.label = n["label"].as<std::string>(p.label);
  if (n["mode"]) p.mode = plannerModeFromString(n["mode"].as<std::string>());
  p.footprint_margin_m = n["footprint_margin_m"].as<double>(p.footprint_margin_m);
  p.goal_xy_tolerance = n["goal_xy_tolerance"].as<double>(p.goal_xy_tolerance);
  p.goal_yaw_tolerance_deg = n["goal_yaw_tolerance_deg"].as<double>(p.goal_yaw_tolerance_deg);
  p.goal_ignore_yaw = n["goal_ignore_yaw"].as<bool>(p.goal_ignore_yaw);
  p.heuristic_weight = n["heuristic_weight"].as<double>(p.heuristic_weight);
  p.uncertainty_weight = n["uncertainty_weight"].as<double>(p.uncertainty_weight);
  p.step_scale = n["step_scale"].as<double>(p.step_scale);
  p.collision_substeps = n["collision_substeps"].as<int>(p.collision_substeps);
  p.yaw_bins = n["yaw_bins"].as<int>(p.yaw_bins);
  p.allow_reverse = n["allow_reverse"].as<bool>(p.allow_reverse);
  p.check_belly_clearance = n["check_belly_clearance"].as<bool>(p.check_belly_clearance);
  p.check_overhead_clearance = n["check_overhead_clearance"].as<bool>(p.check_overhead_clearance);
  p.use_anisotropic_heuristic = n["use_anisotropic_heuristic"].as<bool>(p.use_anisotropic_heuristic);
  p.distance_scaled_budget = n["distance_scaled_budget"].as<bool>(p.distance_scaled_budget);
  p.reverse_penalty = n["reverse_penalty"].as<double>(p.reverse_penalty);
  p.direction_switch_penalty = n["direction_switch_penalty"].as<double>(p.direction_switch_penalty);
  p.steer_change_penalty = n["steer_change_penalty"].as<double>(p.steer_change_penalty);
  p.max_expansions = n["max_expansions"].as<std::size_t>(p.max_expansions);
  p.deterministic_budget_only = n["deterministic_budget_only"].as<bool>(p.deterministic_budget_only);
  return p;
}

YAML::Node queryToYamlNode(const CampaignQuery& q) {
  YAML::Node n;
  n["query_id"] = q.query_id;
  n["tier"] = toString(q.tier);
  n["start_x"] = q.start.x;
  n["start_y"] = q.start.y;
  n["start_z"] = q.start_z;
  n["start_yaw"] = q.start.yaw;
  n["goal_x"] = q.goal.x;
  n["goal_y"] = q.goal.y;
  n["goal_z"] = q.goal_z;
  n["goal_yaw"] = q.goal.yaw;
  n["euclidean_dist_m"] = q.euclidean_dist_m;
  n["geodesic_dist_m"] = q.geodesic_dist_m;
  n["tortuosity"] = q.tortuosity;
  n["ref_feasible_vehicles"] = q.ref_feasible_vehicles;
  n["green_graph_verified"] = q.green_graph_verified;
  return n;
}

CampaignQuery queryFromYamlNode(const YAML::Node& n) {
  CampaignQuery q;
  q.query_id = n["query_id"].as<int>(0);
  q.tier = distanceTierFromString(n["tier"].as<std::string>("medium"));
  q.start.x = n["start_x"].as<double>(0.0);
  q.start.y = n["start_y"].as<double>(0.0);
  q.start_z = n["start_z"].as<float>(0.0f);
  q.start.yaw = n["start_yaw"].as<double>(0.0);
  q.goal.x = n["goal_x"].as<double>(0.0);
  q.goal.y = n["goal_y"].as<double>(0.0);
  q.goal_z = n["goal_z"].as<float>(0.0f);
  q.goal.yaw = n["goal_yaw"].as<double>(0.0);
  q.euclidean_dist_m = n["euclidean_dist_m"].as<double>(0.0);
  q.geodesic_dist_m = n["geodesic_dist_m"].as<double>(0.0);
  q.tortuosity = n["tortuosity"].as<double>(1.0);
  q.ref_feasible_vehicles = n["ref_feasible_vehicles"].as<int>(0);
  q.green_graph_verified = n["green_graph_verified"].as<bool>(true);
  return q;
}

// Generic 8-connected plain 2D point-robot A* (no corner cutting across blocked cells).
PointGraphAStarResult runGeneric2DAStar(
    int W, int H, double origin_x, double origin_y, double res,
    const std::vector<std::uint8_t>& walkable,
    const std::function<float(int, int, double, double)>& sampleZ,
    double start_x, double start_y,
    double goal_x, double goal_y) {
  PointGraphAStarResult out;
  if (W <= 0 || H <= 0 || res <= 1e-6 ||
      walkable.size() != static_cast<std::size_t>(W) * static_cast<std::size_t>(H)) {
    return out;
  }

  auto toCell = [&](double wx, double wy, int& ix, int& iy) -> bool {
    const double fx = std::floor((wx - origin_x) / res);
    const double fy = std::floor((wy - origin_y) / res);
    if (!std::isfinite(fx) || !std::isfinite(fy) || fx < 0.0 || fy < 0.0 ||
        fx >= static_cast<double>(W) || fy >= static_cast<double>(H)) {
      return false;
    }
    ix = static_cast<int>(fx);
    iy = static_cast<int>(fy);
    return true;
  };

  int six = 0, siy = 0, gix = 0, giy = 0;
  if (!toCell(start_x, start_y, six, siy) || !toCell(goal_x, goal_y, gix, giy)) {
    return out;
  }
  const int sidx = siy * W + six;
  const int gidx = giy * W + gix;
  if (!walkable[static_cast<std::size_t>(sidx)] || !walkable[static_cast<std::size_t>(gidx)]) {
    return out;
  }

  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  std::vector<double> g_score(n_cells, std::numeric_limits<double>::infinity());
  std::vector<int> parent(n_cells, -1);

  auto hCost = [&](int ix, int iy) -> double {
    const double dx = static_cast<double>(std::abs(ix - gix));
    const double dy = static_cast<double>(std::abs(iy - giy));
    const double mn = std::min(dx, dy);
    const double mx = std::max(dx, dy);
    return (mn * std::sqrt(2.0) + (mx - mn)) * res;
  };

  using PQItem = std::pair<double, int>;
  std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
  g_score[static_cast<std::size_t>(sidx)] = 0.0;
  pq.push({hCost(six, siy), sidx});

  constexpr int kDx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  constexpr int kDy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const double kStep8[8] = {res, res, res, res, res * std::sqrt(2.0), res * std::sqrt(2.0),
                            res * std::sqrt(2.0), res * std::sqrt(2.0)};

  bool found = false;
  while (!pq.empty()) {
    const auto [f_cur, cur] = pq.top();
    pq.pop();
    const int cx = cur % W;
    const int cy = cur / W;
    const double gc = g_score[static_cast<std::size_t>(cur)];
    if (f_cur > gc + hCost(cx, cy) + 1e-9) continue;
    if (cur == gidx) {
      found = true;
      break;
    }
    for (int k = 0; k < 8; ++k) {
      const int nx = cx + kDx8[k];
      const int ny = cy + kDy8[k];
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const int nidx = ny * W + nx;
      if (!walkable[static_cast<std::size_t>(nidx)]) continue;
      // Prevent diagonal corner cutting through non-green obstacles.
      if (k >= 4) {
        if (!walkable[static_cast<std::size_t>(cy * W + nx)] ||
            !walkable[static_cast<std::size_t>(ny * W + cx)]) {
          continue;
        }
      }
      const double ng = gc + kStep8[k];
      if (ng + 1e-12 < g_score[static_cast<std::size_t>(nidx)]) {
        g_score[static_cast<std::size_t>(nidx)] = ng;
        parent[static_cast<std::size_t>(nidx)] = cur;
        pq.push({ng + hCost(nx, ny), nidx});
      }
    }
  }

  if (!found) return out;

  out.reachable = true;
  out.path_length_m = g_score[static_cast<std::size_t>(gidx)];

  std::vector<int> chain;
  for (int cur = gidx; cur >= 0; cur = parent[static_cast<std::size_t>(cur)]) {
    chain.push_back(cur);
    if (cur == sidx) break;
  }
  std::reverse(chain.begin(), chain.end());

  out.path_xyz.reserve(chain.size());
  for (const int id : chain) {
    const int ix = id % W;
    const int iy = id / W;
    const double wx = origin_x + (static_cast<double>(ix) + 0.5) * res;
    const double wy = origin_y + (static_cast<double>(iy) + 0.5) * res;
    const float wz = sampleZ(ix, iy, wx, wy);
    out.path_xyz.emplace_back(static_cast<float>(wx), static_cast<float>(wy), wz);
  }

  if (out.path_xyz.size() >= 2u) {
    const std::size_t look = std::min<std::size_t>(
        out.path_xyz.size() - 1u,
        std::max<std::size_t>(1u, static_cast<std::size_t>(std::round(4.0 / res))));
    const auto& p0 = out.path_xyz.front();
    const auto& p1 = out.path_xyz[look];
    out.start_tangent_yaw = std::atan2(static_cast<double>(p1.y() - p0.y()),
                                       static_cast<double>(p1.x() - p0.x()));
    const auto& q1 = out.path_xyz.back();
    const auto& q0 = out.path_xyz[out.path_xyz.size() - 1u - look];
    out.goal_tangent_yaw = std::atan2(static_cast<double>(q1.y() - q0.y()),
                                      static_cast<double>(q1.x() - q0.x()));
  }
  return out;
}

}  // namespace

std::string toString(DistanceTier tier) {
  switch (tier) {
    case DistanceTier::Medium: return "medium";
    case DistanceTier::Far: return "far";
    case DistanceTier::VeryFar: return "very_far";
  }
  return "medium";
}

DistanceTier distanceTierFromString(const std::string& s) {
  if (s == "far") return DistanceTier::Far;
  if (s == "very_far") return DistanceTier::VeryFar;
  return DistanceTier::Medium;
}

std::string CampaignRecipeSpec::compactSummary() const {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  if (!use_rising_planes) {
    oss << "RawCloudBaseline | vox=" << voxel_size_m << "m, planRes=" << plan_res_m << "m";
    return oss.str();
  }
  oss << "vox=" << voxel_size_m << "m, S=" << rp_scales << ", L0=" << rp_tile_m
      << "m, lift=" << rp_lift << ", bridge=" << (rp_bridge ? "ON" : "OFF");
  if (use_nogo) {
    oss << ", nogo(z>=" << std::setprecision(0) << (nogo_min_z_m * 100.0f)
        << "cm, vspan=" << (nogo_vspan_m * 100.0f) << "cm"
        << (nogo_occluded ? ", occ=ON" : "") << ")";
  } else {
    oss << ", nogo=OFF";
  }
  oss << ", planRes=" << std::setprecision(2) << plan_res_m << "m";
  return oss.str();
}

HybridAStarOptions PlannerProfileSpec::toHybridAStarOptions(
    double plan_res_m, const VehicleModel& veh) const {
  HybridAStarOptions hopts;
  hopts.mode = mode;
  hopts.xy_resolution = plan_res_m;
  const double base_step = std::clamp(std::max(2.2 * plan_res_m, 0.45 * veh.wheelbase), 0.90, 1.85);
  hopts.step_length = std::clamp(base_step * step_scale, 0.75, 2.20);
  hopts.yaw_bins = yaw_bins;
  hopts.collision_substeps = collision_substeps;
  hopts.allow_reverse = allow_reverse;
  hopts.reverse_penalty = reverse_penalty;
  hopts.direction_switch_penalty = direction_switch_penalty;
  hopts.steer_change_penalty = steer_change_penalty;
  hopts.goal_xy_tolerance = goal_xy_tolerance;
  hopts.goal_yaw_tolerance_deg = goal_yaw_tolerance_deg;
  hopts.goal_ignore_yaw = goal_ignore_yaw;
  hopts.max_expansions = max_expansions;
  hopts.distance_scaled_budget = distance_scaled_budget;
  hopts.heuristic_weight = heuristic_weight;
  hopts.check_belly_clearance = check_belly_clearance;
  hopts.check_overhead_clearance = check_overhead_clearance;
  hopts.use_anisotropic_heuristic = use_anisotropic_heuristic;
  hopts.footprint_margin_m = footprint_margin_m;
  hopts.deterministic_budget_only = deterministic_budget_only;
  hopts.traversability_weights.uncertainty_weight = uncertainty_weight;
  return hopts;
}

std::string PlannerProfileSpec::compactSummary() const {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  oss << id << " [" << toString(mode) << " | margin=" << std::setprecision(0)
      << (footprint_margin_m * 100.0) << "cm, wh=" << std::setprecision(2) << heuristic_weight
      << ", wu=" << uncertainty_weight
      << ", gtol=" << goal_xy_tolerance << "m/"
      << (goal_ignore_yaw ? "anyYaw" : (std::to_string(static_cast<int>(goal_yaw_tolerance_deg)) + "deg"))
      << ", sub=" << collision_substeps << ", rev=" << (allow_reverse ? "ON" : "OFF")
      << (check_belly_clearance ? "" : ", belly=OFF")
      << (check_overhead_clearance ? "" : ", canopy=OFF")
      << (use_anisotropic_heuristic ? "" : ", heur=Euclid")
      << ", maxExp=" << (distance_scaled_budget ? "45k-150k" : std::to_string(max_expansions)) << "]";
  return oss.str();
}

std::vector<CampaignRecipeSpec> makeStructuredRecipeSuite(std::size_t count) {
  const CampaignRecipeSpec nom = []() {
    CampaignRecipeSpec r;
    r.id = "R00_nominal";
    r.family = "nominal";
    r.notes = "Balanced nominal RisingPlanes + Adaptive NoGo + SE(2) planning";
    return r;
  }();

  auto mod = [&](const std::string& id, const std::string& fam, const std::string& notes,
                 auto fn) {
    CampaignRecipeSpec r = nom;
    r.id = id;
    r.family = fam;
    r.notes = notes;
    fn(r);
    return r;
  };

  std::vector<CampaignRecipeSpec> all;
  all.reserve(30);

  // 0) Nominal baseline
  all.push_back(nom);

  // 1..3) OFAT Sweep A: Voxel downsampling
  all.push_back(mod("R01_no_voxel", "ablation_voxel", "Full raw cloud into Rising Planes (no voxelization)",
                    [](auto& r) { r.voxel_size_m = 0.0f; }));
  all.push_back(mod("R02_voxel_010", "ablation_voxel", "Fine 0.10m voxel downsampling",
                    [](auto& r) { r.voxel_size_m = 0.10f; }));
  all.push_back(mod("R03_voxel_030", "ablation_voxel", "Coarse 0.30m voxel downsampling",
                    [](auto& r) { r.voxel_size_m = 0.30f; }));

  // 4..9) OFAT Sweep B: Rising Rigid Support Planes geometry
  all.push_back(mod("R04_tile_2m", "ablation_rising", "Fine 2.0m rigid tiles (subcell 0.25m)",
                    [](auto& r) { r.rp_tile_m = 2.0f; r.rp_subcell_m = 0.25f; }));
  all.push_back(mod("R05_tile_6m", "ablation_rising", "Wide 6.0m rigid tiles (subcell 0.60m)",
                    [](auto& r) { r.rp_tile_m = 6.0f; r.rp_subcell_m = 0.60f; }));
  all.push_back(mod("R06_scales_1", "ablation_rising", "Single-scale ablation (no coarse-to-fine pyramid)",
                    [](auto& r) { r.rp_scales = 1; }));
  all.push_back(mod("R07_lift_015", "ablation_rising", "Low upward lift pressure p_up=0.15",
                    [](auto& r) { r.rp_lift = 0.15f; }));
  all.push_back(mod("R08_lift_035", "ablation_rising", "High upward lift pressure p_up=0.35",
                    [](auto& r) { r.rp_lift = 0.35f; }));
  all.push_back(mod("R09_no_bridge_polish", "ablation_rising", "Ablate harmonic bridging, raw polish, and recentering",
                    [](auto& r) { r.rp_bridge = false; r.rp_raw_polish = false; r.rp_recenter = false; }));

  // 10..15) OFAT Sweep C: Active No-Go obstacle detection & occlusion parameters (zero redundant no-ops!)
  all.push_back(mod("R10_no_nogo", "ablation_nogo", "Ablate No-Go zone filtering completely",
                    [](auto& r) { r.use_nogo = false; }));
  all.push_back(mod("R11_nogo_vspan_10cm", "ablation_nogo", "Sensitive 10cm vertical span obstacle detector",
                    [](auto& r) { r.nogo_vspan_m = 0.10f; }));
  all.push_back(mod("R12_nogo_vspan_35cm", "ablation_nogo", "Permissive 35cm vertical span obstacle threshold",
                    [](auto& r) { r.nogo_vspan_m = 0.35f; }));
  all.push_back(mod("R13_nogo_minz_12cm", "ablation_nogo", "Low 12cm obstacle height floor (catches low curbs/roots)",
                    [](auto& r) { r.nogo_min_z_m = 0.12f; r.rp_gband_m = 0.14f; }));
  all.push_back(mod("R14_nogo_minz_35cm", "ablation_nogo", "Permissive 35cm obstacle height floor",
                    [](auto& r) { r.nogo_min_z_m = 0.35f; r.rp_gband_m = 0.30f; }));
  all.push_back(mod("R15_nogo_occluded_on", "ablation_nogo", "Mark bridged occluded interiors strictly as No-Go",
                    [](auto& r) { r.nogo_occluded = true; r.plan_filter_roofs = true; }));

  // 16..18) OFAT Sweep D: Planning resolution & canopy separation
  all.push_back(mod("R16_plan_res_035", "ablation_plan", "High-resolution 0.35m TerrainMap + Hybrid A*",
                    [](auto& r) { r.plan_res_m = 0.35; }));
  all.push_back(mod("R17_plan_res_075", "ablation_plan", "Coarse fast 0.75m TerrainMap + Hybrid A*",
                    [](auto& r) { r.plan_res_m = 0.75; }));
  all.push_back(mod("R18_no_canopy_adapt", "ablation_plan", "Disable canopy separation and adaptive sigma_z floor",
                    [](auto& r) { r.plan_sep_canopy = false; r.nogo_adaptive = false; }));

  // 19..23) Baselines & multi-parameter archetypes
  all.push_back(mod("R19_raw_cloud_baseline", "baseline", "Raw point cloud directly into TerrainMap (no Rising Planes)",
                    [](auto& r) { r.use_rising_planes = false; r.use_nogo = false; }));
  all.push_back(mod("R20_fast_coarse", "archetype", "Latency-optimized coarse pipeline",
                    [](auto& r) {
                      r.voxel_size_m = 0.25f; r.rp_scales = 2; r.rp_tile_m = 5.0f;
                      r.nogo_cell_m = 0.35f; r.plan_res_m = 0.65;
                    }));
  all.push_back(mod("R21_strict_safety", "archetype", "High-safety tight obstacle + occluded interior protection",
                    [](auto& r) {
                      r.voxel_size_m = 0.10f; r.rp_tile_m = 3.0f; r.rp_subcell_m = 0.35f; r.rp_lift = 0.20f;
                      r.nogo_min_z_m = 0.16f; r.nogo_vspan_m = 0.12f; r.nogo_occluded = true; r.plan_res_m = 0.40;
                    }));
  all.push_back(mod("R22_lhs_balanced_a", "lhs", "Multi-parameter LHS sample A (fine balanced)",
                    [](auto& r) {
                      r.voxel_size_m = 0.12f; r.rp_tile_m = 3.5f; r.rp_lift = 0.22f;
                      r.nogo_vspan_m = 0.16f; r.plan_res_m = 0.45;
                    }));
  all.push_back(mod("R23_lhs_balanced_b", "lhs", "Multi-parameter LHS sample B (medium-wide smooth)",
                    [](auto& r) {
                      r.voxel_size_m = 0.18f; r.rp_tile_m = 4.5f; r.rp_lift = 0.28f;
                      r.nogo_vspan_m = 0.24f; r.plan_res_m = 0.55;
                    }));

  // 24..29) Additional LHS samples if user requests up to 30 recipes
  all.push_back(mod("R24_lhs_c", "lhs", "LHS C: low lift + tight ground band + fine plan",
                    [](auto& r) {
                      r.voxel_size_m = 0.12f; r.rp_tile_m = 3.0f; r.rp_lift = 0.18f;
                      r.nogo_min_z_m = 0.15f; r.nogo_vspan_m = 0.14f; r.plan_res_m = 0.40;
                    }));
  all.push_back(mod("R25_lhs_d", "lhs", "LHS D: occluded interiors ON + tight gband",
                    [](auto& r) {
                      r.nogo_occluded = true; r.rp_gband_m = 0.18f;
                    }));
  all.push_back(mod("R26_lhs_e", "lhs", "LHS E: 2 scales + 0.20m voxel + 0.18m vspan",
                    [](auto& r) {
                      r.voxel_size_m = 0.20f; r.rp_scales = 2; r.rp_tile_m = 4.0f;
                      r.nogo_vspan_m = 0.18f; r.plan_res_m = 0.50;
                    }));
  all.push_back(mod("R27_lhs_f", "lhs", "LHS F: tight ground band 0.14m + fine NoGo cell 0.20m",
                    [](auto& r) {
                      r.rp_gband_m = 0.14f; r.nogo_min_z_m = 0.16f; r.nogo_cell_m = 0.20f;
                      r.nogo_vspan_m = 0.15f;
                    }));
  all.push_back(mod("R28_lhs_g", "lhs", "LHS G: wide ground band 0.32m + relaxed slope 35 deg",
                    [](auto& r) {
                      r.rp_gband_m = 0.32f; r.rp_max_slope_deg = 35.0f; r.nogo_max_slope_deg = 30.0f;
                      r.nogo_vspan_m = 0.28f;
                    }));
  all.push_back(mod("R29_lhs_h", "lhs", "LHS H: no voxel + fine 2.5m tiles + 0.16m vspan",
                    [](auto& r) {
                      r.voxel_size_m = 0.0f; r.rp_tile_m = 2.5f; r.rp_subcell_m = 0.35f;
                      r.nogo_vspan_m = 0.16f; r.plan_res_m = 0.45;
                    }));

  if (count > 0u && count < all.size()) {
    all.resize(count);
  }
  return all;
}

bool saveRecipesYaml(const std::vector<CampaignRecipeSpec>& recipes, const std::string& path) {
  YAML::Node root;
  YAML::Node arr;
  for (const auto& r : recipes) arr.push_back(recipeToYamlNode(r));
  root["recipes"] = arr;
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << root << "\n";
  return ofs.good();
}

bool loadRecipesYaml(const std::string& path, std::vector<CampaignRecipeSpec>& out_recipes) {
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root["recipes"] || !root["recipes"].IsSequence()) return false;
    out_recipes.clear();
    for (const auto& n : root["recipes"]) out_recipes.push_back(recipeFromYamlNode(n));
    return !out_recipes.empty();
  } catch (const std::exception&) {
    return false;
  }
}

std::vector<PlannerProfileSpec> makePaperPlannerSuite() {
  std::vector<PlannerProfileSpec> suite;
  suite.reserve(7);

  // P0: Ultra-tight zero-margin exact chassis envelope
  {
    PlannerProfileSpec p;
    p.id = "P0_tight_00cm";
    p.label = "TerraKin SE2 (Tight 0cm Chassis)";
    p.mode = HybridAStarMode::TerraKinSE2;
    p.footprint_margin_m = 0.00;
    p.goal_xy_tolerance = 0.75;
    p.goal_yaw_tolerance_deg = 15.0;
    p.heuristic_weight = 1.05;
    p.step_scale = 0.90;
    p.collision_substeps = 8;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P1: Primary recommended Tight-Margin (+8 cm chassis buffer)
  {
    PlannerProfileSpec p;
    p.id = "P1_tight_08cm";
    p.label = "TerraKin SE2 (Tight 8cm Margin)";
    p.mode = HybridAStarMode::TerraKinSE2;
    p.footprint_margin_m = 0.08;
    p.goal_xy_tolerance = 0.85;
    p.goal_yaw_tolerance_deg = 18.0;
    p.heuristic_weight = 1.12;
    p.step_scale = 0.95;
    p.collision_substeps = 8;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P2: Conservative +20 cm safety buffer
  {
    PlannerProfileSpec p;
    p.id = "P2_margin_20cm";
    p.label = "TerraKin SE2 (Conservative 20cm Margin)";
    p.mode = HybridAStarMode::TerraKinSE2;
    p.footprint_margin_m = 0.20;
    p.goal_xy_tolerance = 1.25;
    p.goal_yaw_tolerance_deg = 25.0;
    p.heuristic_weight = 1.15;
    p.step_scale = 1.00;
    p.collision_substeps = 6;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P3: Fast weighted A* (w_h = 1.50, tight 8 cm margin)
  {
    PlannerProfileSpec p;
    p.id = "P3_fast_wh150";
    p.label = "TerraKin SE2 (Weighted Fast w=1.50)";
    p.mode = HybridAStarMode::TerraKinSE2;
    p.footprint_margin_m = 0.08;
    p.goal_xy_tolerance = 1.25;
    p.goal_yaw_tolerance_deg = 25.0;
    p.heuristic_weight = 1.50;
    p.step_scale = 1.10;
    p.collision_substeps = 6;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P4: Forward-only ablation (no reverse maneuvers, tight 8 cm margin)
  {
    PlannerProfileSpec p;
    p.id = "P4_fwd_only";
    p.label = "TerraKin SE2 (Forward-Only Ablation)";
    p.mode = HybridAStarMode::TerraKinSE2;
    p.footprint_margin_m = 0.08;
    p.goal_xy_tolerance = 0.85;
    p.goal_yaw_tolerance_deg = 18.0;
    p.heuristic_weight = 1.12;
    p.step_scale = 0.95;
    p.collision_substeps = 8;
    p.yaw_bins = 72;
    p.allow_reverse = false;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P5: Literature Baseline 1 — Dolgov et al. (2008) StandardBinary
  {
    PlannerProfileSpec p;
    p.id = "P5_baseline_binary";
    p.label = "Baseline 1: Dolgov 2008 (StandardBinary)";
    p.mode = HybridAStarMode::StandardBinary;
    p.footprint_margin_m = 0.00;
    p.goal_xy_tolerance = 0.85;
    p.goal_yaw_tolerance_deg = 18.0;
    p.heuristic_weight = 1.12;
    p.step_scale = 0.95;
    p.collision_substeps = 8;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  // P6: Literature Baseline 2 — Thoresen et al. (IEEE RA-L 2021) IsotropicTraversability
  {
    PlannerProfileSpec p;
    p.id = "P6_baseline_isotropic";
    p.label = "Baseline 2: Thoresen 2021 (Isotropic)";
    p.mode = HybridAStarMode::IsotropicTraversability;
    p.footprint_margin_m = 0.00;
    p.goal_xy_tolerance = 0.85;
    p.goal_yaw_tolerance_deg = 18.0;
    p.heuristic_weight = 1.12;
    p.step_scale = 0.95;
    p.collision_substeps = 8;
    p.yaw_bins = 72;
    p.allow_reverse = true;
    p.max_expansions = 45000u;
    p.deterministic_budget_only = true;
    suite.push_back(p);
  }
  return suite;
}

std::vector<PlannerProfileSpec> makeIsie2027ConferencePlannerSuite() {
  PlannerProfileSpec base;
  base.id = "TerraKin";
  base.label = "TerraKin SE(2) (3D Chassis Envelope + Admissible h_LB)";
  base.mode = HybridAStarMode::TerraKinSE2;
  base.footprint_margin_m = 0.00;
  base.goal_xy_tolerance = 1.00;
  base.goal_yaw_tolerance_deg = 180.0;
  base.goal_ignore_yaw = true;
  base.heuristic_weight = 1.00;
  base.uncertainty_weight = 0.00;  // Clean 8-layer geometric contract (w_u = 0)
  base.step_scale = 0.95;
  base.collision_substeps = 8;
  base.yaw_bins = 72;
  base.allow_reverse = true;
  base.check_belly_clearance = true;
  base.check_overhead_clearance = true;
  base.use_anisotropic_heuristic = true;
  base.distance_scaled_budget = true;
  base.reverse_penalty = 1.65;
  base.direction_switch_penalty = 1.25;
  base.steer_change_penalty = 0.15;
  base.max_expansions = 45000u;
  base.deterministic_budget_only = true;

  std::vector<PlannerProfileSpec> suite;
  suite.reserve(9);

  // 1. Proposed TerraKin
  suite.push_back(base);

  // 2. B1: Dolgov et al. (2010) Binary Vehicle-Width EDT (0.5 * W_v)
  {
    PlannerProfileSpec p = base;
    p.id = "B1_Binary_VehicleEDT";
    p.label = "B1: Binary 0.5*W_v EDT (Dolgov 2010)";
    p.mode = HybridAStarMode::StandardBinary;
    suite.push_back(p);
  }
  // 3. B2: Thoresen et al. (2021) Fixed-Halo Isotropic (1.0 m EDT)
  {
    PlannerProfileSpec p = base;
    p.id = "B2_Iso_FixedHalo";
    p.label = "B2: Fixed-Halo 1.0m Isotropic (Thoresen 2021)";
    p.mode = HybridAStarMode::IsotropicTraversability;
    suite.push_back(p);
  }
  // 4. B3: Fair Vehicle-Scaled Isotropic (0.5 * W_v EDT + Vehicle Scalar Limits + H_v Canopy)
  {
    PlannerProfileSpec p = base;
    p.id = "B3_Iso_VehicleScaled";
    p.label = "B3: Vehicle-Scaled 0.5*W_v Isotropic + Canopy";
    p.mode = HybridAStarMode::VehicleScaledIsotropic;
    suite.push_back(p);
  }
  // 5. B4: Xu et al. (2023) / SEB-Naver-Style Single-Ellipse SE(2) Plane (No 4-Wheel Belly / Canopy)
  {
    PlannerProfileSpec p = base;
    p.id = "B4_SE2_SinglePlane";
    p.label = "B4: Single-Ellipse SE(2) Plane (Xu 2023 / SEB-Naver Style)";
    p.mode = HybridAStarMode::SinglePlaneSE2;
    suite.push_back(p);
  }
  // 6. A1: Ablate 4-Wheel Support-Plane Interior Belly High-Centering Check
  {
    PlannerProfileSpec p = base;
    p.id = "A1_NoBelly";
    p.label = "A1: TerraKin w/o Belly Clearance";
    p.check_belly_clearance = false;
    suite.push_back(p);
  }
  // 7. A2: Ablate 3D Overhead Canopy Clearance Check (c_oh >= H_v)
  {
    PlannerProfileSpec p = base;
    p.id = "A2_NoCanopy";
    p.label = "A2: TerraKin w/o Canopy Clearance";
    p.check_overhead_clearance = false;
    suite.push_back(p);
  }
  // 8. A3: Ablate Proposition 1 Anisotropic Lower-Bound Heuristic (Euclidean h only)
  {
    PlannerProfileSpec p = base;
    p.id = "A3_EuclidHeuristic";
    p.label = "A3: TerraKin w/ Euclidean Heuristic";
    p.use_anisotropic_heuristic = false;
    suite.push_back(p);
  }
  // 9. A4: Ablate Symmetric Reverse Primitives (Forward-Only Search)
  {
    PlannerProfileSpec p = base;
    p.id = "A4_ForwardOnly";
    p.label = "A4: TerraKin Forward-Only";
    p.allow_reverse = false;
    suite.push_back(p);
  }
  return suite;
}

bool savePlannerProfilesYaml(const std::vector<PlannerProfileSpec>& profiles, const std::string& path) {
  YAML::Node root;
  YAML::Node arr;
  for (const auto& p : profiles) arr.push_back(plannerToYamlNode(p));
  root["planners"] = arr;
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << root << "\n";
  return ofs.good();
}

bool loadPlannerProfilesYaml(const std::string& path, std::vector<PlannerProfileSpec>& out_profiles) {
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root["planners"] || !root["planners"].IsSequence()) return false;
    out_profiles.clear();
    for (const auto& n : root["planners"]) out_profiles.push_back(plannerFromYamlNode(n));
    return !out_profiles.empty();
  } catch (const std::exception&) {
    return false;
  }
}

PointGraphAStarResult runPlainPointRobotAStar(
    const NoGoZoneMap& green_nogo,
    double start_x, double start_y,
    double goal_x, double goal_y,
    const RisingPlaneResult* ref_surface) {
  const int W = green_nogo.width;
  const int H = green_nogo.height;
  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  if (W <= 0 || H <= 0 || green_nogo.state.size() != n_cells) return PointGraphAStarResult{};

  std::vector<std::uint8_t> walkable(n_cells, 0u);
  for (std::size_t i = 0; i < n_cells; ++i) {
    walkable[i] = (static_cast<NoGoCellState>(green_nogo.state[i]) == NoGoCellState::Traversable) ? 1u : 0u;
  }
  auto sampleZ = [&](int ix, int iy, double wx, double wy) -> float {
    if (ref_surface != nullptr && ref_surface->valid_tiles > 0u) {
      double gz = 0.0;
      Eigen::Vector3d ng;
      if (ref_surface->evaluateGround(wx, wy, gz, ng) && std::isfinite(gz)) {
        return static_cast<float>(gz);
      }
    }
    const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix);
    return (cid < green_nogo.ground_z.size()) ? green_nogo.ground_z[cid] : 0.0f;
  };
  return runGeneric2DAStar(
      W, H, green_nogo.origin_x, green_nogo.origin_y, green_nogo.cell_size_m,
      walkable, sampleZ, start_x, start_y, goal_x, goal_y);
}

PointGraphAStarResult runPlainPointRobotAStarOnTerrain(
    const TerrainMap& terrain,
    double start_x, double start_y,
    double goal_x, double goal_y,
    double max_slope_deg) {
  const int W = terrain.width();
  const int H = terrain.height();
  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  if (W <= 0 || H <= 0) return PointGraphAStarResult{};
  const double max_slope_rad = max_slope_deg * kPi / 180.0;
  std::vector<std::uint8_t> walkable(n_cells, 0u);
  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const auto& c = terrain.at(ix, iy);
      if (c.valid && !c.has_vertical_obstacle && c.surface != SurfaceClass::Obstacle &&
          c.slope_rad <= max_slope_rad) {
        walkable[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix)] = 1u;
      }
    }
  }
  auto sampleZ = [&](int ix, int iy, double, double) -> float {
    return static_cast<float>(terrain.at(ix, iy).elevation);
  };
  return runGeneric2DAStar(
      W, H, terrain.originX(), terrain.originY(), terrain.resolution(),
      walkable, sampleZ, start_x, start_y, goal_x, goal_y);
}

std::vector<CampaignQuery> generateGreenGraphQueryBank(
    const NoGoZoneMap& green_nogo,
    const QueryBankOptions& opts,
    const RisingPlaneResult* ref_surface) {
  std::vector<CampaignQuery> out;
  const int W = green_nogo.width;
  const int H = green_nogo.height;
  const double res = green_nogo.cell_size_m;
  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  if (W < 8 || H < 8 || res <= 1e-6 || green_nogo.state.size() != n_cells || opts.queries_per_tier <= 0) {
    return out;
  }

  // Pure point-robot GREEN graph: strictly NoGoCellState::Traversable with ZERO vehicle-size constraint!
  std::vector<std::uint8_t> is_green(n_cells, 0u);
  for (std::size_t i = 0; i < n_cells; ++i) {
    is_green[i] = (static_cast<NoGoCellState>(green_nogo.state[i]) == NoGoCellState::Traversable) ? 1u : 0u;
  }

  // 1) Connected components on the pure 2D green graph (4-connected so every edge has zero corner cutting).
  std::vector<int> comp(n_cells, -1);
  struct CompInfo {
    int id = -1;
    std::size_t size = 0;
    double diag_m = 0.0;
  };
  std::vector<CompInfo> comps;
  int best_comp = -1;
  std::size_t best_size = 0;
  int next_comp = 0;
  std::queue<int> q;
  constexpr int kDx4[4] = {1, -1, 0, 0};
  constexpr int kDy4[4] = {0, 0, 1, -1};

  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      if (comp[static_cast<std::size_t>(idx)] >= 0 || !is_green[static_cast<std::size_t>(idx)]) continue;
      const int cid = next_comp++;
      std::size_t sz = 0;
      int min_x = ix, max_x = ix, min_y = iy, max_y = iy;
      comp[static_cast<std::size_t>(idx)] = cid;
      q.push(idx);
      while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        ++sz;
        const int cx = cur % W;
        const int cy = cur / W;
        min_x = std::min(min_x, cx);
        max_x = std::max(max_x, cx);
        min_y = std::min(min_y, cy);
        max_y = std::max(max_y, cy);
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + kDx4[k];
          const int ny = cy + kDy4[k];
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const int nidx = ny * W + nx;
          if (comp[static_cast<std::size_t>(nidx)] >= 0 || !is_green[static_cast<std::size_t>(nidx)]) continue;
          comp[static_cast<std::size_t>(nidx)] = cid;
          q.push(nidx);
        }
      }
      const double diag_m = std::hypot(static_cast<double>(max_x - min_x),
                                       static_cast<double>(max_y - min_y)) * res;
      comps.push_back(CompInfo{cid, sz, diag_m});
      if (sz > best_size) {
        best_size = sz;
        best_comp = cid;
      }
    }
  }
  if (best_comp < 0 || best_size < 25u) return out;

  // Keep primary green component + major secondary green road corridors (>= 60 m^2 and >= 20 m span).
  std::vector<std::uint8_t> keep_comp(static_cast<std::size_t>(next_comp), 0u);
  keep_comp[static_cast<std::size_t>(best_comp)] = 1u;
  const std::size_t min_sec_cells = std::max<std::size_t>(
      static_cast<std::size_t>(std::round(60.0 / (res * res))), best_size / 14u);
  for (const auto& ci : comps) {
    if (ci.size >= min_sec_cells && ci.diag_m >= 20.0) {
      keep_comp[static_cast<std::size_t>(ci.id)] = 1u;
    }
  }
  auto isKeptCell = [&](int idx) -> bool {
    const int c = comp[static_cast<std::size_t>(idx)];
    return c >= 0 && keep_comp[static_cast<std::size_t>(c)] != 0u;
  };

  // 2) Exact O(W*H) 2D Euclidean Distance Transform on the pure GREEN graph to measure
  //    medial-axis distance from non-green boundaries (strictly vehicle-agnostic topology!).
  //    Graph traversal & reachability remain 100% uninflated point-robot GREEN cells, while
  //    snapping each tile waypoint onto its local green medial axis prevents placing start/goal
  //    endpoints inside 1-cell tree-trunk/wall pockets.
  std::vector<float> clear_m(n_cells, 0.0f);
  {
    constexpr float kInf = 1e12f;
    std::vector<float> tmp(n_cells, kInf);
    for (int iy = 0; iy < H; ++iy) {
      for (int ix = 0; ix < W; ++ix) {
        const std::size_t idx = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                                static_cast<std::size_t>(ix);
        const bool on_border = (ix == 0 || ix == W - 1 || iy == 0 || iy == H - 1);
        if (on_border || !isKeptCell(static_cast<int>(idx))) {
          tmp[idx] = 0.0f;
        }
      }
    }
    auto edt1d = [](const std::vector<float>& f, int n, std::vector<float>& out_d,
                    std::vector<int>& v, std::vector<float>& z) {
      int k = 0;
      v[0] = 0;
      z[0] = -std::numeric_limits<float>::infinity();
      z[1] = std::numeric_limits<float>::infinity();
      for (int qi = 1; qi < n; ++qi) {
        float s = 0.0f;
        while (k > 0) {
          const int vk = v[static_cast<std::size_t>(k)];
          s = ((f[static_cast<std::size_t>(qi)] + static_cast<float>(qi * qi)) -
               (f[static_cast<std::size_t>(vk)] + static_cast<float>(vk * vk))) /
              static_cast<float>(2 * (qi - vk));
          if (s <= z[static_cast<std::size_t>(k)]) {
            --k;
          } else {
            break;
          }
        }
        const int vk0 = v[static_cast<std::size_t>(k)];
        s = ((f[static_cast<std::size_t>(qi)] + static_cast<float>(qi * qi)) -
             (f[static_cast<std::size_t>(vk0)] + static_cast<float>(vk0 * vk0))) /
            static_cast<float>(2 * (qi - vk0));
        ++k;
        v[static_cast<std::size_t>(k)] = qi;
        z[static_cast<std::size_t>(k)] = s;
        z[static_cast<std::size_t>(k + 1)] = std::numeric_limits<float>::infinity();
      }
      k = 0;
      for (int qi = 0; qi < n; ++qi) {
        while (z[static_cast<std::size_t>(k + 1)] < static_cast<float>(qi)) ++k;
        const float dq = static_cast<float>(qi - v[static_cast<std::size_t>(k)]);
        out_d[static_cast<std::size_t>(qi)] =
            dq * dq + f[static_cast<std::size_t>(v[static_cast<std::size_t>(k)])];
      }
    };
    const int max_dim = std::max(W, H);
    std::vector<float> line_in(static_cast<std::size_t>(max_dim));
    std::vector<float> line_out(static_cast<std::size_t>(max_dim));
    std::vector<int> v(static_cast<std::size_t>(max_dim));
    std::vector<float> z(static_cast<std::size_t>(max_dim + 1));

    for (int iy = 0; iy < H; ++iy) {
      const std::size_t row_off = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W);
      for (int ix = 0; ix < W; ++ix) line_in[static_cast<std::size_t>(ix)] = tmp[row_off + static_cast<std::size_t>(ix)];
      edt1d(line_in, W, line_out, v, z);
      for (int ix = 0; ix < W; ++ix) tmp[row_off + static_cast<std::size_t>(ix)] = line_out[static_cast<std::size_t>(ix)];
    }
    for (int ix = 0; ix < W; ++ix) {
      for (int iy = 0; iy < H; ++iy) {
        line_in[static_cast<std::size_t>(iy)] =
            tmp[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix)];
      }
      edt1d(line_in, H, line_out, v, z);
      for (int iy = 0; iy < H; ++iy) {
        const float d2 = line_out[static_cast<std::size_t>(iy)];
        clear_m[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix)] =
            (d2 < kInf * 0.5f) ? (std::sqrt(std::max(0.0f, d2)) * static_cast<float>(res)) : 0.0f;
      }
    }
  }

  double max_kept_diag = 0.0;
  for (const auto& ci : comps) {
    if (keep_comp[static_cast<std::size_t>(ci.id)] != 0u) {
      max_kept_diag = std::max(max_kept_diag, ci.diag_m);
    }
  }

  // Snap each stride x stride tile onto its local smooth, step-free, open green medial axis
  // (using ONLY intrinsic NoGoZoneMap geometry: clear_m, ground_sigma & ground_z; ZERO vehicle-size bias!).
  const bool has_sigma = (green_nogo.ground_sigma.size() == n_cells);
  const bool has_gz = (green_nogo.ground_z.size() == n_cells);
  std::vector<float> local_step_m(n_cells, 0.0f);
  if (has_gz) {
    const float step_scale = static_cast<float>(0.50 / std::max(0.10, res));
    for (int iy = 1; iy < H - 1; ++iy) {
      for (int ix = 1; ix < W - 1; ++ix) {
        const std::size_t idx = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                                static_cast<std::size_t>(ix);
        if (!isKeptCell(static_cast<int>(idx))) continue;
        const float z0 = green_nogo.ground_z[idx];
        float max_dz = 0.0f;
        for (int k = 0; k < 4; ++k) {
          const std::size_t nidx = static_cast<std::size_t>(iy + kDy4[k]) * static_cast<std::size_t>(W) +
                                   static_cast<std::size_t>(ix + kDx4[k]);
          if (!is_green[nidx]) continue;
          const float dz = std::abs(green_nogo.ground_z[nidx] - z0) * step_scale;
          if (dz > max_dz) max_dz = dz;
        }
        local_step_m[idx] = max_dz;
      }
    }
  }
  float sig_p35 = 0.0f;
  float sig_p50 = 0.0f;
  float sig_p65 = 0.0f;
  if (has_sigma) {
    std::vector<float> kept_sigs;
    kept_sigs.reserve(best_size / 2u + 64u);
    for (std::size_t idx = 0; idx < n_cells; ++idx) {
      if (isKeptCell(static_cast<int>(idx)) && std::isfinite(green_nogo.ground_sigma[idx])) {
        kept_sigs.push_back(green_nogo.ground_sigma[idx]);
      }
    }
    if (kept_sigs.size() >= 16u) {
      std::sort(kept_sigs.begin(), kept_sigs.end());
      sig_p35 = kept_sigs[kept_sigs.size() * 35u / 100u];
      sig_p50 = kept_sigs[kept_sigs.size() * 50u / 100u];
      sig_p65 = kept_sigs[kept_sigs.size() * 65u / 100u];
    }
  }

  const int stride = std::max(1, static_cast<int>(std::round(opts.candidate_stride_m / res)));
  const int margin = std::max(2, static_cast<int>(std::round(1.5 / res)));
  struct Cand {
    int ix = 0;
    int iy = 0;
    int comp_id = -1;
    double wx = 0.0;
    double wy = 0.0;
    float wz = 0.0f;
    float clear_dist_m = 0.0f;
    float sigma_m = 0.0f;
    float step_m = 0.0f;
  };
  auto sampleZ = [&](int ix, int iy, double wx, double wy) -> float {
    if (ref_surface != nullptr && ref_surface->valid_tiles > 0u) {
      double gz = 0.0;
      Eigen::Vector3d ng;
      if (ref_surface->evaluateGround(wx, wy, gz, ng) && std::isfinite(gz)) {
        return static_cast<float>(gz);
      }
    }
    const std::size_t cid = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix);
    return (cid < green_nogo.ground_z.size()) ? green_nogo.ground_z[cid] : 0.0f;
  };

  std::vector<Cand> all_tile_cands;
  for (int ty = margin; ty < H - margin; ty += stride) {
    const int y_end = std::min(H - margin, ty + stride);
    const double cy_tile = 0.5 * static_cast<double>(ty + y_end - 1);
    for (int tx = margin; tx < W - margin; tx += stride) {
      const int x_end = std::min(W - margin, tx + stride);
      const double cx_tile = 0.5 * static_cast<double>(tx + x_end - 1);

      int best_ix = -1;
      int best_iy = -1;
      float best_score = -1e18f;
      float best_clr = 0.0f;
      float best_sig = 0.0f;
      float best_stp = 0.0f;
      double best_center_d2 = std::numeric_limits<double>::infinity();

      for (int iy = ty; iy < y_end; ++iy) {
        for (int ix = tx; ix < x_end; ++ix) {
          const int idx = iy * W + ix;
          if (!isKeptCell(idx)) continue;
          int gnb = 0;
          for (int k = 0; k < 4; ++k) {
            if (is_green[static_cast<std::size_t>((iy + kDy4[k]) * W + (ix + kDx4[k]))]) ++gnb;
          }
          if (gnb < 2) continue;
          const float cm = clear_m[static_cast<std::size_t>(idx)];
          const float sg = has_sigma ? green_nogo.ground_sigma[static_cast<std::size_t>(idx)] : 0.0f;
          const float st = local_step_m[static_cast<std::size_t>(idx)];
          // Prefer open, flat, step-free green centerline over rough verges/embankment seams.
          const float score = cm - 16.0f * std::max(0.0f, sg - 0.035f) - 18.0f * std::max(0.0f, st - 0.055f);
          const double cd2 = (static_cast<double>(ix) - cx_tile) * (static_cast<double>(ix) - cx_tile) +
                             (static_cast<double>(iy) - cy_tile) * (static_cast<double>(iy) - cy_tile);
          if (score > best_score + 1e-4f || (std::abs(score - best_score) <= 1e-4f && cd2 < best_center_d2)) {
            best_score = score;
            best_clr = cm;
            best_sig = sg;
            best_stp = st;
            best_center_d2 = cd2;
            best_ix = ix;
            best_iy = iy;
          }
        }
      }
      if (best_ix >= 0) {
        const int idx = best_iy * W + best_ix;
        const double wx = green_nogo.origin_x + (static_cast<double>(best_ix) + 0.5) * res;
        const double wy = green_nogo.origin_y + (static_cast<double>(best_iy) + 0.5) * res;
        all_tile_cands.push_back(Cand{best_ix, best_iy, comp[static_cast<std::size_t>(idx)],
                                      wx, wy, sampleZ(best_ix, best_iy, wx, wy), best_clr, best_sig, best_stp});
      }
    }
  }
  if (all_tile_cands.size() < 2u) return out;

  auto subsetDiagM = [](const std::vector<Cand>& vec) -> double {
    if (vec.size() < 2u) return 0.0;
    double x0 = vec[0].wx, x1 = vec[0].wx, y0 = vec[0].wy, y1 = vec[0].wy;
    for (const auto& c : vec) {
      x0 = std::min(x0, c.wx); x1 = std::max(x1, c.wx);
      y0 = std::min(y0, c.wy); y1 = std::max(y1, c.wy);
    }
    return std::hypot(x1 - x0, y1 - y0);
  };

  // Tiered pure-topology road-interior filter: avoids 1-cell wall/tree pockets, rough vegetated yards,
  // and embankment step seams while keeping broad road-network coverage.
  struct FilterTier { float min_clr; float max_sig; float max_step; };
  const std::vector<FilterTier> clr_sig_tiers = {
      {2.00f, has_sigma ? std::max(0.055f, sig_p35) : 1e9f, 0.09f},
      {1.65f, has_sigma ? std::max(0.065f, sig_p50) : 1e9f, 0.10f},
      {1.40f, has_sigma ? std::max(0.080f, sig_p65) : 1e9f, 0.12f},
      {1.20f, has_sigma ? std::max(0.095f, sig_p65) : 1e9f, 0.15f},
      {0.80f, 1e9f, 1e9f},
      {0.00f, 1e9f, 1e9f},
  };
  std::vector<Cand> cands;
  for (const auto& ft : clr_sig_tiers) {
    std::vector<Cand> filt;
    for (const auto& c : all_tile_cands) {
      if (c.clear_dist_m >= ft.min_clr && c.sigma_m <= ft.max_sig && c.step_m <= ft.max_step) {
        filt.push_back(c);
      }
    }
    if (filt.size() >= 32u && subsetDiagM(filt) >= 0.35 * max_kept_diag) {
      cands = std::move(filt);
      break;
    }
  }
  if (cands.size() < 2u) {
    for (const auto& ft : clr_sig_tiers) {
      std::vector<Cand> filt;
      for (const auto& c : all_tile_cands) {
        if (c.clear_dist_m >= ft.min_clr && c.sigma_m <= ft.max_sig && c.step_m <= ft.max_step) {
          filt.push_back(c);
        }
      }
      if (filt.size() >= 24u || ft.min_clr == 0.0f) {
        cands = std::move(filt);
        break;
      }
    }
  }
  if (cands.size() < 2u) return out;

  std::mt19937_64 rng(opts.seed);
  if (cands.size() > 240u) {
    std::shuffle(cands.begin(), cands.end(), rng);
    cands.resize(240u);
  }

  // 3) Run exact 8-connected point-robot Dijkstra on the GREEN graph (no corner cutting).
  const std::size_t n_cands = cands.size();
  const std::size_t n_sources = std::min<std::size_t>(n_cands, 72u);
  std::vector<std::size_t> src_indices(n_cands);
  for (std::size_t i = 0; i < n_cands; ++i) src_indices[i] = i;
  std::shuffle(src_indices.begin(), src_indices.end(), rng);
  src_indices.resize(n_sources);

  constexpr int kDx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  constexpr int kDy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const double kStep8[8] = {res, res, res, res, res * std::sqrt(2.0), res * std::sqrt(2.0),
                            res * std::sqrt(2.0), res * std::sqrt(2.0)};

  struct PairCand {
    std::size_t a = 0;
    std::size_t b = 0;
    double geo_m = 0.0;
    double euc_m = 0.0;
  };
  std::vector<PairCand> pairs;
  pairs.reserve(n_sources * n_cands);

  std::vector<double> dist(n_cells);
  using PQItem = std::pair<double, int>;

  for (const std::size_t si : src_indices) {
    const int src_comp = cands[si].comp_id;
    std::fill(dist.begin(), dist.end(), std::numeric_limits<double>::infinity());
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

    const int sidx = cands[si].iy * W + cands[si].ix;
    dist[static_cast<std::size_t>(sidx)] = 0.0;
    pq.push({0.0, sidx});

    while (!pq.empty()) {
      const auto [d, cur] = pq.top();
      pq.pop();
      if (d > dist[static_cast<std::size_t>(cur)] + 1e-9) continue;
      const int cx = cur % W;
      const int cy = cur / W;
      for (int k = 0; k < 8; ++k) {
        const int nx = cx + kDx8[k];
        const int ny = cy + kDy8[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const int nidx = ny * W + nx;
        if (comp[static_cast<std::size_t>(nidx)] != src_comp) continue;
        if (k >= 4) {
          if (comp[static_cast<std::size_t>(cy * W + nx)] != src_comp ||
              comp[static_cast<std::size_t>(ny * W + cx)] != src_comp) {
            continue;
          }
        }
        const double nd = d + kStep8[k];
        if (nd + 1e-12 < dist[static_cast<std::size_t>(nidx)]) {
          dist[static_cast<std::size_t>(nidx)] = nd;
          pq.push({nd, nidx});
        }
      }
    }

    for (std::size_t tj = 0; tj < n_cands; ++tj) {
      if (tj == si || cands[tj].comp_id != src_comp) continue;
      const int tidx = cands[tj].iy * W + cands[tj].ix;
      const double gd = dist[static_cast<std::size_t>(tidx)];
      if (!std::isfinite(gd) || gd < 10.0) continue;
      const double ed = std::hypot(cands[tj].wx - cands[si].wx, cands[tj].wy - cands[si].wy);
      if (ed < 8.0) continue;
      pairs.push_back(PairCand{si, tj, gd, ed});
    }
  }
  if (pairs.empty()) return out;

  // 4) Auto-calibrate Medium / Far / VeryFar tiers from 98th percentile green-graph diameter,
  //    capped at 150 m effective scale so huge 400 m suburban maps retain realistic local/corridor/
  //    cross-map tiers comparable across all benchmarks (Medium ~20-48m, Far ~50-90m, VeryFar ~95-155m).
  std::vector<double> all_geo;
  all_geo.reserve(pairs.size());
  for (const auto& p : pairs) all_geo.push_back(p.geo_m);
  std::sort(all_geo.begin(), all_geo.end());
  const double d_max = all_geo[static_cast<std::size_t>(0.98 * static_cast<double>(all_geo.size() - 1u))];
  const double d_eff = std::min(d_max, 150.0);

  const double m_lo = (opts.medium_min_m > 0.0) ? opts.medium_min_m : std::max(14.0, 0.14 * d_eff);
  const double m_hi = (opts.medium_max_m > 0.0) ? opts.medium_max_m : std::max(m_lo + 10.0, 0.32 * d_eff);
  const double f_lo = (opts.far_min_m > 0.0) ? opts.far_min_m : std::max(m_hi + 3.0, 0.36 * d_eff);
  const double f_hi = (opts.far_max_m > 0.0) ? opts.far_max_m : std::max(f_lo + 12.0, 0.62 * d_eff);
  const double v_lo = (opts.very_far_min_m > 0.0) ? opts.very_far_min_m : std::max(f_hi + 3.0, 0.66 * d_eff);
  const double v_hi = (opts.very_far_max_m > 0.0) ? opts.very_far_max_m : std::max(v_lo + 15.0, 1.05 * d_eff);

  const std::array<std::tuple<DistanceTier, double, double>, 3> tiers = {{
      {DistanceTier::Medium, m_lo, m_hi},
      {DistanceTier::Far, f_lo, f_hi},
      {DistanceTier::VeryFar, v_lo, v_hi},
  }};

  int next_qid = 1;
  for (const auto& [tier, t_lo, t_hi] : tiers) {
    std::vector<PairCand> bucket;
    for (const auto& p : pairs) {
      if (p.geo_m >= t_lo && p.geo_m <= t_hi) bucket.push_back(p);
    }
    if (bucket.empty()) continue;
    std::shuffle(bucket.begin(), bucket.end(), rng);

    std::vector<PairCand> picked;
    for (const double min_sep : {12.0, 6.0, 2.5, 0.0}) {
      for (const auto& p : bucket) {
        if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
        bool dup = false;
        for (const auto& prev : picked) {
          const double ds = std::hypot(cands[p.a].wx - cands[prev.a].wx, cands[p.a].wy - cands[prev.a].wy);
          const double dg = std::hypot(cands[p.b].wx - cands[prev.b].wx, cands[p.b].wy - cands[prev.b].wy);
          const double ds_rev = std::hypot(cands[p.a].wx - cands[prev.b].wx, cands[p.a].wy - cands[prev.b].wy);
          const double dg_rev = std::hypot(cands[p.b].wx - cands[prev.a].wx, cands[p.b].wy - cands[prev.a].wy);
          if ((ds < min_sep && dg < min_sep) || (ds_rev < min_sep && dg_rev < min_sep) ||
              (p.a == prev.a && p.b == prev.b) || (p.a == prev.b && p.b == prev.a)) {
            dup = true;
            break;
          }
        }
        if (!dup) picked.push_back(p);
      }
      if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
    }

    // Verify every selected pair via explicit plain 2D point-robot A* and store its exact path & tangents.
    for (const auto& p : picked) {
      const auto ares = runPlainPointRobotAStar(
          green_nogo, cands[p.a].wx, cands[p.a].wy, cands[p.b].wx, cands[p.b].wy, ref_surface);
      if (!ares.reachable) continue;

      CampaignQuery cq;
      cq.query_id = next_qid++;
      cq.tier = tier;
      cq.start = {cands[p.a].wx, cands[p.a].wy, wrapAngle(ares.start_tangent_yaw), 0.0};
      cq.goal = {cands[p.b].wx, cands[p.b].wy, wrapAngle(ares.goal_tangent_yaw), 0.0};
      cq.start_z = cands[p.a].wz;
      cq.goal_z = cands[p.b].wz;
      cq.euclidean_dist_m = p.euc_m;
      cq.geodesic_dist_m = ares.path_length_m;
      cq.tortuosity = (p.euc_m > 1e-6) ? (ares.path_length_m / p.euc_m) : 1.0;
      cq.green_graph_verified = true;
      cq.astar_path_xyz = ares.path_xyz;
      out.push_back(std::move(cq));
    }
  }
  return out;
}

std::vector<CampaignQuery> generateEndpointValidConferenceQueryBank(
    const NoGoZoneMap& green_nogo,
    const TerrainMap& ref_terrain,
    const std::vector<VehicleModel>& vehicles,
    const QueryBankOptions& opts,
    const RisingPlaneResult* ref_surface) {
  std::vector<CampaignQuery> out;
  const int W = green_nogo.width;
  const int H = green_nogo.height;
  const double res = green_nogo.cell_size_m;
  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  if (W < 8 || H < 8 || res <= 1e-6 || green_nogo.state.size() != n_cells ||
      ref_terrain.width() <= 0 || ref_terrain.height() <= 0 ||
      vehicles.empty() || opts.queries_per_tier <= 0) {
    return out;
  }

  TraversabilityWeights clean_weights;
  clean_weights.uncertainty_weight = 0.0;
  const TraversabilityEvaluator eval(clean_weights);
  const TraversabilityMap b2_trav = eval.evaluateReferenceIsotropic(ref_terrain);

  std::vector<std::uint8_t> is_green(n_cells, 0u);
  for (std::size_t i = 0; i < n_cells; ++i) {
    is_green[i] =
        (static_cast<NoGoCellState>(green_nogo.state[i]) == NoGoCellState::Traversable) ? 1u : 0u;
  }

  std::vector<int> comp(n_cells, -1);
  struct CompInfo {
    int id = -1;
    std::size_t size = 0;
    double diag_m = 0.0;
  };
  std::vector<CompInfo> comps;
  int best_comp = -1;
  std::size_t best_size = 0;
  int next_comp = 0;
  std::queue<int> q;
  constexpr int kDx4[4] = {1, -1, 0, 0};
  constexpr int kDy4[4] = {0, 0, 1, -1};

  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      if (comp[static_cast<std::size_t>(idx)] >= 0 || !is_green[static_cast<std::size_t>(idx)]) {
        continue;
      }
      const int cid = next_comp++;
      std::size_t sz = 0;
      int min_x = ix, max_x = ix, min_y = iy, max_y = iy;
      comp[static_cast<std::size_t>(idx)] = cid;
      q.push(idx);
      while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        ++sz;
        const int cx = cur % W;
        const int cy = cur / W;
        min_x = std::min(min_x, cx);
        max_x = std::max(max_x, cx);
        min_y = std::min(min_y, cy);
        max_y = std::max(max_y, cy);
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + kDx4[k];
          const int ny = cy + kDy4[k];
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const int nidx = ny * W + nx;
          if (comp[static_cast<std::size_t>(nidx)] >= 0 || !is_green[static_cast<std::size_t>(nidx)]) {
            continue;
          }
          comp[static_cast<std::size_t>(nidx)] = cid;
          q.push(nidx);
        }
      }
      const double diag_m =
          std::hypot(static_cast<double>(max_x - min_x), static_cast<double>(max_y - min_y)) * res;
      comps.push_back(CompInfo{cid, sz, diag_m});
      if (sz > best_size) {
        best_size = sz;
        best_comp = cid;
      }
    }
  }
  if (best_comp < 0 || best_size < 25u) return out;

  std::vector<std::uint8_t> keep_comp(static_cast<std::size_t>(next_comp), 0u);
  keep_comp[static_cast<std::size_t>(best_comp)] = 1u;
  const std::size_t min_sec_cells = std::max<std::size_t>(
      static_cast<std::size_t>(std::round(60.0 / (res * res))), best_size / 14u);
  for (const auto& ci : comps) {
    if (ci.size >= min_sec_cells && ci.diag_m >= 20.0) {
      keep_comp[static_cast<std::size_t>(ci.id)] = 1u;
    }
  }
  auto isKeptCell = [&](int idx) -> bool {
    const int c = comp[static_cast<std::size_t>(idx)];
    return c >= 0 && keep_comp[static_cast<std::size_t>(c)] != 0u;
  };

  std::vector<float> clear_m(n_cells, 0.0f);
  {
    constexpr float kInf = 1e12f;
    std::vector<float> tmp(n_cells, kInf);
    for (int iy = 0; iy < H; ++iy) {
      for (int ix = 0; ix < W; ++ix) {
        const std::size_t idx =
            static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix);
        const bool on_border = (ix == 0 || ix == W - 1 || iy == 0 || iy == H - 1);
        if (on_border || !isKeptCell(static_cast<int>(idx))) {
          tmp[idx] = 0.0f;
        }
      }
    }
    auto edt1d = [](const std::vector<float>& f, int n, std::vector<float>& out_d,
                    std::vector<int>& v, std::vector<float>& z) {
      int k = 0;
      v[0] = 0;
      z[0] = -std::numeric_limits<float>::infinity();
      z[1] = std::numeric_limits<float>::infinity();
      for (int qi = 1; qi < n; ++qi) {
        float s = 0.0f;
        while (k > 0) {
          const int vk = v[static_cast<std::size_t>(k)];
          s = ((f[static_cast<std::size_t>(qi)] + static_cast<float>(qi * qi)) -
               (f[static_cast<std::size_t>(vk)] + static_cast<float>(vk * vk))) /
              static_cast<float>(2 * (qi - vk));
          if (s <= z[static_cast<std::size_t>(k)]) {
            --k;
          } else {
            break;
          }
        }
        const int vk0 = v[static_cast<std::size_t>(k)];
        s = ((f[static_cast<std::size_t>(qi)] + static_cast<float>(qi * qi)) -
             (f[static_cast<std::size_t>(vk0)] + static_cast<float>(vk0 * vk0))) /
            static_cast<float>(2 * (qi - vk0));
        ++k;
        v[static_cast<std::size_t>(k)] = qi;
        z[static_cast<std::size_t>(k)] = s;
        z[static_cast<std::size_t>(k + 1)] = std::numeric_limits<float>::infinity();
      }
      k = 0;
      for (int qi = 0; qi < n; ++qi) {
        while (z[static_cast<std::size_t>(k + 1)] < static_cast<float>(qi)) ++k;
        const float dq = static_cast<float>(qi - v[static_cast<std::size_t>(k)]);
        out_d[static_cast<std::size_t>(qi)] =
            dq * dq + f[static_cast<std::size_t>(v[static_cast<std::size_t>(k)])];
      }
    };
    const int max_dim = std::max(W, H);
    std::vector<float> line_in(static_cast<std::size_t>(max_dim));
    std::vector<float> line_out(static_cast<std::size_t>(max_dim));
    std::vector<int> v(static_cast<std::size_t>(max_dim));
    std::vector<float> z(static_cast<std::size_t>(max_dim + 1));

    for (int iy = 0; iy < H; ++iy) {
      const std::size_t row_off = static_cast<std::size_t>(iy) * static_cast<std::size_t>(W);
      for (int ix = 0; ix < W; ++ix) {
        line_in[static_cast<std::size_t>(ix)] = tmp[row_off + static_cast<std::size_t>(ix)];
      }
      edt1d(line_in, W, line_out, v, z);
      for (int ix = 0; ix < W; ++ix) {
        tmp[row_off + static_cast<std::size_t>(ix)] = line_out[static_cast<std::size_t>(ix)];
      }
    }
    for (int ix = 0; ix < W; ++ix) {
      for (int iy = 0; iy < H; ++iy) {
        line_in[static_cast<std::size_t>(iy)] =
            tmp[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                static_cast<std::size_t>(ix)];
      }
      edt1d(line_in, H, line_out, v, z);
      for (int iy = 0; iy < H; ++iy) {
        const float d2 = line_out[static_cast<std::size_t>(iy)];
        clear_m[static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) +
                static_cast<std::size_t>(ix)] =
            (d2 < kInf * 0.5f) ? (std::sqrt(std::max(0.0f, d2)) * static_cast<float>(res)) : 0.0f;
      }
    }
  }

  const bool has_sigma = (green_nogo.ground_sigma.size() == n_cells);
  auto sampleZ = [&](int ix, int iy, double wx, double wy) -> float {
    if (ref_surface != nullptr && ref_surface->valid_tiles > 0u) {
      double gz = 0.0;
      Eigen::Vector3d ng;
      if (ref_surface->evaluateGround(wx, wy, gz, ng) && std::isfinite(gz)) {
        return static_cast<float>(gz);
      }
    }
    int tix = 0, tiy = 0;
    if (ref_terrain.worldToGrid(wx, wy, tix, tiy) && ref_terrain.at(tix, tiy).valid) {
      return static_cast<float>(ref_terrain.at(tix, tiy).elevation);
    }
    const std::size_t cid =
        static_cast<std::size_t>(iy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(ix);
    return (cid < green_nogo.ground_z.size()) ? green_nogo.ground_z[cid] : 0.0f;
  };

  auto countFeasibleVehiclesAnyYaw = [&](double wx, double wy) -> int {
    int cnt = 0;
    for (const auto& veh : vehicles) {
      bool ok = false;
      for (int a = 0; a < 24; ++a) {
        const double yaw = -kPi + static_cast<double>(a) * (2.0 * kPi / 24.0);
        if (eval.evaluatePose(ref_terrain, veh, wx, wy, yaw).feasible) {
          ok = true;
          break;
        }
      }
      if (ok) ++cnt;
    }
    return cnt;
  };

  auto isB2Feasible = [&](double wx, double wy) -> bool {
    int tix = 0, tiy = 0;
    return b2_trav.worldToGrid(wx, wy, tix, tiy) && b2_trav.at(tix, tiy).feasible;
  };

  const double tile_m = std::max(4.0, opts.candidate_stride_m);
  const int stride = std::max(1, static_cast<int>(std::round(tile_m / res)));
  const int margin = std::max(3, static_cast<int>(std::round(2.5 / res)));

  struct Cand {
    int ix = 0;
    int iy = 0;
    int comp_id = -1;
    double wx = 0.0;
    double wy = 0.0;
    float wz = 0.0f;
    float clear_dist_m = 0.0f;
    int veh_cnt = 0;
    bool b2_ok = false;
  };
  std::vector<Cand> cands;

  for (int ty = margin; ty < H - margin; ty += stride) {
    const int y_end = std::min(H - margin, ty + stride);
    for (int tx = margin; tx < W - margin; tx += stride) {
      const int x_end = std::min(W - margin, tx + stride);

      struct RawCell {
        int ix;
        int iy;
        float pre_score;
        float cm;
      };
      std::array<RawCell, 4> top_raw{{{-1, -1, -1e18f, 0.0f},
                                      {-1, -1, -1e18f, 0.0f},
                                      {-1, -1, -1e18f, 0.0f},
                                      {-1, -1, -1e18f, 0.0f}}};
      for (int iy = ty; iy < y_end; ++iy) {
        for (int ix = tx; ix < x_end; ++ix) {
          const int idx = iy * W + ix;
          if (!isKeptCell(idx)) continue;
          const float cm = clear_m[static_cast<std::size_t>(idx)];
          if (cm < 0.50f) continue;
          const float sg = has_sigma ? green_nogo.ground_sigma[static_cast<std::size_t>(idx)] : 0.0f;
          const float ps = cm - 16.0f * std::max(0.0f, sg - 0.035f);
          for (std::size_t slot = 0; slot < top_raw.size(); ++slot) {
            if (ps > top_raw[slot].pre_score) {
              for (std::size_t sh = top_raw.size() - 1u; sh > slot; --sh) {
                top_raw[sh] = top_raw[sh - 1u];
              }
              top_raw[slot] = {ix, iy, ps, cm};
              break;
            }
          }
        }
      }

      int best_ix = -1;
      int best_iy = -1;
      int best_vc = -1;
      bool best_b2 = false;
      float best_cm = 0.0f;
      double best_score = -1e18;

      for (const auto& rc : top_raw) {
        if (rc.ix < 0) continue;
        const double wx = green_nogo.origin_x + (static_cast<double>(rc.ix) + 0.5) * res;
        const double wy = green_nogo.origin_y + (static_cast<double>(rc.iy) + 0.5) * res;
        const int vc = countFeasibleVehiclesAnyYaw(wx, wy);
        if (vc <= 0) continue;
        const bool b2 = isB2Feasible(wx, wy);
        const double sc = 200.0 * static_cast<double>(vc) + (b2 ? 25.0 : 0.0) +
                          static_cast<double>(rc.pre_score);
        if (sc > best_score) {
          best_score = sc;
          best_ix = rc.ix;
          best_iy = rc.iy;
          best_vc = vc;
          best_b2 = b2;
          best_cm = rc.cm;
        }
      }

      if (best_ix >= 0) {
        const int idx = best_iy * W + best_ix;
        const double wx = green_nogo.origin_x + (static_cast<double>(best_ix) + 0.5) * res;
        const double wy = green_nogo.origin_y + (static_cast<double>(best_iy) + 0.5) * res;
        cands.push_back(Cand{best_ix, best_iy, comp[static_cast<std::size_t>(idx)],
                             wx, wy, sampleZ(best_ix, best_iy, wx, wy),
                             best_cm, best_vc, best_b2});
      }
    }
  }
  if (cands.size() < 2u) {
    return generateGreenGraphQueryBank(green_nogo, opts, ref_surface);
  }

  std::mt19937_64 rng(opts.seed);
  std::shuffle(cands.begin(), cands.end(), rng);
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.veh_cnt != b.veh_cnt) return a.veh_cnt > b.veh_cnt;
    return a.b2_ok > b.b2_ok;
  });
  if (cands.size() > 240u) {
    cands.resize(240u);
  }

  const std::size_t n_cands = cands.size();
  const std::size_t n_sources = std::min<std::size_t>(n_cands, 96u);
  std::vector<std::size_t> src_indices(n_cands);
  for (std::size_t i = 0; i < n_cands; ++i) src_indices[i] = i;
  std::shuffle(src_indices.begin(), src_indices.end(), rng);
  std::stable_sort(src_indices.begin(), src_indices.end(), [&](std::size_t ia, std::size_t ib) {
    return cands[ia].veh_cnt > cands[ib].veh_cnt;
  });
  src_indices.resize(n_sources);

  constexpr int kDx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  constexpr int kDy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const double kStep8[8] = {res, res, res, res, res * std::sqrt(2.0), res * std::sqrt(2.0),
                            res * std::sqrt(2.0), res * std::sqrt(2.0)};

  struct PairCand {
    std::size_t a = 0;
    std::size_t b = 0;
    double geo_m = 0.0;
    double euc_m = 0.0;
    int min_vc = 0;
    int sum_vc = 0;
    int b2_cnt = 0;
  };
  std::vector<PairCand> pairs;
  pairs.reserve(n_sources * n_cands);

  std::vector<double> dist(n_cells);
  using PQItem = std::pair<double, int>;

  for (const std::size_t si : src_indices) {
    const int src_comp = cands[si].comp_id;
    std::fill(dist.begin(), dist.end(), std::numeric_limits<double>::infinity());
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

    const int sidx = cands[si].iy * W + cands[si].ix;
    dist[static_cast<std::size_t>(sidx)] = 0.0;
    pq.push({0.0, sidx});

    while (!pq.empty()) {
      const auto [d, cur] = pq.top();
      pq.pop();
      if (d > dist[static_cast<std::size_t>(cur)] + 1e-9) continue;
      const int cx = cur % W;
      const int cy = cur / W;
      for (int k = 0; k < 8; ++k) {
        const int nx = cx + kDx8[k];
        const int ny = cy + kDy8[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const int nidx = ny * W + nx;
        if (comp[static_cast<std::size_t>(nidx)] != src_comp) continue;
        if (k >= 4) {
          if (comp[static_cast<std::size_t>(cy * W + nx)] != src_comp ||
              comp[static_cast<std::size_t>(ny * W + cx)] != src_comp) {
            continue;
          }
        }
        const double nd = d + kStep8[k];
        if (nd + 1e-12 < dist[static_cast<std::size_t>(nidx)]) {
          dist[static_cast<std::size_t>(nidx)] = nd;
          pq.push({nd, nidx});
        }
      }
    }

    for (std::size_t tj = 0; tj < n_cands; ++tj) {
      if (tj == si || cands[tj].comp_id != src_comp) continue;
      const int tidx = cands[tj].iy * W + cands[tj].ix;
      const double gd = dist[static_cast<std::size_t>(tidx)];
      if (!std::isfinite(gd) || gd < 10.0) continue;
      const double ed = std::hypot(cands[tj].wx - cands[si].wx, cands[tj].wy - cands[si].wy);
      if (ed < 8.0) continue;
      pairs.push_back(PairCand{
          si,
          tj,
          gd,
          ed,
          std::min(cands[si].veh_cnt, cands[tj].veh_cnt),
          cands[si].veh_cnt + cands[tj].veh_cnt,
          (cands[si].b2_ok ? 1 : 0) + (cands[tj].b2_ok ? 1 : 0)});
    }
  }
  if (pairs.empty()) {
    return generateGreenGraphQueryBank(green_nogo, opts, ref_surface);
  }

  std::vector<double> all_geo;
  all_geo.reserve(pairs.size());
  for (const auto& p : pairs) all_geo.push_back(p.geo_m);
  std::sort(all_geo.begin(), all_geo.end());
  const double d_max =
      all_geo[static_cast<std::size_t>(0.98 * static_cast<double>(all_geo.size() - 1u))];
  const double d_eff = std::min(d_max, 150.0);

  const double m_lo = (opts.medium_min_m > 0.0) ? opts.medium_min_m : std::max(14.0, 0.14 * d_eff);
  const double m_hi = (opts.medium_max_m > 0.0) ? opts.medium_max_m : std::max(m_lo + 10.0, 0.32 * d_eff);
  const double f_lo = (opts.far_min_m > 0.0) ? opts.far_min_m : std::max(m_hi + 3.0, 0.36 * d_eff);
  const double f_hi = (opts.far_max_m > 0.0) ? opts.far_max_m : std::max(f_lo + 12.0, 0.62 * d_eff);
  const double v_lo = (opts.very_far_min_m > 0.0) ? opts.very_far_min_m : std::max(f_hi + 3.0, 0.66 * d_eff);
  const double v_hi = (opts.very_far_max_m > 0.0) ? opts.very_far_max_m : std::max(v_lo + 15.0, 1.05 * d_eff);

  auto refineBestHeading = [&](double wx, double wy, double pref_yaw, int& out_fc) -> double {
    double best_yaw = wrapAngle(pref_yaw);
    int best_fc = -1;
    double best_score = -1e18;
    for (int k = 0; k < 72; ++k) {
      const double y = wrapAngle(pref_yaw + static_cast<double>(k - 36) * (2.0 * kPi / 72.0));
      int fc = 0;
      for (const auto& v : vehicles) {
        if (eval.evaluatePose(ref_terrain, v, wx, wy, y).feasible) ++fc;
      }
      const double err = std::abs(wrapAngle(y - pref_yaw));
      const double sc = 100.0 * static_cast<double>(fc) - 4.0 * err;
      if (sc > best_score) {
        best_score = sc;
        best_fc = fc;
        best_yaw = y;
      }
    }
    out_fc = best_fc;
    return best_yaw;
  };

  const std::array<std::tuple<DistanceTier, double, double>, 3> tiers = {{
      {DistanceTier::Medium, m_lo, m_hi},
      {DistanceTier::Far, f_lo, f_hi},
      {DistanceTier::VeryFar, v_lo, v_hi},
  }};

  int next_qid = 1;
  for (const auto& [tier, t_lo, t_hi] : tiers) {
    std::vector<PairCand> bucket;
    for (const auto& p : pairs) {
      if (p.geo_m >= t_lo && p.geo_m <= t_hi) bucket.push_back(p);
    }
    if (bucket.empty()) continue;
    std::shuffle(bucket.begin(), bucket.end(), rng);
    std::stable_sort(bucket.begin(), bucket.end(), [](const PairCand& a, const PairCand& b) {
      if (a.min_vc != b.min_vc) return a.min_vc > b.min_vc;
      if (a.sum_vc != b.sum_vc) return a.sum_vc > b.sum_vc;
      return a.b2_cnt > b.b2_cnt;
    });

    std::vector<PairCand> picked;
    for (const double min_sep : {12.0, 6.0, 2.5, 0.0}) {
      for (const auto& p : bucket) {
        if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
        bool dup = false;
        for (const auto& prev : picked) {
          const double ds = std::hypot(cands[p.a].wx - cands[prev.a].wx,
                                       cands[p.a].wy - cands[prev.a].wy);
          const double dg = std::hypot(cands[p.b].wx - cands[prev.b].wx,
                                       cands[p.b].wy - cands[prev.b].wy);
          const double ds_rev = std::hypot(cands[p.a].wx - cands[prev.b].wx,
                                           cands[p.a].wy - cands[prev.b].wy);
          const double dg_rev = std::hypot(cands[p.b].wx - cands[prev.a].wx,
                                           cands[p.b].wy - cands[prev.a].wy);
          if ((ds < min_sep && dg < min_sep) || (ds_rev < min_sep && dg_rev < min_sep) ||
              (p.a == prev.a && p.b == prev.b) || (p.a == prev.b && p.b == prev.a)) {
            dup = true;
            break;
          }
        }
        if (!dup) picked.push_back(p);
      }
      if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
    }

    for (const auto& p : picked) {
      const auto ares = runPlainPointRobotAStar(
          green_nogo, cands[p.a].wx, cands[p.a].wy, cands[p.b].wx, cands[p.b].wy, ref_surface);
      if (!ares.reachable) continue;

      int sfc = 0;
      int gfc_oriented = 0;
      const double sy = refineBestHeading(cands[p.a].wx, cands[p.a].wy, ares.start_tangent_yaw, sfc);
      const double gy =
          refineBestHeading(cands[p.b].wx, cands[p.b].wy, ares.goal_tangent_yaw, gfc_oriented);

      CampaignQuery cq;
      cq.query_id = next_qid++;
      cq.tier = tier;
      cq.start = {cands[p.a].wx, cands[p.a].wy, sy, 0.0};
      cq.goal = {cands[p.b].wx, cands[p.b].wy, gy, 0.0};
      cq.start_z = cands[p.a].wz;
      cq.goal_z = cands[p.b].wz;
      cq.euclidean_dist_m = p.euc_m;
      cq.geodesic_dist_m = ares.path_length_m;
      cq.tortuosity = (p.euc_m > 1e-6) ? (ares.path_length_m / p.euc_m) : 1.0;
      cq.ref_feasible_vehicles = std::min(sfc, cands[p.b].veh_cnt);
      cq.green_graph_verified = true;
      cq.astar_path_xyz = ares.path_xyz;
      out.push_back(std::move(cq));
    }
  }
  return out;
}

std::vector<CampaignQuery> generateGeodesicQueryBank(
    const TerrainMap& ref_terrain,
    const std::vector<VehicleModel>& vehicles,
    const QueryBankOptions& opts,
    const RisingPlaneResult* ref_surface) {
  std::vector<CampaignQuery> out;
  const int W = ref_terrain.width();
  const int H = ref_terrain.height();
  const double res = ref_terrain.resolution();
  if (W < 8 || H < 8 || vehicles.empty() || opts.queries_per_tier <= 0) return out;

  const TraversabilityEvaluator eval;
  const VehicleModel& graph_veh = (vehicles.size() >= 4u) ? vehicles[3] : vehicles.front();
  const TraversabilityMap road_trav = eval.evaluate(ref_terrain, graph_veh);

  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  std::vector<int> comp(n_cells, -1);
  struct CompInfo { int id = -1; std::size_t size = 0; double diag_m = 0.0; };
  std::vector<CompInfo> comps;
  int best_comp = -1;
  std::size_t best_size = 0;
  int next_comp = 0;
  std::queue<int> q;
  constexpr int kDx4[4] = {1, -1, 0, 0};
  constexpr int kDy4[4] = {0, 0, 1, -1};

  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      if (comp[static_cast<std::size_t>(idx)] >= 0 || !road_trav.at(ix, iy).feasible) continue;
      const int cid = next_comp++;
      std::size_t sz = 0;
      int min_x = ix, max_x = ix, min_y = iy, max_y = iy;
      comp[static_cast<std::size_t>(idx)] = cid;
      q.push(idx);
      while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        ++sz;
        const int cx = cur % W;
        const int cy = cur / W;
        min_x = std::min(min_x, cx); max_x = std::max(max_x, cx);
        min_y = std::min(min_y, cy); max_y = std::max(max_y, cy);
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + kDx4[k];
          const int ny = cy + kDy4[k];
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const int nidx = ny * W + nx;
          if (comp[static_cast<std::size_t>(nidx)] >= 0 || !road_trav.at(nx, ny).feasible) continue;
          comp[static_cast<std::size_t>(nidx)] = cid;
          q.push(nidx);
        }
      }
      const double diag_m = std::hypot(static_cast<double>(max_x - min_x),
                                       static_cast<double>(max_y - min_y)) * res;
      comps.push_back(CompInfo{cid, sz, diag_m});
      if (sz > best_size) { best_size = sz; best_comp = cid; }
    }
  }
  if (best_comp < 0 || best_size < 25u) return out;

  std::vector<std::uint8_t> keep_comp(static_cast<std::size_t>(next_comp), 0u);
  keep_comp[static_cast<std::size_t>(best_comp)] = 1u;
  const std::size_t min_sec_cells = std::max<std::size_t>(250u, best_size / 12u);
  for (const auto& ci : comps) {
    if (ci.size >= min_sec_cells && ci.diag_m >= 20.0) keep_comp[static_cast<std::size_t>(ci.id)] = 1u;
  }
  auto isKeptCell = [&](int idx) -> bool {
    const int c = comp[static_cast<std::size_t>(idx)];
    return c >= 0 && keep_comp[static_cast<std::size_t>(c)] != 0u;
  };

  std::vector<int> clear_dist(n_cells, -1);
  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      const bool on_border = (ix == 0 || ix == W - 1 || iy == 0 || iy == H - 1);
      if (on_border || !isKeptCell(idx)) {
        clear_dist[static_cast<std::size_t>(idx)] = 0;
        q.push(idx);
      }
    }
  }
  while (!q.empty()) {
    const int cur = q.front();
    q.pop();
    const int cx = cur % W;
    const int cy = cur / W;
    const int d = clear_dist[static_cast<std::size_t>(cur)];
    for (int k = 0; k < 4; ++k) {
      const int nx = cx + kDx4[k];
      const int ny = cy + kDy4[k];
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const int nidx = ny * W + nx;
      if (clear_dist[static_cast<std::size_t>(nidx)] >= 0) continue;
      clear_dist[static_cast<std::size_t>(nidx)] = d + 1;
      q.push(nidx);
    }
  }

  const int stride = std::max(1, static_cast<int>(std::round(opts.candidate_stride_m / res)));
  const int margin = std::max(3, static_cast<int>(std::round(3.5 / res)));
  struct Cand {
    int ix = 0, iy = 0, comp_id = -1;
    double wx = 0.0, wy = 0.0;
    float wz = 0.0f;
    double base_yaw = 0.0;
    int clear_cells = 0, feas_count = 0;
  };
  std::vector<Cand> cands;
  auto sampleZ = [&](double wx, double wy, int ix, int iy) -> float {
    if (ref_surface != nullptr && ref_surface->valid_tiles > 0u) {
      double gz = 0.0;
      Eigen::Vector3d ng;
      if (ref_surface->evaluateGround(wx, wy, gz, ng) && std::isfinite(gz)) return static_cast<float>(gz);
    }
    return static_cast<float>(ref_terrain.at(ix, iy).elevation);
  };

  for (int iy = margin; iy < H - margin; iy += stride) {
    for (int ix = margin; ix < W - margin; ix += stride) {
      const int idx = iy * W + ix;
      if (!isKeptCell(idx) || clear_dist[static_cast<std::size_t>(idx)] < 2) continue;
      const auto& c = ref_terrain.at(ix, iy);
      if (!c.valid || c.has_vertical_obstacle) continue;
      const double wx = ref_terrain.originX() + (static_cast<double>(ix) + 0.5) * res;
      const double wy = ref_terrain.originY() + (static_cast<double>(iy) + 0.5) * res;

      int best_fc = 0;
      double best_yaw = 0.0;
      for (int a = 0; a < 12; ++a) {
        const double yaw = -kPi + static_cast<double>(a) * (2.0 * kPi / 12.0);
        int fc = 0;
        for (const auto& v : vehicles) {
          if (eval.evaluatePose(ref_terrain, v, wx, wy, yaw).feasible) ++fc;
        }
        if (fc > best_fc) {
          best_fc = fc;
          best_yaw = yaw;
          if (fc == static_cast<int>(vehicles.size())) break;
        }
      }
      if (best_fc >= std::max(1, static_cast<int>(vehicles.size()) - 2)) {
        cands.push_back(Cand{ix, iy, comp[static_cast<std::size_t>(idx)], wx, wy,
                             sampleZ(wx, wy, ix, iy), best_yaw,
                             clear_dist[static_cast<std::size_t>(idx)], best_fc});
      }
    }
  }
  if (cands.size() < 2u) return out;

  std::mt19937_64 rng(opts.seed);
  if (cands.size() > 180u) {
    std::shuffle(cands.begin(), cands.end(), rng);
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
      if (a.feas_count != b.feas_count) return a.feas_count > b.feas_count;
      return (a.clear_cells >= 4) > (b.clear_cells >= 4);
    });
    cands.resize(180u);
  }

  const std::size_t n_cands = cands.size();
  const std::size_t n_sources = std::min<std::size_t>(n_cands, 72u);
  std::vector<std::size_t> src_indices(n_cands);
  for (std::size_t i = 0; i < n_cands; ++i) src_indices[i] = i;
  std::shuffle(src_indices.begin(), src_indices.end(), rng);
  src_indices.resize(n_sources);

  constexpr int kDx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  constexpr int kDy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const double kStep8[8] = {res, res, res, res, res * std::sqrt(2.0), res * std::sqrt(2.0),
                            res * std::sqrt(2.0), res * std::sqrt(2.0)};

  struct PairCand {
    std::size_t a = 0, b = 0;
    double geo_m = 0.0, euc_m = 0.0, start_tangent = 0.0, goal_tangent = 0.0;
    int min_fc = 0;
  };
  std::vector<PairCand> pairs;
  pairs.reserve(n_sources * n_cands);

  std::vector<double> dist(n_cells);
  std::vector<int> parent(n_cells);
  using PQItem = std::pair<double, int>;

  for (const std::size_t si : src_indices) {
    const int src_comp = cands[si].comp_id;
    std::fill(dist.begin(), dist.end(), std::numeric_limits<double>::infinity());
    std::fill(parent.begin(), parent.end(), -1);
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

    const int sidx = cands[si].iy * W + cands[si].ix;
    dist[static_cast<std::size_t>(sidx)] = 0.0;
    pq.push({0.0, sidx});

    while (!pq.empty()) {
      const auto [d, cur] = pq.top();
      pq.pop();
      if (d > dist[static_cast<std::size_t>(cur)] + 1e-9) continue;
      const int cx = cur % W;
      const int cy = cur / W;
      for (int k = 0; k < 8; ++k) {
        const int nx = cx + kDx8[k];
        const int ny = cy + kDy8[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const int nidx = ny * W + nx;
        if (comp[static_cast<std::size_t>(nidx)] != src_comp) continue;
        const double nd = d + kStep8[k];
        if (nd < dist[static_cast<std::size_t>(nidx)]) {
          dist[static_cast<std::size_t>(nidx)] = nd;
          parent[static_cast<std::size_t>(nidx)] = cur;
          pq.push({nd, nidx});
        }
      }
    }

    for (std::size_t tj = 0; tj < n_cands; ++tj) {
      if (tj == si || cands[tj].comp_id != src_comp) continue;
      const int tidx = cands[tj].iy * W + cands[tj].ix;
      const double gd = dist[static_cast<std::size_t>(tidx)];
      if (!std::isfinite(gd) || gd < 8.0) continue;
      const double ed = std::hypot(cands[tj].wx - cands[si].wx, cands[tj].wy - cands[si].wy);
      if (ed < 6.0) continue;

      int g_prev = tidx;
      for (int step = 0; step < 6 && parent[static_cast<std::size_t>(g_prev)] >= 0; ++step) {
        g_prev = parent[static_cast<std::size_t>(g_prev)];
      }
      const double g_tan = std::atan2(
          static_cast<double>(cands[tj].iy - (g_prev / W)),
          static_cast<double>(cands[tj].ix - (g_prev % W)));

      int walk = tidx, s_next = tidx;
      while (walk >= 0 && parent[static_cast<std::size_t>(walk)] >= 0) {
        if (dist[static_cast<std::size_t>(walk)] <= 6.0 * res) s_next = walk;
        walk = parent[static_cast<std::size_t>(walk)];
      }
      const double s_tan = std::atan2(
          static_cast<double>((s_next / W) - cands[si].iy),
          static_cast<double>((s_next % W) - cands[si].ix));

      pairs.push_back(PairCand{si, tj, gd, ed, s_tan, g_tan,
                               std::min(cands[si].feas_count, cands[tj].feas_count)});
    }
  }
  if (pairs.empty()) return out;

  std::vector<double> all_geo;
  all_geo.reserve(pairs.size());
  for (const auto& p : pairs) all_geo.push_back(p.geo_m);
  std::sort(all_geo.begin(), all_geo.end());
  const double d_max = all_geo[static_cast<std::size_t>(0.98 * static_cast<double>(all_geo.size() - 1u))];

  const double m_lo = (opts.medium_min_m > 0.0) ? opts.medium_min_m : std::max(12.0, 0.16 * d_max);
  const double m_hi = (opts.medium_max_m > 0.0) ? opts.medium_max_m : std::max(m_lo + 8.0, 0.36 * d_max);
  const double f_lo = (opts.far_min_m > 0.0) ? opts.far_min_m : std::max(m_hi + 2.0, 0.40 * d_max);
  const double f_hi = (opts.far_max_m > 0.0) ? opts.far_max_m : std::max(f_lo + 10.0, 0.65 * d_max);
  const double v_lo = (opts.very_far_min_m > 0.0) ? opts.very_far_min_m : std::max(f_hi + 2.0, 0.68 * d_max);
  const double v_hi = (opts.very_far_max_m > 0.0) ? opts.very_far_max_m : std::max(v_lo + 10.0, 1.05 * d_max);

  auto refineYaw = [&](const Cand& c, double pref_yaw, int& out_fc) -> double {
    double best_y = pref_yaw;
    int best_fc = -1;
    double best_key = -1e18;
    for (int k = 0; k < 24; ++k) {
      const double y = wrapAngle(pref_yaw + static_cast<double>(k - 12) * (kPi / 12.0));
      int fc = 0;
      for (const auto& v : vehicles) {
        if (eval.evaluatePose(ref_terrain, v, c.wx, c.wy, y).feasible) ++fc;
      }
      const double err = std::abs(wrapAngle(y - pref_yaw));
      const double key = 100.0 * static_cast<double>(fc) - 4.0 * err;
      if (key > best_key) { best_key = key; best_fc = fc; best_y = y; }
    }
    out_fc = best_fc;
    return best_y;
  };

  const std::array<std::tuple<DistanceTier, double, double>, 3> tiers = {{
      {DistanceTier::Medium, m_lo, m_hi},
      {DistanceTier::Far, f_lo, f_hi},
      {DistanceTier::VeryFar, v_lo, v_hi},
  }};

  int next_qid = 1;
  for (const auto& [tier, t_lo, t_hi] : tiers) {
    std::vector<PairCand> bucket;
    for (const auto& p : pairs) {
      if (p.geo_m >= t_lo && p.geo_m <= t_hi) bucket.push_back(p);
    }
    if (bucket.empty()) continue;
    std::shuffle(bucket.begin(), bucket.end(), rng);
    std::stable_sort(bucket.begin(), bucket.end(), [](const PairCand& a, const PairCand& b) {
      return a.min_fc > b.min_fc;
    });

    std::vector<PairCand> picked;
    for (const double min_sep : {12.0, 6.0, 2.5, 0.0}) {
      for (const auto& p : bucket) {
        if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
        bool dup = false;
        for (const auto& prev : picked) {
          const double ds = std::hypot(cands[p.a].wx - cands[prev.a].wx, cands[p.a].wy - cands[prev.a].wy);
          const double dg = std::hypot(cands[p.b].wx - cands[prev.b].wx, cands[p.b].wy - cands[prev.b].wy);
          const double ds_rev = std::hypot(cands[p.a].wx - cands[prev.b].wx, cands[p.a].wy - cands[prev.b].wy);
          const double dg_rev = std::hypot(cands[p.b].wx - cands[prev.a].wx, cands[p.b].wy - cands[prev.a].wy);
          if ((ds < min_sep && dg < min_sep) || (ds_rev < min_sep && dg_rev < min_sep) ||
              (p.a == prev.a && p.b == prev.b) || (p.a == prev.b && p.b == prev.a)) {
            dup = true;
            break;
          }
        }
        if (!dup) picked.push_back(p);
      }
      if (static_cast<int>(picked.size()) >= opts.queries_per_tier) break;
    }

    for (const auto& p : picked) {
      int sfc = 0, gfc = 0;
      const double sy = refineYaw(cands[p.a], p.start_tangent, sfc);
      const double gy = refineYaw(cands[p.b], p.goal_tangent, gfc);

      CampaignQuery cq;
      cq.query_id = next_qid++;
      cq.tier = tier;
      cq.start = {cands[p.a].wx, cands[p.a].wy, sy, 0.0};
      cq.goal = {cands[p.b].wx, cands[p.b].wy, gy, 0.0};
      cq.start_z = cands[p.a].wz;
      cq.goal_z = cands[p.b].wz;
      cq.euclidean_dist_m = p.euc_m;
      cq.geodesic_dist_m = p.geo_m;
      cq.tortuosity = (p.euc_m > 1e-6) ? (p.geo_m / p.euc_m) : 1.0;
      cq.ref_feasible_vehicles = std::min(sfc, gfc);
      out.push_back(cq);
    }
  }
  return out;
}

bool saveQueryBankYaml(const std::vector<CampaignQuery>& queries, const std::string& path) {
  YAML::Node root;
  YAML::Node arr;
  for (const auto& q : queries) arr.push_back(queryToYamlNode(q));
  root["queries"] = arr;
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << std::setprecision(15) << root << "\n";
  return ofs.good();
}

bool loadQueryBankYaml(const std::string& path, std::vector<CampaignQuery>& out_queries) {
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root["queries"] || !root["queries"].IsSequence()) return false;
    out_queries.clear();
    for (const auto& n : root["queries"]) out_queries.push_back(queryFromYamlNode(n));
    return !out_queries.empty();
  } catch (const std::exception&) {
    return false;
  }
}

bool saveQueryBankCsv(const std::vector<CampaignQuery>& queries, const std::string& path) {
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << "query_id,tier,start_x,start_y,start_z,start_yaw_deg,goal_x,goal_y,goal_z,goal_yaw_deg,"
         "euclidean_dist_m,geodesic_dist_m,tortuosity,green_graph_verified\n";
  ofs << std::fixed << std::setprecision(4);
  for (const auto& q : queries) {
    ofs << q.query_id << "," << toString(q.tier) << ","
        << q.start.x << "," << q.start.y << "," << q.start_z << "," << (q.start.yaw * 180.0 / kPi) << ","
        << q.goal.x << "," << q.goal.y << "," << q.goal_z << "," << (q.goal.yaw * 180.0 / kPi) << ","
        << q.euclidean_dist_m << "," << q.geodesic_dist_m << "," << q.tortuosity << ","
        << (q.green_graph_verified ? 1 : 0) << "\n";
  }
  return ofs.good();
}

std::string computeTrajectoryFingerprint(
    const std::vector<StateSE2>& traj,
    std::size_t expanded_nodes,
    std::size_t intruding_pts,
    std::size_t colliding_voxels,
    double occupied_vol_m3) {
  std::uint64_t h = 14695981039346656037ull;
  auto mixU64 = [&](std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v & 0xFFull);
      h *= 1099511628211ull;
      v >>= 8;
    }
  };
  auto mixI64 = [&](double v, double scale) {
    const std::int64_t q = std::isfinite(v) ? static_cast<std::int64_t>(std::llround(v * scale)) : 0;
    mixU64(static_cast<std::uint64_t>(q));
  };
  mixU64(traj.size());
  mixU64(expanded_nodes);
  mixU64(intruding_pts);
  mixU64(colliding_voxels);
  mixI64(occupied_vol_m3, 1e6);
  for (const auto& st : traj) {
    mixI64(st.x, 1e6);
    mixI64(st.y, 1e6);
    mixI64(st.yaw, 1e6);
    mixI64(st.speed, 1e3);
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << h;
  return oss.str();
}

bool saveSingleRunReproYaml(const SingleRunReproSpec& s, const std::string& path) {
  YAML::Node root;
  root["run_id"] = s.run_id;
  root["map_name"] = s.map_name;
  root["map_path"] = s.map_path;
  root["map_file_bytes"] = s.map_file_bytes;
  root["git_commit"] = s.git_commit;
  root["seed"] = s.seed;
  root["audit_voxel_m"] = s.audit_voxel_m;
  root["safe_pen_cm"] = s.safe_pen_cm;
  root["vehicle_name"] = s.vehicle_name;
  root["recipe"] = recipeToYamlNode(s.recipe);
  root["planner"] = plannerToYamlNode(s.planner);
  root["query"] = queryToYamlNode(s.query);
  if (s.has_expected) {
    YAML::Node ex;
    ex["plan_success"] = s.expected_plan_success;
    ex["expanded_nodes"] = s.expected_expanded_nodes;
    ex["path_length_m"] = s.expected_path_length_m;
    ex["occupied_vol_m3"] = s.expected_occupied_vol_m3;
    ex["intersected_vol_m3"] = s.expected_intersected_vol_m3;
    ex["intruding_pts"] = s.expected_intruding_pts;
    ex["max_pen_cm"] = s.expected_max_pen_cm;
    ex["safe_success"] = s.expected_safe_success;
    ex["traj_hash"] = s.expected_traj_hash;
    root["expected_metrics"] = ex;
  }
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << std::setprecision(15) << root << "\n";
  return ofs.good();
}

bool loadSingleRunReproYaml(const std::string& path, SingleRunReproSpec& s) {
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root["map_path"] || !root["recipe"] || !root["planner"] || !root["query"]) return false;
    s = SingleRunReproSpec{};
    s.run_id = root["run_id"].as<std::string>("");
    s.map_name = root["map_name"].as<std::string>("");
    s.map_path = root["map_path"].as<std::string>("");
    s.map_file_bytes = root["map_file_bytes"].as<std::uint64_t>(0ull);
    s.git_commit = root["git_commit"].as<std::string>("");
    s.seed = root["seed"].as<std::uint64_t>(42ull);
    s.audit_voxel_m = root["audit_voxel_m"].as<double>(0.15);
    s.safe_pen_cm = root["safe_pen_cm"].as<double>(5.0);
    s.vehicle_name = root["vehicle_name"].as<std::string>("Jeep");
    s.recipe = recipeFromYamlNode(root["recipe"]);
    s.planner = plannerFromYamlNode(root["planner"]);
    s.query = queryFromYamlNode(root["query"]);
    if (root["expected_metrics"]) {
      const auto& ex = root["expected_metrics"];
      s.has_expected = true;
      s.expected_plan_success = ex["plan_success"].as<bool>(false);
      s.expected_expanded_nodes = ex["expanded_nodes"].as<std::size_t>(0u);
      s.expected_path_length_m = ex["path_length_m"].as<double>(0.0);
      s.expected_occupied_vol_m3 = ex["occupied_vol_m3"].as<double>(0.0);
      s.expected_intersected_vol_m3 = ex["intersected_vol_m3"].as<double>(0.0);
      s.expected_intruding_pts = ex["intruding_pts"].as<std::size_t>(0u);
      s.expected_max_pen_cm = ex["max_pen_cm"].as<double>(0.0);
      s.expected_safe_success = ex["safe_success"].as<bool>(false);
      s.expected_traj_hash = ex["traj_hash"].as<std::string>("");
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string campaignResultsCsvHeader() {
  return "run_id,map_name,recipe_id,recipe_family,planner_id,planner_mode,footprint_margin_m,"
         "query_id,tier,vehicle,euclidean_m,geodesic_m,green_graph_reachable,recipe_astar_m,"
         "plan_success,status_tag,perception_ms,plan_ms,expanded_nodes,"
         "path_length_m,detour_ratio,aol_rad_per_m,feas_pct,max_pitch_deg,max_roll_deg,min_belly_m,"
         "occupied_vol_m3,occupied_voxels,intersects,intruding_pts,intruding_pts_per_m,"
         "colliding_voxels,intersected_vol_m3,intersection_ratio_pct,"
         "max_pen_cm,mean_pen_cm,affected_pose_pct,"
         "intr_ground_cls,intr_canopy_cls,intr_obs_cls,intr_other_cls,"
         "collision_free_strict,safe_success,traj_hash,"
         "intr_low_veg_cls,intr_unlabeled_cls,phys_sg_valid,effective_max_expansions";
}

std::string formatCampaignTrialCsvRow(const CampaignTrialRow& r) {
  std::ostringstream oss;
  oss << std::fixed;
  oss << csvEscape(r.run_id) << "," << csvEscape(r.map_name) << ","
      << csvEscape(r.recipe_id) << "," << csvEscape(r.recipe_family) << ","
      << csvEscape(r.planner_id) << "," << csvEscape(r.planner_mode) << ","
      << std::setprecision(3) << r.footprint_margin_m << ","
      << r.query_id << "," << toString(r.tier) << "," << csvEscape(r.vehicle_name) << ","
      << std::setprecision(2) << r.euclidean_dist_m << "," << r.geodesic_dist_m << ","
      << (r.green_graph_reachable ? 1 : 0) << "," << r.recipe_astar_dist_m << ","
      << (r.plan_success ? 1 : 0) << "," << csvEscape(r.status_tag) << ","
      << std::setprecision(1) << r.perception_ms << "," << r.plan_time_ms << ","
      << r.expanded_nodes << ","
      << std::setprecision(2) << r.path_length_m << ","
      << std::setprecision(3) << r.detour_ratio << "," << r.aol_rad_per_m << ","
      << std::setprecision(1) << r.feas_pct << "," << r.max_pitch_deg << "," << r.max_roll_deg << ","
      << std::setprecision(3) << r.min_belly_m << ","
      << std::setprecision(3) << r.occupied_volume_m3 << "," << r.occupied_voxels << ","
      << (r.intersects ? 1 : 0) << "," << r.intruding_points << ","
      << std::setprecision(3) << r.intruding_pts_per_m << ","
      << r.colliding_voxels << "," << std::setprecision(4) << r.intersected_volume_m3 << ","
      << std::setprecision(3) << r.intersection_ratio_pct << ","
      << std::setprecision(2) << (r.max_penetration_m * 100.0) << ","
      << (r.mean_penetration_m * 100.0) << "," << r.affected_pose_ratio_pct << ","
      << r.intruding_ground_cls << "," << r.intruding_canopy_cls << ","
      << r.intruding_obstacle_cls << "," << r.intruding_other_cls << ","
      << (r.collision_free_strict ? 1 : 0) << "," << (r.safe_success ? 1 : 0) << ","
      << csvEscape(r.traj_hash) << ","
      << r.intruding_low_veg_cls << "," << r.intruding_unlabeled_cls << ","
      << (r.phys_sg_valid ? 1 : 0) << "," << r.effective_max_expansions;
  return oss.str();
}

bool loadCampaignResultsCsv(const std::string& path, std::vector<CampaignTrialRow>& out_rows) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  out_rows.clear();
  std::string header;
  if (!std::getline(ifs, header)) return false;
  const bool v2 = (header.rfind("run_id,", 0) == 0);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    const auto f = splitCsvLine(line);
    try {
      CampaignTrialRow r;
      if (v2) {
        if (f.size() < 44u) continue;
        r.run_id = f[0];
        r.map_name = f[1];
        r.recipe_id = f[2];
        r.recipe_family = f[3];
        r.planner_id = f[4];
        r.planner_mode = f[5];
        r.footprint_margin_m = std::stod(f[6]);
        r.query_id = std::stoi(f[7]);
        r.tier = distanceTierFromString(f[8]);
        r.vehicle_name = f[9];
        r.euclidean_dist_m = std::stod(f[10]);
        r.geodesic_dist_m = std::stod(f[11]);
        r.green_graph_reachable = (std::stoi(f[12]) != 0);
        r.recipe_astar_dist_m = std::stod(f[13]);
        r.plan_success = (std::stoi(f[14]) != 0);
        r.status_tag = f[15];
        r.perception_ms = std::stod(f[16]);
        r.plan_time_ms = std::stod(f[17]);
        r.expanded_nodes = static_cast<std::size_t>(std::stoull(f[18]));
        r.path_length_m = std::stod(f[19]);
        r.detour_ratio = std::stod(f[20]);
        r.aol_rad_per_m = std::stod(f[21]);
        r.feas_pct = std::stod(f[22]);
        r.max_pitch_deg = std::stod(f[23]);
        r.max_roll_deg = std::stod(f[24]);
        r.min_belly_m = std::stod(f[25]);
        r.occupied_volume_m3 = std::stod(f[26]);
        r.occupied_voxels = static_cast<std::size_t>(std::stoull(f[27]));
        r.intersects = (std::stoi(f[28]) != 0);
        r.intruding_points = static_cast<std::size_t>(std::stoull(f[29]));
        r.intruding_pts_per_m = std::stod(f[30]);
        r.colliding_voxels = static_cast<std::size_t>(std::stoull(f[31]));
        r.intersected_volume_m3 = std::stod(f[32]);
        r.intersection_ratio_pct = std::stod(f[33]);
        r.max_penetration_m = std::stod(f[34]) * 0.01;
        r.mean_penetration_m = std::stod(f[35]) * 0.01;
        r.affected_pose_ratio_pct = std::stod(f[36]);
        r.intruding_ground_cls = static_cast<std::size_t>(std::stoull(f[37]));
        r.intruding_canopy_cls = static_cast<std::size_t>(std::stoull(f[38]));
        r.intruding_obstacle_cls = static_cast<std::size_t>(std::stoull(f[39]));
        r.intruding_other_cls = static_cast<std::size_t>(std::stoull(f[40]));
        r.collision_free_strict = (std::stoi(f[41]) != 0);
        r.safe_success = (std::stoi(f[42]) != 0);
        r.traj_hash = f[43];
        if (f.size() >= 48u) {
          r.intruding_low_veg_cls = static_cast<std::size_t>(std::stoull(f[44]));
          r.intruding_unlabeled_cls = static_cast<std::size_t>(std::stoull(f[45]));
          r.phys_sg_valid = (std::stoi(f[46]) != 0);
          r.effective_max_expansions = static_cast<std::size_t>(std::stoull(f[47]));
        } else {
          r.intruding_unlabeled_cls = r.intruding_other_cls;
        }
      } else {
        if (f.size() < 36u) continue;
        r.recipe_id = f[0];
        r.recipe_family = f[1];
        r.query_id = std::stoi(f[2]);
        r.tier = distanceTierFromString(f[3]);
        r.vehicle_name = f[4];
        r.euclidean_dist_m = std::stod(f[5]);
        r.geodesic_dist_m = std::stod(f[6]);
        r.plan_success = (std::stoi(f[7]) != 0);
        r.status_tag = f[8];
        r.perception_ms = std::stod(f[9]);
        r.plan_time_ms = std::stod(f[10]);
        r.expanded_nodes = static_cast<std::size_t>(std::stoull(f[11]));
        r.path_length_m = std::stod(f[12]);
        r.detour_ratio = std::stod(f[13]);
        r.aol_rad_per_m = std::stod(f[14]);
        r.feas_pct = std::stod(f[15]);
        r.max_pitch_deg = std::stod(f[16]);
        r.max_roll_deg = std::stod(f[17]);
        r.min_belly_m = std::stod(f[18]);
        r.occupied_volume_m3 = std::stod(f[19]);
        r.occupied_voxels = static_cast<std::size_t>(std::stoull(f[20]));
        r.intersects = (std::stoi(f[21]) != 0);
        r.intruding_points = static_cast<std::size_t>(std::stoull(f[22]));
        r.intruding_pts_per_m = std::stod(f[23]);
        r.colliding_voxels = static_cast<std::size_t>(std::stoull(f[24]));
        r.intersected_volume_m3 = std::stod(f[25]);
        r.intersection_ratio_pct = std::stod(f[26]);
        r.max_penetration_m = std::stod(f[27]) * 0.01;
        r.mean_penetration_m = std::stod(f[28]) * 0.01;
        r.affected_pose_ratio_pct = std::stod(f[29]);
        r.intruding_ground_cls = static_cast<std::size_t>(std::stoull(f[30]));
        r.intruding_canopy_cls = static_cast<std::size_t>(std::stoull(f[31]));
        r.intruding_obstacle_cls = static_cast<std::size_t>(std::stoull(f[32]));
        r.intruding_other_cls = static_cast<std::size_t>(std::stoull(f[33]));
        r.collision_free_strict = (std::stoi(f[34]) != 0);
        r.safe_success = (std::stoi(f[35]) != 0);
      }
      out_rows.push_back(std::move(r));
    } catch (const std::exception&) {
      continue;
    }
  }
  return true;
}

std::vector<RecipeAggregateSummary> computeRecipeSummaries(
    const std::vector<CampaignTrialRow>& rows,
    int group_mode) {
  struct Acc {
    RecipeAggregateSummary s;
    double sum_occ = 0.0;
    double sum_int = 0.0;
    double sum_iratio = 0.0;
    double sum_pts = 0.0;
    double sum_ptsm = 0.0;
    double sum_maxpen = 0.0;
    double sum_detour = 0.0;
    double sum_aol = 0.0;
    double sum_feas = 0.0;
    double sum_exp = 0.0;
    double sum_plan_ms = 0.0;
    std::size_t succeeded_on_green = 0;
    std::size_t succeeded_on_sg = 0;
  };

  using Key = std::tuple<std::string, std::string, std::string>;
  std::vector<Key> order;
  std::map<Key, Acc> buckets;

  for (const auto& r : rows) {
    Key key;
    if (group_mode == 0) {
      key = {r.recipe_id, r.planner_id, ""};
    } else if (group_mode == 1) {
      key = {r.recipe_id, r.planner_id, r.vehicle_name};
    } else if (group_mode == 2) {
      key = {r.recipe_id, r.planner_id, toString(r.tier)};
    } else if (group_mode == 3) {
      key = {"ALL", r.planner_id, ""};
    } else {
      key = {"ALL", "ALL", r.vehicle_name};
    }
    auto it = buckets.find(key);
    if (it == buckets.end()) {
      order.push_back(key);
      Acc a;
      a.s.recipe_id = std::get<0>(key);
      a.s.recipe_family = (group_mode <= 2) ? r.recipe_family : "aggregate";
      a.s.planner_id = std::get<1>(key);
      a.s.planner_mode = r.planner_mode;
      a.s.footprint_margin_m = r.footprint_margin_m;
      a.s.group_key = std::get<2>(key);
      a.s.perception_ms = r.perception_ms;
      it = buckets.emplace(key, std::move(a)).first;
    }
    auto& acc = it->second;
    ++acc.s.total_trials;
    if (r.phys_sg_valid) ++acc.s.phys_sg_valid_trials;
    if (r.green_graph_reachable) ++acc.s.green_reachable_trials;
    acc.sum_plan_ms += r.plan_time_ms;
    acc.sum_exp += static_cast<double>(r.expanded_nodes);
    if (r.plan_success) {
      ++acc.s.succeeded_trials;
      if (r.phys_sg_valid) ++acc.succeeded_on_sg;
      if (r.green_graph_reachable) ++acc.succeeded_on_green;
      if (r.status_tag == "OK") ++acc.s.strict_ok_trials;
      if (r.collision_free_strict) ++acc.s.collision_free_trials;
      if (r.safe_success) ++acc.s.safe_success_trials;

      acc.sum_occ += r.occupied_volume_m3;
      acc.sum_int += r.intersected_volume_m3;
      acc.sum_iratio += r.intersection_ratio_pct;
      acc.sum_pts += static_cast<double>(r.intruding_points);
      acc.sum_ptsm += r.intruding_pts_per_m;
      const double pen_cm = r.max_penetration_m * 100.0;
      acc.sum_maxpen += pen_cm;
      if (pen_cm > acc.s.worst_penetration_cm) acc.s.worst_penetration_cm = pen_cm;
      acc.s.total_intruding_pts += r.intruding_points;
      acc.s.total_obstacle_cls_pts += r.intruding_obstacle_cls;
      acc.s.total_canopy_cls_pts += r.intruding_canopy_cls;
      acc.s.total_low_veg_cls_pts += r.intruding_low_veg_cls;
      acc.s.total_ground_cls_pts += r.intruding_ground_cls;
      acc.s.total_unlabeled_cls_pts += r.intruding_unlabeled_cls;
      acc.sum_detour += r.detour_ratio;
      acc.sum_aol += r.aol_rad_per_m;
      acc.sum_feas += r.feas_pct;
    }
  }

  std::vector<RecipeAggregateSummary> out;
  out.reserve(order.size());
  for (const auto& key : order) {
    auto& acc = buckets.at(key);
    auto& s = acc.s;
    if (s.total_trials > 0u) {
      s.success_rate_pct = 100.0 * static_cast<double>(s.succeeded_trials) / static_cast<double>(s.total_trials);
      s.safe_success_rate_pct =
          100.0 * static_cast<double>(s.safe_success_trials) / static_cast<double>(s.total_trials);
      s.mean_plan_ms = acc.sum_plan_ms / static_cast<double>(s.total_trials);
      s.mean_expanded_nodes = acc.sum_exp / static_cast<double>(s.total_trials);
    }
    if (s.phys_sg_valid_trials > 0u) {
      s.sr_given_sg_pct =
          100.0 * static_cast<double>(acc.succeeded_on_sg) / static_cast<double>(s.phys_sg_valid_trials);
    }
    if (s.green_reachable_trials > 0u) {
      s.cond_success_rate_pct =
          100.0 * static_cast<double>(acc.succeeded_on_green) / static_cast<double>(s.green_reachable_trials);
    }
    if (s.succeeded_trials > 0u) {
      const double inv_ok = 1.0 / static_cast<double>(s.succeeded_trials);
      s.collision_free_rate_pct = 100.0 * static_cast<double>(s.collision_free_trials) * inv_ok;
      s.mean_occupied_vol_m3 = acc.sum_occ * inv_ok;
      s.mean_intersected_vol_m3 = acc.sum_int * inv_ok;
      s.mean_intersection_ratio_pct = acc.sum_iratio * inv_ok;
      s.mean_intruding_pts = acc.sum_pts * inv_ok;
      s.mean_intruding_pts_per_m = acc.sum_ptsm * inv_ok;
      s.mean_max_penetration_cm = acc.sum_maxpen * inv_ok;
      s.mean_detour_ratio = acc.sum_detour * inv_ok;
      s.mean_aol_rad_per_m = acc.sum_aol * inv_ok;
      s.mean_feas_pct = acc.sum_feas * inv_ok;
    }
    out.push_back(std::move(s));
  }

  if (group_mode == 0 || group_mode == 3) {
    for (std::size_t i = 0; i < out.size(); ++i) {
      bool dominated = false;
      const double ti = out[i].perception_ms + out[i].mean_plan_ms;
      for (std::size_t j = 0; j < out.size(); ++j) {
        if (i == j) continue;
        const double tj = out[j].perception_ms + out[j].mean_plan_ms;
        const bool ge_ssr = out[j].safe_success_rate_pct >= out[i].safe_success_rate_pct - 1e-6;
        const bool le_vol = out[j].mean_intersected_vol_m3 <= out[i].mean_intersected_vol_m3 + 1e-6;
        const bool le_t = tj <= ti + 1e-3;
        const bool strictly = (out[j].safe_success_rate_pct > out[i].safe_success_rate_pct + 1e-6) ||
                              (out[j].mean_intersected_vol_m3 < out[i].mean_intersected_vol_m3 - 1e-6) ||
                              (tj < ti - 1e-3);
        if (ge_ssr && le_vol && le_t && strictly) {
          dominated = true;
          break;
        }
      }
      out[i].pareto_optimal = !dominated;
    }
  }
  return out;
}

bool saveSummaryCsv(
    const std::vector<RecipeAggregateSummary>& summaries,
    const std::string& path,
    const std::string& group_col_name) {
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << "recipe_id,recipe_family,planner_id,planner_mode,footprint_margin_m";
  if (!group_col_name.empty()) ofs << "," << group_col_name;
  ofs << ",total_trials,phys_sg_valid,green_reachable,succeeded,safe_success,sr_pct,sr_sg_pct,cond_sr_pct,cfr_pct,ssr_pct,"
         "mean_occ_vol_m3,mean_int_vol_m3,mean_int_ratio_pct,mean_intr_pts,mean_intr_pts_per_m,"
         "mean_max_pen_cm,worst_pen_cm,total_intr_pts,total_obs_cls_pts,total_canopy_cls_pts,"
         "total_low_veg_cls_pts,total_ground_cls_pts,total_unlabeled_cls_pts,"
         "mean_detour,mean_aol,mean_feas_pct,mean_expanded,perception_ms,mean_plan_ms,pareto_optimal\n";
  ofs << std::fixed;
  for (const auto& s : summaries) {
    ofs << csvEscape(s.recipe_id) << "," << csvEscape(s.recipe_family) << ","
        << csvEscape(s.planner_id) << "," << csvEscape(s.planner_mode) << ","
        << std::setprecision(3) << s.footprint_margin_m;
    if (!group_col_name.empty()) ofs << "," << csvEscape(s.group_key);
    ofs << "," << s.total_trials << "," << s.phys_sg_valid_trials << "," << s.green_reachable_trials << ","
        << s.succeeded_trials << "," << s.safe_success_trials << ","
        << std::setprecision(2) << s.success_rate_pct << "," << s.sr_given_sg_pct << ","
        << s.cond_success_rate_pct << ","
        << s.collision_free_rate_pct << "," << s.safe_success_rate_pct << ","
        << std::setprecision(2) << s.mean_occupied_vol_m3 << ","
        << std::setprecision(4) << s.mean_intersected_vol_m3 << ","
        << std::setprecision(3) << s.mean_intersection_ratio_pct << ","
        << std::setprecision(2) << s.mean_intruding_pts << ","
        << std::setprecision(3) << s.mean_intruding_pts_per_m << ","
        << std::setprecision(2) << s.mean_max_penetration_cm << ","
        << s.worst_penetration_cm << ","
        << s.total_intruding_pts << "," << s.total_obstacle_cls_pts << ","
        << s.total_canopy_cls_pts << "," << s.total_low_veg_cls_pts << ","
        << s.total_ground_cls_pts << "," << s.total_unlabeled_cls_pts << ","
        << std::setprecision(3) << s.mean_detour_ratio << ","
        << s.mean_aol_rad_per_m << ","
        << std::setprecision(1) << s.mean_feas_pct << ","
        << s.mean_expanded_nodes << ","
        << s.perception_ms << "," << s.mean_plan_ms << ","
        << (s.pareto_optimal ? 1 : 0) << "\n";
  }
  return ofs.good();
}

}  // namespace tkp
