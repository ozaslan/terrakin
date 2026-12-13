#include "tkp/octree/octree_store.hpp"
#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/proc/rising_plane_ground.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_library.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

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

struct AutoQuery {
  bool found = false;
  tkp::StateSE2 start{};
  tkp::StateSE2 goal{};
  int start_feas_count = 0;
  int goal_feas_count = 0;
};

// Finds a realistic road-aligned Start->Goal pair on the largest traversable road component
// so heterogeneous vehicles are compared on the corridor between Start and Goal rather than
// trivial spawn collisions.
AutoQuery findAutoStartGoal(
    const tkp::TerrainMap& tmap,
    const tkp::TraversabilityEvaluator& eval,
    const std::vector<tkp::VehicleModel>& vehicles,
    double min_dist_m,
    double max_dist_m) {
  AutoQuery best;
  const int W = tmap.width();
  const int H = tmap.height();
  const double res = tmap.resolution();
  if (W < 16 || H < 16 || vehicles.size() < 5u) return best;

  // Use Jeep (index 3) 2D traversability to identify the full drivable road / off-road track network,
  // so forest/gravel tracks remain connected even where Passenger Car / Truck face roughness or canopy limits.
  const tkp::TraversabilityMap road_trav = eval.evaluate(tmap, vehicles[3]);

  // Connected component labeling on primary road-network feasible cells.
  std::vector<int> comp(static_cast<std::size_t>(W) * static_cast<std::size_t>(H), -1);
  int best_comp = -1;
  std::size_t best_size = 0;
  int next_comp = 0;
  std::queue<int> q;
  constexpr int kDx[4] = {1, -1, 0, 0};
  constexpr int kDy[4] = {0, 0, 1, -1};

  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      if (comp[idx] >= 0 || !road_trav.at(ix, iy).feasible) continue;
      const int cid = next_comp++;
      std::size_t sz = 0;
      comp[idx] = cid;
      q.push(idx);
      while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        ++sz;
        const int cx = cur % W;
        const int cy = cur / W;
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + kDx[k];
          const int ny = cy + kDy[k];
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const int nidx = ny * W + nx;
          if (comp[nidx] >= 0 || !road_trav.at(nx, ny).feasible) continue;
          comp[nidx] = cid;
          q.push(nidx);
        }
      }
      if (sz > best_size) {
        best_size = sz;
        best_comp = cid;
      }
    }
  }
  if (best_comp < 0 || best_size < 40u) return best;

  // Compute distance-to-obstacle clearance inside the primary component so we prefer road centers.
  std::vector<int> clear_dist(static_cast<std::size_t>(W) * static_cast<std::size_t>(H), -1);
  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      const int idx = iy * W + ix;
      if (comp[idx] != best_comp) {
        clear_dist[idx] = 0;
        q.push(idx);
      }
    }
  }
  while (!q.empty()) {
    const int cur = q.front();
    q.pop();
    const int cx = cur % W;
    const int cy = cur / W;
    const int d = clear_dist[cur];
    for (int k = 0; k < 4; ++k) {
      const int nx = cx + kDx[k];
      const int ny = cy + kDy[k];
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const int nidx = ny * W + nx;
      if (clear_dist[nidx] >= 0) continue;
      clear_dist[nidx] = d + 1;
      q.push(nidx);
    }
  }

  // Gather well-spaced road-center candidates (every 3 m).
  const int stride = std::max(1, static_cast<int>(std::round(3.0 / res)));
  const int margin = std::max(4, static_cast<int>(std::round(5.0 / res)));
  struct Cand {
    int ix = 0;
    int iy = 0;
    double wx = 0.0;
    double wy = 0.0;
    double yaw = 0.0;
    int clear_cells = 0;
    int feas_count = 0;
  };
  std::vector<Cand> cands;
  for (int iy = margin; iy < H - margin; iy += stride) {
    for (int ix = margin; ix < W - margin; ix += stride) {
      const int idx = iy * W + ix;
      if (comp[idx] != best_comp || clear_dist[idx] < 2) continue;
      const auto& c = tmap.at(ix, iy);
      if (!c.valid || c.has_vertical_obstacle) continue;
      const double wx = tmap.originX() + (static_cast<double>(ix) + 0.5) * res;
      const double wy = tmap.originY() + (static_cast<double>(iy) + 0.5) * res;

      // Pick the orientation (among 12 angles) maximizing feasible vehicle count (esp. Truck!).
      double best_yaw = 0.0;
      int best_fc = -1;
      for (int a = 0; a < 12; ++a) {
        const double yaw = -kPi + static_cast<double>(a) * (2.0 * kPi / 12.0);
        int fc = 0;
        for (const auto& v : vehicles) {
          if (eval.evaluatePose(tmap, v, wx, wy, yaw).feasible) ++fc;
        }
        if (fc > best_fc) {
          best_fc = fc;
          best_yaw = yaw;
          if (fc == static_cast<int>(vehicles.size())) break;
        }
      }
      if (best_fc >= 1) {
        cands.push_back(Cand{ix, iy, wx, wy, best_yaw, clear_dist[idx], best_fc});
      }
    }
  }
  if (cands.size() < 2u) return best;

  // Sort candidates by (feas_count desc, clear_cells desc) and pick top 120 to test pairs.
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.feas_count != b.feas_count) return a.feas_count > b.feas_count;
    return a.clear_cells > b.clear_cells;
  });
  if (cands.size() > 120u) cands.resize(120u);

  const double target_dist = 0.5 * (min_dist_m + max_dist_m);
  double best_score = -1e18;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    for (std::size_t j = i + 1u; j < cands.size(); ++j) {
      const double dx = cands[j].wx - cands[i].wx;
      const double dy = cands[j].wy - cands[i].wy;
      const double d = std::hypot(dx, dy);
      if (d < min_dist_m || d > max_dist_m) continue;

      const double line_yaw = std::atan2(dy, dx);
      // Prefer Start/Goal yaw that maximizes feasible vehicle count AND aligns with local road corridor
      // (free forward/backward clearance so vehicles are not spawned perpendicular to narrow tracks).
      auto refineYaw = [&](const Cand& c, double pref_yaw, int& out_fc) {
        double chosen = c.yaw;
        int chosen_fc = -1;
        double best_key = -1e18;
        for (int k = 0; k < 24; ++k) {
          const double y = pref_yaw + static_cast<double>(k - 12) * (kPi / 12.0);
          int fc = 0;
          for (const auto& v : vehicles) {
            if (eval.evaluatePose(tmap, v, c.wx, c.wy, y).feasible) ++fc;
          }
          // Measure unobstructed forward/backward road run along heading y (up to +-4 m).
          int ray_ok = 0;
          const double cy = std::cos(y);
          const double sy = std::sin(y);
          for (double d_step : {-4.0, -2.5, -1.5, 1.5, 2.5, 4.0}) {
            if (eval.evaluatePose(tmap, vehicles[3], c.wx + d_step * cy, c.wy + d_step * sy, y).feasible) {
              ++ray_ok;
            }
          }
          const double err = std::abs(std::atan2(std::sin(y - pref_yaw), std::cos(y - pref_yaw)));
          const double key = 100.0 * static_cast<double>(fc) + 12.0 * static_cast<double>(ray_ok) - err;
          if (key > best_key) {
            best_key = key;
            chosen_fc = fc;
            chosen = y;
          }
        }
        out_fc = chosen_fc;
        return chosen;
      };

      int s_fc = 0;
      int g_fc = 0;
      const double sy = refineYaw(cands[i], line_yaw, s_fc);
      const double gy = refineYaw(cands[j], line_yaw, g_fc);

      const double score = 500.0 * static_cast<double>(s_fc + g_fc) +
                           4.0 * static_cast<double>(cands[i].clear_cells + cands[j].clear_cells) -
                           std::abs(d - target_dist);
      if (score > best_score) {
        best_score = score;
        best.found = true;
        best.start = {cands[i].wx, cands[i].wy, sy, 0.0};
        best.goal = {cands[j].wx, cands[j].wy, gy, 0.0};
        best.start_feas_count = s_fc;
        best.goal_feas_count = g_fc;
      }
    }
  }
  return best;
}

void printUsage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " <map.tkoc> [options]\n"
      << "Options:\n"
      << "  --roi <span_m>             Centered XY ROI span in meters (default: 140.0)\n"
      << "  --box <x0> <x1> <y0> <y1>  Explicit XY ROI box in local coordinates\n"
      << "  --max-pts <N>              Max ROI points extracted (default: 2500000)\n"
      << "  --res <m>                  TerrainMap grid resolution (default: 0.50)\n"
      << "  --start <x> <y> <yaw_deg>  Explicit Start SE(2) pose\n"
      << "  --goal <x> <y> <yaw_deg>   Explicit Goal SE(2) pose\n"
      << "  --dist <min_m> <max_m>     Auto Start->Goal Euclidean span (default: 35 90)\n"
      << "  --timeout <sec>            Per-vehicle planner timeout (default: 8.0)\n"
      << "  --nogo                     Also compute & fuse Adaptive NoGoZoneMap\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    printUsage(argv[0]);
    return 1;
  }

  const std::string tkoc_path = argv[1];
  double roi_span = 140.0;
  bool has_explicit_box = false;
  double box_x0 = 0.0, box_x1 = 0.0, box_y0 = 0.0, box_y1 = 0.0;
  std::size_t max_pts = 2500000u;
  double res = 0.50;
  bool has_start = false;
  bool has_goal = false;
  tkp::StateSE2 explicit_start{};
  tkp::StateSE2 explicit_goal{};
  double min_dist = 35.0;
  double max_dist = 90.0;
  double timeout_sec = 8.0;
  bool use_nogo = false;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--roi" && i + 1 < argc) {
      roi_span = std::stod(argv[++i]);
    } else if (arg == "--box" && i + 4 < argc) {
      has_explicit_box = true;
      box_x0 = std::stod(argv[++i]);
      box_x1 = std::stod(argv[++i]);
      box_y0 = std::stod(argv[++i]);
      box_y1 = std::stod(argv[++i]);
    } else if (arg == "--max-pts" && i + 1 < argc) {
      max_pts = static_cast<std::size_t>(std::stoull(argv[++i]));
    } else if (arg == "--res" && i + 1 < argc) {
      res = std::stod(argv[++i]);
    } else if (arg == "--start" && i + 3 < argc) {
      has_start = true;
      explicit_start.x = std::stod(argv[++i]);
      explicit_start.y = std::stod(argv[++i]);
      explicit_start.yaw = std::stod(argv[++i]) * kPi / 180.0;
    } else if (arg == "--goal" && i + 3 < argc) {
      has_goal = true;
      explicit_goal.x = std::stod(argv[++i]);
      explicit_goal.y = std::stod(argv[++i]);
      explicit_goal.yaw = std::stod(argv[++i]) * kPi / 180.0;
    } else if (arg == "--dist" && i + 2 < argc) {
      min_dist = std::stod(argv[++i]);
      max_dist = std::stod(argv[++i]);
    } else if (arg == "--timeout" && i + 1 < argc) {
      timeout_sec = std::stod(argv[++i]);
    } else if (arg == "--nogo") {
      use_nogo = true;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      printUsage(argv[0]);
      return 1;
    }
  }

  tkp::OctreeStore store;
  if (!store.open(tkoc_path)) {
    std::cerr << "Failed to open .tkoc file: " << tkoc_path << "\n";
    return 1;
  }
  const auto& hdr = store.header();

  Eigen::Vector3f roi_min(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2] - 2.0f);
  Eigen::Vector3f roi_max(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2] + 2.0f);
  if (has_explicit_box) {
    roi_min.x() = static_cast<float>(std::min(box_x0, box_x1));
    roi_max.x() = static_cast<float>(std::max(box_x0, box_x1));
    roi_min.y() = static_cast<float>(std::min(box_y0, box_y1));
    roi_max.y() = static_cast<float>(std::max(box_y0, box_y1));
  } else {
    const float cx = 0.5f * (hdr.bbox_min[0] + hdr.bbox_max[0]);
    const float cy = 0.5f * (hdr.bbox_min[1] + hdr.bbox_max[1]);
    const float half = static_cast<float>(0.5 * std::max(20.0, roi_span));
    roi_min.x() = std::max(hdr.bbox_min[0], cx - half);
    roi_max.x() = std::min(hdr.bbox_max[0], cx + half);
    roi_min.y() = std::max(hdr.bbox_min[1], cy - half);
    roi_max.y() = std::min(hdr.bbox_max[1], cy + half);
  }

  std::cout << "==================================================================================\n"
            << "TerraKin 5-Core-Vehicle Real-Map Benchmark\n"
            << "Map: " << tkoc_path << " (total=" << hdr.total_points << " pts)\n"
            << "ROI: X[" << std::fixed << std::setprecision(1) << roi_min.x() << ", " << roi_max.x()
            << "] Y[" << roi_min.y() << ", " << roi_max.y() << "] m\n";

  const auto t_ext0 = std::chrono::steady_clock::now();
  auto pts = store.extractRoiVertices(roi_min, roi_max, max_pts);
  const double ext_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_ext0).count();
  if (pts.empty()) {
    std::cerr << "ROI extracted 0 points.\n";
    return 1;
  }

  tkp::RisingPlaneOptions rp_opts;
  rp_opts.num_scales = 3;
  rp_opts.tile_size_m = 4.0f;
  rp_opts.subcell_size_m = 0.50f;
  rp_opts.recenter_ground_mode = true;
  rp_opts.raw_point_polish = true;

  const auto t_rp0 = std::chrono::steady_clock::now();
  const tkp::RisingPlaneResult surf = tkp::segmentRisingRigidPlanes(pts, rp_opts);
  const double rp_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_rp0).count();

  tkp::NoGoZoneMap nogo_map;
  double nogo_ms = 0.0;
  if (use_nogo) {
    tkp::NoGoZoneOptions ng_opts;
    ng_opts.cell_size_m = static_cast<float>(std::min(0.35, res));
    ng_opts.robot_inflation_radius_m = 0.0f;  // Let SE(2) vehicle footprints handle inflation!
    nogo_map = tkp::buildNoGoZoneMap(surf, pts, ng_opts);
    nogo_ms = nogo_map.elapsed_ms;
  }

  tkp::RisingTerrainMapOptions rt_opts;
  rt_opts.resolution_m = res;
  rt_opts.vertical_obstacle_max_m = 2.00;
  rt_opts.max_overhead_check_m = 5.00;

  const auto t_tm0 = std::chrono::steady_clock::now();
  const tkp::TerrainMap tmap = tkp::buildTerrainMapFromRisingSurface(
      surf, pts, rt_opts, use_nogo ? &nogo_map : nullptr);
  const double tm_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_tm0).count();

  std::size_t valid_cells = 0, obs_cells = 0, canopy_cells = 0;
  for (int iy = 0; iy < tmap.height(); ++iy) {
    for (int ix = 0; ix < tmap.width(); ++ix) {
      const auto& c = tmap.at(ix, iy);
      if (!c.valid) continue;
      ++valid_cells;
      if (c.has_vertical_obstacle) ++obs_cells;
      if (std::isfinite(c.overhead_clearance)) ++canopy_cells;
    }
  }

  std::cout << "Pipeline: extract=" << ext_ms << " ms (" << pts.size() << " pts)"
            << " | RisingPlanes=" << rp_ms << " ms (" << surf.valid_tiles << " tiles, mean sigma_z="
            << std::setprecision(1) << surf.mean_ground_sigma_m * 100.0 << " cm)"
            << (use_nogo ? (" | NoGo=" + std::to_string(static_cast<int>(nogo_ms)) + " ms") : "")
            << " | TerrainMap=" << tm_ms << " ms (" << tmap.width() << "x" << tmap.height()
            << " @ " << std::setprecision(2) << tmap.resolution() << " m, valid=" << valid_cells
            << ", obs=" << obs_cells << ", canopy=" << canopy_cells << ")\n";

  const auto vehicles = tkp::VehicleLibrary::coreArchetypes();
  const tkp::TraversabilityEvaluator eval;

  // Print per-vehicle 2D traversability coverage and dominant limiting factors on this map.
  std::cout << "Cell Feasibility Summary (of " << valid_cells << " valid cells):\n";
  for (const auto& veh : vehicles) {
    const auto t2d = eval.evaluate(tmap, veh);
    std::array<std::size_t, 12> lf_cnt{};
    std::size_t feas = 0;
    for (int iy = 0; iy < t2d.height(); ++iy) {
      for (int ix = 0; ix < t2d.width(); ++ix) {
        if (!tmap.at(ix, iy).valid) continue;
        const auto& c = t2d.at(ix, iy);
        if (c.feasible) ++feas;
        else ++lf_cnt[static_cast<std::size_t>(c.limiting_factor)];
      }
    }
    const double pct = 100.0 * static_cast<double>(feas) / static_cast<double>(std::max<std::size_t>(1u, valid_cells));
    std::cout << "  " << std::left << std::setw(14) << veh.name << ": "
              << std::right << std::fixed << std::setprecision(1) << std::setw(5) << pct << "% feas ("
              << feas << ") | Obs=" << (lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::VerticalObstacle)] +
                                         lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::ObstacleSurface)])
              << " Slope=" << lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::SlopeExceeded)]
              << " Step=" << lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::StepExceeded)]
              << " Rough=" << lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::RoughnessExceeded)]
              << " Clear=" << lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::OverheadClearanceExceeded)]
              << " Surf=" << lf_cnt[static_cast<std::size_t>(tkp::LimitingFactor::SurfaceForbidden)] << "\n";
  }

  tkp::PlanRequest req;
  req.timeout_sec = timeout_sec;
  if (has_start && has_goal) {
    req.start = explicit_start;
    req.goal = explicit_goal;
  } else {
    const AutoQuery aq = findAutoStartGoal(tmap, eval, vehicles, min_dist, max_dist);
    if (!aq.found) {
      std::cerr << "Could not automatically locate a valid Start->Goal pair on the road network.\n";
      return 2;
    }
    req.start = aq.start;
    req.goal = aq.goal;
    std::cout << "Auto Query: Start=(" << std::setprecision(2) << req.start.x << ", " << req.start.y
              << ", " << std::setprecision(1) << req.start.yaw * 180.0 / kPi << " deg, "
              << aq.start_feas_count << "/5 ok) -> Goal=(" << std::setprecision(2) << req.goal.x
              << ", " << req.goal.y << ", " << std::setprecision(1) << req.goal.yaw * 180.0 / kPi
              << " deg, " << aq.goal_feas_count << "/5 ok) | Euclidean="
              << std::hypot(req.goal.x - req.start.x, req.goal.y - req.start.y) << " m\n";
  }

  std::cout << "\n"
            << std::left << std::setw(16) << "Vehicle"
            << std::setw(10) << "Status"
            << std::right << std::setw(8) << "Len(m)"
            << std::setw(8) << "Feas%"
            << std::setw(9) << "Pitch(d)"
            << std::setw(8) << "Roll(d)"
            << std::setw(9) << "Belly(m)"
            << std::setw(9) << "Clear(m)"
            << std::setw(8) << "Nodes"
            << std::setw(10) << "Time(ms)" << "\n"
            << std::string(95, '-') << "\n";

  for (const auto& veh : vehicles) {
    const tkp::TraversabilityMap dummy_trav = eval.evaluate(tmap, veh);
    tkp::HybridAStarOptions hopts;
    hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
    hopts.xy_resolution = res;
    hopts.step_length = std::clamp(std::max(2.2 * res, 0.45 * veh.wheelbase), 0.95, 1.85);
    hopts.collision_substeps = 5;
    hopts.max_expansions = 180000u;

    const tkp::HybridAStarPlanner planner(hopts);
    const auto t0 = std::chrono::steady_clock::now();
    const tkp::PlanResult pr = planner.plan(tmap, dummy_trav, veh, req);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();

    if (pr.success && !pr.trajectory.empty()) {
      const auto aud = tkp::auditTrajectory(tmap, veh, eval, pr.trajectory);
      double min_clr = std::numeric_limits<double>::infinity();
      for (const auto& st : pr.trajectory) {
        const auto pt = eval.evaluatePose(tmap, veh, st.x, st.y, st.yaw);
        if (pt.min_overhead_clearance < min_clr) min_clr = pt.min_overhead_clearance;
      }
      const std::string clr_str = std::isfinite(min_clr)
                                      ? ([](double v) {
                                          std::ostringstream o;
                                          o << std::fixed << std::setprecision(2) << v;
                                          return o.str();
                                        })(min_clr)
                                      : "open";
      std::cout << std::left << std::setw(16) << veh.name
                << std::setw(10) << (aud.infeasible_poses == 0u ? "OK" : "WARN")
                << std::right << std::fixed
                << std::setw(8) << std::setprecision(1) << aud.path_length_m
                << std::setw(8) << std::setprecision(1) << (100.0 * aud.feasible_ratio)
                << std::setw(9) << std::setprecision(1) << aud.max_abs_pitch_deg
                << std::setw(8) << std::setprecision(1) << aud.max_abs_roll_deg
                << std::setw(9) << std::setprecision(2) << aud.min_belly_clearance_m
                << std::setw(9) << clr_str
                << std::setw(8) << planner.lastExpandedNodes()
                << std::setw(10) << std::setprecision(1) << ms << "\n";
    } else {
      const auto ps = eval.evaluatePose(tmap, veh, req.start.x, req.start.y, req.start.yaw);
      const auto pg = eval.evaluatePose(tmap, veh, req.goal.x, req.goal.y, req.goal.yaw);
      std::string reason = "Blocked";
      if (!ps.feasible) reason = "S:" + shortLimit(ps.limiting_factor);
      else if (!pg.feasible) reason = "G:" + shortLimit(pg.limiting_factor);
      std::cout << std::left << std::setw(16) << veh.name
                << std::setw(10) << reason
                << std::right << std::fixed
                << std::setw(8) << "-"
                << std::setw(8) << "-"
                << std::setw(9) << "-"
                << std::setw(8) << "-"
                << std::setw(9) << "-"
                << std::setw(9) << "-"
                << std::setw(8) << planner.lastExpandedNodes()
                << std::setw(10) << std::setprecision(1) << ms << "\n";
    }
  }
  std::cout << "==================================================================================\n";
  return 0;
}
