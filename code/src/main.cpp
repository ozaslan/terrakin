#include "tkp/io/point_cloud_io.hpp"
#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

std::vector<tkp::TerrainPoint> buildDemoSyntheticCloud() {
  std::vector<tkp::TerrainPoint> pts;
  const double step = 0.20;
  for (double y = 0.0; y <= 30.0; y += step) {
    for (double x = 0.0; x <= 40.0; x += step) {
      tkp::TerrainPoint p;
      p.x = x;
      p.y = y;
      if (y < 10.0) {
        p.z = 0.0;
        p.surface = tkp::SurfaceClass::Asphalt;
      } else if (y < 20.0) {
        p.z = (y - 10.0) * std::tan(10.0 * kDegToRad);
        p.surface = tkp::SurfaceClass::Gravel;
      } else {
        const double z0 = 10.0 * std::tan(10.0 * kDegToRad);
        p.z = z0 + (y - 20.0) * std::tan(20.0 * kDegToRad);
        p.surface = tkp::SurfaceClass::Soil;
      }
      pts.push_back(p);
    }
  }
  return pts;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string config_path = "config/vehicles.yaml";
    std::string tkpc_path;
    std::string out_dir;
    double resolution = 0.50;
    double patch_radius = 1.00;
    bool filter_3d = false;
    bool filter_roofs = false;
    bool run_plan = false;
    double sx = 0.0, sy = 0.0, syaw_deg = 0.0;
    double gx = 0.0, gy = 0.0, gyaw_deg = 0.0;
    double timeout_sec = 5.0;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto needVal = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
          throw std::invalid_argument("Missing value for " + flag);
        }
        return argv[++i];
      };
      if (arg == "--vehicles") {
        config_path = needVal(arg);
      } else if (arg == "--cloud") {
        tkpc_path = needVal(arg);
        filter_3d = true;
        filter_roofs = true;
      } else if (arg == "--out-dir") {
        out_dir = needVal(arg);
      } else if (arg == "--res") {
        resolution = std::stod(needVal(arg));
      } else if (arg == "--patch-radius") {
        patch_radius = std::stod(needVal(arg));
      } else if (arg == "--no-roof-filter") {
        filter_roofs = false;
      } else if (arg == "--start") {
        sx = std::stod(needVal(arg));
        sy = std::stod(needVal(arg));
        syaw_deg = std::stod(needVal(arg));
        run_plan = true;
      } else if (arg == "--goal") {
        gx = std::stod(needVal(arg));
        gy = std::stod(needVal(arg));
        gyaw_deg = std::stod(needVal(arg));
        run_plan = true;
      } else if (arg == "--timeout") {
        timeout_sec = std::stod(needVal(arg));
      }
    }

    const auto vehicles = tkp::loadVehiclesFromYaml(config_path);

    const auto t_load0 = std::chrono::steady_clock::now();
    std::vector<tkp::TerrainPoint> cloud;
    if (tkpc_path.empty()) {
      cloud = buildDemoSyntheticCloud();
    } else {
      tkp::PointCloudMetadata meta;
      cloud = tkp::loadPointCloudTkpc(tkpc_path, &meta);
      std::cout << "Loaded " << cloud.size() << " points from " << tkpc_path
                << " (origin: " << std::fixed << std::setprecision(2)
                << meta.origin_x << ", " << meta.origin_y << ", " << meta.origin_z << ")\n";
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0)
            .count();

    tkp::TerrainBuildOptions opts;
    opts.resolution = resolution;
    opts.patch_radius = patch_radius;
    opts.filter_canopy_and_obstacles = filter_3d;
    opts.filter_disconnected_roofs = filter_roofs;

    const auto t_build0 = std::chrono::steady_clock::now();
    const tkp::TerrainMap terrain = tkp::TerrainMap::buildFromPointCloud(cloud, opts);
    const double build_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_build0)
            .count();

    const tkp::TraversabilityEvaluator evaluator;
    const std::size_t total_cells =
        static_cast<std::size_t>(terrain.width()) * static_cast<std::size_t>(terrain.height());

    std::size_t valid_cells = 0;
    std::size_t vert_obs_cells = 0;
    std::size_t overhang_cells = 0;
    for (const auto& c : terrain.cells()) {
      if (c.valid) ++valid_cells;
      if (c.has_vertical_obstacle) ++vert_obs_cells;
      if (c.valid && !c.has_vertical_obstacle && std::isfinite(c.overhead_clearance)) {
        ++overhang_cells;
      }
    }

    std::cout << "Built terrain grid: " << terrain.width() << " x " << terrain.height()
              << " cells (" << total_cells << " total, " << valid_cells << " valid, "
              << vert_obs_cells << " vertical_obs/roofs, " << overhang_cells
              << " overhead_canopy) [load=" << std::fixed << std::setprecision(1) << load_ms
              << " ms, build=" << build_ms << " ms]\n\n";

    if (!out_dir.empty()) {
      std::filesystem::create_directories(out_dir);
      tkp::saveTerrainMapCsv(terrain, out_dir + "/terrain.csv");
    }

    std::cout << std::left << std::setw(18) << "Vehicle"
              << std::setw(20) << "Locomotion"
              << std::right << std::setw(14) << "Feasible (%)"
              << std::setw(14) << "OfValid (%)"
              << std::setw(12) << "Mean Cost" << "\n";
    std::cout << std::string(78, '-') << "\n";

    for (const auto& vehicle : vehicles) {
      const auto trav = evaluator.evaluate(terrain, vehicle);
      const double ratio_tot =
          100.0 * static_cast<double>(trav.feasibleCount()) / static_cast<double>(total_cells);
      const double ratio_val =
          (valid_cells > 0)
              ? (100.0 * static_cast<double>(trav.feasibleCount()) / static_cast<double>(valid_cells))
              : 0.0;
      std::cout << std::left << std::setw(18) << vehicle.name
                << std::setw(20) << tkp::toString(vehicle.locomotion)
                << std::right << std::fixed << std::setprecision(2)
                << std::setw(14) << ratio_tot
                << std::setw(14) << ratio_val
                << std::setw(12) << trav.meanFeasibleCost() << "\n";

      if (!out_dir.empty()) {
        tkp::saveTraversabilityMapCsv(trav, out_dir + "/trav_" + vehicle.name + ".csv");
      }
    }

    if (run_plan) {
      tkp::PlanRequest req;
      req.start = {sx, sy, syaw_deg * kDegToRad, 0.0};
      req.goal = {gx, gy, gyaw_deg * kDegToRad, 0.0};
      req.timeout_sec = timeout_sec;

      std::ofstream summary_csv;
      if (!out_dir.empty()) {
        summary_csv.open(out_dir + "/plan_summary.csv");
        summary_csv << "vehicle,mode,success,time_ms,expansions,length_m,aol_rad_m,"
                       "feasible_ratio,infeasible_poses,max_pitch_deg,rms_pitch_deg,"
                       "max_roll_deg,rms_roll_deg,max_step_m,min_belly_m,true_cost\n";
      }

      const std::vector<tkp::HybridAStarMode> modes = {
          tkp::HybridAStarMode::StandardBinary,
          tkp::HybridAStarMode::IsotropicTraversability,
          tkp::HybridAStarMode::TerraKinSE2};

      std::cout << "\nPlanning query: (" << sx << ", " << sy << ", " << syaw_deg
                << " deg) -> (" << gx << ", " << gy << ", " << gyaw_deg << " deg)\n";
      std::cout << std::left << std::setw(15) << "Vehicle"
                << std::setw(14) << "Mode"
                << std::right << std::setw(5) << "OK"
                << std::setw(9) << "Time(ms)"
                << std::setw(9) << "Len(m)"
                << std::setw(9) << "Feas(%)"
                << std::setw(9) << "MaxP(d)"
                << std::setw(9) << "MaxR(d)"
                << std::setw(9) << "MinC(m)"
                << std::setw(10) << "TrueCost" << "\n";
      std::cout << std::string(98, '-') << "\n";

      for (const auto& vehicle : vehicles) {
        const auto dummy_trav = evaluator.evaluate(terrain, vehicle);
        for (const auto mode : modes) {
          tkp::HybridAStarOptions popts;
          popts.mode = mode;
          popts.xy_resolution = std::max(1.0, 2.0 * resolution);
          popts.yaw_bins = 36;
          popts.step_length = std::max(1.6, 1.6 * popts.xy_resolution);
          popts.goal_xy_tolerance = 2.5;
          popts.goal_yaw_tolerance_deg = 45.0;
          popts.heuristic_weight = 1.30;
          popts.max_expansions = 120000;

          const tkp::HybridAStarPlanner planner(popts);
          const auto plan_res = planner.plan(terrain, dummy_trav, vehicle, req);

          const std::string short_mode =
              (mode == tkp::HybridAStarMode::StandardBinary) ? "B1_Binary"
              : (mode == tkp::HybridAStarMode::IsotropicTraversability) ? "B2_IsoTrav"
                                                                        : "TerraKin";

          if (plan_res.success) {
            const auto audit = tkp::auditTrajectory(terrain, vehicle, evaluator, plan_res.trajectory);
            std::cout << std::left << std::setw(15) << vehicle.name
                      << std::setw(14) << short_mode
                      << std::right << std::setw(5) << "YES"
                      << std::fixed << std::setprecision(1)
                      << std::setw(9) << plan_res.planning_time_ms
                      << std::setw(9) << audit.path_length_m
                      << std::setw(9) << (100.0 * audit.feasible_ratio)
                      << std::setw(9) << audit.max_abs_pitch_deg
                      << std::setw(9) << audit.max_abs_roll_deg
                      << std::setprecision(3) << std::setw(9) << audit.min_belly_clearance_m
                      << std::setprecision(1) << std::setw(10) << audit.integrated_true_cost
                      << "\n";

            if (!out_dir.empty()) {
              tkp::saveTrajectoryCsv(
                  plan_res.trajectory,
                  out_dir + "/path_" + vehicle.name + "_" + short_mode + ".csv");
              summary_csv << vehicle.name << ',' << short_mode << ",1,"
                          << plan_res.planning_time_ms << ',' << planner.lastExpandedNodes() << ','
                          << audit.path_length_m << ',' << audit.aol_rad_per_m << ','
                          << audit.feasible_ratio << ',' << audit.infeasible_poses << ','
                          << audit.max_abs_pitch_deg << ',' << audit.rms_pitch_deg << ','
                          << audit.max_abs_roll_deg << ',' << audit.rms_roll_deg << ','
                          << audit.max_step_m << ',' << audit.min_belly_clearance_m << ','
                          << audit.integrated_true_cost << '\n';
            }
          } else {
            std::cout << std::left << std::setw(15) << vehicle.name
                      << std::setw(14) << short_mode
                      << std::right << std::setw(5) << "NO"
                      << std::fixed << std::setprecision(1)
                      << std::setw(9) << plan_res.planning_time_ms
                      << "  (" << plan_res.message << ")\n";
            if (!out_dir.empty()) {
              summary_csv << vehicle.name << ',' << short_mode << ",0,"
                          << plan_res.planning_time_ms << ',' << planner.lastExpandedNodes()
                          << ",0,0,0,0,0,0,0,0,0,0,0\n";
            }
          }
        }
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
