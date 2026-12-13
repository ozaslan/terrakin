#include "tkp/io/point_cloud_io.hpp"
#include "tkp/octree/octree_store.hpp"
#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/proc/ortho_bev.hpp"
#include "tkp/proc/point_cloud_ops.hpp"
#include "tkp/proc/recipe_campaign.hpp"
#include "tkp/proc/rising_plane_ground.hpp"
#include "tkp/proc/swept_volume_audit.hpp"
#include "tkp/proc/synthetic_city.hpp"
#include "tkp/studio/preset_store.hpp"
#include "tkp/studio/studio_session.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_library.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

TEST(TerrainMapTest, NoiselessInclinedPlaneExactRecovery) {
  const double slope_deg = 18.0;
  const double slope_rad = slope_deg * kPi / 180.0;
  const double tan_slope = std::tan(slope_rad);

  std::vector<tkp::TerrainPoint> cloud;
  for (double y = 0.0; y <= 10.0; y += 0.125) {
    for (double x = 0.0; x <= 10.0; x += 0.125) {
      tkp::TerrainPoint p;
      p.x = x;
      p.y = y;
      p.z = 2.0 + tan_slope * x;
      p.surface = tkp::SurfaceClass::Asphalt;
      cloud.push_back(p);
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.5;
  opts.patch_radius = 1.0;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, opts);

  const int cx = map.width() / 2;
  const int cy = map.height() / 2;
  const auto& cell = map.at(cx, cy);
  ASSERT_TRUE(cell.valid);
  EXPECT_LT(cell.roughness, 1e-14);
  EXPECT_NEAR(cell.slope_rad, slope_rad, 1e-12);
  EXPECT_LT(cell.step_height, 1e-13);

  const Eigen::Vector2d xy = map.gridToWorld(cx, cy);
  EXPECT_NEAR(cell.elevation, 2.0 + tan_slope * xy.x(), 1e-13);
}

TEST(TerrainMapTest, DetectsCurbStepDiscontinuity) {
  std::vector<tkp::TerrainPoint> cloud;
  for (double y = 0.0; y <= 6.0; y += 0.10) {
    for (double x = 0.0; x <= 6.0; x += 0.10) {
      tkp::TerrainPoint p;
      p.x = x;
      p.y = y;
      p.z = (x >= 3.0) ? 0.25 : 0.0;
      p.surface = tkp::SurfaceClass::Asphalt;
      cloud.push_back(p);
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.25;
  opts.patch_radius = 0.20;
  opts.min_points_for_plane = 4;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, opts);

  double max_detected_step = 0.0;
  for (int iy = 1; iy < map.height() - 1; ++iy) {
    for (int ix = 1; ix < map.width() - 1; ++ix) {
      max_detected_step = std::max(max_detected_step, map.at(ix, iy).step_height);
    }
  }
  EXPECT_NEAR(max_detected_step, 0.25, 0.02);
}

TEST(VehicleAndTraversabilityTest, LoadsArchetypesAndDifferentiatesSteepSoil) {
  const std::string yaml_path = std::string(TKP_CONFIG_DIR) + "/vehicles.yaml";
  const auto vehicles = tkp::loadVehiclesFromYaml(yaml_path);
  ASSERT_EQ(vehicles.size(), 4u);

  const double slope_rad = 18.0 * kPi / 180.0;
  std::vector<tkp::TerrainPoint> steep_soil;
  for (double y = 0.0; y <= 6.0; y += 0.15) {
    for (double x = 0.0; x <= 6.0; x += 0.15) {
      tkp::TerrainPoint p;
      p.x = x;
      p.y = y;
      p.z = std::tan(slope_rad) * x;
      p.surface = tkp::SurfaceClass::Soil;
      steep_soil.push_back(p);
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.5;
  opts.patch_radius = 1.0;
  const auto map = tkp::TerrainMap::buildFromPointCloud(steep_soil, opts);
  const tkp::TraversabilityEvaluator evaluator;

  std::size_t truck_feasible = 0;
  std::size_t car_feasible = 0;
  std::size_t excavator_feasible = 0;

  for (const auto& v : vehicles) {
    const auto trav = evaluator.evaluate(map, v);
    if (v.name == "semi_truck") truck_feasible = trav.feasibleCount();
    if (v.name == "sedan_car") car_feasible = trav.feasibleCount();
    if (v.name == "tracked_excavator") excavator_feasible = trav.feasibleCount();
  }

  EXPECT_EQ(truck_feasible, 0u);
  EXPECT_EQ(car_feasible, 0u);
  EXPECT_GT(excavator_feasible, 0u);
}

TEST(PoseTraversabilityTest, DirectionalPitchRollDecompositionExact) {
  // 14 deg ramp rising along +x: feasible straight up (pitch=14 <= 16), infeasible cross-slope (roll=14 > 10).
  const double slope_rad = 14.0 * kPi / 180.0;
  const double tan_s = std::tan(slope_rad);

  std::vector<tkp::TerrainPoint> cloud;
  for (double y = 0.0; y <= 14.0; y += 0.25) {
    for (double x = 0.0; x <= 14.0; x += 0.25) {
      cloud.push_back({x, y, tan_s * x, tkp::SurfaceClass::Asphalt, true});
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.5;
  opts.patch_radius = 0.8;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, opts);

  tkp::VehicleModel v;
  v.name = "asym_slope_test";
  v.length = 4.0;
  v.width = 1.8;
  v.height = 1.5;
  v.wheelbase = 2.6;
  v.track_width = 1.6;
  v.cg_height = 0.6;
  v.ground_clearance = 0.16;
  v.max_pitch_deg = 16.0;
  v.max_roll_deg = 10.0;
  v.max_step_height = 0.12;
  v.max_roughness = 0.05;

  const tkp::TraversabilityEvaluator evaluator;
  const auto pose_straight = evaluator.evaluatePose(map, v, 7.0, 7.0, 0.0);
  EXPECT_TRUE(pose_straight.feasible);
  EXPECT_NEAR(pose_straight.pitch_rad, slope_rad, 1e-11);
  EXPECT_NEAR(pose_straight.roll_rad, 0.0, 1e-11);
  EXPECT_NEAR(pose_straight.min_belly_clearance, v.ground_clearance, 1e-11);

  const auto pose_sideways = evaluator.evaluatePose(map, v, 7.0, 7.0, 0.5 * kPi);
  EXPECT_FALSE(pose_sideways.feasible);
  EXPECT_EQ(pose_sideways.limiting_factor, tkp::LimitingFactor::RollExceeded);
  EXPECT_NEAR(pose_sideways.pitch_rad, 0.0, 1e-11);
  EXPECT_NEAR(std::abs(pose_sideways.roll_rad), slope_rad, 1e-11);

  const auto pose_diag = evaluator.evaluatePose(map, v, 7.0, 7.0, 0.25 * kPi);
  const double expected_comp = std::atan(tan_s / std::sqrt(2.0));
  EXPECT_NEAR(pose_diag.pitch_rad, expected_comp, 1e-11);
  EXPECT_NEAR(std::abs(pose_diag.roll_rad), expected_comp, 1e-11);
}

TEST(PoseTraversabilityTest, BellyClearanceDetectsHighCentering) {
  // Flat ground with a smooth 0.20 m convex ridge running along x = 6.0 m.
  // Wheels at +/-1.35 m sit on z = 0; undercarriage at x = 6.0 sees 0.20 m protrusion.
  std::vector<tkp::TerrainPoint> cloud;
  for (double y = 0.0; y <= 12.0; y += 0.20) {
    for (double x = 0.0; x <= 12.0; x += 0.20) {
      const double dx = x - 6.0;
      const double z = 0.20 * std::exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      cloud.push_back({x, y, z, tkp::SurfaceClass::Asphalt, true});
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.25;
  opts.patch_radius = 0.35;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, opts);

  tkp::VehicleModel low_car;
  low_car.name = "low_sedan";
  low_car.length = 4.2;
  low_car.width = 1.8;
  low_car.height = 1.5;
  low_car.wheelbase = 2.7;
  low_car.track_width = 1.55;
  low_car.ground_clearance = 0.14;
  low_car.max_pitch_deg = 30.0;
  low_car.max_roll_deg = 30.0;
  low_car.max_step_height = 0.25;
  low_car.max_roughness = 0.20;

  tkp::VehicleModel high_4x4 = low_car;
  high_4x4.name = "high_4x4";
  high_4x4.ground_clearance = 0.26;

  const tkp::TraversabilityEvaluator evaluator;
  const auto res_low = evaluator.evaluatePose(map, low_car, 6.0, 6.0, 0.0);
  const auto res_high = evaluator.evaluatePose(map, high_4x4, 6.0, 6.0, 0.0);

  EXPECT_FALSE(res_low.feasible);
  EXPECT_EQ(res_low.limiting_factor, tkp::LimitingFactor::BellyClearanceExceeded);
  EXPECT_LT(res_low.min_belly_clearance, 0.0);

  EXPECT_TRUE(res_high.feasible);
  EXPECT_GT(res_high.min_belly_clearance, 0.04);
}

TEST(HybridAStarTest, CorridorBifurcationAndPhysicalAudit) {
  // Synthetic 46m x 36m terrain with two corridors separated by a central wall (x in [16, 30], y in [10, 22]):
  // - South corridor (y in [2, 10]): short direct route with a smooth-entry 13 deg cross-slope bank
  // - North corridor (y in [22, 34]): longer flat paved detour (0 deg slope)
  const double cross_tan = std::tan(13.0 * kPi / 180.0);
  auto smoothRamp = [](double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  };
  std::vector<tkp::TerrainPoint> cloud;
  for (double y = 0.0; y <= 36.0; y += 0.40) {
    for (double x = 0.0; x <= 46.0; x += 0.40) {
      const bool in_wall = (x >= 16.0 && x <= 30.0 && y >= 10.0 && y <= 22.0);
      double z = 0.0;
      tkp::SurfaceClass surf = tkp::SurfaceClass::Asphalt;
      if (in_wall) {
        surf = tkp::SurfaceClass::Obstacle;
        z = 3.0;
      } else if (y < 10.0 && x >= 10.0 && x <= 36.0) {
        // Smooth longitudinal entry [10,18] and exit [28,36] into a 13 deg lateral bank.
        double env = 1.0;
        if (x < 18.0) env = smoothRamp((x - 10.0) / 8.0);
        else if (x > 28.0) env = smoothRamp((36.0 - x) / 8.0);
        z = env * cross_tan * (10.0 - y);
      }
      cloud.push_back({x, y, z, surf, true});
    }
  }

  tkp::TerrainBuildOptions opts;
  opts.resolution = 0.50;
  opts.patch_radius = 0.90;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, opts);

  const std::string yaml_path = std::string(TKP_CONFIG_DIR) + "/vehicles_isie2027.yaml";
  const auto vehicles = tkp::loadVehiclesFromYaml(yaml_path);
  ASSERT_EQ(vehicles.size(), 5u);

  const tkp::VehicleModel& ugv = vehicles[0];        // compact_ugv (roll=18 deg -> south shortcut OK)
  const tkp::VehicleModel& ambulance = vehicles[3];  // ambulance (roll=8.5 deg -> must take north detour)

  tkp::PlanRequest req;
  req.start = {5.0, 6.0, 0.0, 0.0};
  req.goal = {41.0, 6.0, 0.0, 0.0};
  req.timeout_sec = 5.0;

  tkp::TraversabilityEvaluator evaluator;
  tkp::HybridAStarOptions tk_opts;
  tk_opts.mode = tkp::HybridAStarMode::TerraKinSE2;
  tk_opts.xy_resolution = 0.50;
  tk_opts.step_length = 1.50;
  tk_opts.goal_xy_tolerance = 2.0;
  tk_opts.goal_yaw_tolerance_deg = 45.0;
  const tkp::HybridAStarPlanner tk_planner(tk_opts);

  const auto dummy_ugv = evaluator.evaluate(map, ugv);
  const auto dummy_amb = evaluator.evaluate(map, ambulance);

  const auto res_ugv = tk_planner.plan(map, dummy_ugv, ugv, req);
  const auto res_amb = tk_planner.plan(map, dummy_amb, ambulance, req);
  ASSERT_TRUE(res_ugv.success) << res_ugv.message;
  ASSERT_TRUE(res_amb.success) << res_amb.message;

  const auto audit_ugv = tkp::auditTrajectory(map, ugv, evaluator, res_ugv.trajectory);
  const auto audit_amb = tkp::auditTrajectory(map, ambulance, evaluator, res_amb.trajectory);
  EXPECT_DOUBLE_EQ(audit_ugv.feasible_ratio, 1.0);
  EXPECT_DOUBLE_EQ(audit_amb.feasible_ratio, 1.0);
  // Ambulance must detour north around the wall, making its path significantly longer than UGV's south shortcut.
  EXPECT_GT(audit_amb.path_length_m, audit_ugv.path_length_m + 15.0);

  // Baseline 1 (StandardBinary) ignores slope and sends ambulance through the unsafe south shortcut.
  tkp::HybridAStarOptions b1_opts = tk_opts;
  b1_opts.mode = tkp::HybridAStarMode::StandardBinary;
  const tkp::HybridAStarPlanner b1_planner(b1_opts);
  const auto res_amb_b1 = b1_planner.plan(map, dummy_amb, ambulance, req);
  ASSERT_TRUE(res_amb_b1.success);
  const auto audit_amb_b1 = tkp::auditTrajectory(map, ambulance, evaluator, res_amb_b1.trajectory);
  EXPECT_LT(audit_amb_b1.feasible_ratio, 0.90);
}

TEST(OctreeAndProcessingTest, OctreeRoundTripAndRoiExtraction) {
  std::vector<tkp::OctreeVertex> verts;
  verts.reserve(2500);
  for (int iy = 0; iy < 50; ++iy) {
    for (int ix = 0; ix < 50; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix) * 0.5f;
      v.y = static_cast<float>(iy) * 0.5f;
      v.z = 0.1f * v.x + 0.05f * v.y;
      v.r = 120;
      v.g = 180;
      v.b = 90;
      v.scalar = v.z;
      verts.push_back(v);
    }
  }

  const std::string tmp_path =
      (std::filesystem::temp_directory_path() / "tkp_unit_test_octree.tkoc").string();
  tkp::OctreeBuildConfig cfg;
  cfg.max_points_per_node = 300;
  cfg.max_depth = 5;
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(verts, tmp_path, 100.0, 200.0, 10.0, cfg));

  tkp::OctreeStore store;
  ASSERT_TRUE(store.open(tmp_path));
  EXPECT_EQ(store.header().total_points, verts.size());
  EXPECT_GT(store.nodes().size(), 1u);

  std::size_t read_sum = 0;
  std::vector<tkp::OctreeVertex> buf;
  for (std::uint32_t nid = 0; nid < store.nodes().size(); ++nid) {
    ASSERT_TRUE(store.readNodeVertices(nid, buf));
    read_sum += buf.size();
  }
  EXPECT_EQ(read_sum, verts.size());

  const auto roi = store.extractRoiVertices(
      Eigen::Vector3f(5.0f, 5.0f, -1.0f), Eigen::Vector3f(10.0f, 10.0f, 20.0f));
  EXPECT_EQ(roi.size(), 121u);  // 11 x 11 grid points in [5.0, 10.0] at 0.5 m spacing.
  for (const auto& v : roi) {
    EXPECT_GE(v.x, 5.0f);
    EXPECT_LE(v.x, 10.0f);
    EXPECT_GE(v.y, 5.0f);
    EXPECT_LE(v.y, 10.0f);
  }
  store.close();
  std::remove(tmp_path.c_str());
}

TEST(OctreeAndProcessingTest, VoxelNormalsSegmentationAndMeshes) {
  // 1. Inclined plane normal accuracy (< 0.02 rad under snorm8 quantization).
  const float slope = std::tan(20.0f * static_cast<float>(kPi) / 180.0f);
  std::vector<tkp::OctreeVertex> plane;
  for (int iy = 0; iy < 30; ++iy) {
    for (int ix = 0; ix < 30; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix) * 0.25f;
      v.y = static_cast<float>(iy) * 0.25f;
      v.z = slope * v.x;
      plane.push_back(v);
    }
  }

  const auto down = tkp::voxelDownsample(plane, 0.50f, tkp::VoxelMode::Centroid);
  EXPECT_LT(down.size(), plane.size());
  EXPECT_GT(down.size(), 100u);

  tkp::estimateNormals3D(plane, 0.80f, true);
  const Eigen::Vector3f expected_n = Eigen::Vector3f(-slope, 0.0f, 1.0f).normalized();
  const Eigen::Vector3f center_n = tkp::unpackNormal(plane[15 * 30 + 15]).normalized();
  EXPECT_GT(center_n.dot(expected_n), 0.999f);

  // 2. Two distinct RANSAC planes + two well-separated Euclidean clusters.
  std::vector<tkp::OctreeVertex> two_clusters;
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 20; ++ix) {
      tkp::OctreeVertex a;
      a.x = static_cast<float>(ix) * 0.2f;
      a.y = static_cast<float>(iy) * 0.2f;
      a.z = 0.0f;
      two_clusters.push_back(a);

      tkp::OctreeVertex b;
      b.x = 12.0f + static_cast<float>(ix) * 0.2f;
      b.y = static_cast<float>(iy) * 0.2f;
      b.z = 3.0f;
      two_clusters.push_back(b);
    }
  }
  auto ransac_pts = two_clusters;
  EXPECT_EQ(tkp::segmentRansacPlanes(ransac_pts, 0.05f, 4, 200, 100), 2);
  auto clust_pts = two_clusters;
  EXPECT_EQ(tkp::segmentEuclideanClusters(clust_pts, 0.50f, 50, false), 2);

  // 3. 3D Screened Poisson Surface Reconstruction on a synthetic sphere (R = 2.0 m).
  const float R = 2.0f;
  std::vector<tkp::OctreeVertex> sphere;
  const int n_lat = 28;
  const int n_lon = 56;
  sphere.reserve(static_cast<std::size_t>(n_lat * n_lon));
  for (int i = 1; i < n_lat; ++i) {
    const float theta = static_cast<float>(kPi) * static_cast<float>(i) / static_cast<float>(n_lat);
    for (int j = 0; j < n_lon; ++j) {
      const float phi = 2.0f * static_cast<float>(kPi) * static_cast<float>(j) / static_cast<float>(n_lon);
      const Eigen::Vector3f n(
          std::sin(theta) * std::cos(phi),
          std::sin(theta) * std::sin(phi),
          std::cos(theta));
      tkp::OctreeVertex v;
      v.x = R * n.x();
      v.y = R * n.y();
      v.z = R * n.z();
      tkp::packNormal(v, n);
      sphere.push_back(v);
    }
  }
  const auto pmesh = tkp::reconstructPoissonMesh3D(sphere, 28, 2.0f, 3);
  ASSERT_GT(pmesh.indices.size(), 300u);
  double mean_r = 0.0;
  for (const auto& mv : pmesh.vertices) {
    mean_r += mv.norm();
  }
  mean_r /= static_cast<double>(pmesh.vertices.size());
  EXPECT_NEAR(mean_r, R, 0.20);

  // 4. Multi-parameter non-destructive multiplicity: coarse vs fine Poisson mesh & voxel layers from same source.
  const auto pmesh_coarse = tkp::reconstructPoissonMesh3D(sphere, 18, 1.0f, 3);
  ASSERT_GT(pmesh_coarse.indices.size(), 100u);
  EXPECT_LT(pmesh_coarse.indices.size(), pmesh.indices.size());
  const auto vox_fine = tkp::voxelDownsample(plane, 0.40f, tkp::VoxelMode::Centroid);
  const auto vox_coarse = tkp::voxelDownsample(plane, 0.90f, tkp::VoxelMode::LowestZ);
  EXPECT_GT(vox_fine.size(), vox_coarse.size());
}

TEST(OctreeAndProcessingTest, ConstructionConeDropThroughCanopyAndExactSlope) {
  // 12 deg sloped road + overhead tree canopy at z + 3.2 m + 1 stray underground spike at z - 5.0 m.
  const float slope_deg = 12.0f;
  const float tan_s = std::tan(slope_deg * static_cast<float>(kPi) / 180.0f);
  std::vector<tkp::OctreeVertex> cloud;
  for (int iy = -15; iy <= 15; ++iy) {
    for (int ix = -15; ix <= 15; ++ix) {
      const float x = 10.0f + static_cast<float>(ix) * 0.12f;
      const float y = 10.0f + static_cast<float>(iy) * 0.12f;
      const float zg = 2.0f + tan_s * (x - 10.0f);
      tkp::OctreeVertex g;
      g.x = x; g.y = y; g.z = zg;
      cloud.push_back(g);
      if ((ix + iy) % 2 == 0) {
        tkp::OctreeVertex c;
        c.x = x; c.y = y; c.z = zg + 3.20f;
        cloud.push_back(c);
      }
    }
  }
  // Add one stray underground outlier directly under click point.
  tkp::OctreeVertex outlier;
  outlier.x = 10.0f; outlier.y = 10.0f; outlier.z = -3.0f;
  cloud.push_back(outlier);

  tkp::ConeDropOptions opts;
  opts.cone_radius_m = 0.70f;
  opts.snap_to_lowest_ground = true;
  // User clicks on canopy at z = 5.2 m; cone must drop through canopy AND reject single outlier.
  const auto res = tkp::dropConstructionCone(cloud, 10.0f, 10.0f, 5.2f, opts);
  ASSERT_TRUE(res.landed);
  EXPECT_NEAR(res.position.z(), 2.0f, 1e-3f);
  EXPECT_NEAR(res.slope_deg, slope_deg, 0.25f);
  EXPECT_LT(res.roughness_m, 1e-3f);
  EXPECT_NEAR(res.overhead_clearance_m, 3.20f, 0.15f);
}

TEST(OctreeAndProcessingTest, SeededSurfelGroundGrowRampCurbAndRoof) {
  // Smooth 14 deg ramp along x in [0, 20], y in [0, 8], plus:
  // - Elevated building roof at y in [9.5, 16], z = 6.0 m (disconnected by vertical cliff)
  // - Side terrace separated by a sharp 0.35 m curb step at y in [-6, -0.5]
  const float tan_ramp = std::tan(14.0f * static_cast<float>(kPi) / 180.0f);
  std::vector<tkp::OctreeVertex> cloud;
  std::size_t roof_start_idx = 0;
  std::size_t roof_end_idx = 0;

  for (float y = 0.0f; y <= 8.0f; y += 0.20f) {
    for (float x = 0.0f; x <= 20.0f; x += 0.20f) {
      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = tan_ramp * x;
      cloud.push_back(v);
    }
  }
  // Curb terrace (+0.35 m vertical step at y = -0.5)
  const std::size_t curb_start_idx = cloud.size();
  for (float y = -5.0f; y <= -0.5f; y += 0.20f) {
    for (float x = 0.0f; x <= 20.0f; x += 0.20f) {
      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = tan_ramp * x + 0.35f;
      cloud.push_back(v);
    }
  }
  const std::size_t curb_end_idx = cloud.size();

  // Elevated disconnected building roof
  roof_start_idx = cloud.size();
  for (float y = 8.4f; y <= 14.0f; y += 0.20f) {
    for (float x = 4.0f; x <= 16.0f; x += 0.20f) {
      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = 6.0f;
      cloud.push_back(v);
    }
  }
  roof_end_idx = cloud.size();

  tkp::GroundGrowOptions gopts;
  gopts.surfel_cell_m = 0.50f;
  gopts.max_step_m = 0.15f;
  gopts.max_normal_diff_deg = 18.0f;
  gopts.max_slope_deg = 22.0f;
  gopts.max_roughness_m = 0.06f;
  gopts.gap_bridge_cells = 1;
  gopts.export_surfel_mesh = true;

  const Eigen::Vector3f start_seed(2.0f, 4.0f, tan_ramp * 2.0f);
  const Eigen::Vector3f goal_pos(18.0f, 4.0f, tan_ramp * 18.0f);
  const auto res = tkp::growDrivableGroundFromSeeds(cloud, {start_seed}, true, goal_pos, gopts);

  EXPECT_TRUE(res.goal_reached);
  EXPECT_GT(res.reachable_surfels, 300u);
  EXPECT_GT(res.manifold_mesh.indices.size(), 600u);

  // Zero roof points and zero 0.35 m curb-terrace points may be labeled reachable ground (cls == 1).
  std::size_t roof_leaked = 0;
  for (std::size_t i = roof_start_idx; i < roof_end_idx; ++i) {
    if (cloud[i].cls == 1) ++roof_leaked;
  }
  std::size_t curb_leaked = 0;
  for (std::size_t i = curb_start_idx; i < curb_end_idx; ++i) {
    if (cloud[i].cls == 1) ++curb_leaked;
  }
  EXPECT_EQ(roof_leaked, 0u);
  EXPECT_EQ(curb_leaked, 0u);
}

TEST(OctreeAndProcessingTest, OrthoBevMultiChannelEdgesEdtAndFloodFill) {
  // 12 deg sloped road corridor (x in [0, 20], y in [2, 10], 8m wide):
  // - Overhead tree canopy 3.2m above road at x in [8, 12]
  // - Solid vertical building walls at y in [0, 2) and y in (10, 12] (z up to 3.0m)
  // - Flat elevated roof at y in [12.5, 16.5], z = 6.0m (must stay disconnected island!)
  // - One stray underground outlier spike at (10, 6, -4.0)
  const float tan_s = std::tan(12.0f * static_cast<float>(kPi) / 180.0f);
  std::vector<tkp::OctreeVertex> cloud;

  for (float y = 2.0f; y <= 10.0f; y += 0.125f) {
    for (float x = 0.0f; x <= 20.0f; x += 0.125f) {
      const float zg = tan_s * x;
      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = zg; v.r = 120; v.g = 125; v.b = 130;
      cloud.push_back(v);
      if (x >= 8.0f && x <= 12.0f) {
        tkp::OctreeVertex c = v;
        c.z = zg + 3.20f;
        c.r = 40; c.g = 140; c.b = 50;
        cloud.push_back(c);
      }
    }
  }
  // Vertical walls bordering the 8 m corridor
  for (float x = 0.0f; x <= 20.0f; x += 0.20f) {
    for (float h = 0.5f; h <= 2.5f; h += 0.5f) {
      tkp::OctreeVertex w1; w1.x = x; w1.y = 1.6f; w1.z = tan_s * x + h; cloud.push_back(w1);
      tkp::OctreeVertex w2; w2.x = x; w2.y = 10.4f; w2.z = tan_s * x + h; cloud.push_back(w2);
    }
  }
  // Elevated disconnected roof
  for (float y = 12.5f; y <= 16.5f; y += 0.15f) {
    for (float x = 4.0f; x <= 16.0f; x += 0.15f) {
      tkp::OctreeVertex rf; rf.x = x; rf.y = y; rf.z = 6.0f; cloud.push_back(rf);
    }
  }
  // Single underground outlier spike right under the canopy
  tkp::OctreeVertex spike; spike.x = 10.0f; spike.y = 6.0f; spike.z = -4.0f;
  cloud.push_back(spike);

  tkp::OrthoBevOptions opts;
  opts.gsd_m = 0.25f;
  opts.hole_fill_iters = 2;
  opts.bilateral_smooth = true;
  opts.depth_edge_thresh_m = 0.12f;
  opts.normal_edge_thresh_deg = 18.0f;
  opts.max_slope_deg = 22.0f;
  opts.morph_close_radius = 1;

  const auto bev = tkp::buildOrthoBevStack(
      cloud, opts, true, Eigen::Vector2f(2.0f, 6.0f), true, Eigen::Vector2f(18.0f, 6.0f));
  ASSERT_FALSE(bev.empty());
  EXPECT_TRUE(bev.goal_reached);

  // Under-canopy center pixel (10, 6): recovers true road Z (~2.125m), clearance ~3.2m, slope ~12 deg,
  // zero false depth edge on smooth ramp, EDT ~3.5-4.0m to walls at y=2 and y=10, and REACHABLE (2).
  int ix = 0, iy = 0;
  ASSERT_TRUE(bev.worldToPixel(10.0f, 6.0f, ix, iy));
  const std::size_t mid_idx = static_cast<std::size_t>(iy) * bev.width + ix;
  EXPECT_NEAR(bev.z_ground[mid_idx], tan_s * 10.0f, 0.08f);
  EXPECT_NEAR(bev.overhead_clearance[mid_idx], 3.20f, 0.15f);
  EXPECT_NEAR(bev.slope_deg[mid_idx], 12.0f, 1.5f);
  EXPECT_LT(bev.depth_edge[mid_idx], 0.04f);
  EXPECT_GT(bev.edt_clearance[mid_idx], 3.0f);
  EXPECT_LT(bev.edt_clearance[mid_idx], 4.5f);
  EXPECT_EQ(bev.drivable_mask[mid_idx], 2u);

  // Flat roof at (10, 14.5) must stay disconnected island (1), NEVER reachable road (2)!
  int rix = 0, riy = 0;
  ASSERT_TRUE(bev.worldToPixel(10.0f, 14.5f, rix, riy));
  const std::size_t roof_idx = static_cast<std::size_t>(riy) * bev.width + rix;
  EXPECT_NE(bev.drivable_mask[roof_idx], 2u);

  // Back-projection to 3D + 3D drivable road mesh extraction
  auto copy = cloud;
  tkp::projectBevToPointCloud(bev, copy, true);
  const auto rmesh = tkp::extractBevDrivableMesh(bev, true, 0.50f);
  EXPECT_GT(rmesh.indices.size(), 2000u);
}

TEST(OctreeAndProcessingTest, SyntheticCityGeneratorAndEndToEndBevPipeline) {
  tkp::SyntheticCityConfig cfg;
  cfg.seed = 101;
  cfg.size_x_m = 110.0f;
  cfg.size_y_m = 110.0f;
  cfg.max_hill_slope_deg = 8.0f;
  cfg.grid_blocks_x = 3;
  cfg.grid_blocks_y = 3;
  cfg.point_density_m2 = 22.0f;
  cfg.tree_count = 20;
  cfg.parked_car_count = 10;

  tkp::SyntheticCityStats stats;
  const auto city = tkp::generateSyntheticCity(cfg, &stats);
  ASSERT_GT(stats.total_points, 150000u);
  EXPECT_GT(stats.road_points, 20000u);
  EXPECT_GT(stats.buildings_placed, 4);
  EXPECT_GT(stats.trees_placed, 5);
  EXPECT_GT(stats.bridges_placed, 0);

  // Feed the generated synthetic city directly into the 12-channel Orthographic BEV pipeline!
  tkp::OrthoBevOptions bopts;
  bopts.gsd_m = 0.30f;
  bopts.depth_edge_thresh_m = 0.14f;
  bopts.normal_edge_thresh_deg = 20.0f;
  bopts.max_slope_deg = 22.0f;
  bopts.morph_close_radius = 1;

  const auto bev = tkp::buildOrthoBevStack(
      city, bopts, true, stats.suggested_start.head<2>(),
      true, stats.suggested_goal.head<2>());
  ASSERT_FALSE(bev.empty());
  EXPECT_TRUE(bev.goal_reached);
  EXPECT_GT(bev.reachable_area_m2, 1200.0f);
  EXPECT_GT(bev.max_edt_m, 2.5f);
}

TEST(OctreeAndProcessingTest, OrthoBevGeometryGatedRoadClosingPreservesObstacles) {
  // 24m x 14m road inclined at 8 deg along X containing four interior features surrounded by road:
  //   (1) 1.2m x 1.2m LiDAR scan shadow void at (7, 7)      -> MUST be closed as road (2)
  //   (2) 0.5m x 0.5m noisy roughness patch at (11, 7)      -> MUST be closed as road (2)
  //   (3) 0.4m x 0.4m solid vertical pole/trunk at (15, 7)  -> MUST stay protected (!= 2)
  //   (4) 1.4m x 1.4m raised +0.22m curb island at (19, 7)  -> MUST stay protected (!= 2)
  const float tan_s = std::tan(8.0f * 3.14159265f / 180.0f);
  std::vector<tkp::OctreeVertex> cloud;
  for (float y = 0.0f; y <= 14.0f; y += 0.125f) {
    for (float x = 0.0f; x <= 24.0f; x += 0.125f) {
      // (1) Scan shadow void centered at (7, 7)
      if (std::abs(x - 7.0f) <= 0.60f && std::abs(y - 7.0f) <= 0.60f) continue;

      float z = tan_s * x;
      // (2) Roughness speck patch at (11, 7) with zero mean offset but high local vertical variance
      if (std::abs(x - 11.0f) <= 0.25f && std::abs(y - 7.0f) <= 0.25f) {
        const bool sign = ((static_cast<int>(std::round(x * 8.0f)) +
                            static_cast<int>(std::round(y * 8.0f))) & 1) == 0;
        z += sign ? 0.10f : -0.10f;
      }
      // (4) Raised +0.22m curb-bounded traffic island at (19, 7)
      if (std::abs(x - 19.0f) <= 0.70f && std::abs(y - 7.0f) <= 0.70f) {
        z += 0.22f;
      }

      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = z; v.r = 90; v.g = 94; v.b = 100;
      cloud.push_back(v);
    }
  }
  // (3) Thin solid vertical pole/tree trunk at (15, 7), height 0.35m..2.0m
  for (float pz = 0.35f; pz <= 2.0f; pz += 0.18f) {
    for (float dy = -0.18f; dy <= 0.18f; dy += 0.12f) {
      for (float dx = -0.18f; dx <= 0.18f; dx += 0.12f) {
        tkp::OctreeVertex p;
        p.x = 15.0f + dx; p.y = 7.0f + dy; p.z = tan_s * p.x + pz;
        p.r = 100; p.g = 70; p.b = 45;
        cloud.push_back(p);
      }
    }
  }

  tkp::OrthoBevOptions opts;
  opts.gsd_m = 0.25f;
  opts.hole_fill_iters = 0;  // Leave full 1.2m x 1.2m void for post-flood-fill road closing & hole fill
  opts.depth_edge_thresh_m = 0.12f;
  opts.max_roughness_m = 0.06f;
  opts.morph_close_radius = 1;
  opts.road_close_radius = 2;
  opts.max_enclosed_hole_area_m2 = 4.0f;
  opts.road_close_max_dz_m = 0.12f;

  const auto bev = tkp::buildOrthoBevStack(
      cloud, opts, true, Eigen::Vector2f(2.0f, 7.0f), true, Eigen::Vector2f(22.0f, 7.0f));
  ASSERT_FALSE(bev.empty());
  EXPECT_TRUE(bev.goal_reached);
  EXPECT_GT(bev.closed_hole_pixels, 20u);

  auto checkMask = [&](float wx, float wy) -> std::uint8_t {
    int ix = 0, iy = 0;
    EXPECT_TRUE(bev.worldToPixel(wx, wy, ix, iy));
    return bev.drivable_mask[static_cast<std::size_t>(iy) * bev.width + ix];
  };

  // (1) Shadow void at (7, 7) MUST be closed as drivable road (2) with accurate inclined Z!
  EXPECT_EQ(checkMask(7.0f, 7.0f), 2u);
  int vx = 0, vy = 0;
  ASSERT_TRUE(bev.worldToPixel(7.0f, 7.0f, vx, vy));
  EXPECT_NEAR(bev.z_ground[static_cast<std::size_t>(vy) * bev.width + vx], tan_s * 7.0f, 0.05f);

  // (2) Asphalt roughness noise patch at (11, 7) MUST be closed as drivable road (2)!
  EXPECT_EQ(checkMask(11.0f, 7.0f), 2u);

  // (3) Thin solid vertical trunk/pole at (15, 7) MUST stay protected (!= 2)!
  EXPECT_NE(checkMask(15.0f, 7.0f), 2u);

  // (4) Raised +0.22m curb traffic island at (19, 7) MUST stay protected (!= 2)!
  EXPECT_NE(checkMask(19.0f, 7.0f), 2u);

  // Verify 3D back-projection labels closed roughness patch points as road (cls=1) while keeping
  // pole & raised curb island non-road!
  auto labeled = cloud;
  tkp::projectBevToPointCloud(bev, labeled, true);
  std::size_t rough_road_cnt = 0;
  std::size_t pole_road_cnt = 0;
  std::size_t island_road_cnt = 0;
  for (const auto& v : labeled) {
    if (std::abs(v.x - 11.0f) <= 0.20f && std::abs(v.y - 7.0f) <= 0.20f && v.cls == 1u) {
      ++rough_road_cnt;
    }
    if (std::abs(v.x - 15.0f) <= 0.18f && std::abs(v.y - 7.0f) <= 0.18f && v.cls == 1u) {
      ++pole_road_cnt;
    }
    if (std::abs(v.x - 19.0f) <= 0.45f && std::abs(v.y - 7.0f) <= 0.45f && v.cls == 1u) {
      ++island_road_cnt;
    }
  }
  EXPECT_GT(rough_road_cnt, 4u);
  EXPECT_EQ(pole_road_cnt, 0u);
  EXPECT_EQ(island_road_cnt, 0u);
}

TEST(OctreeAndProcessingTest, BuildFromBinaryPlyPreservesCoordsRgbAndClasses) {
  const std::string ply_path = "/tmp/tkp_test_goose_sample.ply";
  const std::string tkoc_path = "/tmp/tkp_test_goose_sample.tkoc";
  {
    std::ofstream ofs(ply_path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    ofs << "ply\n"
        << "format binary_little_endian 1.0\n"
        << "element vertex 3\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "property uchar red\n"
        << "property uchar green\n"
        << "property uchar blue\n"
        << "property uchar intensity\n"
        << "property uchar label_key\n"
        << "end_header\n";
#pragma pack(push, 1)
    struct Rec { float x, y, z; std::uint8_t r, g, b, i, lbl; };
#pragma pack(pop)
    const Rec recs[3] = {
        {1.5f, 2.5f, 0.2f, 176, 160, 134, 210, 24},  // gravel -> cls 1 (official GOOSE label_key 24)
        {4.0f, 5.0f, 3.5f,  56, 152,  62, 120, 27},  // tree_crown -> cls 4 (official GOOSE label_key 27)
        {7.0f, 1.0f, 1.2f, 125,  88,  52, 180, 28},  // tree_trunk -> cls 6 (official GOOSE label_key 28)
    };
    ofs.write(reinterpret_cast<const char*>(recs), sizeof(recs));
  }

  ASSERT_TRUE(tkp::OctreeStore::buildFromPly(ply_path, tkoc_path));
  tkp::OctreeStore store;
  ASSERT_TRUE(store.open(tkoc_path));
  EXPECT_EQ(store.header().total_points, 3u);
  const auto pts = store.extractRoiVertices(
      Eigen::Vector3f(-10.0f, -10.0f, -10.0f), Eigen::Vector3f(20.0f, 20.0f, 20.0f));
  ASSERT_EQ(pts.size(), 3u);

  bool saw_gravel = false, saw_crown = false, saw_trunk = false;
  for (const auto& v : pts) {
    if (std::abs(v.x - 1.5f) < 1e-4f && v.cls == 1u && v.r == 176u && v.intensity == 210u) saw_gravel = true;
    if (std::abs(v.x - 4.0f) < 1e-4f && v.cls == 4u && v.g == 152u) saw_crown = true;
    if (std::abs(v.x - 7.0f) < 1e-4f && v.cls == 6u && v.r == 125u) saw_trunk = true;
  }
  EXPECT_TRUE(saw_gravel);
  EXPECT_TRUE(saw_crown);
  EXPECT_TRUE(saw_trunk);
  std::remove(ply_path.c_str());
  std::remove(tkoc_path.c_str());
}

TEST(RisingPlaneGroundTest, DoublePrecisionNoiselessInclinedPlaneExactRecovery) {
  // Exact 18 deg X-tilt and -6 deg Y-tilt plane in double precision: verify residual < 1e-15!
  const double a_true = std::tan(18.0 * kPi / 180.0);
  const double b_true = -std::tan(6.0 * kPi / 180.0);
  const double c_true = 2.35;

  std::vector<tkp::RisingActiveCell> cells;
  std::vector<tkp::RisingSupportContact> contacts;
  for (int iy = -5; iy <= 5; ++iy) {
    for (int ix = -5; ix <= 5; ++ix) {
      const double x = 10.0 + static_cast<double>(ix) * 0.5;
      const double y = 20.0 + static_cast<double>(iy) * 0.5;
      const double z = c_true + a_true * (x - 10.0) + b_true * (y - 20.0);
      const std::uint32_t cid = static_cast<std::uint32_t>(cells.size());
      cells.push_back(tkp::RisingActiveCell{x, y, 1.0});
      contacts.push_back(tkp::RisingSupportContact{x, y, z, 1.0, cid});
    }
  }

  tkp::RisingPlaneOptions opts;
  opts.max_slope_deg = 35.0f;
  opts.refine_inlier_plane = true;
  const auto tp = tkp::solveSingleRisingTile(10.0, 20.0, 3.0, cells, contacts, opts);
  ASSERT_TRUE(tp.valid);
  EXPECT_LT(std::abs(tp.a - a_true), 1e-14);
  EXPECT_LT(std::abs(tp.b - b_true), 1e-14);
  EXPECT_LT(std::abs(tp.c - c_true), 1e-14);
  double max_res = 0.0;
  for (const auto& ct : contacts) {
    max_res = std::max(max_res, std::abs(ct.z - tp.evalZ(ct.x, ct.y)));
  }
  EXPECT_LT(max_res, 1e-14);
}

TEST(RisingPlaneGroundTest, ScaleSpaceRejectsOutliersCanopyHalfEmptyAndOpaqueBush) {
  // 40m x 32m hillside inclined at 14 deg along X with:
  //   (1) 20 scattered underground multipath noise spikes (-3m to -5m below ground)
  //   (2) dense overhanging forest canopy (+3.0m to +4.8m above ground)
  //   (3) solid vertical tree trunks (+0.5m to +2.0m above ground)
  //   (4) an opaque 4.5m x 4.5m dense bush block at [18..22.5, 14..18.5] with ZERO ground returns underneath
  //   (5) empty half-border beyond x=40m and y=32m (verifies zero 90 deg edge flip)
  const float tan_s = std::tan(14.0f * static_cast<float>(kPi) / 180.0f);
  auto trueZ = [tan_s](float x, float y) { return 1.0f + tan_s * x - 0.04f * y; };

  std::vector<tkp::OctreeVertex> cloud;
  std::vector<std::uint8_t> gt_kind;  // 1=ground, 2=trunk/bush, 3=canopy, 4=underground

  for (float y = 0.0f; y <= 32.0f; y += 0.25f) {
    for (float x = 0.0f; x <= 40.0f; x += 0.25f) {
      const float zg = trueZ(x, y);
      const bool in_opaque_bush = (x >= 18.0f && x <= 22.5f && y >= 14.0f && y <= 18.5f);
      if (in_opaque_bush) {
        // Dense opaque bush: points ONLY at +1.4m..+2.2m, zero bare dirt underneath!
        tkp::OctreeVertex b;
        b.x = x; b.y = y; b.z = zg + 1.55f;
        cloud.push_back(b);
        gt_kind.push_back(2u);
      } else {
        tkp::OctreeVertex g;
        g.x = x; g.y = y; g.z = zg;
        cloud.push_back(g);
        gt_kind.push_back(1u);
      }
      // Overhanging tree canopy over half the map
      if (x >= 8.0f && x <= 32.0f && y >= 6.0f && y <= 26.0f) {
        tkp::OctreeVertex c;
        c.x = x; c.y = y; c.z = zg + 3.40f;
        cloud.push_back(c);
        gt_kind.push_back(3u);
      }
    }
  }

  // Add solid tree trunks
  for (int t = 0; t < 6; ++t) {
    const float tx = 6.0f + static_cast<float>(t) * 5.5f;
    const float ty = (t % 2 == 0) ? 8.0f : 24.0f;
    for (float dz = 0.45f; dz <= 1.85f; dz += 0.20f) {
      tkp::OctreeVertex tr;
      tr.x = tx; tr.y = ty; tr.z = trueZ(tx, ty) + dz;
      cloud.push_back(tr);
      gt_kind.push_back(2u);
    }
  }

  // Add 20 scattered underground multipath outliers
  for (int k = 0; k < 20; ++k) {
    const float ox = 3.0f + static_cast<float>((k * 7) % 34);
    const float oy = 3.0f + static_cast<float>((k * 11) % 26);
    tkp::OctreeVertex u;
    u.x = ox; u.y = oy; u.z = trueZ(ox, oy) - (3.0f + 0.1f * static_cast<float>(k));
    cloud.push_back(u);
    gt_kind.push_back(4u);
  }

  tkp::RisingPlaneOptions opts;
  opts.num_scales = 3;          // 2.0m/16m -> 1.0m/8m -> 0.5m/4m + raw polish
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.overlap_ratio = 0.50f;
  opts.raw_point_polish = true;

  const auto res = tkp::segmentRisingRigidPlanes(cloud, opts);
  ASSERT_EQ(res.pyramid_levels.size(), 3u);
  ASSERT_GT(res.valid_tiles, 50u);
  EXPECT_GT(res.raw_polished_tiles, 40u);
  EXPECT_LT(res.max_slope_deg, 20.0);  // True slope is ~14.2 deg; zero 90 deg border flips!

  // Check classification accuracy across all 4 ground-truth categories!
  std::size_t g_tot = 0, g_hit = 0, bush_fp = 0, canopy_fp = 0, under_fp = 0;
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    if (gt_kind[i] == 1u) {
      ++g_tot;
      if (cloud[i].cls == 1u) ++g_hit;
    } else if (gt_kind[i] == 2u && cloud[i].cls == 1u) {
      ++bush_fp;
    } else if (gt_kind[i] == 3u && cloud[i].cls == 1u) {
      ++canopy_fp;
    } else if (gt_kind[i] == 4u && cloud[i].cls == 1u) {
      ++under_fp;
    }
  }
  const double ground_recall = static_cast<double>(g_hit) / static_cast<double>(g_tot);
  EXPECT_GT(ground_recall, 0.995);
  EXPECT_EQ(bush_fp, 0u);     // Scale-space pyramid bridges right underneath opaque 4.5m bush!
  EXPECT_EQ(canopy_fp, 0u);
  EXPECT_EQ(under_fp, 0u);

  // Verify ground prediction right underneath the opaque bush center (20.25, 16.25)!
  double zg_under_bush = 0.0;
  Eigen::Vector3d n_under_bush;
  ASSERT_TRUE(res.evaluateGround(20.25, 16.25, zg_under_bush, n_under_bush));
  EXPECT_NEAR(zg_under_bush, trueZ(20.25f, 16.25f), 0.08);

  // Verify 3D visualization meshes build cleanly.
  const auto tile_mesh = tkp::buildRisingTilePlanesMesh(res);
  const auto ground_mesh = tkp::buildRisingBlendedGroundMesh(res, 1.0f);
  EXPECT_GT(tile_mesh.indices.size(), 300u);
  EXPECT_GT(ground_mesh.indices.size(), 1000u);
}

TEST(RisingPlaneGroundTest, ConvexRidgeAndConcaveValleyFollowCurvature) {
  // Smooth undulating terrain: z(x, y) = 1.2 * sin(2*pi*x / 32) -> convex ridge at x=8, concave valley at x=24.
  auto hillZ = [](float x) {
    return 1.2f * std::sin(2.0f * static_cast<float>(kPi) * x / 32.0f);
  };
  std::vector<tkp::OctreeVertex> cloud;
  for (float y = 0.0f; y <= 24.0f; y += 0.25f) {
    for (float x = 0.0f; x <= 32.0f; x += 0.25f) {
      tkp::OctreeVertex v;
      v.x = x; v.y = y; v.z = hillZ(x);
      cloud.push_back(v);
    }
  }

  tkp::RisingPlaneOptions opts;
  opts.num_scales = 3;
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.overlap_ratio = 0.50f;
  opts.raw_point_polish = true;

  const auto res = tkp::segmentRisingRigidPlanes(cloud, opts);
  ASSERT_GT(res.valid_tiles, 30u);

  double z_ridge = 0.0, z_valley = 0.0;
  Eigen::Vector3d n_r, n_v;
  ASSERT_TRUE(res.evaluateGround(8.0, 12.0, z_ridge, n_r));
  ASSERT_TRUE(res.evaluateGround(24.0, 12.0, z_valley, n_v));
  EXPECT_NEAR(z_ridge, hillZ(8.0f), 0.10);
  EXPECT_NEAR(z_valley, hillZ(24.0f), 0.10);

  const double recall = static_cast<double>(res.ground_points) / static_cast<double>(cloud.size());
  EXPECT_GT(recall, 0.98);
}

TEST(RisingPlaneGroundTest, UrbanStreetNextToTallBuildingsNeverFlipsOrDivesUnderground) {
  // Reproduces TUM2TWIN urban geometry: flat street (z = 6.0 m) bordered by a 25 m tall building
  // (x in [16, 36], y in [8, 28], roof at z = 25.0 m + walls) and a lower 3.2 m shed
  // (x in [4, 12], y in [22, 30], roof at z = 9.2 m). Neither building may flip adjacent street planes!
  std::vector<tkp::OctreeVertex> cloud;
  std::vector<std::uint8_t> kind;  // 1=street, 2=roof/ghost, 3=sunken_pit

  for (float y = 0.0f; y <= 36.0f; y += 0.30f) {
    for (float x = 0.0f; x <= 40.0f; x += 0.30f) {
      const bool in_tall = (x >= 16.0f && x <= 36.0f && y >= 8.0f && y <= 28.0f);
      const bool in_shed = (x >= 4.0f && x <= 12.0f && y >= 22.0f && y <= 30.0f);
      const bool in_pit = (x <= 3.5f && y >= 32.5f);
      tkp::OctreeVertex v;
      v.x = x;
      v.y = y;
      if (in_tall) {
        v.z = 25.0f;
        cloud.push_back(v);
        kind.push_back(2u);
      } else if (in_shed) {
        v.z = 9.2f;
        cloud.push_back(v);
        kind.push_back(2u);
      } else if (in_pit) {
        v.z = 2.2f;
        cloud.push_back(v);
        kind.push_back(3u);
      } else {
        v.z = 6.0f + 0.02f * x;  // Gentle 1.15 deg urban street slope
        cloud.push_back(v);
        kind.push_back(1u);
      }
    }
  }

  // Add sparse sub-surface multipath/reflection ghost points (3 pts per 2m x 2m cell, ~2.2 m under street).
  // Sub-surface ghosts must never saturate a cell ahead of the dominant street layer!
  for (float y = 1.0f; y <= 20.0f; y += 2.0f) {
    for (float x = 1.0f; x <= 14.0f; x += 2.0f) {
      for (int g = 0; g < 3; ++g) {
        tkp::OctreeVertex ghost;
        ghost.x = x + 0.15f * static_cast<float>(g);
        ghost.y = y;
        ghost.z = 3.8f;
        cloud.push_back(ghost);
        kind.push_back(2u);
      }
    }
  }

  tkp::RisingPlaneOptions opts;
  opts.num_scales = 3;
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.raw_point_polish = true;

  const auto res = tkp::segmentRisingRigidPlanes(cloud, opts);
  ASSERT_GT(res.valid_tiles, 50u);
  EXPECT_LT(res.mean_slope_deg, 2.5);
  EXPECT_LT(res.max_slope_deg, 10.0);

  std::size_t street_tot = 0, street_hit = 0, roof_fp = 0;
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    if (kind[i] == 1u) {
      ++street_tot;
      if (cloud[i].cls == 1u) ++street_hit;
    } else if (kind[i] == 2u && cloud[i].cls == 1u) {
      ++roof_fp;
    }
  }
  EXPECT_GT(static_cast<double>(street_hit) / static_cast<double>(street_tot), 0.96);
  EXPECT_EQ(roof_fp, 0u);

  // Even right under the center of the 20m x 20m tall building roof, ground must stay near 6.52 m, NOT curl downward!
  double z_under_bldg = 0.0;
  Eigen::Vector3d n_bldg;
  ASSERT_TRUE(res.evaluateGround(26.0, 18.0, z_under_bldg, n_bldg));
  EXPECT_NEAR(z_under_bldg, 6.0 + 0.02 * 26.0, 0.25);
  EXPECT_GT(n_bldg.z(), 0.995);  // < 5.7 deg
  // Verify Maximum Principle: NO point inside the building interior may curl downward below street level!
  for (float by = 10.0f; by <= 26.0f; by += 4.0f) {
    for (float bx = 18.0f; bx <= 34.0f; bx += 4.0f) {
      double zb = 0.0;
      Eigen::Vector3d nb;
      ASSERT_TRUE(res.evaluateGround(bx, by, zb, nb));
      EXPECT_GE(zb, 5.90);
      EXPECT_LE(zb, 6.90);
    }
  }
}

TEST(RisingPlaneGroundTest, HeightBandFilterExtractsExactVerticalAndNormalSlices) {
  // Inclined 20 deg ground plane with layered vertical features at exact heights above surface:
  //   h = 0.00 m (ground), h = 0.20 m (low curb), h = 0.45 m (bush/bumper),
  //   h = 1.50 m (car/trunk), h = 2.20 m (tall van), h = 3.50 m (tree canopy), h = -0.50 m (under).
  const double slope_rad = 20.0 * kPi / 180.0;
  const double tan_s = std::tan(slope_rad);
  const double cos_s = std::cos(slope_rad);
  auto trueZ = [tan_s](double x) { return 2.0 + tan_s * x; };

  std::vector<tkp::OctreeVertex> cloud;
  for (float y = 0.0f; y <= 16.0f; y += 0.40f) {
    for (float x = 0.0f; x <= 20.0f; x += 0.40f) {
      tkp::OctreeVertex g;
      g.x = x; g.y = y; g.z = static_cast<float>(trueZ(x));
      cloud.push_back(g);
    }
  }

  // Fit ground surface on clean sloped terrain.
  tkp::RisingPlaneOptions opts;
  opts.num_scales = 2;
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.raw_point_polish = true;
  auto surf_cloud = cloud;
  const auto surface = tkp::segmentRisingRigidPlanes(surf_cloud, opts);
  ASSERT_GT(surface.valid_tiles, 20u);

  // Build probe cloud with 7 distinct height strata at interior (x=10, y=8).
  const std::array<float, 7> strata_h = {-0.50f, 0.00f, 0.20f, 0.45f, 1.50f, 2.20f, 3.50f};
  std::vector<tkp::OctreeVertex> probes;
  for (float h : strata_h) {
    tkp::OctreeVertex p;
    p.x = 10.0f;
    p.y = 8.0f;
    p.z = static_cast<float>(trueZ(10.0)) + h;
    probes.push_back(p);
  }

  // 1) Vehicle collision corridor: [30 cm .. 230 cm] vertical -> must keep ONLY {0.45, 1.50, 2.20}
  tkp::HeightBandFilterOptions f_veh;
  f_veh.min_height_m = 0.30f;
  f_veh.max_height_m = 2.30f;
  tkp::HeightBandFilterStats st_veh;
  const auto veh_pts = tkp::filterPointsByHeightAboveSurface(surface, probes, f_veh, &st_veh);
  ASSERT_EQ(veh_pts.size(), 3u);
  EXPECT_EQ(st_veh.kept_points, 3u);
  EXPECT_EQ(st_veh.below_points, 3u);  // -0.50, 0.00, 0.20
  EXPECT_EQ(st_veh.above_points, 1u);  // 3.50
  EXPECT_NEAR(veh_pts[0].scalar, 0.45f, 1e-3f);
  EXPECT_NEAR(veh_pts[1].scalar, 1.50f, 1e-3f);
  EXPECT_NEAR(veh_pts[2].scalar, 2.20f, 1e-3f);

  // 2) Low band: [0 cm .. 50 cm] (with -1 cm tolerance for 0.00 m ground) -> keeps {0.00, 0.20, 0.45}
  tkp::HeightBandFilterOptions f_low;
  f_low.min_height_m = -0.01f;
  f_low.max_height_m = 0.50f;
  const auto low_pts = tkp::filterPointsByHeightAboveSurface(surface, probes, f_low);
  ASSERT_EQ(low_pts.size(), 3u);
  EXPECT_NEAR(low_pts[0].scalar, 0.00f, 1e-3f);
  EXPECT_NEAR(low_pts[2].scalar, 0.45f, 1e-3f);

  // 3) Inverted [30 cm .. 230 cm] -> keeps the 4 outside strata {-0.50, 0.00, 0.20, 3.50}
  f_veh.invert = true;
  const auto inv_pts = tkp::filterPointsByHeightAboveSurface(surface, probes, f_veh);
  ASSERT_EQ(inv_pts.size(), 4u);

  // 4) Perpendicular normal clearance h_perp = dz * cos(20 deg) on a 20 deg slope:
  //    dz = 2.20 m -> h_perp = 2.20 * cos(20 deg) = 2.067 m (< 2.15 m);
  //    whereas dz = 2.20 m is > 2.15 m vertically!
  tkp::HeightBandFilterOptions f_norm;
  f_norm.min_height_m = 1.90f;
  f_norm.max_height_m = 2.15f;
  f_norm.use_normal_distance = true;
  const auto norm_pts = tkp::filterPointsByHeightAboveSurface(surface, probes, f_norm);
  ASSERT_EQ(norm_pts.size(), 1u);
  EXPECT_NEAR(norm_pts[0].scalar, static_cast<float>(2.20 * cos_s), 2e-3f);
}

TEST(RisingPlaneGroundTest, ModeRecenteringRemovesMinZBiasOnThickNoisyRoadSlab) {
  // Simulates a 40 cm thick smeared gravel road (z_true +- 0.20 m deterministic uniform noise)
  // on a 6 deg slope, plus overhanging bushes (+0.85..+2.0 m) and canopy (+3.4 m).
  // Valley-guarded mode recentering must pull the surface out of the bottom noise tail straight
  // into the center of the road slab without climbing into bushes, and accurately estimate sigma_z.
  const double tan_s = std::tan(6.0 * kPi / 180.0);
  auto trueZ = [tan_s](double x) { return 1.0 + tan_s * x; };

  std::vector<tkp::OctreeVertex> cloud;
  std::vector<bool> is_road;
  std::uint32_t rng = 1234567u;
  auto nextU01 = [&rng]() -> double {
    rng = 1664525u * rng + 1013904223u;
    return static_cast<double>(rng & 0x00FFFFFFu) / static_cast<double>(0x01000000u);
  };

  for (float y = 0.0f; y <= 24.0f; y += 0.25f) {
    for (float x = 0.0f; x <= 28.0f; x += 0.25f) {
      const double zt = trueZ(x);
      // 3 smeared scans per XY position uniformly spanning [-0.20, +0.20] m around z_true
      for (int k = 0; k < 3; ++k) {
        const double noise = (nextU01() - 0.5) * 0.40;
        tkp::OctreeVertex v;
        v.x = x; v.y = y; v.z = static_cast<float>(zt + noise);
        cloud.push_back(v);
        is_road.push_back(true);
      }
      // Overhanging canopy over center strip
      if (x >= 6.0f && x <= 22.0f && y >= 6.0f && y <= 18.0f && (static_cast<int>(x * 4) % 2 == 0)) {
        tkp::OctreeVertex c;
        c.x = x; c.y = y; c.z = static_cast<float>(zt + 3.4);
        cloud.push_back(c);
        is_road.push_back(false);
      }
      // Dense roadside bush on y >= 19 m starting at +0.75 m above road
      if (y >= 19.0f && (static_cast<int>(x * 4) % 2 == 0)) {
        tkp::OctreeVertex b;
        b.x = x; b.y = y; b.z = static_cast<float>(zt + 0.75 + 1.1 * nextU01());
        cloud.push_back(b);
        is_road.push_back(false);
      }
    }
  }

  auto evalRoadMeanH = [&](const tkp::RisingPlaneResult& res) {
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < cloud.size(); ++i) {
      if (!is_road[i]) continue;
      if (cloud[i].x < 4.0f || cloud[i].x > 24.0f || cloud[i].y < 4.0f || cloud[i].y > 18.0f) continue;
      double zg = 0.0;
      Eigen::Vector3d ng;
      if (res.evaluateGround(cloud[i].x, cloud[i].y, zg, ng)) {
        sum += static_cast<double>(cloud[i].z) - zg;
        ++cnt;
      }
    }
    return sum / static_cast<double>(std::max<std::size_t>(1u, cnt));
  };

  tkp::RisingPlaneOptions o_no;
  o_no.num_scales = 3;
  o_no.recenter_ground_mode = false;
  auto c_no = cloud;
  const auto r_no = tkp::segmentRisingRigidPlanes(c_no, o_no);
  const double mean_h_no = evalRoadMeanH(r_no);

  tkp::RisingPlaneOptions o_yes;
  o_yes.num_scales = 3;
  o_yes.recenter_ground_mode = true;
  auto c_yes = cloud;
  const auto r_yes = tkp::segmentRisingRigidPlanes(c_yes, o_yes);
  const double mean_h_yes = evalRoadMeanH(r_yes);

  // Without recentering, min-z bias keeps the surface noticeably below true mean;
  // with valley-guarded recentering, mean height error collapses close to 0.00 m!
  EXPECT_GT(mean_h_no, 0.04);
  EXPECT_LT(std::abs(mean_h_yes), 0.035);
  EXPECT_LT(std::abs(mean_h_yes), std::abs(mean_h_no));
  // Uniform [-0.20, +0.20] std is 0.40 / sqrt(12) = 0.115 m.
  EXPECT_GT(r_yes.mean_ground_sigma_m, 0.07);
  EXPECT_LT(r_yes.mean_ground_sigma_m, 0.17);
}

TEST(RisingPlaneGroundTest, AdaptiveNoGoZoneRejectsRoadNoiseAndDetectsTrueObstaclesAndSteepSlope) {
  // 36 m x 28 m terrain:
  //   - Flat noisy gravel road (y in [0, 21], z in [-0.18, +0.18] + stray smear tail at +0.34 m)
  //   - Overhead canopy at z = +3.2 m over [6..14, 4..10] (must remain Traversable!)
  //   - Solid 1.8 m tall obstacle block at [18..21, 10..13] (must be Obstacle + Inflated halo!)
  //   - Steep 32 deg embankment for y > 21 m (must be SteepSlope No-Go!)
  std::vector<tkp::OctreeVertex> cloud;
  std::uint32_t rng = 7654321u;
  auto nextU01 = [&rng]() -> double {
    rng = 1664525u * rng + 1013904223u;
    return static_cast<double>(rng & 0x00FFFFFFu) / static_cast<double>(0x01000000u);
  };
  const double steep_tan = std::tan(32.0 * kPi / 180.0);

  for (float y = 0.0f; y <= 28.0f; y += 0.25f) {
    for (float x = 0.0f; x <= 36.0f; x += 0.25f) {
      const double z_base = (y <= 21.0f) ? 1.0 : (1.0 + steep_tan * (y - 21.0));
      for (int k = 0; k < 2; ++k) {
        tkp::OctreeVertex g;
        g.x = x; g.y = y; g.z = static_cast<float>(z_base + (nextU01() - 0.5) * 0.36);
        cloud.push_back(g);
      }
      // Inject sparse stray smear points at +34 cm above flat road around (10, 14)
      if (x >= 8.0f && x <= 12.0f && y >= 12.0f && y <= 16.0f && (static_cast<int>(x * 4) % 2 == 0)) {
        tkp::OctreeVertex smear;
        smear.x = x; smear.y = y; smear.z = static_cast<float>(z_base + 0.34);
        cloud.push_back(smear);
      }
      // Overhead tree canopy at +3.2 m (above 2.3 m vehicle roof!)
      if (x >= 6.0f && x <= 14.0f && y >= 4.0f && y <= 10.0f) {
        tkp::OctreeVertex c;
        c.x = x; c.y = y; c.z = static_cast<float>(z_base + 3.20);
        cloud.push_back(c);
      }
      // Solid 1.8 m obstacle (bush/boulder/car) at [18..21, 10..13]
      if (x >= 18.0f && x <= 21.0f && y >= 10.0f && y <= 13.0f) {
        for (float dz = 0.35f; dz <= 1.85f; dz += 0.25f) {
          tkp::OctreeVertex ob;
          ob.x = x; ob.y = y; ob.z = static_cast<float>(z_base + dz);
          cloud.push_back(ob);
        }
      }
    }
  }

  tkp::RisingPlaneOptions rp;
  rp.num_scales = 3;
  rp.max_slope_deg = 40.0f;  // Allow surface to follow the 32 deg bank so No-Go detects SteepSlope
  rp.recenter_ground_mode = true;
  auto surf_pts = cloud;
  const auto surface = tkp::segmentRisingRigidPlanes(surf_pts, rp);
  ASSERT_GT(surface.valid_tiles, 40u);

  tkp::NoGoZoneOptions ng;
  ng.cell_size_m = 0.25f;
  ng.min_obstacle_height_m = 0.30f;
  ng.max_obstacle_height_m = 2.30f;
  ng.use_adaptive_noise_floor = true;
  ng.min_vertical_span_m = 0.20f;
  ng.max_traversable_slope_deg = 24.0f;
  ng.robot_inflation_radius_m = 0.75f;

  std::vector<tkp::OctreeVertex> obs_cloud;
  const auto nogo = tkp::buildNoGoZoneMap(surface, cloud, ng, &obs_cloud);
  ASSERT_GT(nogo.width, 50);
  ASSERT_GT(nogo.height, 50);
  EXPECT_GT(nogo.obstacle_cells, 80u);
  EXPECT_GT(nogo.steep_cells, 200u);
  EXPECT_GT(nogo.inflated_cells, 40u);
  EXPECT_GT(obs_cloud.size(), 500u);

  auto queryState = [&](double wx, double wy) {
    int gx = 0, gy = 0;
    EXPECT_TRUE(nogo.worldToGrid(wx, wy, gx, gy));
    return nogo.stateAt(gx, gy);
  };

  // 1) Noisy gravel road with stray +34 cm smear points stays 100% Traversable!
  EXPECT_EQ(queryState(10.0, 14.0), tkp::NoGoCellState::Traversable);
  // 2) Road under +3.2 m overhead tree canopy stays 100% Traversable!
  EXPECT_EQ(queryState(10.0, 7.0), tkp::NoGoCellState::Traversable);
  // 3) Solid obstacle block is verified Obstacle!
  EXPECT_EQ(queryState(19.5, 11.5), tkp::NoGoCellState::Obstacle);
  // 4) 0.45 m outside obstacle block falls inside 0.75 m Inflated safety halo!
  EXPECT_EQ(queryState(17.55, 11.5), tkp::NoGoCellState::Inflated);
  // 5) 32 deg embankment at y=26 m is SteepSlope No-Go!
  EXPECT_EQ(queryState(10.0, 26.0), tkp::NoGoCellState::SteepSlope);

  const auto mesh = tkp::buildNoGoZoneMesh(nogo, true, false);
  EXPECT_GT(mesh.indices.size(), 1000u);
}

TEST(TerrainMapTest, EmptyInvalidResolutionAndNonFinitePoints) {
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  // Default-constructed TerrainMap & TraversabilityMap safely reject finite & NaN queries.
  tkp::TerrainMap empty_tm;
  int ix = 0, iy = 0;
  EXPECT_FALSE(empty_tm.worldToGrid(0.0, 0.0, ix, iy));
  EXPECT_FALSE(empty_tm.worldToGrid(nan_d, 0.0, ix, iy));

  tkp::TraversabilityMap empty_trav;
  EXPECT_FALSE(empty_trav.worldToGrid(0.0, 0.0, ix, iy));
  EXPECT_FALSE(empty_trav.worldToGrid(nan_d, inf_d, ix, iy));

  std::vector<tkp::TerrainPoint> empty_cloud;
  EXPECT_THROW(tkp::TerrainMap::buildFromPointCloud(empty_cloud), std::invalid_argument);

  std::vector<tkp::TerrainPoint> all_nan = {
      {nan_d, 1.0, 0.0, tkp::SurfaceClass::Asphalt, true},
      {1.0, inf_d, 0.0, tkp::SurfaceClass::Asphalt, true},
      {1.0, 1.0, nan_d, tkp::SurfaceClass::Asphalt, true}};
  EXPECT_THROW(tkp::TerrainMap::buildFromPointCloud(all_nan), std::invalid_argument);

  tkp::TerrainBuildOptions bad_opts;
  bad_opts.resolution = 0.0;
  std::vector<tkp::TerrainPoint> cloud = all_nan;
  for (double y = 0.0; y <= 4.0; y += 0.25) {
    for (double x = 0.0; x <= 4.0; x += 0.25) {
      cloud.push_back({x, y, 3.5, tkp::SurfaceClass::Asphalt, true});
    }
  }
  EXPECT_THROW(tkp::TerrainMap::buildFromPointCloud(cloud, bad_opts), std::invalid_argument);
  bad_opts.resolution = nan_d;
  EXPECT_THROW(tkp::TerrainMap::buildFromPointCloud(cloud, bad_opts), std::invalid_argument);

  tkp::TerrainBuildOptions ok_opts;
  ok_opts.resolution = 0.5;
  ok_opts.patch_radius = 1.0;
  const auto map = tkp::TerrainMap::buildFromPointCloud(cloud, ok_opts);
  ASSERT_GT(map.width(), 4);
  ASSERT_GT(map.height(), 4);
  EXPECT_TRUE(map.at(map.width() / 2, map.height() / 2).valid);
  EXPECT_NEAR(map.at(map.width() / 2, map.height() / 2).elevation, 3.5, 1e-12);
  EXPECT_FALSE(map.worldToGrid(nan_d, 2.0, ix, iy));
  (void)nan_f;
}

TEST(PointCloudIoTest, TkpcRoundTripAndCorruptHeaderRejection) {
  const std::string valid_path =
      (std::filesystem::temp_directory_path() / "tkp_test_valid.tkpc").string();
  const std::string corrupt_path =
      (std::filesystem::temp_directory_path() / "tkp_test_corrupt.tkpc").string();

#pragma pack(push, 1)
  struct Header {
    char magic[4];
    std::uint32_t version;
    std::uint64_t num_points;
    double origin_x, origin_y, origin_z;
  };
  struct Rec {
    float x, y, z;
    std::uint8_t surface;
    std::uint8_t flags;
    std::uint16_t reserved;
  };
#pragma pack(pop)

  {
    std::ofstream ofs(valid_path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    Header h{{'T', 'K', 'P', 'C'}, 1u, 2u, 10.0, 20.0, 30.0};
    Rec r[2] = {
        {1.0f, 2.0f, 3.0f, static_cast<std::uint8_t>(tkp::SurfaceClass::Gravel), 0x01u, 0u},
        {4.0f, 5.0f, 6.0f, static_cast<std::uint8_t>(tkp::SurfaceClass::Soil), 0x00u, 0u}};
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.write(reinterpret_cast<const char*>(r), sizeof(r));
  }
  tkp::PointCloudMetadata meta{};
  const auto pts = tkp::loadPointCloudTkpc(valid_path, &meta);
  ASSERT_EQ(pts.size(), 2u);
  EXPECT_EQ(meta.point_count, 2u);
  EXPECT_DOUBLE_EQ(meta.origin_x, 10.0);
  EXPECT_EQ(pts[0].surface, tkp::SurfaceClass::Gravel);
  EXPECT_TRUE(pts[0].is_last_return);
  EXPECT_EQ(pts[1].surface, tkp::SurfaceClass::Soil);
  EXPECT_FALSE(pts[1].is_last_return);

  // Corrupt header claiming 1 trillion points in a 40-byte file must throw cleanly (no OOM).
  {
    std::ofstream ofs(corrupt_path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    Header h{{'T', 'K', 'P', 'C'}, 1u, 1000000000000ull, 0.0, 0.0, 0.0};
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
  }
  EXPECT_THROW(tkp::loadPointCloudTkpc(corrupt_path), std::runtime_error);

  std::remove(valid_path.c_str());
  std::remove(corrupt_path.c_str());
}

TEST(TraversabilityTest, EdtInflationMatchesBruteForceAndAuditExcludesEarlyRejects) {
  // 1) Exact EDT inflation check vs brute force on 40x30 map with scattered obstacles.
  const int W = 40;
  const int H = 30;
  const double res = 0.5;
  tkp::TerrainMap terrain(W, H, res, 0.0, 0.0);
  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      auto& c = terrain.at(ix, iy);
      c.valid = true;
      c.elevation = 0.0;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.surface = tkp::SurfaceClass::Asphalt;
    }
  }
  // Place obstacles at several corners & interior positions.
  const std::vector<std::pair<int, int>> obs_cells = {{10, 8}, {25, 18}, {0, 0}, {39, 29}, {17, 15}};
  for (const auto& [ox, oy] : obs_cells) {
    terrain.at(ox, oy).has_vertical_obstacle = true;
  }

  const tkp::TraversabilityEvaluator evaluator;
  const double infl_r = 2.25;  // 4.5 cells
  const auto bmap = evaluator.evaluateBinaryObstacle(terrain, infl_r);
  const double r_sq = infl_r * infl_r + 1e-12;
  for (int iy = 0; iy < H; ++iy) {
    for (int ix = 0; ix < W; ++ix) {
      double min_d2 = std::numeric_limits<double>::infinity();
      for (const auto& [ox, oy] : obs_cells) {
        const double dx = static_cast<double>(ix - ox) * res;
        const double dy = static_cast<double>(iy - oy) * res;
        min_d2 = std::min(min_d2, dx * dx + dy * dy);
      }
      const bool expected_feasible = (min_d2 > r_sq);
      EXPECT_EQ(bmap.at(ix, iy).feasible, expected_feasible) << "mismatch at (" << ix << "," << iy << ")";
    }
  }

  // 2) auditTrajectory must NOT dilute RMS pitch/roll with 0.0 from early-rejected
  //    OverheadClearanceExceeded / SurfaceForbidden poses.
  const double slope_rad = 15.0 * kPi / 180.0;
  const Eigen::Vector3d n_15(-std::sin(slope_rad), 0.0, std::cos(slope_rad));
  tkp::TerrainMap sloped(40, 20, 0.5, 0.0, 0.0);
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 40; ++ix) {
      auto& c = sloped.at(ix, iy);
      c.valid = true;
      c.elevation = std::tan(slope_rad) * (static_cast<double>(ix) + 0.5) * 0.5;
      c.normal = n_15;
      c.slope_rad = slope_rad;
      c.surface = (ix >= 22 && ix <= 28) ? tkp::SurfaceClass::Rock : tkp::SurfaceClass::Asphalt;
      c.overhead_clearance = (ix >= 10 && ix <= 16) ? 1.0 : std::numeric_limits<double>::infinity();
    }
  }
  tkp::VehicleModel v;
  v.length = 2.0;
  v.width = 1.2;
  v.height = 1.8;  // Triggers OverheadClearanceExceeded on ix in [10..16]
  v.wheelbase = 1.5;
  v.track_width = 1.1;
  v.cg_height = 0.5;
  v.ground_clearance = 0.25;
  v.max_pitch_deg = 25.0;
  v.max_roll_deg = 25.0;
  v.max_step_height = 0.25;
  v.max_roughness = 0.20;
  v.surface_cost_multiplier[tkp::SurfaceClass::Asphalt] = 1.0;
  v.surface_cost_multiplier[tkp::SurfaceClass::Rock] = 100.0;  // Triggers SurfaceForbidden

  const std::vector<tkp::StateSE2> traj = {
      {2.5, 5.0, 0.0, 1.0},   // Feasible on 15 deg slope
      {6.5, 5.0, 0.0, 1.0},   // OverheadClearanceExceeded (early reject!)
      {12.5, 5.0, 0.0, 1.0},  // SurfaceForbidden (early reject!)
      {17.5, 5.0, 0.0, 1.0},  // Feasible on 15 deg slope
  };
  const auto audit = tkp::auditTrajectory(sloped, v, evaluator, traj, 0.5);
  EXPECT_GT(audit.limiting_counts[static_cast<std::size_t>(tkp::LimitingFactor::OverheadClearanceExceeded)], 0u);
  EXPECT_GT(audit.limiting_counts[static_cast<std::size_t>(tkp::LimitingFactor::SurfaceForbidden)], 0u);
  // All attitude-evaluated poses sit on the exact 15 deg slope, so RMS pitch must stay ~15 deg!
  EXPECT_NEAR(audit.rms_pitch_deg, 15.0, 0.25);
}

TEST(HybridAStarTest, UnreachableGoalInvalidOptionsAndTrackedSkidSteer) {
  tkp::TerrainMap terrain(40, 24, 0.5, 0.0, 0.0);
  for (int iy = 0; iy < 24; ++iy) {
    for (int ix = 0; ix < 40; ++ix) {
      auto& c = terrain.at(ix, iy);
      c.valid = true;
      c.elevation = 0.0;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.surface = tkp::SurfaceClass::Asphalt;
      // Solid dividing wall at ix == 20 separating left and right halves.
      if (ix == 20) {
        c.has_vertical_obstacle = true;
        c.surface = tkp::SurfaceClass::Obstacle;
      }
    }
  }

  tkp::VehicleModel tracked;
  tracked.name = "tracked_robot";
  tracked.locomotion = tkp::LocomotionType::TrackedSkidSteer;
  tracked.length = 2.0;
  tracked.width = 1.4;
  tracked.height = 1.2;
  tracked.wheelbase = 1.6;
  tracked.track_width = 1.3;
  tracked.cg_height = 0.5;
  tracked.ground_clearance = 0.25;
  tracked.min_turning_radius = 0.0;  // Enables in-place skid-steer rotations
  tracked.max_pitch_deg = 30.0;
  tracked.max_roll_deg = 25.0;
  tracked.max_step_height = 0.30;
  tracked.max_roughness = 0.20;

  const tkp::TraversabilityEvaluator evaluator;
  const auto dummy_trav = evaluator.evaluate(terrain, tracked);

  // 1) Invalid xy_resolution rejected cleanly.
  tkp::HybridAStarOptions bad_opts;
  bad_opts.xy_resolution = 0.0;
  tkp::PlanRequest req;
  req.start = {3.0, 6.0, 0.0, 0.0};
  req.goal = {16.0, 6.0, 0.0, 0.0};
  const auto bad_res = tkp::HybridAStarPlanner(bad_opts).plan(terrain, dummy_trav, tracked, req);
  EXPECT_FALSE(bad_res.success);

  // 2) Completely walled-off goal rejected upfront without wasting expansions.
  tkp::HybridAStarOptions ok_opts;
  ok_opts.mode = tkp::HybridAStarMode::TerraKinSE2;
  ok_opts.xy_resolution = 0.5;
  ok_opts.step_length = 1.0;
  const tkp::HybridAStarPlanner planner(ok_opts);
  const auto wall_res = planner.plan(terrain, dummy_trav, tracked, req);
  EXPECT_FALSE(wall_res.success);
  EXPECT_EQ(planner.lastExpandedNodes(), 0u);

  // 3) Same-side goal with 180-deg yaw reversal solved by tracked in-place rotation primitives.
  tkp::PlanRequest turn_req;
  turn_req.start = {3.0, 6.0, kPi, 0.0};
  turn_req.goal = {7.0, 6.0, 0.0, 0.0};
  turn_req.timeout_sec = 3.0;
  const auto turn_res = planner.plan(terrain, dummy_trav, tracked, turn_req);
  ASSERT_TRUE(turn_res.success) << turn_res.message;
  const auto audit = tkp::auditTrajectory(terrain, tracked, evaluator, turn_res.trajectory);
  EXPECT_DOUBLE_EQ(audit.feasible_ratio, 1.0);
}

TEST(OctreeAndProcessingTest, AsciiPlyNormalsMalformedLinesAndCorruptTkoc) {
  const std::string ply_path =
      (std::filesystem::temp_directory_path() / "tkp_test_ascii_normals.ply").string();
  const std::string tkoc_path =
      (std::filesystem::temp_directory_path() / "tkp_test_ascii_normals.tkoc").string();
  const std::string bad_tkoc =
      (std::filesystem::temp_directory_path() / "tkp_test_corrupt.tkoc").string();

  // ASCII PLY with normals + an embedded blank line and malformed line that must be skipped cleanly.
  {
    std::ofstream ofs(ply_path);
    ASSERT_TRUE(ofs.good());
    ofs << "ply\n"
        << "format ascii 1.0\n"
        << "element vertex 2\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "property float nx\n"
        << "property float ny\n"
        << "property float nz\n"
        << "property uchar label_key\n"
        << "end_header\n"
        << "1.0 2.0 3.0 0.0 0.0 1.0 23\n"
        << "\n"
        << "not_a_number malformed row\n"
        << "4.0 5.0 6.0 0.0 1.0 0.0 28\n";
  }

  ASSERT_TRUE(tkp::OctreeStore::buildFromPly(ply_path, tkoc_path));
  tkp::OctreeStore store;
  ASSERT_TRUE(store.open(tkoc_path));
  ASSERT_EQ(store.header().total_points, 2u);
  const auto pts = store.extractRoiVertices(
      Eigen::Vector3f(-10.0f, -10.0f, -10.0f), Eigen::Vector3f(10.0f, 10.0f, 10.0f));
  ASSERT_EQ(pts.size(), 2u);
  bool saw_p0 = false, saw_p1 = false;
  for (const auto& v : pts) {
    const Eigen::Vector3f n = tkp::unpackNormal(v);
    if (std::abs(v.x - 1.0f) < 1e-4f) {
      EXPECT_EQ(v.cls, 1u);  // asphalt -> 1
      EXPECT_GT(n.z(), 0.98f);
      saw_p0 = true;
    } else if (std::abs(v.x - 4.0f) < 1e-4f) {
      EXPECT_EQ(v.cls, 6u);  // tree_trunk -> 6
      EXPECT_GT(n.y(), 0.98f);
      saw_p1 = true;
    }
  }
  EXPECT_TRUE(saw_p0);
  EXPECT_TRUE(saw_p1);
  store.close();

  // buildFromVertices with max_points_per_node == 0 and NaN vertices must not divide by zero!
  std::vector<tkp::OctreeVertex> mixed = pts;
  tkp::OctreeVertex nan_v;
  nan_v.x = std::numeric_limits<float>::quiet_NaN();
  mixed.push_back(nan_v);
  tkp::OctreeBuildConfig zero_cfg;
  zero_cfg.max_points_per_node = 0;
  zero_cfg.max_depth = 3;
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(mixed, tkoc_path, 0.0, 0.0, 0.0, zero_cfg));
  ASSERT_TRUE(store.open(tkoc_path));
  EXPECT_EQ(store.header().total_points, 2u);
  store.close();

  // Corrupt .tkoc claiming 500M nodes in a small file must fail open() without OOM.
  {
    std::ofstream ofs(bad_tkoc, std::ios::binary);
    tkp::OctreeHeader hdr{};
    std::memcpy(hdr.magic, "TKOC", 4);
    hdr.version = 1u;
    hdr.node_count = 500000000u;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  }
  EXPECT_FALSE(store.open(bad_tkoc));

  // Corrupt .tkoc with out-of-bounds child index must fail open().
  {
    std::ofstream ofs(bad_tkoc, std::ios::binary);
    tkp::OctreeHeader hdr{};
    std::memcpy(hdr.magic, "TKOC", 4);
    hdr.version = 1u;
    hdr.node_count = 1u;
    tkp::OctreeNodeMeta nm{};
    nm.node_id = 0u;
    nm.point_count = 0u;
    nm.data_offset = sizeof(hdr) + sizeof(nm);
    nm.children[0] = 42;  // Out of range (>= node_count)
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(&nm), sizeof(nm));
  }
  EXPECT_FALSE(store.open(bad_tkoc));

  std::remove(ply_path.c_str());
  std::remove(tkoc_path.c_str());
  std::remove(bad_tkoc.c_str());
}

TEST(OctreeAndProcessingTest, RansacNoPhantomLabelsClustersPreserveGroundAndObjWithoutNormals) {
  // 1) RANSAC: when a candidate plane is below min_inliers, NO vertex may receive a phantom cls!
  std::vector<tkp::OctreeVertex> cloud;
  for (int i = 0; i < 40; ++i) {
    tkp::OctreeVertex v;
    v.x = static_cast<float>(i % 8) * 0.5f;
    v.y = static_cast<float>(i / 8) * 0.5f;
    v.z = 0.0f;
    cloud.push_back(v);
  }
  // Add 100 scattered points at distinct heights so remaining.size() >= min_inliers (60),
  // yet the best plane has only ~40 inliers (< 60).
  for (int i = 0; i < 100; ++i) {
    tkp::OctreeVertex v;
    v.x = static_cast<float>((i * 13) % 37);
    v.y = static_cast<float>((i * 17) % 29);
    v.z = 1.0f + static_cast<float>(i) * 0.37f;
    cloud.push_back(v);
  }
  EXPECT_EQ(tkp::segmentRansacPlanes(cloud, 0.02f, 2, 120, 60), 0);
  for (const auto& v : cloud) {
    EXPECT_EQ(v.cls, 0u);
    EXPECT_FLOAT_EQ(v.scalar, 0.0f);
  }

  // 2) Euclidean clustering with only_obstacles == true across 255 obstacle clusters:
  //    ground points stay cls == 1, and NO obstacle cluster may ever wrap onto cls == 1!
  std::vector<tkp::OctreeVertex> scene;
  for (int g = 0; g < 10; ++g) {
    tkp::OctreeVertex gv;
    gv.x = static_cast<float>(g) * 0.5f;
    gv.y = -10.0f;
    gv.z = 0.0f;
    gv.cls = 1u;
    scene.push_back(gv);
  }
  for (int cid = 0; cid < 255; ++cid) {
    const float cx = static_cast<float>(cid) * 5.0f;
    for (int k = 0; k < 4; ++k) {
      tkp::OctreeVertex ov;
      ov.x = cx + 0.05f * static_cast<float>(k);
      ov.y = 0.0f;
      ov.z = 1.0f;
      ov.cls = 6u;
      scene.push_back(ov);
    }
  }
  const int n_clusters = tkp::segmentEuclideanClusters(scene, 0.40f, 3u, true);
  EXPECT_EQ(n_clusters, 255);
  for (std::size_t i = 0; i < 10u; ++i) {
    EXPECT_EQ(scene[i].cls, 1u);
  }
  for (std::size_t i = 10u; i < scene.size(); ++i) {
    EXPECT_NE(scene[i].cls, 1u);
    EXPECT_GE(scene[i].cls, 2u);
  }

  // 3) saveMeshObj without normals must emit "f a b c" (not invalid "f a//a ...").
  const std::string obj_no_n =
      (std::filesystem::temp_directory_path() / "tkp_test_no_normals.obj").string();
  tkp::TriangleMesh mesh;
  mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  mesh.indices = {0, 1, 2};
  ASSERT_TRUE(tkp::saveMeshObj(mesh, obj_no_n));
  {
    std::ifstream ifs(obj_no_n);
    const std::string content((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
    EXPECT_EQ(content.find("//"), std::string::npos);
    EXPECT_NE(content.find("f 1 2 3"), std::string::npos);
  }
  std::remove(obj_no_n.c_str());
}

TEST(OctreeAndProcessingTest, OrthoBevNegativeElevationClosingAndExactEdt) {
  // Negative-elevation road at z = -12.5 m with a 1.0m x 1.0m scan shadow void in the middle.
  std::vector<tkp::OctreeVertex> cloud;
  for (float y = 0.0f; y <= 10.0f; y += 0.125f) {
    for (float x = 0.0f; x <= 14.0f; x += 0.125f) {
      if (std::abs(x - 7.0f) <= 0.45f && std::abs(y - 5.0f) <= 0.45f) continue;
      tkp::OctreeVertex v;
      v.x = x;
      v.y = y;
      v.z = -12.5f;
      v.r = 100; v.g = 110; v.b = 120;
      cloud.push_back(v);
    }
  }
  tkp::OrthoBevOptions opts;
  opts.gsd_m = 0.25f;
  opts.hole_fill_iters = 0;
  opts.road_close_radius = 2;
  opts.max_enclosed_hole_area_m2 = 4.0f;
  opts.morph_close_radius = 1;

  const auto bev = tkp::buildOrthoBevStack(
      cloud, opts, true, Eigen::Vector2f(2.0f, 5.0f), true, Eigen::Vector2f(12.0f, 5.0f));
  ASSERT_FALSE(bev.empty());
  EXPECT_TRUE(bev.goal_reached);

  int hx = 0, hy = 0;
  ASSERT_TRUE(bev.worldToPixel(7.0f, 5.0f, hx, hy));
  const std::size_t hidx = static_cast<std::size_t>(hy) * static_cast<std::size_t>(bev.width) +
                           static_cast<std::size_t>(hx);
  EXPECT_EQ(bev.drivable_mask[hidx], 2u);
  EXPECT_NEAR(bev.z_ground[hidx], -12.5f, 0.05f);
  // Regression check: z_top on negative-Z closed void must be ~-12.5f, NEVER clamped to 0.0f!
  EXPECT_NEAR(bev.z_top[hidx], -12.5f, 0.05f);

  // Verify exact 2D EDT clearance against brute-force Euclidean distance to barrier_mask.
  std::vector<std::pair<int, int>> barriers;
  for (int y = 0; y < bev.height; ++y) {
    for (int x = 0; x < bev.width; ++x) {
      if (bev.barrier_mask[static_cast<std::size_t>(y) * bev.width + x]) {
        barriers.emplace_back(x, y);
      }
    }
  }
  ASSERT_FALSE(barriers.empty());
  for (int y = 0; y < bev.height; y += 3) {
    for (int x = 0; x < bev.width; x += 3) {
      int best_d2 = std::numeric_limits<int>::max();
      for (const auto& [bx, by] : barriers) {
        const int d2 = (x - bx) * (x - bx) + (y - by) * (y - by);
        if (d2 < best_d2) best_d2 = d2;
      }
      const float expected_m = std::sqrt(static_cast<float>(best_d2)) * bev.gsd_m;
      EXPECT_NEAR(bev.edt_clearance[static_cast<std::size_t>(y) * bev.width + x], expected_m, 1e-4f);
    }
  }

  // Verify rendering all 12 BEV channels succeeds with exact RGB8 buffer sizing.
  std::vector<std::uint8_t> rgb;
  for (int ch = 0; ch < static_cast<int>(tkp::BevChannel::Count); ++ch) {
    tkp::renderBevChannelRgb8(bev, static_cast<tkp::BevChannel>(ch), rgb, true);
    EXPECT_EQ(rgb.size(), bev.size() * 3u);
  }
}

TEST(RisingPlaneGroundTest, EdgeCasesTileBoundariesOctreeFitAndExactNoGoEdt) {
  // 1) Empty, tiny, and all-NaN clouds return cleanly with valid_tiles == 0.
  tkp::RisingPlaneOptions opts;
  opts.num_scales = 2;
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.overlap_ratio = 0.50f;

  std::vector<tkp::OctreeVertex> empty_v;
  const auto r_empty = tkp::segmentRisingRigidPlanes(empty_v, opts);
  EXPECT_EQ(r_empty.valid_tiles, 0u);
  double zg = 0.0;
  Eigen::Vector3d ng;
  EXPECT_FALSE(r_empty.evaluateGround(0.0, 0.0, zg, ng));
  EXPECT_FALSE(r_empty.evaluateGround(std::numeric_limits<double>::quiet_NaN(), 0.0, zg, ng));

  std::vector<tkp::OctreeVertex> all_nan(10);
  for (auto& v : all_nan) {
    v.x = std::numeric_limits<float>::quiet_NaN();
    v.y = 0.0f;
    v.z = 0.0f;
  }
  const auto r_nan = tkp::segmentRisingRigidPlanes(all_nan, opts);
  EXPECT_EQ(r_nan.valid_tiles, 0u);

  // 2) Exact right/top tile boundary coverage on a 16m x 12m flat plane (exact multiples of stride=2m).
  std::vector<tkp::OctreeVertex> flat;
  for (float y = 0.0f; y <= 12.0f; y += 0.25f) {
    for (float x = 0.0f; x <= 16.0f; x += 0.25f) {
      tkp::OctreeVertex v;
      v.x = x;
      v.y = y;
      v.z = 2.5f;
      flat.push_back(v);
    }
  }
  auto flat_copy = flat;
  const auto r_flat = tkp::segmentRisingRigidPlanes(flat_copy, opts);
  ASSERT_GT(r_flat.valid_tiles, 20u);
  for (const auto& [qx, qy] : std::vector<std::pair<double, double>>{
           {0.0, 0.0}, {16.0, 0.0}, {0.0, 12.0}, {16.0, 12.0}, {8.0, 6.0}}) {
    ASSERT_TRUE(r_flat.evaluateGround(qx, qy, zg, ng)) << "failed at (" << qx << "," << qy << ")";
    EXPECT_NEAR(zg, 2.5, 1e-2);
  }
  EXPECT_FALSE(r_flat.evaluateGround(std::numeric_limits<double>::quiet_NaN(), 6.0, zg, ng));

  // 3) Out-of-core OctreeStore fit round-trip.
  const std::string tkoc_path =
      (std::filesystem::temp_directory_path() / "tkp_test_rp_octree.tkoc").string();
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(flat, tkoc_path));
  tkp::OctreeStore store;
  ASSERT_TRUE(store.open(tkoc_path));
  const auto r_oct = tkp::fitRisingRigidPlanesOnOctree(store, opts);
  EXPECT_EQ(r_oct.valid_tiles, r_flat.valid_tiles);
  ASSERT_TRUE(r_oct.evaluateGround(8.0, 6.0, zg, ng));
  EXPECT_NEAR(zg, 2.5, 1e-2);
  store.close();
  std::remove(tkoc_path.c_str());

  // 4) NoGoZoneMap: zero-obstacle flat map + max-boundary obstacle inclusion + exact EDT check.
  tkp::NoGoZoneOptions ng_opts;
  ng_opts.cell_size_m = 0.50f;
  ng_opts.min_obstacle_height_m = 0.30f;
  ng_opts.max_obstacle_height_m = 2.30f;
  ng_opts.min_points_per_cell = 3;
  ng_opts.min_vertical_span_m = 0.20f;
  ng_opts.min_cluster_cells = 1;
  ng_opts.robot_inflation_radius_m = 1.0f;
  ng_opts.use_adaptive_noise_floor = false;

  const auto nogo_clean = tkp::buildNoGoZoneMap(r_flat, flat, ng_opts);
  EXPECT_EQ(nogo_clean.obstacle_cells, 0u);
  EXPECT_EQ(nogo_clean.inflated_cells, 0u);

  // Add a solid vertical pole right on the max corner (16.0, 12.0) and an interior pole at (8.0, 6.0).
  auto flat_with_obs = flat;
  for (float dz = 0.40f; dz <= 1.60f; dz += 0.20f) {
    tkp::OctreeVertex p1; p1.x = 16.0f; p1.y = 12.0f; p1.z = 2.5f + dz;
    tkp::OctreeVertex p2; p2.x = 8.0f; p2.y = 6.0f; p2.z = 2.5f + dz;
    flat_with_obs.push_back(p1);
    flat_with_obs.push_back(p2);
  }
  const auto nogo_obs = tkp::buildNoGoZoneMap(r_flat, flat_with_obs, ng_opts);
  int cx = 0, cy = 0;
  ASSERT_TRUE(nogo_obs.worldToGrid(16.0, 12.0, cx, cy));
  EXPECT_EQ(nogo_obs.stateAt(cx, cy), tkp::NoGoCellState::Obstacle);

  // Verify NoGo EDT clearance_m against brute-force Euclidean distance to hard No-Go cells.
  std::vector<std::pair<int, int>> hard_cells;
  for (int y = 0; y < nogo_obs.height; ++y) {
    for (int x = 0; x < nogo_obs.width; ++x) {
      const auto st = nogo_obs.stateAt(x, y);
      if (st == tkp::NoGoCellState::Obstacle || st == tkp::NoGoCellState::SteepSlope ||
          st == tkp::NoGoCellState::Occluded) {
        hard_cells.emplace_back(x, y);
      }
    }
  }
  ASSERT_FALSE(hard_cells.empty());
  for (int y = 0; y < nogo_obs.height; y += 2) {
    for (int x = 0; x < nogo_obs.width; x += 2) {
      int best_d2 = std::numeric_limits<int>::max();
      for (const auto& [hx, hy] : hard_cells) {
        const int d2 = (x - hx) * (x - hx) + (y - hy) * (y - hy);
        if (d2 < best_d2) best_d2 = d2;
      }
      const float expected_m = std::sqrt(static_cast<float>(best_d2)) * nogo_obs.cell_size_m;
      EXPECT_NEAR(
          nogo_obs.clearance_edt_m[static_cast<std::size_t>(y) * static_cast<std::size_t>(nogo_obs.width) +
                                   static_cast<std::size_t>(x)],
          expected_m, 1e-4f);
    }
  }
}

TEST(RisingPlaneGroundTest, OpenMpNestedTeamMismatchFallbackAndNonFiniteGuards) {
  // 1) Build a 36,000+ point sloped cloud (>32768 so parallel_scatter is active) and run
  //    segmentRisingRigidPlanes both standalone AND inside a nested OpenMP parallel region
  //    (where omp_get_num_threads() == 1 < omp_get_max_threads(), exposing team-size bugs).
  std::vector<tkp::OctreeVertex> base_cloud;
  base_cloud.reserve(40000);
  for (int iy = 0; iy < 190; ++iy) {
    for (int ix = 0; ix < 190; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix) * 0.15f;
      v.y = static_cast<float>(iy) * 0.15f;
      v.z = 1.0f + 0.08f * v.x - 0.03f * v.y;
      base_cloud.push_back(v);
    }
  }
  tkp::RisingPlaneOptions opts;
  opts.num_scales = 2;
  opts.tile_size_m = 4.0f;
  opts.subcell_size_m = 0.50f;
  opts.raw_point_polish = true;
  opts.recenter_ground_mode = true;

  auto c_normal = base_cloud;
  const auto r_normal = tkp::segmentRisingRigidPlanes(c_normal, opts);
  ASSERT_GT(r_normal.valid_tiles, 20u);
  ASSERT_EQ(r_normal.ground_points, base_cloud.size());

  tkp::RisingPlaneResult r_nested;
  auto c_nested = base_cloud;
#ifdef _OPENMP
#pragma omp parallel num_threads(2)
#endif
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    if (tid == 0) {
      r_nested = tkp::segmentRisingRigidPlanes(c_nested, opts);
    }
  }
  EXPECT_EQ(r_nested.valid_tiles, r_normal.valid_tiles);
  EXPECT_EQ(r_nested.ground_points, r_normal.ground_points);
  EXPECT_EQ(r_nested.raw_polished_tiles, r_normal.raw_polished_tiles);

  // 2) Exercise non-parallel scatter fallback (total_cells > 262144: 300m x 300m @ 0.5m = 361k cells)
  //    and extreme 1D aspect ratio without signed integer overflow.
  std::vector<tkp::OctreeVertex> large_span;
  for (int iy = 0; iy <= 300; iy += 15) {
    for (int ix = 0; ix <= 300; ix += 15) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix);
      v.y = static_cast<float>(iy);
      v.z = 0.5f;
      large_span.push_back(v);
    }
  }
  tkp::RisingPlaneOptions large_opts;
  large_opts.num_scales = 1;
  large_opts.tile_size_m = 40.0f;
  large_opts.subcell_size_m = 0.50f;
  large_opts.raw_point_polish = false;
  const auto r_large = tkp::segmentRisingRigidPlanes(large_span, large_opts);
  EXPECT_GT(r_large.valid_tiles, 0u);

  std::vector<tkp::OctreeVertex> needle_1d;
  for (int i = 0; i < 10; ++i) {
    tkp::OctreeVertex v;
    v.x = static_cast<float>(i) * 5.0e6f;
    v.y = 0.0f;
    v.z = 1.0f;
    needle_1d.push_back(v);
  }
  (void)tkp::segmentRisingRigidPlanes(needle_1d, large_opts);

  // 3) Extreme out-of-range coordinates (1e30) must return false without float-cast-overflow UB.
  double zg = 0.0;
  Eigen::Vector3d ng;
  EXPECT_FALSE(r_normal.evaluateGround(1e30, 1e30, zg, ng));
  EXPECT_FALSE(r_normal.evaluateGround(-1e30, 5.0, zg, ng));

  // 4) NaN Z handling in filterPointsByHeightAboveSurface, classifyPointsWithRisingPlanes, and NoGoZoneMap.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<tkp::OctreeVertex> probes(3);
  probes[0].x = 10.0f; probes[0].y = 10.0f; probes[0].z = qnan;  // finite XY, NaN Z
  probes[1].x = 10.0f; probes[1].y = 10.0f; probes[1].z = 1.0f + 0.08f * 10.0f - 0.03f * 10.0f + 0.50f;
  probes[2].x = qnan;  probes[2].y = 10.0f; probes[2].z = 2.0f;

  tkp::HeightBandFilterOptions hf;
  hf.min_height_m = 0.20f;
  hf.max_height_m = 1.00f;
  hf.invert = false;
  tkp::HeightBandFilterStats hf_st;
  const auto kept_norm = tkp::filterPointsByHeightAboveSurface(r_normal, probes, hf, &hf_st);
  ASSERT_EQ(kept_norm.size(), 1u);
  EXPECT_EQ(hf_st.uncovered_points, 2u);

  hf.invert = true;
  const auto kept_inv = tkp::filterPointsByHeightAboveSurface(r_normal, probes, hf, &hf_st);
  EXPECT_EQ(kept_inv.size(), 0u);  // NaN Z must NEVER pass inverted filter either!
  EXPECT_EQ(hf_st.uncovered_points, 2u);

  auto cls_probes = probes;
  std::size_t n_g = 0, n_o = 0, n_c = 0, n_u = 0, n_unc = 0;
  tkp::classifyPointsWithRisingPlanes(r_normal, cls_probes, &n_g, &n_o, &n_c, &n_u, &n_unc);
  EXPECT_EQ(cls_probes[0].cls, 0u);  // NaN Z must be Uncovered (0), NOT Canopy (4)!
  EXPECT_EQ(cls_probes[2].cls, 0u);
  EXPECT_EQ(n_unc, 2u);
  EXPECT_EQ(n_c, 0u);

  tkp::NoGoZoneOptions ng_opts;
  ng_opts.cell_size_m = 0.50f;
  const auto nogo = tkp::buildNoGoZoneMap(r_normal, probes, ng_opts);
  int nx = 0, ny = 0;
  EXPECT_FALSE(nogo.worldToGrid(std::numeric_limits<double>::quiet_NaN(), 10.0, nx, ny));
  EXPECT_FALSE(nogo.worldToGrid(10.0, std::numeric_limits<double>::infinity(), nx, ny));
}

TEST(OctreeAndProcessingTest, RansacMinInliersZeroAndNonFinitePointCloudOps) {
  // 1) Purely planar cloud with min_inliers = 0 and max_planes = 3:
  //    plane 1 consumes all points (remaining becomes empty), plane 2 must stop cleanly without UB/SIGSEGV!
  std::vector<tkp::OctreeVertex> plane_pts;
  for (int iy = 0; iy < 10; ++iy) {
    for (int ix = 0; ix < 10; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix);
      v.y = static_cast<float>(iy);
      v.z = 2.0f;
      plane_pts.push_back(v);
    }
  }
  EXPECT_EQ(tkp::segmentRansacPlanes(plane_pts, 0.05f, 3, 80, 0u), 1);
  for (const auto& v : plane_pts) {
    EXPECT_EQ(v.cls, 1u);
  }
  EXPECT_EQ(tkp::segmentRansacPlanes(plane_pts, std::numeric_limits<float>::quiet_NaN(), 2, 50, 3u), 0);
  EXPECT_EQ(tkp::segmentRansacPlanes(plane_pts, -0.1f, 2, 50, 3u), 0);

  // 2) voxelDownsample, dropConstructionCone, growDrivableGroundFromSeeds & segmentGroundAndObstacles with NaN.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  auto mixed = plane_pts;
  tkp::OctreeVertex bad_z;
  bad_z.x = 5.0f; bad_z.y = 5.0f; bad_z.z = qnan;
  mixed.push_back(bad_z);

  const auto ds = tkp::voxelDownsample(mixed, 0.5f, tkp::VoxelMode::Centroid);
  EXPECT_EQ(ds.size(), plane_pts.size());
  const auto ds_nan = tkp::voxelDownsample(mixed, qnan, tkp::VoxelMode::Centroid);
  EXPECT_EQ(ds_nan.size(), mixed.size());

  tkp::ConeDropOptions copt;
  copt.cone_radius_m = -1.0f;
  EXPECT_FALSE(tkp::dropConstructionCone(plane_pts, 5.0f, 5.0f, 2.0f, copt).landed);
  copt.cone_radius_m = 1.5f;
  EXPECT_FALSE(tkp::dropConstructionCone(plane_pts, qnan, 5.0f, 2.0f, copt).landed);

  auto seg_mixed = mixed;
  tkp::segmentGroundAndObstacles(seg_mixed, 1.0, false);
  EXPECT_EQ(seg_mixed.back().cls, 0u);  // Finite XY with NaN Z must NOT be classified as ground!

  auto grow_mixed = mixed;
  tkp::GroundGrowOptions gopt;
  gopt.surfel_cell_m = 2.5f;  // 1m-spaced plane points -> >= 4 points per 2.5m surfel cell
  const std::vector<Eigen::Vector3f> seeds = {
      Eigen::Vector3f(qnan, 0.0f, 0.0f),
      Eigen::Vector3f(5.0f, 5.0f, 2.0f)};
  const auto grow_res = tkp::growDrivableGroundFromSeeds(
      grow_mixed, seeds, true, Eigen::Vector3f(qnan, 5.0f, 2.0f), gopt);
  EXPECT_GT(grow_res.reachable_surfels, 0u);
  EXPECT_FALSE(grow_res.goal_reached);
}

TEST(OctreeAndProcessingTest, OrthoBevInteractiveReseedRestoresValidAndEdt) {
  // Two disconnected flat yards separated by a 2.5m wall at x in [10.25, 11.75]:
  //   Yard A (x in [0, 10]): has a 1m x 1m enclosed scan hole at (5, 5).
  //   Yard B (x in [12, 20]): completely solid flat road (0 holes).
  std::vector<tkp::OctreeVertex> cloud;
  for (float y = 0.0f; y <= 10.0f; y += 0.125f) {
    for (float x = 0.0f; x <= 20.0f; x += 0.125f) {
      if (std::abs(x - 5.0f) <= 0.45f && std::abs(y - 5.0f) <= 0.45f) continue;  // Hole in Yard A
      tkp::OctreeVertex v;
      v.x = x;
      v.y = y;
      v.z = (x >= 10.25f && x <= 11.75f) ? 2.5f : 0.0f;
      cloud.push_back(v);
    }
  }
  tkp::OrthoBevOptions opts;
  opts.gsd_m = 0.25f;
  opts.hole_fill_iters = 0;
  opts.road_close_radius = 2;
  opts.max_enclosed_hole_area_m2 = 4.0f;
  opts.morph_close_radius = 1;

  // Non-finite GSD rejected cleanly.
  auto bad_opts = opts;
  bad_opts.gsd_m = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(tkp::buildOrthoBevStack(cloud, bad_opts).empty());

  // Seed 1 in Yard A: closes hole at (5, 5) and updates EDT so hole has positive clearance.
  auto bev = tkp::buildOrthoBevStack(cloud, opts, true, Eigen::Vector2f(2.0f, 5.0f));
  ASSERT_FALSE(bev.empty());
  EXPECT_GT(bev.closed_hole_pixels, 0u);
  int hx = 0, hy = 0;
  ASSERT_TRUE(bev.worldToPixel(5.0f, 5.0f, hx, hy));
  const std::size_t hidx = static_cast<std::size_t>(hy) * static_cast<std::size_t>(bev.width) +
                           static_cast<std::size_t>(hx);
  EXPECT_EQ(bev.valid[hidx], 1u);
  EXPECT_EQ(bev.barrier_mask[hidx], 0u);
  EXPECT_GT(bev.edt_clearance[hidx], 0.5f);

  // Seed 2 interactively in Yard B (0 holes): must restore Yard A's hole valid=0, barrier=1, EDT=0!
  tkp::runBevSeededFloodFill(bev, true, Eigen::Vector2f(16.0f, 5.0f));
  EXPECT_EQ(bev.closed_hole_pixels, 0u);
  EXPECT_EQ(bev.valid[hidx], 0u);
  EXPECT_EQ(bev.barrier_mask[hidx], 1u);
  EXPECT_FLOAT_EQ(bev.edt_clearance[hidx], 0.0f);

  // projectBevToPointCloud must classify finite-XY + NaN-Z vertices as cls=0, scalar=0.
  std::vector<tkp::OctreeVertex> pv(1);
  pv[0].x = 16.0f; pv[0].y = 5.0f; pv[0].z = std::numeric_limits<float>::quiet_NaN();
  tkp::projectBevToPointCloud(bev, pv, true);
  EXPECT_EQ(pv[0].cls, 0u);
  EXPECT_FLOAT_EQ(pv[0].scalar, 0.0f);
}

TEST(OctreeAndProcessingTest, PackNormalNonFiniteInflatedTkocAndNanPly) {
  // 1) packNormal with NaN and Inf must zero normal cleanly without UB.
  tkp::OctreeVertex nv;
  nv.nx = 50; nv.ny = 50; nv.nz = 50;
  tkp::packNormal(nv, Eigen::Vector3f(std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f));
  EXPECT_EQ(nv.nx, 0); EXPECT_EQ(nv.ny, 0); EXPECT_EQ(nv.nz, 0);
  nv.nx = 50;
  tkp::packNormal(nv, Eigen::Vector3f(std::numeric_limits<float>::infinity(), 0.0f, 0.0f));
  EXPECT_EQ(nv.nx, 0); EXPECT_EQ(nv.ny, 0); EXPECT_EQ(nv.nz, 0);

  // 2) Corrupt .tkoc with inflated hdr.total_points = UINT64_MAX must be rejected by OctreeStore::open.
  const std::string tkoc_path =
      (std::filesystem::temp_directory_path() / "tkp_test_inflated_total.tkoc").string();
  std::vector<tkp::OctreeVertex> tiny(4);
  for (int i = 0; i < 4; ++i) { tiny[i].x = static_cast<float>(i); }
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(tiny, tkoc_path));
  {
    std::fstream fs(tkoc_path, std::ios::in | std::ios::out | std::ios::binary);
    tkp::OctreeHeader hdr{};
    fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    hdr.total_points = std::numeric_limits<std::uint64_t>::max();
    fs.seekp(0);
    fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  }
  tkp::OctreeStore bad_store;
  EXPECT_FALSE(bad_store.open(tkoc_path));
  std::remove(tkoc_path.c_str());

  // 3) ASCII PLY with NaN float color/normal/scalar and float-overflowing double coord (1e40).
  const std::string ply_path =
      (std::filesystem::temp_directory_path() / "tkp_test_nan_props.ply").string();
  const std::string out_tkoc =
      (std::filesystem::temp_directory_path() / "tkp_test_nan_props.tkoc").string();
  {
    std::ofstream ofs(ply_path);
    ofs << "ply\n"
        << "format ascii 1.0\n"
        << "element vertex 2\n"
        << "property double x\n"
        << "property double y\n"
        << "property double z\n"
        << "property float red\n"
        << "property float green\n"
        << "property float blue\n"
        << "property float nx\n"
        << "property float ny\n"
        << "property float nz\n"
        << "property float scalar\n"
        << "end_header\n"
        << "1.0 2.0 3.0 nan 100.0 50.0 nan 0.0 1.0 nan\n"
        << "1e40 2.0 3.0 10.0 20.0 30.0 0.0 0.0 1.0 1.0\n";
  }
  ASSERT_TRUE(tkp::OctreeStore::buildFromPly(ply_path, out_tkoc));
  tkp::OctreeStore st;
  ASSERT_TRUE(st.open(out_tkoc));
  EXPECT_EQ(st.header().total_points, 1u);  // 1e40 -> float +inf dropped cleanly!
  std::vector<tkp::OctreeVertex> loaded;
  ASSERT_TRUE(st.readNodeVertices(0u, loaded));
  ASSERT_EQ(loaded.size(), 1u);
  EXPECT_FLOAT_EQ(loaded[0].x, 1.0f);
  EXPECT_FLOAT_EQ(loaded[0].scalar, 3.0f);  // NaN scalar fell back to z
  EXPECT_EQ(loaded[0].nx, 0);
  EXPECT_EQ(loaded[0].ny, 0);
  EXPECT_EQ(loaded[0].nz, 0);
  st.close();
  std::remove(ply_path.c_str());
  std::remove(out_tkoc.c_str());
}

TEST(TraversabilityTest, NegativeDimsOverheadClearanceAndHybridAStarMapFallback) {
  // 1) Negative map dimensions must throw std::invalid_argument instead of wrapping to huge alloc.
  EXPECT_THROW(tkp::TerrainMap(-1, 4, 0.5, 0.0, 0.0), std::invalid_argument);
  EXPECT_THROW(tkp::TraversabilityMap(4, -2, 0.5, 0.0, 0.0), std::invalid_argument);

  // 2) Center-cell OverheadClearanceExceeded must report finite min_overhead_clearance (not +inf!).
  tkp::TerrainMap terrain(20, 20, 0.5, 0.0, 0.0);
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 20; ++ix) {
      auto& c = terrain.at(ix, iy);
      c.valid = true;
      c.elevation = 0.0;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.surface = tkp::SurfaceClass::Asphalt;
      c.overhead_clearance = 10.0;
    }
  }
  terrain.at(10, 10).overhead_clearance = 1.15;
  tkp::VehicleModel veh;
  veh.height = 1.8;
  tkp::TraversabilityEvaluator eval;
  const auto pose_res = eval.evaluatePose(terrain, veh, 5.25, 5.25, 0.0);
  EXPECT_FALSE(pose_res.feasible);
  EXPECT_EQ(pose_res.limiting_factor, tkp::LimitingFactor::OverheadClearanceExceeded);
  EXPECT_DOUBLE_EQ(pose_res.min_overhead_clearance, 1.15);

  // 3) HybridAStarPlanner unordered_map fallback (total_states > 4M) and non-finite start/goal guard.
  terrain.at(10, 10).overhead_clearance = 10.0;
  tkp::HybridAStarOptions hopt;
  hopt.mode = tkp::HybridAStarMode::StandardBinary;
  hopt.xy_resolution = 0.02;  // 500 x 500 x 36 = 9,000,000 > 4,000,000 -> forces best_g_map!
  hopt.step_length = 0.6;
  hopt.max_expansions = 4000;
  tkp::HybridAStarPlanner planner(hopt);
  tkp::TraversabilityMap dummy_trav;

  tkp::PlanRequest req;
  req.start = {2.0, 2.0, 0.0, 1.0};
  req.goal = {7.0, 2.0, 0.0, 1.0};
  req.timeout_sec = 2.0;
  const auto plan = planner.plan(terrain, dummy_trav, veh, req);
  EXPECT_TRUE(plan.success) << plan.message;
  EXPECT_GT(plan.trajectory.size(), 2u);

  req.start.x = std::numeric_limits<double>::quiet_NaN();
  const auto bad_plan = planner.plan(terrain, dummy_trav, veh, req);
  EXPECT_FALSE(bad_plan.success);
  EXPECT_GE(bad_plan.planning_time_ms, 0.0);
}

TEST(TraversabilityTest, LargeFiniteCoordinatesAvoidFloatCastOverflow) {
  tkp::TerrainMap terrain(16, 16, 0.5, 0.0, 0.0);
  for (int iy = 0; iy < 16; ++iy) {
    for (int ix = 0; ix < 16; ++ix) {
      auto& c = terrain.at(ix, iy);
      c.valid = true;
      c.elevation = 0.0;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.surface = tkp::SurfaceClass::Asphalt;
      c.overhead_clearance = 10.0;
    }
  }
  tkp::TraversabilityEvaluator eval;
  tkp::VehicleModel veh;
  const auto trav = eval.evaluate(terrain, veh);

  // Huge finite coordinates must return false cleanly without double->int UB.
  int ix = 77;
  int iy = 88;
  for (const double huge : {1e12, -1e12, 1e30, -1e30, 1e300, -1e300}) {
    EXPECT_FALSE(terrain.worldToGrid(huge, 2.0, ix, iy));
    EXPECT_FALSE(terrain.worldToGrid(2.0, huge, ix, iy));
    EXPECT_FALSE(trav.worldToGrid(huge, 2.0, ix, iy));
    EXPECT_FALSE(trav.worldToGrid(2.0, huge, ix, iy));

    const auto pose = eval.evaluatePose(terrain, veh, huge, 2.0, 0.0);
    EXPECT_FALSE(pose.feasible);
    EXPECT_EQ(pose.limiting_factor, tkp::LimitingFactor::InvalidTerrain);

    const auto pose_y = eval.evaluatePose(terrain, veh, 2.0, huge, 0.0);
    EXPECT_FALSE(pose_y.feasible);
    EXPECT_EQ(pose_y.limiting_factor, tkp::LimitingFactor::InvalidTerrain);
  }
  EXPECT_EQ(ix, 77);
  EXPECT_EQ(iy, 88);

  // Valid center cell with huge vehicle footprint must also avoid float-cast-overflow in footprint scan.
  tkp::VehicleModel giant_veh = veh;
  giant_veh.length = 1e15;
  giant_veh.width = 1e15;
  const auto giant_pose = eval.evaluatePose(terrain, giant_veh, 4.0, 4.0, 0.3);
  EXPECT_FALSE(giant_pose.feasible);
  EXPECT_EQ(giant_pose.limiting_factor, tkp::LimitingFactor::InvalidTerrain);

  // HybridAStarPlanner with huge finite start/goal must fail cleanly without UB.
  tkp::HybridAStarPlanner planner;
  tkp::PlanRequest req;
  req.start = {1e12, 2.0, 0.0, 1.0};
  req.goal = {4.0, 4.0, 0.0, 1.0};
  req.timeout_sec = 0.5;
  const auto plan_res = planner.plan(terrain, trav, veh, req);
  EXPECT_FALSE(plan_res.success);
}

TEST(RisingPlaneGroundTest, NoGoZoneNanOptionsExtremeAspectRatioAndMultiStripScatter) {
  // Build a clean flat ground cloud with a vertical pole obstacle.
  std::vector<tkp::OctreeVertex> cloud;
  cloud.reserve(4500);
  for (int iy = 0; iy <= 60; ++iy) {
    for (int ix = 0; ix <= 60; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix) * 0.25f;
      v.y = static_cast<float>(iy) * 0.25f;
      v.z = 1.5f;
      cloud.push_back(v);
    }
  }
  for (int dx = 0; dx < 3; ++dx) {
    for (int dy = 0; dy < 3; ++dy) {
      for (float dz = 0.4f; dz <= 1.6f; dz += 0.2f) {
        tkp::OctreeVertex obs;
        obs.x = 7.5f + static_cast<float>(dx) * 0.20f;
        obs.y = 7.5f + static_cast<float>(dy) * 0.20f;
        obs.z = 1.5f + dz;
        cloud.push_back(obs);
      }
    }
  }

  tkp::RisingPlaneOptions rp_opts;
  rp_opts.num_scales = 2;
  rp_opts.tile_size_m = 4.0f;
  rp_opts.subcell_size_m = 0.50f;
  auto seg_cloud = cloud;
  const auto surf = tkp::segmentRisingRigidPlanes(seg_cloud, rp_opts);
  ASSERT_GT(surf.valid_tiles, 0u);

  // 1) NaN queries into evaluateGround / evaluateGroundWithUncertainty exercise computeTileRange NaN guard.
  const double qnan_d = std::numeric_limits<double>::quiet_NaN();
  double zg = 0.0, sig = 0.0, up90 = 0.0;
  Eigen::Vector3d ng;
  EXPECT_FALSE(surf.evaluateGround(qnan_d, 7.5, zg, ng));
  EXPECT_FALSE(surf.evaluateGround(7.5, qnan_d, zg, ng));
  EXPECT_FALSE(surf.evaluateGroundWithUncertainty(qnan_d, qnan_d, zg, ng, sig, up90));

  // 2) buildNoGoZoneMap with ALL floating-point options set to NaN must fall back to finite defaults cleanly.
  const float qnan_f = std::numeric_limits<float>::quiet_NaN();
  tkp::NoGoZoneOptions nan_opts;
  nan_opts.cell_size_m = qnan_f;
  nan_opts.max_traversable_slope_deg = qnan_f;
  nan_opts.min_obstacle_height_m = qnan_f;
  nan_opts.max_obstacle_height_m = qnan_f;
  nan_opts.noise_floor_scale = qnan_f;
  nan_opts.min_vertical_span_m = qnan_f;
  nan_opts.robot_inflation_radius_m = qnan_f;

  const auto nogo_nan = tkp::buildNoGoZoneMap(surf, cloud, nan_opts);
  EXPECT_GT(nogo_nan.width, 0);
  EXPECT_GT(nogo_nan.height, 0);
  EXPECT_TRUE(std::isfinite(nogo_nan.cell_size_m));
  EXPECT_GT(nogo_nan.traversable_cells, 0u);
  EXPECT_GT(nogo_nan.obstacle_cells, 0u);
  EXPECT_EQ(nogo_nan.inflated_cells, 0u);
  EXPECT_TRUE(std::isfinite(nogo_nan.traversable_area_m2));
  EXPECT_TRUE(std::isfinite(nogo_nan.nogo_area_m2));

  // Large finite coordinates in NoGoZoneMap::worldToGrid must return false without float-cast-overflow UB.
  int gx = 0, gy = 0;
  for (const double huge : {1e12, -1e12, 1e30, -1e30, 1e300}) {
    EXPECT_FALSE(nogo_nan.worldToGrid(huge, 7.5, gx, gy));
    EXPECT_FALSE(nogo_nan.worldToGrid(7.5, huge, gx, gy));
  }

  // 3) Extreme 1D aspect ratio (1e9 x 1.0) in buildNoGoZoneMap must cap w*h <= 4,000,000 without int overflow.
  std::vector<tkp::OctreeVertex> needle = cloud;
  tkp::OctreeVertex far_pt;
  far_pt.x = 1.0e9f;
  far_pt.y = 1.0f;
  far_pt.z = 1.5f;
  needle.push_back(far_pt);
  tkp::NoGoZoneOptions needle_opts;
  needle_opts.cell_size_m = 0.25f;
  const auto nogo_needle = tkp::buildNoGoZoneMap(surf, needle, needle_opts);
  EXPECT_GT(nogo_needle.width, 0);
  EXPECT_GT(nogo_needle.height, 0);
  const std::size_t needle_cells =
      static_cast<std::size_t>(nogo_needle.width) * static_cast<std::size_t>(nogo_needle.height);
  EXPECT_LE(needle_cells, 4000000u);
  EXPECT_TRUE(std::isfinite(nogo_needle.cell_size_m));

  // 4) High-cell-count multi-strip parallel scatter (> 262,144 cells and > 16M cell*threads when multi-threaded)
  //    must match single-threaded execution with 0.00% deviation.
  std::vector<tkp::OctreeVertex> wide_cloud;
  wide_cloud.reserve(37000);
  // 192 x 192 = 36,864 points (>= 32,768 threshold) spanning 400m x 400m at h = 0.25m -> 2,563,201 cells!
  // At 8 threads: 2.56M * 8 = 20.5M > 16M kMaxHistEntries -> exercises multi-strip parallel scatter!
  for (int iy = 0; iy < 192; ++iy) {
    for (int ix = 0; ix < 192; ++ix) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix) * (400.0f / 191.0f);
      v.y = static_cast<float>(iy) * (400.0f / 191.0f);
      v.z = 2.0f + 0.03f * v.x - 0.02f * v.y;
      wide_cloud.push_back(v);
    }
  }
  tkp::RisingPlaneOptions strip_opts;
  strip_opts.num_scales = 1;
  strip_opts.tile_size_m = 20.0f;
  strip_opts.subcell_size_m = 0.25f;
  strip_opts.raw_point_polish = false;

  auto c_mt = wide_cloud;
  const auto r_mt = tkp::segmentRisingRigidPlanes(c_mt, strip_opts);
  ASSERT_GT(r_mt.valid_tiles, 50u);
  ASSERT_EQ(r_mt.ground_points, wide_cloud.size());

  tkp::RisingPlaneResult r_st;
  auto c_st = wide_cloud;
#ifdef _OPENMP
#pragma omp parallel num_threads(2)
#endif
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    if (tid == 0) {
      r_st = tkp::segmentRisingRigidPlanes(c_st, strip_opts);
    }
  }
  EXPECT_EQ(r_mt.valid_tiles, r_st.valid_tiles);
  EXPECT_EQ(r_mt.bridged_tiles, r_st.bridged_tiles);
  EXPECT_EQ(r_mt.ground_points, r_st.ground_points);
  EXPECT_EQ(r_mt.obstacle_points, r_st.obstacle_points);
  EXPECT_DOUBLE_EQ(r_mt.mean_slope_deg, r_st.mean_slope_deg);
  EXPECT_DOUBLE_EQ(r_mt.mean_contact_rms_m, r_st.mean_contact_rms_m);
}

TEST(RisingPlaneGroundTest, BlendedMeshAndSiblingFloatCastOverflowGuards) {
  // 1) buildRisingBlendedGroundMesh with extreme 1D aspect ratio (1e9 x 1.0) & NaN step/jump
  //    must cap vertices <= 350,000 without int overflow or std::length_error.
  tkp::RisingPlaneResult rp;
  rp.valid_tiles = 2;
  rp.tiles_x = 2;
  rp.tiles_y = 1;
  rp.grid_x0 = 0.0;
  rp.grid_y0 = 0.0;
  rp.tile_size_m = 4.0;
  rp.stride_m = 2.0;
  rp.tiles.resize(2);
  rp.tiles[0].valid = true;
  rp.tiles[0].cx = 2.0;
  rp.tiles[0].cy = 0.5;
  rp.tiles[0].half_size = 2.0;
  rp.tiles[0].active_xmin = 0.0f;
  rp.tiles[0].active_xmax = 1.0f;
  rp.tiles[0].active_ymin = 0.0f;
  rp.tiles[0].active_ymax = 1.0f;
  rp.tiles[1].valid = true;
  rp.tiles[1].cx = 1.0e9;
  rp.tiles[1].cy = 0.5;
  rp.tiles[1].half_size = 2.0;
  rp.tiles[1].active_xmin = 1.0e9f - 1.0f;
  rp.tiles[1].active_xmax = 1.0e9f;
  rp.tiles[1].active_ymin = 0.0f;
  rp.tiles[1].active_ymax = 1.0f;

  const auto mesh_1d = tkp::buildRisingBlendedGroundMesh(rp, 0.25f, 1.0f);
  EXPECT_LE(mesh_1d.vertices.size(), 350000u);

  const float qnan_f = std::numeric_limits<float>::quiet_NaN();
  const float pinf_f = std::numeric_limits<float>::infinity();
  const auto mesh_nan = tkp::buildRisingBlendedGroundMesh(rp, qnan_f, qnan_f);
  EXPECT_LE(mesh_nan.vertices.size(), 350000u);

  // 2) segmentRisingRigidPlanes with NaN options and extreme 1e11 x 1.0 needle cloud.
  std::vector<tkp::OctreeVertex> huge_needle;
  for (int i = 0; i < 8; ++i) {
    tkp::OctreeVertex v;
    v.x = static_cast<float>(i) * 2.0e10f;
    v.y = 0.5f * static_cast<float>(i & 1);
    v.z = 1.0f;
    huge_needle.push_back(v);
  }
  tkp::RisingPlaneOptions nan_rp_opts;
  nan_rp_opts.num_scales = 2;
  nan_rp_opts.overlap_ratio = qnan_f;
  nan_rp_opts.max_slope_deg = qnan_f;
  nan_rp_opts.tile_size_m = qnan_f;
  nan_rp_opts.subcell_size_m = qnan_f;
  nan_rp_opts.blend_lower_sigma_m = qnan_f;
  nan_rp_opts.pyramid_corridor_factor = qnan_f;
  nan_rp_opts.subcell_cluster_band_m = qnan_f;
  nan_rp_opts.subcell_sat_points = qnan_f;
  const auto rp_needle = tkp::segmentRisingRigidPlanes(huge_needle, nan_rp_opts);
  EXPECT_LE(static_cast<std::size_t>(rp_needle.tiles_x) * static_cast<std::size_t>(rp_needle.tiles_y), 1000000u);

  // 3) buildNoGoZoneMap with +/-Inf options, non-positive cell_size_m, and huge noise_floor_scale.
  std::vector<tkp::OctreeVertex> small_box(2);
  small_box[0].x = 0.2f; small_box[0].y = 0.2f; small_box[0].z = 0.0f;
  small_box[1].x = 0.9f; small_box[1].y = 0.9f; small_box[1].z = 0.0f;
  tkp::NoGoZoneOptions inf_ng;
  inf_ng.cell_size_m = -1.0f;
  inf_ng.max_traversable_slope_deg = pinf_f;
  inf_ng.min_obstacle_height_m = -pinf_f;
  inf_ng.max_obstacle_height_m = pinf_f;
  inf_ng.noise_floor_scale = 3.0e38f;
  inf_ng.min_vertical_span_m = pinf_f;
  inf_ng.robot_inflation_radius_m = pinf_f;
  inf_ng.use_adaptive_noise_floor = true;
  rp.tiles[0].ground_upper_90_m = 2.0f;
  rp.tiles[0].support_ratio = 1.0f;
  const auto ng_inf = tkp::buildNoGoZoneMap(rp, small_box, inf_ng);
  EXPECT_GT(ng_inf.width, 0);
  EXPECT_TRUE(std::isfinite(ng_inf.cell_size_m));

  // 4) OrthoBevStack::worldToPixel, voxelDownsample, estimateNormals, segmentEuclideanClusters,
  //    growDrivableGroundFromSeeds, and auditTrajectory with huge finite coordinates (1e12).
  tkp::OrthoBevStack bev;
  bev.width = 10;
  bev.height = 10;
  bev.gsd_m = 0.25f;
  bev.origin_x = 0.0f;
  bev.origin_y = 0.0f;
  bev.valid.assign(100, 1u);
  int ix = 0, iy = 0;
  for (const float huge : {1e12f, -1e12f, 1e30f, -1e30f, qnan_f, pinf_f}) {
    EXPECT_FALSE(bev.worldToPixel(huge, 1.0f, ix, iy));
    EXPECT_FALSE(bev.worldToPixel(1.0f, huge, ix, iy));
  }

  std::vector<tkp::OctreeVertex> huge_pts(2);
  huge_pts[0].x = 1e12f; huge_pts[0].y = -1e12f; huge_pts[0].z = 0.0f;
  huge_pts[1].x = 1.0f;  huge_pts[1].y = 1.0f;   huge_pts[1].z = 0.0f;
  const auto ds = tkp::voxelDownsample(huge_pts, 0.25f);
  EXPECT_EQ(ds.size(), 1u);
  auto norm_pts = huge_pts;
  tkp::estimateNormals3D(norm_pts, 0.5f);
  auto clus_pts = huge_pts;
  EXPECT_EQ(tkp::segmentEuclideanClusters(clus_pts, 0.5f, 1u, false), 1);
  auto grow_pts = huge_pts;
  const std::vector<Eigen::Vector3f> huge_seeds = {Eigen::Vector3f(1e12f, 0.0f, 0.0f)};
  const auto gr = tkp::growDrivableGroundFromSeeds(
      grow_pts, huge_seeds, true, Eigen::Vector3f(1e12f, 0.0f, 0.0f));
  EXPECT_EQ(gr.reachable_surfels, 0u);

  tkp::TerrainMap tm(4, 4, 0.5, 0.0, 0.0);
  tkp::VehicleModel vm;
  tkp::TraversabilityEvaluator ev;
  const std::vector<tkp::StateSE2> huge_traj = {
      {0.0, 0.0, 0.0, 1.0},
      {1e12, 0.0, 0.0, 1.0},
      {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0}};
  const auto audit = tkp::auditTrajectory(tm, vm, ev, huge_traj, 0.5);
  EXPECT_LE(audit.total_poses, 200005u);

  // 5) OctreeStore coincident points with huge max_depth must stop cleanly on half <= 1e-6f.
  std::vector<tkp::OctreeVertex> dup(8);
  for (auto& v : dup) { v.x = 1.0f; v.y = 2.0f; v.z = 3.0f; }
  const std::string dup_tkoc =
      (std::filesystem::temp_directory_path() / "tkp_test_coincident_depth.tkoc").string();
  tkp::OctreeBuildConfig deep_cfg;
  deep_cfg.max_points_per_node = 1u;
  deep_cfg.max_depth = 1000u;
  ASSERT_TRUE(tkp::OctreeStore::buildFromVertices(dup, dup_tkoc, 0.0, 0.0, 0.0, deep_cfg));
  tkp::OctreeStore dup_store;
  ASSERT_TRUE(dup_store.open(dup_tkoc));
  EXPECT_EQ(dup_store.header().total_points, 8u);
  EXPECT_LT(dup_store.header().max_depth, 30u);
  dup_store.close();
  std::remove(dup_tkoc.c_str());
}

TEST(StudioPresetStoreTest, DefaultsCrudYamlRoundTripAndCorruptRecovery) {
  auto store = tkp::studio::PresetStore::makeDefaults();
  for (const std::string op : {"roi", "voxel", "rising_planes", "height_band", "nogo", "planning"}) {
    const auto& list = store.presetsFor(op);
    EXPECT_GE(list.size(), 3u) << "Missing built-in presets for " << op;
    EXPECT_LE(list.size(), 5u) << "Too many built-in presets for " << op;
    for (const auto& p : list) {
      EXPECT_FALSE(p.name.empty());
    }
  }

  // Update existing preset (also verify NaN number is sanitized out).
  tkp::studio::ToolPreset edited = store.presetsFor("rising_planes")[0];
  edited.ints["scales"] = 4;
  edited.numbers["tile_m"] = 2.5;
  edited.numbers["bad_nan"] = std::numeric_limits<double>::quiet_NaN();
  edited.flags["ground_mesh"] = true;
  ASSERT_TRUE(store.updatePreset("rising_planes", 0u, edited));
  EXPECT_EQ(store.presetsFor("rising_planes")[0].getInt("scales", 0), 4);
  EXPECT_DOUBLE_EQ(store.presetsFor("rising_planes")[0].getNumber("tile_m", 0.0), 2.5);
  EXPECT_DOUBLE_EQ(store.presetsFor("rising_planes")[0].getNumber("bad_nan", -1.0), -1.0);
  EXPECT_TRUE(store.presetsFor("rising_planes")[0].getFlag("ground_mesh", false));

  // Add, rename, and save to YAML atomically.
  tkp::studio::ToolPreset custom;
  custom.name = "  My Custom Gravel  ";
  custom.numbers["cell_m"] = 0.18;
  custom.ints["min_pts"] = 5;
  custom.flags["adaptive"] = true;
  ASSERT_TRUE(store.addPreset("nogo", custom));
  const std::size_t new_idx = store.presetsFor("nogo").size() - 1u;
  EXPECT_EQ(store.presetsFor("nogo")[new_idx].name, "My Custom Gravel");
  ASSERT_TRUE(store.renamePreset("nogo", new_idx, "Gravel Tuned"));
  EXPECT_FALSE(store.renamePreset("nogo", new_idx, "   "));

  const std::string yaml_path =
      (std::filesystem::temp_directory_path() / "tkp_test_presets.yaml").string();
  ASSERT_TRUE(store.saveToYaml(yaml_path));

  auto reloaded = tkp::studio::PresetStore::makeDefaults();
  ASSERT_TRUE(reloaded.loadFromYaml(yaml_path));
  EXPECT_EQ(reloaded.presetsFor("rising_planes")[0].getInt("scales", 0), 4);
  EXPECT_DOUBLE_EQ(reloaded.presetsFor("rising_planes")[0].getNumber("tile_m", 0.0), 2.5);
  ASSERT_EQ(reloaded.presetsFor("nogo").size(), store.presetsFor("nogo").size());
  EXPECT_EQ(reloaded.presetsFor("nogo")[new_idx].name, "Gravel Tuned");
  EXPECT_DOUBLE_EQ(reloaded.presetsFor("nogo")[new_idx].getNumber("cell_m", 0.0), 0.18);
  EXPECT_EQ(reloaded.presetsFor("nogo")[new_idx].getInt("min_pts", 0), 5);

  // Deleting down to 1 preset is allowed; deleting the final remaining preset must be rejected.
  while (reloaded.presetsFor("voxel").size() > 1u) {
    ASSERT_TRUE(reloaded.deletePreset("voxel", 0u));
  }
  EXPECT_FALSE(reloaded.deletePreset("voxel", 0u));
  EXPECT_EQ(reloaded.presetsFor("voxel").size(), 1u);

  // Resetting restores built-in defaults cleanly.
  reloaded.resetOperationToDefaults("voxel");
  EXPECT_EQ(reloaded.presetsFor("voxel").size(), 4u);

  // Corrupt YAML must fail cleanly without losing built-in defaults.
  {
    std::ofstream bad(yaml_path, std::ios::out | std::ios::trunc);
    bad << "presets: [not: valid: yaml\n";
  }
  auto guarded = tkp::studio::PresetStore::makeDefaults();
  EXPECT_FALSE(guarded.loadFromYaml(yaml_path));
  EXPECT_EQ(guarded.presetsFor("rising_planes").size(), 5u);

  std::remove(yaml_path.c_str());
}

TEST(VehicleLibraryTest, FiveCoreArchetypesImmutableVariationsPersistAndKinematicsExact) {
  auto lib = tkp::VehicleLibrary::makeWithCoreArchetypes();
  ASSERT_EQ(lib.coreCount(), 5u);
  ASSERT_EQ(lib.size(), 5u);

  const std::vector<std::string> expected_names = {
      "Motorcycle", "AGV", "Passenger Car", "Jeep", "Truck"};
  const std::vector<std::string> expected_types = {
      "motorcycle", "agv", "passenger_car", "jeep", "truck"};
  for (std::size_t i = 0; i < 5u; ++i) {
    EXPECT_TRUE(lib.isCoreIndex(i));
    EXPECT_TRUE(lib.vehicles()[i].is_builtin);
    EXPECT_EQ(lib.vehicles()[i].name, expected_names[i]);
    EXPECT_EQ(lib.vehicles()[i].base_type, expected_types[i]);
  }

  // Verify kinematics: Motorcycle active roll balance, AGV 0-turn skid-steer, Ackermann R = WB / tan(delta).
  const auto& moto = lib.vehicles()[0];
  EXPECT_TRUE(moto.active_roll_balance);
  EXPECT_NEAR(moto.effectiveRollLimitRad(), moto.maxRollRad(), 1e-12);
  EXPECT_NEAR(moto.min_turning_radius,
              moto.wheelbase / std::tan(moto.max_steering_angle_deg * kPi / 180.0), 1e-9);

  const auto& agv = lib.vehicles()[1];
  EXPECT_EQ(agv.locomotion, tkp::LocomotionType::TrackedSkidSteer);
  EXPECT_DOUBLE_EQ(agv.min_turning_radius, 0.0);

  for (const std::size_t idx : {2u, 3u, 4u}) {
    const auto& v = lib.vehicles()[idx];
    EXPECT_FALSE(v.active_roll_balance);
    EXPECT_NEAR(v.min_turning_radius,
                v.wheelbase / std::tan(v.max_steering_angle_deg * kPi / 180.0), 1e-9);
  }

  // Core archetypes MUST NOT be overwritten, renamed, or deleted.
  for (std::size_t i = 0; i < 5u; ++i) {
    tkp::VehicleModel hack = lib.vehicles()[i];
    hack.length = 9.99;
    EXPECT_FALSE(lib.updateUserVariation(i, hack));
    EXPECT_FALSE(lib.renameUserVariation(i, "Overwritten_" + std::to_string(i)));
    EXPECT_FALSE(lib.deleteUserVariation(i));
  }
  // Core names are reserved case-insensitively.
  tkp::VehicleModel dup_core = lib.vehicles()[3];
  dup_core.name = "  jEeP ";
  EXPECT_FALSE(lib.addVariation(dup_core));

  // Modifying Jeep -> save as a new variation succeeds and leaves core Jeep untouched.
  tkp::VehicleModel jeep_var = lib.vehicles()[3];
  const double orig_jeep_pitch = lib.vehicles()[3].max_pitch_deg;
  jeep_var.name = lib.suggestVariationName("Jeep");
  jeep_var.max_pitch_deg = 33.0;
  jeep_var.max_roll_deg = 25.0;
  jeep_var.max_steering_angle_deg = 36.0;
  jeep_var.syncTurningRadiusFromSteering();
  std::size_t var_idx = 0;
  ASSERT_TRUE(lib.addVariation(jeep_var, &var_idx));
  ASSERT_EQ(var_idx, 5u);
  EXPECT_FALSE(lib.isCoreIndex(var_idx));
  EXPECT_DOUBLE_EQ(lib.vehicles()[3].max_pitch_deg, orig_jeep_pitch);
  EXPECT_DOUBLE_EQ(lib.vehicles()[var_idx].max_pitch_deg, 33.0);

  // User variations CAN be updated, renamed, persisted to YAML, reloaded, and deleted.
  jeep_var.ground_clearance = 0.36;
  EXPECT_TRUE(lib.updateUserVariation(var_idx, jeep_var));
  EXPECT_TRUE(lib.renameUserVariation(var_idx, "Jeep Expedition 36cm"));
  EXPECT_FALSE(lib.renameUserVariation(var_idx, "Truck"));  // Cannot collide with core

  const std::string yaml_path =
      (std::filesystem::temp_directory_path() / "tkp_test_vehicle_library.yaml").string();
  ASSERT_TRUE(lib.saveUserVariationsToYaml(yaml_path));

  // Reloading preserves all 5 locked core types + custom variation.
  auto reloaded = tkp::VehicleLibrary::makeWithCoreArchetypes();
  ASSERT_TRUE(reloaded.loadUserVariationsFromYaml(yaml_path));
  ASSERT_EQ(reloaded.size(), 6u);
  EXPECT_EQ(reloaded.vehicles()[5].name, "Jeep Expedition 36cm");
  EXPECT_EQ(reloaded.vehicles()[5].base_type, "jeep");
  EXPECT_DOUBLE_EQ(reloaded.vehicles()[5].ground_clearance, 0.36);
  EXPECT_DOUBLE_EQ(reloaded.vehicles()[5].max_steering_angle_deg, 36.0);
  EXPECT_NEAR(reloaded.vehicles()[5].min_turning_radius,
              reloaded.vehicles()[5].wheelbase / std::tan(36.0 * kPi / 180.0), 1e-9);

  // A malicious YAML attempting to shadow "Truck" must be ignored while core Truck remains intact.
  {
    std::ofstream ofs(yaml_path, std::ios::out | std::ios::trunc);
    ofs << "version: 1\nvehicles:\n"
        << "  - name: Truck\n    length: 1.0\n"
        << "  - name: Tiny Rover\n    base_type: agv\n    locomotion: tracked_skid_steer\n"
        << "    length: 0.9\n    width: 0.6\n    height: 0.45\n";
  }
  auto guarded = tkp::VehicleLibrary::makeWithCoreArchetypes();
  ASSERT_TRUE(guarded.loadUserVariationsFromYaml(yaml_path));
  ASSERT_EQ(guarded.size(), 6u);
  EXPECT_DOUBLE_EQ(guarded.vehicles()[4].length, 9.20);  // Core Truck untouched
  EXPECT_EQ(guarded.vehicles()[5].name, "Tiny Rover");
  EXPECT_TRUE(guarded.deleteUserVariation(5u));
  EXPECT_EQ(guarded.size(), 5u);

  std::remove(yaml_path.c_str());
}

TEST(RisingSurfacePlanningTest, BuildsTerrainMapAndDifferentiatesFiveCoreVehicles) {
  // 52 m x 36 m synthetic corridor:
  //   - Smooth ground with a gentle 6 deg hill along X on x in [0, 52], y in [0, 36]
  //   - Solid divider wall at x in [24, 27] with TWO openings:
  //       (a) Direct shortcut opening at y in [6, 14] with a LOW 2.45 m overhead bridge/canopy!
  //           -> Motorcycle (1.25m), AGV (0.65m), Passenger Car (1.48m), Jeep (1.88m) PASS under it.
  //           -> Truck (3.65m) hits OverheadClearanceExceeded and MUST detour!
  //       (b) Open-sky tall detour opening at y in [23, 33] (10 m wide, no canopy)
  //           -> Truck takes the longer open detour with 100% physical feasibility!
  //   - Single stray noise point at (12, 10, z+0.9) that must be rejected by cluster pruning.
  std::vector<tkp::OctreeVertex> cloud;
  cloud.reserve(40000);
  const double ramp_tan = std::tan(6.0 * kPi / 180.0);

  for (float y = 0.0f; y <= 36.0f; y += 0.35f) {
    for (float x = 0.0f; x <= 52.0f; x += 0.35f) {
      const float zg = static_cast<float>(1.0 + ramp_tan * static_cast<double>(x));
      tkp::OctreeVertex g;
      g.x = x;
      g.y = y;
      g.z = zg;
      cloud.push_back(g);

      const bool in_wall_x = (x >= 24.5f && x <= 26.5f);
      const bool in_low_gate = (y >= 6.0f && y <= 14.0f);
      const bool in_open_gate = (y >= 23.0f && y <= 33.0f);

      if (in_wall_x && !in_low_gate && !in_open_gate) {
        // Solid wall pillar
        for (float dz = 0.40f; dz <= 1.85f; dz += 0.35f) {
          tkp::OctreeVertex w;
          w.x = x;
          w.y = y;
          w.z = zg + dz;
          cloud.push_back(w);
        }
      } else if (x >= 23.5f && x <= 27.5f && in_low_gate) {
        // Low 2.45 m overhead bridge deck / low canopy
        for (float dz = 2.45f; dz <= 2.95f; dz += 0.25f) {
          tkp::OctreeVertex br;
          br.x = x;
          br.y = y;
          br.z = zg + dz;
          cloud.push_back(br);
        }
      }
    }
  }
  // Inject isolated 1-point noise fleck on open road that cluster pruning must ignore.
  tkp::OctreeVertex fleck;
  fleck.x = 12.0f;
  fleck.y = 10.0f;
  fleck.z = static_cast<float>(1.0 + ramp_tan * 12.0 + 0.90);
  cloud.push_back(fleck);

  tkp::RisingPlaneOptions rpopts;
  rpopts.num_scales = 3;
  rpopts.tile_size_m = 4.0f;
  rpopts.subcell_size_m = 0.50f;
  rpopts.recenter_ground_mode = true;
  auto surf_pts = cloud;
  const auto surf = tkp::segmentRisingRigidPlanes(surf_pts, rpopts);
  ASSERT_GT(surf.valid_tiles, 50u);

  tkp::RisingTerrainMapOptions rtopts;
  rtopts.resolution_m = 0.50;
  rtopts.vertical_obstacle_max_m = 2.00;
  rtopts.max_overhead_check_m = 5.00;
  const tkp::TerrainMap tmap = tkp::buildTerrainMapFromRisingSurface(surf, cloud, rtopts);
  ASSERT_GT(tmap.width(), 80);
  ASSERT_GT(tmap.height(), 50);

  // Verify exact bridge geometry in TerrainMap:
  // 1) Smooth 6 deg ramp cell has slope ~6 deg, slope-compensated step_height ~0, no obstacle.
  int ix = 0, iy = 0;
  ASSERT_TRUE(tmap.worldToGrid(12.0, 10.0, ix, iy));
  EXPECT_TRUE(tmap.at(ix, iy).valid);
  EXPECT_FALSE(tmap.at(ix, iy).has_vertical_obstacle);  // 1-point noise fleck pruned!
  EXPECT_NEAR(tmap.at(ix, iy).slope_rad * 180.0 / kPi, 6.0, 1.5);
  EXPECT_LT(tmap.at(ix, iy).step_height, 0.05);
  EXPECT_EQ(tmap.at(ix, iy).surface, tkp::SurfaceClass::Asphalt);

  // 2) Low bridge cell at (25.5, 10.0) has overhead_clearance ~2.45 m and NO vertical obstacle.
  ASSERT_TRUE(tmap.worldToGrid(25.5, 10.0, ix, iy));
  EXPECT_TRUE(tmap.at(ix, iy).valid);
  EXPECT_FALSE(tmap.at(ix, iy).has_vertical_obstacle);
  EXPECT_NEAR(tmap.at(ix, iy).overhead_clearance, 2.45, 0.25);

  // 3) Solid divider pillar at (25.5, 18.5) is a verified vertical obstacle.
  ASSERT_TRUE(tmap.worldToGrid(25.5, 18.5, ix, iy));
  EXPECT_TRUE(tmap.at(ix, iy).has_vertical_obstacle);

  // 4) Plan all 5 core vehicles across the same Start (8, 10, 0 deg) -> Goal (44, 10, 0 deg).
  const auto vehicles = tkp::VehicleLibrary::coreArchetypes();
  ASSERT_EQ(vehicles.size(), 5u);
  const tkp::TraversabilityEvaluator eval;

  // Truck must fail directly under the 2.45 m bridge with OverheadClearanceExceeded.
  const auto truck_under = eval.evaluatePose(tmap, vehicles[4], 25.5, 10.0, 0.0);
  EXPECT_FALSE(truck_under.feasible);
  EXPECT_EQ(truck_under.limiting_factor, tkp::LimitingFactor::OverheadClearanceExceeded);

  tkp::PlanRequest req;
  req.start = {8.0, 10.0, 0.0, 0.0};
  req.goal = {44.0, 10.0, 0.0, 0.0};
  req.timeout_sec = 8.0;

  std::array<double, 5> lengths{};
  for (std::size_t i = 0; i < 5u; ++i) {
    const auto& veh = vehicles[i];
    const auto dummy_trav = eval.evaluate(tmap, veh);
    tkp::HybridAStarOptions hopts;
    hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
    hopts.xy_resolution = 0.50;
    hopts.step_length = std::clamp(std::max(1.1, 0.45 * veh.wheelbase), 0.95, 1.85);
    hopts.collision_substeps = 5;
    const tkp::HybridAStarPlanner planner(hopts);
    const auto pr = planner.plan(tmap, dummy_trav, veh, req);
    ASSERT_TRUE(pr.success) << "Failed for " << veh.name << ": " << pr.message;
    const auto aud = tkp::auditTrajectory(tmap, veh, eval, pr.trajectory);
    EXPECT_DOUBLE_EQ(aud.feasible_ratio, 1.0) << "Infeasible pose for " << veh.name;
    lengths[i] = aud.path_length_m;
  }

  // Motorcycle, AGV, Passenger Car, and Jeep go straight under the 2.45 m bridge (~36 m),
  // whereas Truck (3.65 m tall) MUST detour north through the open gate (> 48 m)!
  for (std::size_t i = 0; i < 4u; ++i) {
    EXPECT_LT(lengths[i], 42.0) << vehicles[i].name << " should pass under 2.45 m bridge";
  }
  EXPECT_GT(lengths[4], 48.0) << "Truck (3.65 m) must detour around 2.45 m low bridge";
}

TEST(StudioSessionAndRecipeStoreTest, SessionRoundTripRecentFilesAndRecipeCrud) {
  const std::string sess_path =
      (std::filesystem::temp_directory_path() / "tkp_test_studio_session.yaml").string();
  const std::string rec_path =
      (std::filesystem::temp_directory_path() / "tkp_test_studio_recipes.yaml").string();

  // 1) SessionState recent files: dedup, most-recent-first, cap at 10, remove, clear.
  tkp::studio::SessionState sess;
  sess.theme_mode = 1;
  sess.active_tool = 11;
  sess.window_width = 1920;
  sess.window_height = 1080;
  sess.window_maximized = true;
  sess.recipe_dialog_width = 1480;
  sess.recipe_dialog_height = 840;
  sess.recipe_dialog_maximized = true;
  sess.viewport_bg = {0.24f, 0.27f, 0.32f};
  sess.display.ints["color_mode"] = 4;
  sess.display.numbers["point_size"] = 3.5;
  sess.display.flags["edl_enabled"] = false;
  sess.tool_params["rising_planes"].ints["scales"] = 4;
  sess.tool_params["rising_planes"].numbers["lift"] = 0.18;
  sess.tool_params["planning"].strings["vehicle"] = "Truck";
  sess.tool_params["planning"].ints["path_style"] = 2;

  for (int i = 0; i < 12; ++i) {
    sess.addRecentFile("/tmp/tkp_recent_map_" + std::to_string(i) + ".tkoc");
  }
  EXPECT_EQ(sess.recent_files.size(), tkp::studio::SessionState::kMaxRecentFiles);
  EXPECT_EQ(sess.recent_files.front(), "/tmp/tkp_recent_map_11.tkoc");
  // Re-adding an existing entry moves it to index 0 without creating a duplicate.
  sess.addRecentFile("/tmp/tkp_recent_map_5.tkoc");
  EXPECT_EQ(sess.recent_files.size(), tkp::studio::SessionState::kMaxRecentFiles);
  EXPECT_EQ(sess.recent_files.front(), "/tmp/tkp_recent_map_5.tkoc");

  ASSERT_TRUE(sess.saveToYaml(sess_path));
  tkp::studio::SessionState loaded;
  ASSERT_TRUE(loaded.loadFromYaml(sess_path));
  EXPECT_EQ(loaded.theme_mode, 1);
  EXPECT_EQ(loaded.active_tool, 11);
  EXPECT_EQ(loaded.window_width, 1920);
  EXPECT_EQ(loaded.window_height, 1080);
  EXPECT_TRUE(loaded.window_maximized);
  EXPECT_EQ(loaded.recipe_dialog_width, 1480);
  EXPECT_EQ(loaded.recipe_dialog_height, 840);
  EXPECT_TRUE(loaded.recipe_dialog_maximized);
  EXPECT_NEAR(loaded.viewport_bg[0], 0.24f, 1e-4f);
  EXPECT_EQ(loaded.display.getInt("color_mode", 0), 4);
  EXPECT_DOUBLE_EQ(loaded.display.getNumber("point_size", 0.0), 3.5);
  EXPECT_FALSE(loaded.display.getFlag("edl_enabled", true));
  EXPECT_EQ(loaded.tool_params.at("rising_planes").getInt("scales", 0), 4);
  EXPECT_DOUBLE_EQ(loaded.tool_params.at("rising_planes").getNumber("lift", 0.0), 0.18);
  EXPECT_EQ(loaded.tool_params.at("planning").getString("vehicle", ""), "Truck");
  EXPECT_EQ(loaded.tool_params.at("planning").getInt("path_style", 0), 2);
  EXPECT_EQ(loaded.recent_files.size(), tkp::studio::SessionState::kMaxRecentFiles);
  EXPECT_EQ(loaded.recent_files.front(), "/tmp/tkp_recent_map_5.tkoc");

  loaded.removeRecentFile("/tmp/tkp_recent_map_5.tkoc");
  EXPECT_EQ(loaded.recent_files.size(), 9u);
  loaded.clearRecentFiles();
  EXPECT_TRUE(loaded.recent_files.empty());

  // Corrupt session YAML must fail cleanly without throwing.
  {
    std::ofstream ofs(sess_path, std::ios::out | std::ios::trunc);
    ofs << ":::not_valid_yaml: [[[[\n";
  }
  EXPECT_FALSE(loaded.loadFromYaml(sess_path));

  // 2) RecipeStore defaults, CRUD, summaries, YAML round-trip, and corrupt-file resilience.
  auto rstore = tkp::studio::RecipeStore::makeDefaults();
  ASSERT_EQ(rstore.size(), 4u);
  for (const auto& op : tkp::studio::RecipeStore::supportedStepKeys()) {
    const auto st = tkp::studio::RecipeStore::makeDefaultStep(op);
    EXPECT_EQ(st.op_key, op);
    EXPECT_FALSE(tkp::studio::RecipeStore::stepDisplayTitle(op).empty());
    EXPECT_FALSE(tkp::studio::RecipeStore::summarizeStep(st).empty());
  }

  tkp::studio::PipelineRecipe custom;
  custom.name = "My Off-Road Recipe";
  custom.description = "ROI + Voxel + Rising Planes + Planning";
  custom.steps.push_back(tkp::studio::RecipeStore::makeDefaultStep("roi"));
  custom.steps.push_back(tkp::studio::RecipeStore::makeDefaultStep("voxel"));
  auto rp_st = tkp::studio::RecipeStore::makeDefaultStep("rising_planes");
  rp_st.params.numbers["lift"] = 0.16;
  custom.steps.push_back(rp_st);
  auto pl_st = tkp::studio::RecipeStore::makeDefaultStep("planning");
  pl_st.enabled = false;
  custom.steps.push_back(pl_st);

  std::size_t new_idx = 0;
  ASSERT_TRUE(rstore.addRecipe(custom, &new_idx));
  EXPECT_EQ(new_idx, 4u);
  EXPECT_FALSE(rstore.addRecipe(custom));  // Duplicate name rejected
  EXPECT_TRUE(rstore.renameRecipe(new_idx, "Off-Road Custom v2"));
  EXPECT_FALSE(rstore.renameRecipe(new_idx, rstore.recipes()[0].name));

  ASSERT_TRUE(rstore.saveToYaml(rec_path));
  auto rloaded = tkp::studio::RecipeStore::makeDefaults();
  ASSERT_TRUE(rloaded.loadFromYaml(rec_path));
  ASSERT_EQ(rloaded.size(), 5u);
  EXPECT_EQ(rloaded.recipes()[4].name, "Off-Road Custom v2");
  ASSERT_EQ(rloaded.recipes()[4].steps.size(), 4u);
  EXPECT_DOUBLE_EQ(rloaded.recipes()[4].steps[2].params.getNumber("lift", 0.0), 0.16);
  EXPECT_FALSE(rloaded.recipes()[4].steps[3].enabled);

  EXPECT_TRUE(rloaded.deleteRecipe(4u));
  EXPECT_EQ(rloaded.size(), 4u);
  rloaded.resetToDefaults();
  EXPECT_EQ(rloaded.size(), 4u);

  {
    std::ofstream ofs(rec_path, std::ios::out | std::ios::trunc);
    ofs << "recipes: [broken\n";
  }
  EXPECT_FALSE(rloaded.loadFromYaml(rec_path));

  std::remove(sess_path.c_str());
  std::remove(rec_path.c_str());
}

TEST(TypedPipelineDagConstraintsTest, EnforcesMultiIoTypesCyclesConditionalOutputsAndTopoOrder) {
  using namespace tkp::studio;

  // 1) All 4 built-in starter recipes are valid typed DAGs with explicit port wiring.
  const auto defaults = RecipeStore::makeDefaults();
  ASSERT_EQ(defaults.size(), 4u);
  for (const auto& r : defaults.recipes()) {
    const auto val = RecipeStore::validateRecipe(r);
    EXPECT_TRUE(val.valid) << "Starter recipe '" << r.name << "' invalid: " << val.summary();
    EXPECT_EQ(val.execution_order_ids.size(), r.steps.size());
  }

  // Verify Recipe #3 (Urban Branching) wires BOTH #3 Height Band AND #4 No-Go to #2 Rising Planes'
  // full cloud + surface (NOT #3's sliced cloud into #4!).
  const auto& branch_rec = defaults.recipes()[2];
  ASSERT_EQ(branch_rec.steps.size(), 4u);
  EXPECT_EQ(branch_rec.steps[2].inputs.at("cloud"), (PortRef{2, "cloud"}));
  EXPECT_EQ(branch_rec.steps[2].inputs.at("surface"), (PortRef{2, "surface"}));
  EXPECT_EQ(branch_rec.steps[3].inputs.at("cloud"), (PortRef{2, "cloud"}));
  EXPECT_EQ(branch_rec.steps[3].inputs.at("surface"), (PortRef{2, "surface"}));

  // Verify Recipe #4 converges 3 typed inputs into TerraKin Plan (#2.cloud, #2.surface, #3.nogo_map).
  const auto& conv_rec = defaults.recipes()[3];
  ASSERT_EQ(conv_rec.steps.size(), 4u);
  EXPECT_EQ(conv_rec.steps[3].inputs.at("cloud"), (PortRef{2, "cloud"}));
  EXPECT_EQ(conv_rec.steps[3].inputs.at("surface"), (PortRef{2, "surface"}));
  EXPECT_EQ(conv_rec.steps[3].inputs.at("nogo_map"), (PortRef{3, "nogo_map"}));

  // 2) Multi-output fan-out from No-Go: obstacle_cloud -> Voxel (#5), nogo_map -> Planning (#6).
  PipelineRecipe dag;
  dag.name = "Branching Multi-IO";
  auto s1 = RecipeStore::makeDefaultStep("roi");          s1.id = 1;
  auto s2 = RecipeStore::makeDefaultStep("rising_planes"); s2.id = 2;
  auto s3 = RecipeStore::makeDefaultStep("nogo");          s3.id = 3; s3.params.flags["add_cloud"] = true;
  auto s4 = RecipeStore::makeDefaultStep("voxel");         s4.id = 4;
  auto s5 = RecipeStore::makeDefaultStep("planning");      s5.id = 5;
  s1.inputs["octree"] = {0, "octree"};
  s2.inputs["cloud"] = {1, "cloud"};
  s3.inputs["cloud"] = {2, "cloud"};
  s3.inputs["surface"] = {2, "surface"};
  s4.inputs["cloud"] = {3, "obstacle_cloud"};
  s5.inputs["cloud"] = {2, "cloud"};
  s5.inputs["surface"] = {2, "surface"};
  s5.inputs["nogo_map"] = {3, "nogo_map"};
  dag.steps = {s1, s2, s3, s4, s5};
  EXPECT_TRUE(RecipeStore::validateRecipe(dag).valid);

  // 3) Parameter-gated output constraint: disabling add_cloud on #3 breaks #4 bound to #3.obstacle_cloud!
  dag.steps[2].params.flags["add_cloud"] = false;
  const auto val_off = RecipeStore::validateRecipe(dag);
  EXPECT_FALSE(val_off.valid);
  EXPECT_TRUE(val_off.hasNodeError(4));
  std::string why;
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 3, "obstacle_cloud", 4, "cloud", &why));
  dag.steps[2].params.flags["add_cloud"] = true;

  // 4) Strict type compatibility: mismatched types are rejected by canConnectPorts & validateRecipe.
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 0, "octree", 2, "cloud", &why));
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 2, "cloud", 3, "surface", &why));
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 3, "nogo_map", 4, "cloud", &why));
  EXPECT_TRUE(RecipeStore::canConnectPorts(dag, 2, "surface", 3, "surface", &why));

  // 5) Cycle & self-loop prohibition: #2 -> #2 and #3 -> #2 (since #2 -> #3) are rejected.
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 2, "cloud", 2, "cloud", &why));
  EXPECT_FALSE(RecipeStore::canConnectPorts(dag, 3, "obstacle_cloud", 2, "cloud", &why));
  EXPECT_TRUE(RecipeStore::wouldCreateCycle(dag, 3, 2));
  EXPECT_FALSE(RecipeStore::wouldCreateCycle(dag, 1, 5));

  // Forced directed cycle is caught by validateRecipe + computeTopologicalOrder.
  auto cyclic = dag;
  cyclic.steps[1].inputs["cloud"] = {3, "obstacle_cloud"};  // #2 <-> #3 cycle
  const auto val_cyc = RecipeStore::validateRecipe(cyclic);
  EXPECT_FALSE(val_cyc.valid);
  std::vector<std::size_t> topo_bad;
  std::vector<int> cyc_ids;
  EXPECT_FALSE(RecipeStore::computeTopologicalOrder(cyclic, topo_bad, true, &cyc_ids));
  EXPECT_GE(cyc_ids.size(), 2u);

  // 6) Disabled producer invalidates enabled consumer.
  auto dis = dag;
  dis.steps[1].enabled = false;
  EXPECT_FALSE(RecipeStore::validateRecipe(dis).valid);

  // 7) Domain coupling rule: Planning with nogo_map connected requires surface too;
  //    disconnecting both surface & nogo_map (raw cloud planning) is valid!
  auto dom = dag;
  dom.steps[4].inputs["surface"] = PortRef{};
  const auto val_dom = RecipeStore::validateRecipe(dom);
  EXPECT_FALSE(val_dom.valid);
  EXPECT_TRUE(val_dom.hasNodeError(5));
  dom.steps[4].inputs["nogo_map"] = PortRef{};
  EXPECT_TRUE(RecipeStore::validateRecipe(dom).valid);

  // 8) Free 2D placement / reversed step array order still yields exact topological order!
  PipelineRecipe unordered = dag;
  std::reverse(unordered.steps.begin(), unordered.steps.end());
  const auto val_rev = RecipeStore::validateRecipe(unordered);
  ASSERT_TRUE(val_rev.valid) << val_rev.summary();
  ASSERT_EQ(val_rev.execution_order_ids.size(), 5u);
  // #1 must precede #2, #2 must precede #3/#5, #3 must precede #4/#5.
  auto posOf = [&](int id) {
    return std::find(val_rev.execution_order_ids.begin(), val_rev.execution_order_ids.end(), id) -
           val_rev.execution_order_ids.begin();
  };
  EXPECT_LT(posOf(1), posOf(2));
  EXPECT_LT(posOf(2), posOf(3));
  EXPECT_LT(posOf(3), posOf(4));
  EXPECT_LT(posOf(3), posOf(5));

  // 9) YAML v2 round-trip preserves explicit ids, positions, and multi-input bindings.
  RecipeStore::autoLayoutRecipe(dag);
  const std::string yaml_p =
      (std::filesystem::temp_directory_path() / "tkp_test_typed_dag.yaml").string();
  RecipeStore rs;
  ASSERT_TRUE(rs.addRecipe(dag));
  ASSERT_TRUE(rs.saveToYaml(yaml_p));
  RecipeStore rs_load;
  ASSERT_TRUE(rs_load.loadFromYaml(yaml_p));
  ASSERT_EQ(rs_load.size(), 1u);
  ASSERT_EQ(rs_load.recipes()[0].steps.size(), 5u);
  EXPECT_EQ(rs_load.recipes()[0].steps[3].inputs.at("cloud"), (PortRef{3, "obstacle_cloud"}));
  EXPECT_FLOAT_EQ(rs_load.recipes()[0].steps[3].pos_x, dag.steps[3].pos_x);
  EXPECT_TRUE(RecipeStore::validateRecipe(rs_load.recipes()[0]).valid);
  std::remove(yaml_p.c_str());
}

TEST(SweptVolumeAuditTest, ExactAnalyticalVolumeAndIntrusionMetrics) {
  tkp::VehicleModel veh;
  veh.name = "TestSedan";
  veh.length = 4.0;
  veh.width = 2.0;
  veh.height = 1.7;
  veh.ground_clearance = 0.20;

  // Straight flat path from x=0 to x=10 along +X:
  // Exact continuous swept chassis box = [-2, 12] x [-1, 1] x [0.20, 1.70] -> Volume = 14 * 2 * 1.5 = 42.0 m^3.
  std::vector<tkp::VehiclePose3D> poses = {
      {Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(0.0f, 0.0f, 1.0f), 0.0f},
      {Eigen::Vector3f(10.0f, 0.0f, 0.0f), Eigen::Vector3f(0.0f, 0.0f, 1.0f), 0.0f},
  };

  std::vector<tkp::OctreeVertex> cloud;
  // 1) Clean road points at z=0 (below ground_clearance=0.20) -> 0 intrusions in chassis mode.
  for (int ix = -2; ix <= 12; ++ix) {
    for (int iy = -2; iy <= 2; ++iy) {
      tkp::OctreeVertex v;
      v.x = static_cast<float>(ix);
      v.y = static_cast<float>(iy) * 0.4f;
      v.z = 0.0f;
      v.cls = 1u;
      cloud.push_back(v);
    }
  }
  // 2) High canopy above roof (z=2.50 > 1.70) & lateral wall outside width (y=1.35 > 1.00) -> 0 intrusions.
  for (int i = 0; i < 20; ++i) {
    tkp::OctreeVertex canopy;
    canopy.x = 0.5f * static_cast<float>(i);
    canopy.y = 0.0f;
    canopy.z = 2.50f;
    canopy.cls = 4u;
    cloud.push_back(canopy);

    tkp::OctreeVertex wall;
    wall.x = 0.5f * static_cast<float>(i);
    wall.y = 1.35f;
    wall.z = 0.90f;
    wall.cls = 6u;
    cloud.push_back(wall);
  }
  // 3) Exactly 12 intruding points strictly inside [-2, 12] x [-1, 1] x [0.20, 1.70]:
  //    - 6 deep obstacles (cls=6) centered at (5.0, 0.0, 0.95) -> exact penetration = min(1.0, 0.75) = 0.75 m.
  for (int k = 0; k < 6; ++k) {
    tkp::OctreeVertex obs;
    obs.x = 5.0f + 0.02f * static_cast<float>(k);
    obs.y = 0.0f;
    obs.z = 0.95f;
    obs.cls = 6u;
    cloud.push_back(obs);
  }
  //    - 4 low canopy points (cls=4) grazing roof at z=1.60 -> penetration = 0.10 m.
  for (int k = 0; k < 4; ++k) {
    tkp::OctreeVertex low_b;
    low_b.x = 8.0f + 0.05f * static_cast<float>(k);
    low_b.y = 0.20f;
    low_b.z = 1.60f;
    low_b.cls = 4u;
    cloud.push_back(low_b);
  }
  //    - 2 misclassified ground bump points (cls=1) penetrating belly at z=0.35 -> penetration = 0.15 m.
  for (int k = 0; k < 2; ++k) {
    tkp::OctreeVertex bump;
    bump.x = 2.0f + 0.10f * static_cast<float>(k);
    bump.y = -0.30f;
    bump.z = 0.35f;
    bump.cls = 1u;
    cloud.push_back(bump);
  }
  //    - Non-finite points safely ignored.
  {
    tkp::OctreeVertex bad;
    bad.x = std::numeric_limits<float>::quiet_NaN();
    bad.y = 0.0f;
    bad.z = 1.0f;
    cloud.push_back(bad);
  }

  tkp::SweptVolumeAuditOptions opts;
  opts.voxel_size_m = 0.10;
  opts.pose_step_m = 0.25;
  opts.use_ground_clearance = true;
  opts.ignore_ground_class = false;
  opts.build_volume_mesh = true;

  const auto res = tkp::analyzeRouteSweptVolume(veh, poses, cloud, opts, "TestRoute");
  EXPECT_NEAR(res.path_length_m, 10.0, 1e-4);
  EXPECT_NEAR(res.occupied_volume_m3, 42.0, 0.25);
  EXPECT_TRUE(res.intersects);
  EXPECT_EQ(res.intruding_point_count, 12u);
  EXPECT_EQ(res.intruding_points.size(), 12u);
  EXPECT_EQ(res.intruding_obstacle_cls, 6u);
  EXPECT_EQ(res.intruding_canopy_cls, 4u);
  EXPECT_EQ(res.intruding_ground_cls, 2u);
  EXPECT_EQ(res.intruding_other_cls, 0u);
  EXPECT_NEAR(res.max_penetration_m, 0.75, 1e-4);
  EXPECT_GT(res.colliding_voxel_count, 0u);
  EXPECT_GT(res.intersected_volume_m3, 0.0);
  EXPECT_LT(res.intersected_volume_m3, res.occupied_volume_m3);
  EXPECT_GT(res.intersection_ratio_pct, 0.0);
  EXPECT_GT(res.affected_pose_count, 0u);
  EXPECT_FALSE(res.occupied_volume_mesh.indices.empty());
  EXPECT_FALSE(res.intersection_volume_mesh.indices.empty());

  // Skipping cls==1 drops the 2 ground-class bump points -> 10 intruding points.
  opts.ignore_ground_class = true;
  const auto res_nog = tkp::analyzeRouteSweptVolume(veh, poses, cloud, opts, "TestRouteNoG");
  EXPECT_EQ(res_nog.intruding_point_count, 10u);

  // Full envelope (z >= 0) with all classes catches the z=0 road points as well.
  opts.ignore_ground_class = false;
  opts.use_ground_clearance = false;
  const auto res_full = tkp::analyzeRouteSweptVolume(veh, poses, cloud, opts, "TestRouteFull");
  EXPECT_GT(res_full.intruding_point_count, 12u);
  EXPECT_NEAR(res_full.occupied_volume_m3, 14.0 * 2.0 * 1.7, 0.35);
}

TEST(SweptVolumeAuditTest, TiltedRampAndInPlaceTurnRespect3dFrame) {
  tkp::VehicleModel veh;
  veh.name = "TiltedAGV";
  veh.length = 2.0;
  veh.width = 1.0;
  veh.height = 1.2;
  veh.ground_clearance = 0.20;

  // 20-degree inclined ramp climbing along +X: z(x) = x * tan(20 deg).
  const double slope = 20.0 * kPi / 180.0;
  const double cs = std::cos(slope);
  const double sn = std::sin(slope);
  const Eigen::Vector3f ramp_n(static_cast<float>(-sn), 0.0f, static_cast<float>(cs));
  auto zRamp = [&](float x) { return x * static_cast<float>(std::tan(slope)); };

  std::vector<tkp::VehiclePose3D> ramp_poses = {
      {Eigen::Vector3f(0.0f, 0.0f, zRamp(0.0f)), ramp_n, 0.0f},
      {Eigen::Vector3f(6.0f, 0.0f, zRamp(6.0f)), ramp_n, 0.0f},
  };

  std::vector<tkp::OctreeVertex> ramp_cloud;
  // Dense road points right on the tilted ramp + low gravel at h_perp = 0.10m (< 0.20m clearance).
  for (float x = -1.0f; x <= 7.0f; x += 0.25f) {
    tkp::OctreeVertex road;
    road.x = x;
    road.y = 0.0f;
    road.z = zRamp(x);
    road.cls = 1u;
    ramp_cloud.push_back(road);

    const Eigen::Vector3f g_pt = Eigen::Vector3f(x, 0.0f, zRamp(x)) + 0.10f * ramp_n;
    tkp::OctreeVertex gravel;
    gravel.x = g_pt.x();
    gravel.y = g_pt.y();
    gravel.z = g_pt.z();
    gravel.cls = 1u;
    ramp_cloud.push_back(gravel);
  }

  tkp::SweptVolumeAuditOptions opts;
  opts.voxel_size_m = 0.15;
  opts.use_ground_clearance = true;
  opts.build_volume_mesh = false;

  const auto clean_ramp = tkp::analyzeRouteSweptVolume(veh, ramp_poses, ramp_cloud, opts);
  EXPECT_FALSE(clean_ramp.intersects);
  EXPECT_EQ(clean_ramp.intruding_point_count, 0u);
  EXPECT_GT(clean_ramp.occupied_volume_m3, 6.0);

  // Add 1 obstacle 0.60m perpendicular above the ramp at x=3.0m -> strictly inside tilted chassis!
  const Eigen::Vector3f hit_p = Eigen::Vector3f(3.0f, 0.0f, zRamp(3.0f)) + 0.60f * ramp_n;
  tkp::OctreeVertex hit_v;
  hit_v.x = hit_p.x();
  hit_v.y = hit_p.y();
  hit_v.z = hit_p.z();
  hit_v.cls = 6u;
  ramp_cloud.push_back(hit_v);

  const auto hit_ramp = tkp::analyzeRouteSweptVolume(veh, ramp_poses, ramp_cloud, opts);
  EXPECT_TRUE(hit_ramp.intersects);
  EXPECT_EQ(hit_ramp.intruding_point_count, 1u);
  EXPECT_NEAR(hit_ramp.max_penetration_m, 0.40, 1e-3);  // min(0.60 - 0.20, 1.20 - 0.60, 0.50) = 0.40 m

  // In-place 90-degree AGV turn: sweeps the corner arc and catches an obstacle at 45 deg, r=0.95m!
  std::vector<tkp::VehiclePose3D> spin_poses = {
      {Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(0.0f, 0.0f, 1.0f), 0.0f},
      {Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(0.0f, 0.0f, 1.0f), static_cast<float>(0.5 * kPi)},
  };
  tkp::OctreeVertex corner_obs;
  corner_obs.x = 0.68f;  // r = 0.96 m along 45 deg (outside yaw=0 and yaw=90 boxes, INSIDE yaw=45 box!)
  corner_obs.y = 0.68f;
  corner_obs.z = 0.60f;
  corner_obs.cls = 6u;
  const auto spin_res = tkp::analyzeRouteSweptVolume(veh, spin_poses, {corner_obs}, opts);
  EXPECT_TRUE(spin_res.intersects);
  EXPECT_EQ(spin_res.intruding_point_count, 1u);
}

TEST(RecipeCampaignTest, StructuredSuiteGeodesicQueryBankYamlCsvAndParetoMath) {
  // 1) Structured recipe suite supports 10..30 unique recipes and round-trips through YAML.
  const auto suite30 = tkp::makeStructuredRecipeSuite(30u);
  ASSERT_EQ(suite30.size(), 30u);
  std::set<std::string> ids;
  for (const auto& r : suite30) {
    EXPECT_TRUE(ids.insert(r.id).second) << "Duplicate recipe ID: " << r.id;
    EXPECT_FALSE(r.compactSummary().empty());
  }
  const std::string rec_yaml =
      (std::filesystem::temp_directory_path() / "tkp_test_campaign_recipes.yaml").string();
  ASSERT_TRUE(tkp::saveRecipesYaml(suite30, rec_yaml));
  std::vector<tkp::CampaignRecipeSpec> rec_loaded;
  ASSERT_TRUE(tkp::loadRecipesYaml(rec_yaml, rec_loaded));
  ASSERT_EQ(rec_loaded.size(), 30u);
  EXPECT_EQ(rec_loaded[19].id, "R19_raw_cloud_baseline");
  EXPECT_FALSE(rec_loaded[19].use_rising_planes);

  // 2) Frozen geodesic-stratified query bank on a synthetic 100m x 100m flat road grid.
  std::vector<tkp::TerrainPoint> pts;
  for (double y = 0.0; y <= 100.0; y += 1.0) {
    for (double x = 0.0; x <= 100.0; x += 1.0) {
      pts.push_back(tkp::TerrainPoint{x, y, 0.0, tkp::SurfaceClass::Asphalt, true});
    }
  }
  tkp::TerrainBuildOptions topts;
  topts.resolution = 1.0;
  topts.patch_radius = 1.5;
  const auto tmap = tkp::TerrainMap::buildFromPointCloud(pts, topts);
  const auto vehicles = tkp::VehicleLibrary::coreArchetypes();

  tkp::QueryBankOptions qopts;
  qopts.queries_per_tier = 15;
  qopts.seed = 42ull;
  qopts.candidate_stride_m = 4.0;
  const auto bank = tkp::generateGeodesicQueryBank(tmap, vehicles, qopts);
  ASSERT_EQ(bank.size(), 45u);

  int cnt_m = 0, cnt_f = 0, cnt_v = 0;
  double mean_m = 0.0, mean_f = 0.0, mean_v = 0.0;
  for (const auto& q : bank) {
    if (q.tier == tkp::DistanceTier::Medium) { ++cnt_m; mean_m += q.geodesic_dist_m; }
    else if (q.tier == tkp::DistanceTier::Far) { ++cnt_f; mean_f += q.geodesic_dist_m; }
    else { ++cnt_v; mean_v += q.geodesic_dist_m; }
    EXPECT_GE(q.geodesic_dist_m, q.euclidean_dist_m - 1e-3);
  }
  EXPECT_EQ(cnt_m, 15);
  EXPECT_EQ(cnt_f, 15);
  EXPECT_EQ(cnt_v, 15);
  EXPECT_LT(mean_m / cnt_m, mean_f / cnt_f);
  EXPECT_LT(mean_f / cnt_f, mean_v / cnt_v);

  // Query bank YAML round-trip + deterministic reproducibility.
  const std::string q_yaml =
      (std::filesystem::temp_directory_path() / "tkp_test_campaign_queries.yaml").string();
  ASSERT_TRUE(tkp::saveQueryBankYaml(bank, q_yaml));
  std::vector<tkp::CampaignQuery> bank_loaded;
  ASSERT_TRUE(tkp::loadQueryBankYaml(q_yaml, bank_loaded));
  ASSERT_EQ(bank_loaded.size(), 45u);
  EXPECT_NEAR(bank_loaded[0].geodesic_dist_m, bank[0].geodesic_dist_m, 1e-6);

  // 3) CSV round-trip & Pareto frontier correctness (dominance check).
  tkp::CampaignTrialRow r_good;
  r_good.recipe_id = "R_good";
  r_good.recipe_family = "nominal";
  r_good.query_id = 1;
  r_good.tier = tkp::DistanceTier::VeryFar;
  r_good.vehicle_name = "Jeep";
  r_good.plan_success = true;
  r_good.status_tag = "OK";
  r_good.perception_ms = 500.0;
  r_good.plan_time_ms = 20.0;
  r_good.occupied_volume_m3 = 180.0;
  r_good.intersected_volume_m3 = 0.0;
  r_good.collision_free_strict = true;
  r_good.safe_success = true;

  tkp::CampaignTrialRow r_dom = r_good;
  r_dom.recipe_id = "R_dominated";
  r_dom.perception_ms = 900.0;
  r_dom.intersected_volume_m3 = 1.25;
  r_dom.intruding_points = 40u;
  r_dom.collision_free_strict = false;
  r_dom.safe_success = false;

  const std::string res_csv =
      (std::filesystem::temp_directory_path() / "tkp_test_campaign_results.csv").string();
  {
    std::ofstream ofs(res_csv);
    ofs << tkp::campaignResultsCsvHeader() << "\n"
        << tkp::formatCampaignTrialCsvRow(r_good) << "\n"
        << tkp::formatCampaignTrialCsvRow(r_dom) << "\n";
  }
  std::vector<tkp::CampaignTrialRow> csv_loaded;
  ASSERT_TRUE(tkp::loadCampaignResultsCsv(res_csv, csv_loaded));
  ASSERT_EQ(csv_loaded.size(), 2u);
  const auto sums = tkp::computeRecipeSummaries(csv_loaded, 0);
  ASSERT_EQ(sums.size(), 2u);
  EXPECT_TRUE(sums[0].pareto_optimal);
  EXPECT_FALSE(sums[1].pareto_optimal);
  EXPECT_NEAR(sums[0].safe_success_rate_pct, 100.0, 1e-6);
  EXPECT_NEAR(sums[1].safe_success_rate_pct, 0.0, 1e-6);

  std::remove(rec_yaml.c_str());
  std::remove(q_yaml.c_str());
  std::remove(res_csv.c_str());
}

TEST(RecipeCampaignTest, GreenGraphPointRobotAStarTightMarginsAndBitExactRepro) {
  // 1) Pure point-robot GREEN drivability graph with a narrow 1.0 m doorway (passable by
  //    zero-size point-robot A* and Motorcycle/AGV, impassable for Truck!).
  tkp::NoGoZoneMap green;
  green.width = 160;
  green.height = 160;
  green.cell_size_m = 0.50;
  green.origin_x = 0.0;
  green.origin_y = 0.0;
  const std::size_t nc = static_cast<std::size_t>(green.width) * static_cast<std::size_t>(green.height);
  green.state.assign(nc, static_cast<std::uint8_t>(tkp::NoGoCellState::Traversable));
  green.ground_z.assign(nc, 0.0f);

  // Add a vertical obstacle wall at x = 40 m (ix = 80) with a narrow 1.0 m green doorway (iy = 80..81).
  for (int iy = 0; iy < green.height; ++iy) {
    if (iy == 80 || iy == 81) continue;
    green.state[static_cast<std::size_t>(iy) * static_cast<std::size_t>(green.width) + 80u] =
        static_cast<std::uint8_t>(tkp::NoGoCellState::Obstacle);
  }

  // Plain 2D point-robot A* MUST thread the 1.0 m green doorway without vehicle-size constraints.
  const auto astar = tkp::runPlainPointRobotAStar(green, 10.0, 20.0, 70.0, 20.0);
  ASSERT_TRUE(astar.reachable);
  EXPECT_GT(astar.path_length_m, 60.0);  // Must detour north through y=40m doorway!
  EXPECT_GE(astar.path_xyz.size(), 50u);

  // Green-graph query bank MUST select 45 strictly green, plain-A*-verified queries across Medium/Far/VeryFar.
  tkp::QueryBankOptions qopts;
  qopts.queries_per_tier = 15;
  qopts.seed = 42ull;
  qopts.candidate_stride_m = 4.0;
  const auto gbank = tkp::generateGreenGraphQueryBank(green, qopts);
  ASSERT_EQ(gbank.size(), 45u);
  for (const auto& q : gbank) {
    EXPECT_TRUE(q.green_graph_verified);
    EXPECT_GE(q.geodesic_dist_m, q.euclidean_dist_m - 1e-3);
    EXPECT_GE(q.astar_path_xyz.size(), 2u);
  }

  // 2) Paper planner profile suite round-trip & tight-margin + bit-exact determinism verification.
  const auto planners = tkp::makePaperPlannerSuite();
  ASSERT_EQ(planners.size(), 7u);
  const std::string p_yaml =
      (std::filesystem::temp_directory_path() / "tkp_test_planners.yaml").string();
  ASSERT_TRUE(tkp::savePlannerProfilesYaml(planners, p_yaml));
  std::vector<tkp::PlannerProfileSpec> p_loaded;
  ASSERT_TRUE(tkp::loadPlannerProfilesYaml(p_yaml, p_loaded));
  ASSERT_EQ(p_loaded.size(), 7u);
  EXPECT_EQ(p_loaded[0].id, "P0_tight_00cm");
  EXPECT_NEAR(p_loaded[1].footprint_margin_m, 0.08, 1e-6);
  EXPECT_EQ(p_loaded[5].mode, tkp::HybridAStarMode::StandardBinary);
  EXPECT_EQ(p_loaded[6].mode, tkp::HybridAStarMode::IsotropicTraversability);

  // Build flat synthetic TerrainMap with an obstacle pillar and verify deterministic bit-exact replay.
  std::vector<tkp::TerrainPoint> pts;
  for (double y = 0.0; y <= 30.0; y += 0.5) {
    for (double x = 0.0; x <= 30.0; x += 0.5) {
      pts.push_back(tkp::TerrainPoint{x, y, 0.0, tkp::SurfaceClass::Asphalt, true});
    }
  }
  for (double z = 0.3; z <= 1.8; z += 0.3) {
    pts.push_back(tkp::TerrainPoint{15.0, 15.0, z, tkp::SurfaceClass::Obstacle, false});
  }
  tkp::TerrainBuildOptions topts;
  topts.resolution = 0.50;
  topts.patch_radius = 0.85;
  const auto tmap = tkp::TerrainMap::buildFromPointCloud(pts, topts);
  const auto veh = tkp::VehicleLibrary::coreArchetypes()[3];  // Jeep
  const tkp::TraversabilityEvaluator eval;
  const auto trav = eval.evaluate(tmap, veh);

  tkp::PlanRequest req;
  req.start = {4.0, 15.0, 0.0, 0.0};
  req.goal = {26.0, 15.0, 0.0, 0.0};
  req.timeout_sec = 0.0;

  const auto hopts = planners[1].toHybridAStarOptions(0.50, veh);
  const tkp::HybridAStarPlanner planner_a(hopts);
  const tkp::HybridAStarPlanner planner_b(hopts);
  const auto res_a = planner_a.plan(tmap, trav, veh, req);
  const auto res_b = planner_b.plan(tmap, trav, veh, req);
  ASSERT_TRUE(res_a.success);
  ASSERT_TRUE(res_b.success);
  EXPECT_EQ(planner_a.lastExpandedNodes(), planner_b.lastExpandedNodes());
  ASSERT_EQ(res_a.trajectory.size(), res_b.trajectory.size());
  const std::string h_a = tkp::computeTrajectoryFingerprint(res_a.trajectory, planner_a.lastExpandedNodes(), 0u, 0u, 12.345);
  const std::string h_b = tkp::computeTrajectoryFingerprint(res_b.trajectory, planner_b.lastExpandedNodes(), 0u, 0u, 12.345);
  EXPECT_EQ(h_a, h_b);

  // 3) SingleRunReproSpec YAML round-trip test.
  tkp::SingleRunReproSpec card;
  card.run_id = "unit__R00_nominal__P1_tight_08cm__Q01__Jeep";
  card.map_name = "unit_map";
  card.map_path = "/tmp/unit.tkoc";
  card.recipe = tkp::makeStructuredRecipeSuite(1u).front();
  card.planner = planners[1];
  card.query = gbank.front();
  card.vehicle_name = "Jeep";
  card.has_expected = true;
  card.expected_plan_success = true;
  card.expected_expanded_nodes = planner_a.lastExpandedNodes();
  card.expected_traj_hash = h_a;
  const std::string card_yaml =
      (std::filesystem::temp_directory_path() / "tkp_test_repro_card.yaml").string();
  ASSERT_TRUE(tkp::saveSingleRunReproYaml(card, card_yaml));
  tkp::SingleRunReproSpec card_loaded;
  ASSERT_TRUE(tkp::loadSingleRunReproYaml(card_yaml, card_loaded));
  EXPECT_EQ(card_loaded.run_id, card.run_id);
  EXPECT_EQ(card_loaded.expected_traj_hash, h_a);
  EXPECT_NEAR(card_loaded.query.start.x, card.query.start.x, 1e-12);

  std::remove(p_yaml.c_str());
  std::remove(card_yaml.c_str());
}

TEST(Isie2027ConferenceUpgradeTest, RigidFleetAndResolutionMatchedTruckThinObstacleSampling) {
  // 1) Verify 4-vehicle rigid conference fleet and backward-compatible 5-vehicle coreArchetypes().
  const auto core = tkp::VehicleLibrary::coreArchetypes();
  ASSERT_EQ(core.size(), 5u);
  EXPECT_EQ(core[4].locomotion, tkp::LocomotionType::WheeledAckermann);

  const auto fleet = tkp::VehicleLibrary::rigidConferenceFleet();
  ASSERT_EQ(fleet.size(), 4u);

  EXPECT_EQ(fleet[0].name, "AGV");
  EXPECT_EQ(fleet[0].locomotion, tkp::LocomotionType::TrackedSkidSteer);
  EXPECT_NEAR(fleet[0].length, 1.15, 1e-9);
  EXPECT_NEAR(fleet[0].width, 0.80, 1e-9);
  EXPECT_NEAR(fleet[0].height, 0.65, 1e-9);
  EXPECT_NEAR(fleet[0].min_turning_radius, 0.0, 1e-9);

  EXPECT_EQ(fleet[1].name, "Passenger Car");
  EXPECT_EQ(fleet[1].locomotion, tkp::LocomotionType::WheeledAckermann);
  EXPECT_NEAR(fleet[1].length, 4.55, 1e-9);
  EXPECT_NEAR(fleet[1].width, 1.85, 1e-9);
  EXPECT_NEAR(fleet[1].height, 1.48, 1e-9);
  EXPECT_NEAR(fleet[1].min_turning_radius, 5.12, 1e-2);

  EXPECT_EQ(fleet[2].name, "SUV");
  EXPECT_EQ(fleet[2].locomotion, tkp::LocomotionType::WheeledAckermann);
  EXPECT_NEAR(fleet[2].length, 4.78, 1e-9);
  EXPECT_NEAR(fleet[2].width, 1.92, 1e-9);
  EXPECT_NEAR(fleet[2].height, 1.88, 1e-9);
  EXPECT_NEAR(fleet[2].min_turning_radius, 4.72, 1e-2);

  EXPECT_EQ(fleet[3].name, "Rigid Box Truck");
  EXPECT_EQ(fleet[3].locomotion, tkp::LocomotionType::WheeledAckermann);
  EXPECT_FALSE(fleet[3].active_roll_balance);
  EXPECT_NEAR(fleet[3].length, 9.20, 1e-9);
  EXPECT_NEAR(fleet[3].width, 2.55, 1e-9);
  EXPECT_NEAR(fleet[3].height, 3.65, 1e-9);
  EXPECT_NEAR(fleet[3].wheelbase, 5.20, 1e-9);
  EXPECT_NEAR(fleet[3].track_width, 2.12, 1e-9);
  EXPECT_NEAR(fleet[3].min_turning_radius, 10.21, 1e-2);
  const double quasi_roll_cap =
      std::atan(fleet[3].track_width / (2.0 * fleet[3].effectiveCgHeight()));
  EXPECT_LE(fleet[3].effectiveRollLimitRad(), quasi_roll_cap + 1e-12);

  for (const auto& v : fleet) {
    EXPECT_NE(v.base_type, "motorcycle");
    EXPECT_NE(v.locomotion, tkp::LocomotionType::WheeledArticulated);
  }

  // 2) Resolution-matched body sampling: dl, dw <= res / sqrt(2) across all 4 rigid vehicles at 0.50 m.
  const double res = 0.50;
  const double max_spacing = res / std::sqrt(2.0);
  for (const auto& v : fleet) {
    int nl = 0, nw = 0;
    double dl = 0.0, dw = 0.0;
    tkp::TraversabilityEvaluator::computeFootprintLattice(v.length, v.width, res, nl, nw, dl, dw);
    EXPECT_LE(dl, max_spacing + 1e-12) << v.name;
    EXPECT_LE(dw, max_spacing + 1e-12) << v.name;
    EXPECT_LE(static_cast<std::size_t>(nl * nw), 384u) << v.name;
  }

  // 3) Thin-obstacle non-leakage on 9.20 m Rigid Box Truck: sweep a SINGLE 0.50 m obstacle cell across
  //    every interior grid cell under the truck at yaw = 0 deg AND yaw = 27 deg; ZERO cells may slip!
  tkp::TerrainMap base_map(48, 48, res, 0.0, 0.0);
  for (int iy = 0; iy < base_map.height(); ++iy) {
    for (int ix = 0; ix < base_map.width(); ++ix) {
      auto& c = base_map.at(ix, iy);
      c.valid = true;
      c.elevation = 0.0;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.surface = tkp::SurfaceClass::Asphalt;
      c.uncertainty = 0.0;
    }
  }
  const auto& truck = fleet[3];
  const tkp::TraversabilityEvaluator eval(tkp::TraversabilityWeights(2.0, 3.0, 2.5, 0.0, 1.5, 50.0));
  const double cx_pose = 12.0;
  const double cy_pose = 12.0;

  for (const double test_yaw : {0.0, 27.0 * kPi / 180.0}) {
    ASSERT_TRUE(eval.evaluatePose(base_map, truck, cx_pose, cy_pose, test_yaw).feasible);
    const double cy = std::cos(test_yaw);
    const double sy = std::sin(test_yaw);
    std::size_t tested_cells = 0;
    for (int iy = 0; iy < base_map.height(); ++iy) {
      for (int ix = 0; ix < base_map.width(); ++ix) {
        // Test every cell whose entire 0.50 m x 0.50 m square lies inside the 9.20 x 2.55 m body.
        const Eigen::Vector2d wxy = base_map.gridToWorld(ix, iy);
        const double dx = wxy.x() - cx_pose;
        const double dy = wxy.y() - cy_pose;
        const double lx = cy * dx + sy * dy;
        const double ly = -sy * dx + cy * dy;
        if (std::abs(lx) <= 0.5 * truck.length - 0.36 &&
            std::abs(ly) <= 0.5 * truck.width - 0.36) {
          base_map.at(ix, iy).has_vertical_obstacle = true;
          const auto pr = eval.evaluatePose(base_map, truck, cx_pose, cy_pose, test_yaw);
          EXPECT_FALSE(pr.feasible)
              << "Thin 0.50 m obstacle cell (" << ix << "," << iy << ") slipped between truck rows at yaw="
              << test_yaw;
          base_map.at(ix, iy).has_vertical_obstacle = false;
          ++tested_cells;
        }
      }
    }
    EXPECT_GT(tested_cells, 45u);
  }
}

TEST(Isie2027ConferenceUpgradeTest, SymmetricPrimitivesSubsteppedAgvRotationsAndHeadingFreeGoal) {
  // 1) 5-deg-substepped AGV rotation check: elongated skid-steer body (R_min = 0) where yaw = 0 deg
  //    and yaw = +45 deg are both collision-free, while intermediate yaw = +20 deg hits an obstacle!
  const double res = 0.50;
  tkp::TerrainMap rot_map(32, 32, res, 0.0, 0.0);
  for (int iy = 0; iy < rot_map.height(); ++iy) {
    for (int ix = 0; ix < rot_map.width(); ++ix) {
      auto& c = rot_map.at(ix, iy);
      c.valid = true;
      c.surface = tkp::SurfaceClass::Asphalt;
      c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      c.uncertainty = 0.0;
    }
  }
  tkp::VehicleModel skid = tkp::VehicleLibrary::rigidConferenceFleet()[0];
  skid.length = 3.80;  // Elongated tracked carrier so +25 deg sweeps cell (19,17) while 0 & +45 deg clear it
  skid.width = 0.40;
  skid.min_turning_radius = 0.0;

  // Confine (8.0, 8.0) in a circular turn bay so the AGV cannot translate away to dodge rotation,
  // and place obstacle pins in cell (19,17) (+25 deg) and symmetric cell (19,14) (-25 deg).
  const double rx = 8.0;
  const double ry = 8.0;
  for (int iy = 0; iy < rot_map.height(); ++iy) {
    for (int ix = 0; ix < rot_map.width(); ++ix) {
      const Eigen::Vector2d p = rot_map.gridToWorld(ix, iy);
      const double d = std::hypot(p.x() - rx, p.y() - ry);
      if (d >= 2.40 && d <= 3.50) {
        rot_map.at(ix, iy).has_vertical_obstacle = true;
      }
    }
  }
  const int pin_pos_ix = 19, pin_pos_iy = 17;  // [9.5, 10.0) x [8.5, 9.0): hit at +25 deg, clear at 0 & +45 deg
  const int pin_neg_ix = 19, pin_neg_iy = 14;  // [9.5, 10.0) x [7.0, 7.5): hit at -25 deg
  rot_map.at(pin_pos_ix, pin_pos_iy).has_vertical_obstacle = true;
  rot_map.at(pin_neg_ix, pin_neg_iy).has_vertical_obstacle = true;

  const tkp::TraversabilityEvaluator eval(tkp::TraversabilityWeights(2.0, 3.0, 2.5, 0.0, 1.5, 50.0));
  ASSERT_TRUE(eval.evaluatePose(rot_map, skid, rx, ry, 0.0).feasible);
  ASSERT_TRUE(eval.evaluatePose(rot_map, skid, rx, ry, 45.0 * kPi / 180.0).feasible);
  ASSERT_FALSE(eval.evaluatePose(rot_map, skid, rx, ry, 25.0 * kPi / 180.0).feasible);

  tkp::HybridAStarOptions ropts;
  ropts.mode = tkp::HybridAStarMode::TerraKinSE2;
  ropts.xy_resolution = 0.50;
  ropts.yaw_bins = 72;
  ropts.goal_xy_tolerance = 0.25;
  ropts.goal_yaw_tolerance_deg = 3.0;
  ropts.goal_ignore_yaw = false;
  ropts.heuristic_weight = 1.0;
  ropts.max_expansions = 5000;
  ropts.traversability_weights.uncertainty_weight = 0.0;

  tkp::PlanRequest rreq;
  rreq.start = {rx, ry, 0.0, 0.0};
  rreq.goal = {rx, ry, 45.0 * kPi / 180.0, 0.0};

  // With both +25 deg and -25 deg pins active, the +45 deg macro-primitive MUST NOT tunnel!
  const tkp::HybridAStarPlanner rplanner(ropts);
  const auto dummy_trav = eval.evaluate(rot_map, skid);
  const auto blocked_res = rplanner.plan(rot_map, dummy_trav, skid, rreq);
  EXPECT_FALSE(blocked_res.success);

  // Also verify fine 5-deg rotation reaches +5 deg (before the +25 deg pin) with 100%
  // intermediate feasibility, while +35 deg (beyond the +25 deg pin) remains strictly blocked!
  tkp::PlanRequest pre_pin_req = rreq;
  pre_pin_req.goal.yaw = 5.0 * kPi / 180.0;
  const auto pre_pin_res = rplanner.plan(rot_map, dummy_trav, skid, pre_pin_req);
  ASSERT_TRUE(pre_pin_res.success) << pre_pin_res.message;
  EXPECT_DOUBLE_EQ(tkp::auditTrajectory(rot_map, skid, eval, pre_pin_res.trajectory, 0.20).feasible_ratio, 1.0);

  tkp::PlanRequest post_pin_req = rreq;
  post_pin_req.goal.yaw = 35.0 * kPi / 180.0;
  EXPECT_FALSE(rplanner.plan(rot_map, dummy_trav, skid, post_pin_req).success);

  // Removing the +25 deg pin unblocks the +45 deg rotation, reconstructed & verified at every 5 deg!
  rot_map.at(pin_pos_ix, pin_pos_iy).has_vertical_obstacle = false;
  const auto ccw_res = rplanner.plan(rot_map, dummy_trav, skid, rreq);
  ASSERT_TRUE(ccw_res.success) << ccw_res.message;
  EXPECT_GE(ccw_res.trajectory.size(), 10u);  // 0, 5, 10, ..., 45 deg substeps reconstructed!
  const auto ccw_audit = tkp::auditTrajectory(rot_map, skid, eval, ccw_res.trajectory, 0.20);
  EXPECT_DOUBLE_EQ(ccw_audit.feasible_ratio, 1.0);

  // 2) Oriented Start (x_s, y_s, psi_s) + Heading-Free Goal Disk ||p - p_g||_2 <= r_goal:
  //    13.5 deg ramp rising along +x: Passenger Car (pitch_max=15 deg, roll_max=12 deg) is feasible
  //    at yaw = 0 deg and RollExceeded at yaw = 90 deg.
  const double ramp_rad = 13.5 * kPi / 180.0;
  const double tan_r = std::tan(ramp_rad);
  tkp::TerrainMap slope_map(50, 36, res, 0.0, 0.0);
  const Eigen::Vector3d ramp_n = Eigen::Vector3d(-tan_r, 0.0, 1.0).normalized();
  for (int iy = 0; iy < slope_map.height(); ++iy) {
    for (int ix = 0; ix < slope_map.width(); ++ix) {
      const Eigen::Vector2d p = slope_map.gridToWorld(ix, iy);
      auto& c = slope_map.at(ix, iy);
      c.valid = true;
      c.elevation = tan_r * p.x();
      c.normal = ramp_n;
      c.slope_rad = ramp_rad;
      c.surface = tkp::SurfaceClass::Asphalt;
      c.uncertainty = 0.0;
    }
  }
  const auto car = tkp::VehicleLibrary::rigidConferenceFleet()[1];
  ASSERT_TRUE(eval.evaluatePose(slope_map, car, 5.0, 9.0, 0.0).feasible);
  ASSERT_FALSE(eval.evaluatePose(slope_map, car, 5.0, 9.0, 0.5 * kPi).feasible);

  tkp::HybridAStarOptions sopts = ropts;
  sopts.goal_xy_tolerance = 1.0;
  sopts.goal_ignore_yaw = true;
  const tkp::HybridAStarPlanner splanner_free(sopts);

  // Infeasible Start heading psi_s = 90 deg MUST be rejected even when goal_ignore_yaw = true.
  tkp::PlanRequest bad_start;
  bad_start.start = {5.0, 9.0, 0.5 * kPi, 0.0};
  bad_start.goal = {20.0, 9.0, 0.0, 0.0};
  EXPECT_FALSE(splanner_free.plan(slope_map, dummy_trav, car, bad_start).success);

  // Feasible Start psi_s = 0 deg + infeasible nominal goal.yaw = 90 deg:
  //   - Rejected when goal_ignore_yaw = false
  //   - Accepted & solved when goal_ignore_yaw = true (because psi_k = 0 deg at goal IS feasible!)
  tkp::PlanRequest free_goal_req;
  free_goal_req.start = {5.0, 9.0, 0.0, 0.0};
  free_goal_req.goal = {20.0, 9.0, 0.5 * kPi, 0.0};

  tkp::HybridAStarOptions sopts_oriented = sopts;
  sopts_oriented.goal_ignore_yaw = false;
  EXPECT_FALSE(tkp::HybridAStarPlanner(sopts_oriented).plan(slope_map, dummy_trav, car, free_goal_req).success);

  const auto free_res = splanner_free.plan(slope_map, dummy_trav, car, free_goal_req);
  ASSERT_TRUE(free_res.success) << free_res.message;
  ASSERT_FALSE(free_res.trajectory.empty());
  const auto& end_st = free_res.trajectory.back();
  EXPECT_LE(std::hypot(end_st.x - free_goal_req.goal.x, end_st.y - free_goal_req.goal.y),
            sopts.goal_xy_tolerance + 1e-6);
  EXPECT_DOUBLE_EQ(tkp::auditTrajectory(slope_map, car, eval, free_res.trajectory).feasible_ratio, 1.0);
}

TEST(Isie2027ConferenceUpgradeTest, Proposition1StrictAdmissibilityAndEdgeConsistency) {
  // Build a non-trivial 52 m x 40 m (0.50 m) 3D terrain combining:
  //   - 5 deg inclined section, V-valley gentle dip, gravel/soil patches, roughness & micro-steps,
  //   - straddlable narrow center bump (0.50 m wide, step=0.11 m between wheel tracks),
  //   - hard obstacle pillars and a 2.50 m low-canopy zone (blocks 3.65 m Truck, passes smaller 3).
  const double res = 0.50;
  tkp::TerrainMap tmap(104, 80, res, 0.0, 0.0);
  const double tan5 = std::tan(5.0 * kPi / 180.0);
  for (int iy = 0; iy < tmap.height(); ++iy) {
    for (int ix = 0; ix < tmap.width(); ++ix) {
      const Eigen::Vector2d p = tmap.gridToWorld(ix, iy);
      auto& c = tmap.at(ix, iy);
      c.valid = true;
      c.uncertainty = 0.45;  // Must have ZERO effect because conference w_u = 0.0!
      c.surface = tkp::SurfaceClass::Asphalt;

      double gx = 0.0;
      double gy = 0.0;
      double z = 0.0;
      if (p.x() >= 14.0 && p.x() <= 34.0) {
        gx = tan5;
        z = tan5 * (p.x() - 14.0);
      } else if (p.x() > 34.0) {
        z = tan5 * 20.0;
      }
      // Gentle V-valley modulation along y around y = 20 m on x in [16, 28]
      if (p.x() >= 16.0 && p.x() <= 28.0 && std::abs(p.y() - 20.0) <= 4.0) {
        const double sgn = (p.y() >= 20.0) ? 0.05 : -0.05;
        gy = sgn;
        z += 0.05 * std::abs(p.y() - 20.0);
      }
      c.elevation = z;
      c.normal = Eigen::Vector3d(-gx, -gy, 1.0).normalized();
      c.slope_rad = std::acos(std::clamp(c.normal.z(), -1.0, 1.0));

      if (p.x() >= 18.0 && p.x() <= 30.0 && p.y() >= 8.0 && p.y() <= 24.0) {
        c.surface = tkp::SurfaceClass::Gravel;
        c.roughness = 0.018;
        c.step_height = 0.035;
      } else if (p.x() >= 30.0 && p.x() <= 38.0 && p.y() >= 24.0 && p.y() <= 34.0) {
        c.surface = tkp::SurfaceClass::Soil;
        c.roughness = 0.022;
        c.step_height = 0.040;
      }

      // Hard obstacle divider pillar
      if (p.x() >= 23.0 && p.x() <= 26.0 && p.y() >= 13.0 && p.y() <= 17.0) {
        c.has_vertical_obstacle = true;
      }
      // Low 2.50 m canopy overhang across south lane y in [6, 13]
      if (p.x() >= 23.0 && p.x() <= 26.0 && p.y() >= 5.0 && p.y() < 13.0) {
        c.overhead_clearance = 2.50;
      }
    }
  }

  // Straddlable 1-cell narrow bump at (12.25, 10.25) with step_height = 0.11 m:
  // Proposition 1(a) circumscribed erosion must NOT mark surrounding cells infeasible for 4x4 SUV!
  int bix = 0, biy = 0;
  ASSERT_TRUE(tmap.worldToGrid(12.25, 10.25, bix, biy));
  tmap.at(bix, biy).step_height = 0.11;

  const auto fleet = tkp::VehicleLibrary::rigidConferenceFleet();
  ASSERT_EQ(fleet.size(), 4u);

  tkp::HybridAStarOptions hopts;
  hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
  hopts.xy_resolution = 0.50;
  hopts.yaw_bins = 72;
  hopts.step_length = 1.50;
  hopts.collision_substeps = 6;
  hopts.allow_reverse = true;
  hopts.goal_xy_tolerance = 1.00;
  hopts.goal_ignore_yaw = true;
  hopts.heuristic_weight = 1.0;
  hopts.distance_scaled_budget = true;
  hopts.traversability_weights.uncertainty_weight = 0.0;

  const tkp::TraversabilityEvaluator eval(hopts.traversability_weights);
  const tkp::HybridAStarPlanner planner(hopts);

  // Verify straddlable narrow cell is NOT blocked in LowerBoundGrid for 4x4 SUV (max_step = 0.30 m)
  // or even Passenger Car (max_step = 0.12 m, and even if elevated to 0.16 m > 0.12 m, eroded over R_circ!).
  tmap.at(bix, biy).step_height = 0.16;  // Exceeds Passenger Car max_step (0.12 m) at that single cell!
  const auto car_lb_grid = planner.buildLowerBoundGrid(tmap, fleet[1]);
  EXPECT_TRUE(car_lb_grid.at(bix, biy).feasible)
      << "Single-cell bump inside R_circ must erode to neighboring 0.0 step so straddling is never falsely pruned";
  tmap.at(bix, biy).step_height = 0.03;

  tkp::PlanRequest req;
  req.start = {7.0, 10.0, 0.0, 0.0};
  req.goal = {44.0, 10.0, 0.0, 0.0};

  const double yaw_bin_rad = 2.0 * kPi / 72.0;

  for (const auto& veh : fleet) {
    // (1) Goal-disk zero property: h(x, y) == 0 everywhere inside B(p_g, r_goal).
    std::vector<std::pair<double, double>> goal_disk_pts;
    for (double r : {0.0, 0.35, 0.70, 0.99}) {
      for (int a = 0; a < 8; ++a) {
        const double th = static_cast<double>(a) * 0.25 * kPi;
        goal_disk_pts.emplace_back(req.goal.x + r * std::cos(th), req.goal.y + r * std::sin(th));
      }
    }
    const auto goal_h = planner.evaluateHeuristicBatch(tmap, veh, req, goal_disk_pts);
    ASSERT_EQ(goal_h.size(), goal_disk_pts.size());
    for (std::size_t i = 0; i < goal_h.size(); ++i) {
      EXPECT_NEAR(goal_h[i], 0.0, 1e-12) << veh.name << " goal disk pt " << i;
    }

    // (2) Strict edge consistency h(q) <= step_cost(q, q') + h(q') across hundreds of feasible
    //     forward, reverse, and 5-deg-substepped AGV rotation primitive transitions!
    struct TestPrim {
      int dir;
      int rot_steps;
      double kappa;
      double length;
    };
    std::vector<TestPrim> prims;
    double step_len = std::max(hopts.step_length, 1.5 * hopts.xy_resolution);
    if (veh.min_turning_radius > 1e-6) {
      step_len = std::max(step_len, std::min(3.0, 1.15 * yaw_bin_rad * veh.min_turning_radius));
      const double kmax = 1.0 / veh.min_turning_radius;
      for (double k : {-kmax, -0.5 * kmax, 0.0, 0.5 * kmax, kmax}) {
        prims.push_back({+1, 1, k, step_len});
        prims.push_back({-1, 1, k, step_len});
      }
    } else {
      for (double k : {-0.5, 0.0, 0.5}) {
        prims.push_back({+1, 1, k, step_len});
        prims.push_back({-1, 1, k, step_len});
      }
      for (int bins : {1, -1, 3, -3, 9, -9}) {
        const int ns = std::abs(bins);
        prims.push_back({0, ns, static_cast<double>(bins) * yaw_bin_rad,
                         static_cast<double>(ns) * ((ns == 1) ? 0.20 : 0.195)});
      }
    }

    struct EdgeSample {
      std::size_t src_idx;
      std::size_t dst_idx;
      double step_cost;
    };
    std::vector<std::pair<double, double>> query_xy;
    std::vector<EdgeSample> edges;

    for (double x = 7.0; x <= 44.0; x += 3.5) {
      for (double y = 6.0; y <= 33.0; y += 3.5) {
        for (int yb = 0; yb < 72; yb += 9) {
          const double yaw = -kPi + static_cast<double>(yb) * yaw_bin_rad;
          if (!eval.evaluatePose(tmap, veh, x, y, yaw).feasible) continue;
          const std::size_t src_i = query_xy.size();
          query_xy.emplace_back(x, y);

          for (const auto& pr : prims) {
            double nx = x;
            double ny = y;
            double nyaw = yaw;
            double edge_cost = 0.0;
            bool ok = true;
            if (pr.dir == 0) {
              const double sub_dyaw = pr.kappa / static_cast<double>(pr.rot_steps);
              const double sub_len = pr.length / static_cast<double>(pr.rot_steps);
              for (int s = 1; s <= pr.rot_steps; ++s) {
                nyaw = std::atan2(std::sin(yaw + s * sub_dyaw), std::cos(yaw + s * sub_dyaw));
                const auto pt = eval.evaluatePose(tmap, veh, nx, ny, nyaw);
                if (!pt.feasible) {
                  ok = false;
                  break;
                }
                edge_cost += pt.cost * sub_len;
              }
            } else {
              const int nsub = std::max(hopts.collision_substeps,
                                        static_cast<int>(std::ceil(pr.length / (0.5 * res))));
              const double sub_ds = pr.length / static_cast<double>(nsub);
              for (int s = 1; s <= nsub; ++s) {
                const double ds = static_cast<double>(pr.dir) * sub_ds;
                const double mid = nyaw + 0.5 * ds * pr.kappa;
                nx += ds * std::cos(mid);
                ny += ds * std::sin(mid);
                nyaw = std::atan2(std::sin(nyaw + ds * pr.kappa), std::cos(nyaw + ds * pr.kappa));
                const auto pt = eval.evaluatePose(tmap, veh, nx, ny, nyaw);
                if (!pt.feasible) {
                  ok = false;
                  break;
                }
                edge_cost += pt.cost * sub_ds;
              }
            }
            if (!ok) continue;
            if (pr.dir < 0) edge_cost *= hopts.reverse_penalty;
            const std::size_t dst_i = query_xy.size();
            query_xy.emplace_back(nx, ny);
            edges.push_back({src_i, dst_i, edge_cost});
          }
        }
      }
    }

    ASSERT_GT(edges.size(), 400u) << veh.name;
    const auto h_batch = planner.evaluateHeuristicBatch(tmap, veh, req, query_xy);
    std::size_t consistency_violations = 0;
    double max_excess = 0.0;
    for (const auto& e : edges) {
      const double h_q = h_batch[e.src_idx];
      const double h_qn = h_batch[e.dst_idx];
      if (!std::isfinite(h_q) || !std::isfinite(h_qn)) continue;
      const double excess = h_q - (e.step_cost + h_qn);
      if (excess > 1e-7) {
        ++consistency_violations;
        max_excess = std::max(max_excess, excess);
      }
    }
    EXPECT_EQ(consistency_violations, 0u)
        << veh.name << " max consistency excess = " << max_excess;

    // (3) Full planning run at w_h = 1.0: strict admissibility h(start) <= g_total and 100% feasible!
    const auto dummy_trav = eval.evaluate(tmap, veh);
    const auto plan_res = planner.plan(tmap, dummy_trav, veh, req);
    ASSERT_TRUE(plan_res.success) << veh.name << ": " << plan_res.message;
    const auto start_h = planner.evaluateHeuristicBatch(tmap, veh, req, {{req.start.x, req.start.y}});
    ASSERT_EQ(start_h.size(), 1u);
    EXPECT_LE(start_h[0], plan_res.total_cost + 1e-7) << veh.name;
    const auto aud = tkp::auditTrajectory(tmap, veh, eval, plan_res.trajectory);
    EXPECT_DOUBLE_EQ(aud.feasible_ratio, 1.0) << veh.name;
  }
}

TEST(Isie2027ConferenceUpgradeTest, ControlledBaselinesAblationsCommonBudgetAndGooseSemanticSplit) {
  // 1) Verify 9-profile ISIE 2027 suite contract, YAML round-trip, and identical common node budget.
  const auto suite = tkp::makeIsie2027ConferencePlannerSuite();
  ASSERT_EQ(suite.size(), 9u);
  const std::array<std::string, 9> expected_ids = {
      "TerraKin", "B1_Binary_VehicleEDT", "B2_Iso_FixedHalo", "B3_Iso_VehicleScaled",
      "B4_SE2_SinglePlane", "A1_NoBelly", "A2_NoCanopy", "A3_EuclidHeuristic", "A4_ForwardOnly"};
  for (std::size_t i = 0; i < 9u; ++i) {
    EXPECT_EQ(suite[i].id, expected_ids[i]);
    EXPECT_DOUBLE_EQ(suite[i].heuristic_weight, 1.0);
    EXPECT_DOUBLE_EQ(suite[i].uncertainty_weight, 0.0);
    EXPECT_DOUBLE_EQ(suite[i].footprint_margin_m, 0.0);
    EXPECT_TRUE(suite[i].goal_ignore_yaw);
    EXPECT_TRUE(suite[i].distance_scaled_budget);
  }

  const std::string yaml_p =
      (std::filesystem::temp_directory_path() / "tkp_test_isie2027_planners.yaml").string();
  ASSERT_TRUE(tkp::savePlannerProfilesYaml(suite, yaml_p));
  std::vector<tkp::PlannerProfileSpec> loaded;
  ASSERT_TRUE(tkp::loadPlannerProfilesYaml(yaml_p, loaded));
  ASSERT_EQ(loaded.size(), 9u);
  EXPECT_EQ(loaded[3].mode, tkp::HybridAStarMode::VehicleScaledIsotropic);
  EXPECT_EQ(loaded[4].mode, tkp::HybridAStarMode::SinglePlaneSE2);
  EXPECT_FALSE(loaded[5].check_belly_clearance);
  EXPECT_FALSE(loaded[6].check_overhead_clearance);
  EXPECT_FALSE(loaded[7].use_anisotropic_heuristic);
  EXPECT_FALSE(loaded[8].allow_reverse);
  std::remove(yaml_p.c_str());

  // 2) Verify common distance-scaled node budget across ALL 9 planners on a belly + canopy scenario:
  //    - South lane (y = 8 m): 0.22 m sharp transverse belly ridge at x = 22 m (high-centers Passenger Car!)
  //    - Middle lane (y = 18 m): 2.50 m low canopy overhang at x = 22 m (passes Car, collides 3.65 m Truck!)
  //    - North lane (y = 28 m): clean open-sky flat detour (passable by all vehicles)
  const double res = 0.50;
  tkp::TerrainMap cmap(92, 72, res, 0.0, 0.0);
  for (int iy = 0; iy < cmap.height(); ++iy) {
    for (int ix = 0; ix < cmap.width(); ++ix) {
      const Eigen::Vector2d p = cmap.gridToWorld(ix, iy);
      auto& c = cmap.at(ix, iy);
      c.valid = true;
      c.surface = tkp::SurfaceClass::Asphalt;
      c.uncertainty = 0.0;

      // Divider walls at x in [20, 24] framing a 3.0 m south gate (y in (6.5, 9.5)),
      // an 8.0 m middle canopy gate (y in (14.0, 22.0)), and an open north gate (y > 24.0).
      if (p.x() >= 20.0 && p.x() <= 24.0 &&
          (p.y() <= 6.5 || (p.y() >= 9.5 && p.y() <= 14.0) || (p.y() >= 22.0 && p.y() <= 24.0))) {
        c.has_vertical_obstacle = true;
      }
      // Isolated straddled boulder in center of south gate ((22.25, 7.75), z = 0.33 m):
      // all 4 wheels of 4x4 SUV stay on flat z = 0 asphalt, and ~2% of ellipse samples hit z = 0.33 m
      // so B4 single-plane RMS (~0.045 m << 0.14 m) easily passes B4_SE2_SinglePlane, whereas true
      // undercarriage clearance (0.28 m - 0.33 m = -0.05 m < 0) high-centers the 4x4 SUV!
      if (p.y() >= 7.60 && p.y() <= 7.90 && p.x() >= 22.05 && p.x() <= 22.45) {
        c.elevation = 0.33;
        c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
        c.slope_rad = 0.0;
      }
      // Low 2.50 m canopy overhang in middle lane (14 < y < 22)
      if (p.x() >= 20.5 && p.x() <= 23.5 && p.y() > 14.0 && p.y() < 22.0) {
        c.overhead_clearance = 2.50;
      }
    }
  }

  const auto fleet = tkp::VehicleLibrary::rigidConferenceFleet();
  const auto& car = fleet[1];    // Passenger Car (for semantic audit below)
  const auto& suv = fleet[2];    // 4x4 SUV: ground_clearance = 0.24 m, max_roughness = 0.14 m
  const auto& truck = fleet[3];  // Rigid Box Truck: ground_clearance = 0.28 m, height = 3.65 m
  const tkp::TraversabilityEvaluator eval(tkp::TraversabilityWeights(2.0, 3.0, 2.5, 0.0, 1.5, 50.0));

  tkp::PlanRequest suv_req;
  suv_req.start = {6.0, 8.0, 0.0, 0.0};
  suv_req.goal = {40.0, 8.0, 0.0, 0.0};
  suv_req.reference_corridor_dist_m = 60.0;  // Expected budget: 45000 + 750 * 60 = 90000

  const auto dummy_suv = eval.evaluate(cmap, suv);
  std::vector<tkp::PlanResult> suv_results(9);
  for (std::size_t i = 0; i < 9u; ++i) {
    const tkp::HybridAStarPlanner pl(suite[i].toHybridAStarOptions(res, suv));
    suv_results[i] = pl.plan(cmap, dummy_suv, suv, suv_req);
    EXPECT_EQ(pl.lastEffectiveMaxExpansions(), 90000u) << suite[i].id;
  }

  // TerraKin (0) avoids the breakover berm (100% feasible), whereas B4_SE2_SinglePlane (4) and
  // A1_NoBelly (5) drive straight over the south breakover berm and high-center the 4x4 SUV!
  ASSERT_TRUE(suv_results[0].success);
  ASSERT_TRUE(suv_results[4].success);
  ASSERT_TRUE(suv_results[5].success);
  ASSERT_TRUE(suv_results[7].success);
  const auto aud_tk_suv = tkp::auditTrajectory(cmap, suv, eval, suv_results[0].trajectory);
  const auto aud_b4_suv = tkp::auditTrajectory(cmap, suv, eval, suv_results[4].trajectory);
  const auto aud_a1_suv = tkp::auditTrajectory(cmap, suv, eval, suv_results[5].trajectory);
  EXPECT_DOUBLE_EQ(aud_tk_suv.feasible_ratio, 1.0);
  EXPECT_GT(aud_tk_suv.min_belly_clearance_m, 0.0);
  EXPECT_LT(aud_b4_suv.min_belly_clearance_m, 0.0);
  EXPECT_LT(aud_a1_suv.min_belly_clearance_m, 0.0);

  // On Rigid Box Truck starting in middle lane (y = 18 m), TerraKin (0) and B3_Iso_VehicleScaled (3)
  // avoid the 2.50 m low canopy via the north gate, whereas B4 (4) and A2_NoCanopy (6) collide with canopy!
  tkp::PlanRequest truck_req;
  truck_req.start = {7.0, 18.0, 0.0, 0.0};
  truck_req.goal = {39.0, 18.0, 0.0, 0.0};
  truck_req.reference_corridor_dist_m = 200.0;  // Clamped to 150000!
  const auto dummy_truck = eval.evaluate(cmap, truck);

  const tkp::HybridAStarPlanner pl_tk_tr(suite[0].toHybridAStarOptions(res, truck));
  const tkp::HybridAStarPlanner pl_b3_tr(suite[3].toHybridAStarOptions(res, truck));
  const tkp::HybridAStarPlanner pl_b4_tr(suite[4].toHybridAStarOptions(res, truck));
  const tkp::HybridAStarPlanner pl_a2_tr(suite[6].toHybridAStarOptions(res, truck));
  const tkp::HybridAStarPlanner pl_a3_tr(suite[7].toHybridAStarOptions(res, truck));

  const auto res_tk_tr = pl_tk_tr.plan(cmap, dummy_truck, truck, truck_req);
  const auto res_b3_tr = pl_b3_tr.plan(cmap, dummy_truck, truck, truck_req);
  const auto res_b4_tr = pl_b4_tr.plan(cmap, dummy_truck, truck, truck_req);
  const auto res_a2_tr = pl_a2_tr.plan(cmap, dummy_truck, truck, truck_req);
  const auto res_a3_tr = pl_a3_tr.plan(cmap, dummy_truck, truck, truck_req);

  EXPECT_EQ(pl_tk_tr.lastEffectiveMaxExpansions(), 150000u);
  EXPECT_EQ(pl_a3_tr.lastEffectiveMaxExpansions(), 150000u);
  ASSERT_TRUE(res_tk_tr.success) << res_tk_tr.message;
  ASSERT_TRUE(res_b3_tr.success) << res_b3_tr.message;
  ASSERT_TRUE(res_b4_tr.success);
  ASSERT_TRUE(res_a2_tr.success);
  ASSERT_TRUE(res_a3_tr.success);

  EXPECT_DOUBLE_EQ(tkp::auditTrajectory(cmap, truck, eval, res_tk_tr.trajectory).feasible_ratio, 1.0);
  EXPECT_DOUBLE_EQ(tkp::auditTrajectory(cmap, truck, eval, res_b3_tr.trajectory).feasible_ratio, 1.0);
  EXPECT_LT(tkp::auditTrajectory(cmap, truck, eval, res_b4_tr.trajectory).feasible_ratio, 1.0);
  EXPECT_LT(tkp::auditTrajectory(cmap, truck, eval, res_a2_tr.trajectory).feasible_ratio, 1.0);
  EXPECT_LT(pl_tk_tr.lastExpandedNodes(), pl_a3_tr.lastExpandedNodes())
      << "TerraKin h_LB must expand strictly fewer nodes than A3 Euclidean heuristic around canopy wall";

  // 3) Verify clean 5-class GOOSE semantic split in analyzeRouteSweptVolume + CSV round-trip.
  std::vector<tkp::VehiclePose3D> poses = {
      {Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(0.0f, 0.0f, 1.0f), 0.0f}};
  std::vector<tkp::OctreeVertex> sem_cloud;
  auto pushPts = [&](std::uint8_t cls, int count, float x_off) {
    for (int i = 0; i < count; ++i) {
      tkp::OctreeVertex v;
      v.x = x_off + 0.05f * static_cast<float>(i);
      v.y = 0.0f;
      v.z = 0.60f;  // Strictly inside Passenger Car [0.145, 1.48] chassis OBB
      v.cls = cls;
      sem_cloud.push_back(v);
    }
  };
  pushPts(6u, 5, -0.6f);  // Hard Obstacle
  pushPts(4u, 4, -0.3f);  // Canopy & Bush
  pushPts(2u, 3,  0.0f);  // Low Vegetation
  pushPts(1u, 2,  0.3f);  // Bare Terrain
  pushPts(0u, 1,  0.6f);  // Unlabeled

  tkp::SweptVolumeAuditOptions sv_opts;
  sv_opts.build_volume_mesh = false;
  const auto sv = tkp::analyzeRouteSweptVolume(car, poses, sem_cloud, sv_opts, "goose_sem_test");
  EXPECT_EQ(sv.intruding_point_count, 15u);
  EXPECT_EQ(sv.intruding_obstacle_cls, 5u);
  EXPECT_EQ(sv.intruding_canopy_cls, 4u);
  EXPECT_EQ(sv.intruding_low_veg_cls, 3u);
  EXPECT_EQ(sv.intruding_ground_cls, 2u);
  EXPECT_EQ(sv.intruding_unlabeled_cls, 1u);
  EXPECT_EQ(sv.intruding_other_cls, 4u);

  tkp::CampaignTrialRow row;
  row.map_name = "goose_suburban";
  row.recipe_id = "R00_nominal";
  row.recipe_family = "Nominal";
  row.planner_id = "TerraKin";
  row.vehicle_name = "Passenger Car";
  row.plan_success = true;
  row.phys_sg_valid = true;
  row.effective_max_expansions = 90000u;
  row.intruding_obstacle_cls = sv.intruding_obstacle_cls;
  row.intruding_canopy_cls = sv.intruding_canopy_cls;
  row.intruding_low_veg_cls = sv.intruding_low_veg_cls;
  row.intruding_ground_cls = sv.intruding_ground_cls;
  row.intruding_unlabeled_cls = sv.intruding_unlabeled_cls;
  row.intruding_other_cls = sv.intruding_other_cls;

  const std::string csv_p =
      (std::filesystem::temp_directory_path() / "tkp_test_isie2027_results.csv").string();
  {
    std::ofstream ofs(csv_p);
    ofs << tkp::campaignResultsCsvHeader() << "\n" << tkp::formatCampaignTrialCsvRow(row) << "\n";
  }
  std::vector<tkp::CampaignTrialRow> rows_in;
  ASSERT_TRUE(tkp::loadCampaignResultsCsv(csv_p, rows_in));
  ASSERT_EQ(rows_in.size(), 1u);
  EXPECT_EQ(rows_in[0].intruding_obstacle_cls, 5u);
  EXPECT_EQ(rows_in[0].intruding_canopy_cls, 4u);
  EXPECT_EQ(rows_in[0].intruding_low_veg_cls, 3u);
  EXPECT_EQ(rows_in[0].intruding_ground_cls, 2u);
  EXPECT_EQ(rows_in[0].intruding_unlabeled_cls, 1u);
  EXPECT_TRUE(rows_in[0].phys_sg_valid);
  EXPECT_EQ(rows_in[0].effective_max_expansions, 90000u);
  std::remove(csv_p.c_str());
}

TEST(Isie2027ConferenceUpgradeTest, HellyCornerDiffractionPointGoalAdmissibilityAndNarrowStage1Parity) {
  constexpr double kPi = 3.14159265358979323846;
  const auto fleet = tkp::VehicleLibrary::rigidConferenceFleet();
  ASSERT_EQ(fleet.size(), 4u);
  const tkp::TraversabilityWeights weights(2.0, 3.0, 2.5, 0.0, 1.5, 50.0);
  const tkp::TraversabilityEvaluator eval(weights);

  // (a) U-Wall 90-deg corner diffraction + cross-cell high-contrast substep counterexample:
  //     step_length = 0.35 m, xy_resolution = 0.20 m, Delta = 0.50 m, r_goal = 1.00 m.
  {
    const double res = 0.50;
    tkp::TerrainMap umap(48, 48, res, 0.0, 0.0);
    for (int iy = 0; iy < umap.height(); ++iy) {
      for (int ix = 0; ix < umap.width(); ++ix) {
        const Eigen::Vector2d p = umap.gridToWorld(ix, iy);
        auto& c = umap.at(ix, iy);
        c.valid = true;
        c.surface = tkp::SurfaceClass::Asphalt;
        c.uncertainty = 0.0;
        // Sharp U-shaped obstacle wall framing goal (11.5, 9.5) with 90-deg exterior corners
        // around (9.0, 12.5) and (14.0, 12.5) where 2x1 knight moves are blocked.
        const bool top_bar = (p.x() >= 9.0 && p.x() <= 14.0 && p.y() >= 12.0 && p.y() <= 12.5);
        const bool left_leg = (p.x() >= 9.0 && p.x() <= 9.5 && p.y() >= 7.0 && p.y() <= 12.5);
        const bool right_leg = (p.x() >= 13.5 && p.x() <= 14.0 && p.y() >= 7.0 && p.y() <= 12.5);
        if (top_bar || left_leg || right_leg) {
          c.has_vertical_obstacle = true;
        }
        // Sharp cross-cell Asphalt -> Rock + step/roughness contrast band to stress substep_pad_m.
        if (!c.has_vertical_obstacle && p.x() >= 16.0 && p.x() <= 19.0 && p.y() >= 9.0 && p.y() <= 15.0) {
          c.surface = tkp::SurfaceClass::Rock;
          c.roughness = 0.05;
          c.step_height = 0.08;
        }
      }
    }

    tkp::VehicleModel agv = fleet[0];
    agv.surface_cost_multiplier[tkp::SurfaceClass::Rock] = 12.0;

    tkp::HybridAStarOptions hopts;
    hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
    hopts.xy_resolution = 0.20;
    hopts.yaw_bins = 72;
    hopts.step_length = 0.35;
    hopts.collision_substeps = 8;
    hopts.goal_xy_tolerance = 1.00;
    hopts.goal_ignore_yaw = true;
    hopts.heuristic_weight = 1.0;
    hopts.use_anisotropic_heuristic = true;
    hopts.allow_reverse = true;
    hopts.check_belly_clearance = true;
    hopts.check_overhead_clearance = true;
    hopts.traversability_weights = weights;

    const tkp::HybridAStarPlanner planner(hopts);
    tkp::PlanRequest req;
    req.start = {13.80, 13.30, -kPi / 3.0, 0.0};
    req.goal = {11.50, 9.50, 0.0, 0.0};

    const double yaw_bin_rad = 2.0 * kPi / static_cast<double>(hopts.yaw_bins);
    const double step_len = std::max(hopts.step_length, 1.5 * hopts.xy_resolution);
    struct Prim {
      int dir;
      int rot_steps;
      double kappa;
      double length;
    };
    std::vector<Prim> prims;
    for (double k : {-0.5, 0.0, 0.5}) {
      prims.push_back({+1, 1, k, step_len});
      prims.push_back({-1, 1, k, step_len});
    }
    for (int bins : {1, -1, 3, -3, 9, -9}) {
      const int ns = std::abs(bins);
      prims.push_back({0, ns, static_cast<double>(bins) * yaw_bin_rad,
                       static_cast<double>(ns) * ((ns == 1) ? 0.20 : 0.195)});
    }

    struct EdgeSample {
      std::size_t src_idx;
      std::size_t dst_idx;
      double step_cost;
    };
    std::vector<std::pair<double, double>> query_xy;
    std::vector<EdgeSample> edges;

    auto samplePoseAndEdges = [&](double x, double y, double yaw) {
      if (!eval.evaluatePose(umap, agv, x, y, yaw).feasible) return;
      const std::size_t src_i = query_xy.size();
      query_xy.emplace_back(x, y);
      for (const auto& pr : prims) {
        double nx = x;
        double ny = y;
        double nyaw = yaw;
        double edge_cost = 0.0;
        bool ok = true;
        if (pr.dir == 0) {
          const double sub_dyaw = pr.kappa / static_cast<double>(pr.rot_steps);
          const double sub_len = pr.length / static_cast<double>(pr.rot_steps);
          for (int s = 1; s <= pr.rot_steps; ++s) {
            nyaw = std::atan2(std::sin(yaw + s * sub_dyaw), std::cos(yaw + s * sub_dyaw));
            const auto pt = eval.evaluatePose(umap, agv, nx, ny, nyaw);
            if (!pt.feasible) {
              ok = false;
              break;
            }
            edge_cost += pt.cost * sub_len;
          }
        } else {
          const int nsub = std::max(
              hopts.collision_substeps,
              static_cast<int>(std::ceil(pr.length / std::max(0.20, 0.5 * res))));
          const double sub_ds = pr.length / static_cast<double>(nsub);
          for (int s = 1; s <= nsub; ++s) {
            const double ds = static_cast<double>(pr.dir) * sub_ds;
            const double mid = nyaw + 0.5 * ds * pr.kappa;
            nx += ds * std::cos(mid);
            ny += ds * std::sin(mid);
            nyaw = std::atan2(std::sin(nyaw + ds * pr.kappa), std::cos(nyaw + ds * pr.kappa));
            const auto pt = eval.evaluatePose(umap, agv, nx, ny, nyaw);
            if (!pt.feasible) {
              ok = false;
              break;
            }
            edge_cost += pt.cost * sub_ds;
          }
        }
        if (!ok) continue;
        if (pr.dir < 0) edge_cost *= hopts.reverse_penalty;
        const std::size_t dst_i = query_xy.size();
        query_xy.emplace_back(nx, ny);
        edges.push_back({src_i, dst_i, edge_cost});
      }
    };

    // Dense grid around both 90-deg U-wall diffraction corners + Rock substep boundary + exact (-60 deg) ray.
    samplePoseAndEdges(13.80, 12.30, -kPi / 3.0);
    samplePoseAndEdges(14.80, 13.30, -kPi / 3.0);
    for (double x = 7.20; x <= 17.40; x += 0.30) {
      for (double y = 10.60; y <= 15.10; y += 0.30) {
        for (int yb = 0; yb < 72; yb += 6) {
          samplePoseAndEdges(x, y, -kPi + static_cast<double>(yb) * yaw_bin_rad);
        }
      }
    }

    ASSERT_GT(edges.size(), 4000u);
    const auto h_vals = planner.evaluateHeuristicBatch(umap, agv, req, query_xy);
    std::size_t violations = 0;
    double max_excess = -1e9;
    for (const auto& e : edges) {
      const double h_q = h_vals[e.src_idx];
      const double h_qn = h_vals[e.dst_idx];
      if (!std::isfinite(h_q) || !std::isfinite(h_qn)) continue;
      const double excess = h_q - (e.step_cost + h_qn);
      max_excess = std::max(max_excess, excess);
      if (excess > 1e-11) {
        ++violations;
      }
    }
    EXPECT_EQ(violations, 0u) << "U-wall corner diffraction max excess = " << max_excess;
  }

  // (b) Uniform Rock isolated point-goal seed counterexample:
  //     mu_AGV = 12.0, Delta = 0.50 m, r_goal = 0.002 m, p_g = (-0.04, -0.04),
  //     q_start = (0.25, 0.25, -135 deg), step_length = 0.409 m (1 straight step reaches B(p_g, r_goal)
  //     with exact cost g*(q_start) = 12.0 * 0.409 = 4.908).
  {
    const double res = 0.50;
    tkp::TerrainMap rmap(16, 16, res, -4.0, -4.0);
    for (int iy = 0; iy < rmap.height(); ++iy) {
      for (int ix = 0; ix < rmap.width(); ++ix) {
        auto& c = rmap.at(ix, iy);
        c.valid = true;
        c.surface = tkp::SurfaceClass::Rock;
        c.uncertainty = 0.0;
      }
    }

    tkp::VehicleModel agv = fleet[0];
    agv.surface_cost_multiplier[tkp::SurfaceClass::Rock] = 12.0;

    tkp::HybridAStarOptions hopts;
    hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
    hopts.xy_resolution = 0.20;
    hopts.yaw_bins = 72;
    hopts.step_length = 0.409;
    hopts.collision_substeps = 8;
    hopts.goal_xy_tolerance = 0.002;
    hopts.goal_ignore_yaw = true;
    hopts.heuristic_weight = 1.0;
    hopts.use_anisotropic_heuristic = true;
    hopts.allow_reverse = true;
    hopts.check_belly_clearance = true;
    hopts.check_overhead_clearance = true;
    hopts.traversability_weights = weights;

    tkp::PlanRequest req;
    req.start = {0.25, 0.25, -0.75 * kPi, 0.0};
    req.goal = {-0.04, -0.04, 0.0, 0.0};

    const tkp::HybridAStarPlanner planner_wh1(hopts);
    tkp::HybridAStarOptions hopts_dijkstra = hopts;
    hopts_dijkstra.heuristic_weight = 0.0;
    hopts_dijkstra.use_anisotropic_heuristic = false;
    const tkp::HybridAStarPlanner planner_wh0(hopts_dijkstra);

    const auto dummy_trav = eval.evaluate(rmap, agv);
    const auto res_wh1 = planner_wh1.plan(rmap, dummy_trav, agv, req);
    const auto res_wh0 = planner_wh0.plan(rmap, dummy_trav, agv, req);
    ASSERT_TRUE(res_wh1.success) << res_wh1.message;
    ASSERT_TRUE(res_wh0.success) << res_wh0.message;
    EXPECT_NEAR(res_wh0.total_cost, 12.0 * 0.409, 1e-10);
    EXPECT_NEAR(res_wh1.total_cost, res_wh0.total_cost, 1e-10);

    const auto h_start = planner_wh1.evaluateHeuristicBatch(rmap, agv, req, {{req.start.x, req.start.y}});
    ASSERT_EQ(h_start.size(), 1u);
    EXPECT_LE(h_start[0], res_wh0.total_cost + 1e-11)
        << "h(q_start)=" << h_start[0] << " exceeded g*(q_start)=" << res_wh0.total_cost;
  }

  // (c) evaluatePose vs evalState Stage-1 parity on a 0.40 m-wide narrow vehicle over a forbidden center cell.
  {
    tkp::VehicleModel narrow = fleet[0];
    narrow.name = "NarrowSensorBot";
    narrow.length = 0.80;
    narrow.width = 0.40;
    narrow.height = 0.65;
    narrow.wheelbase = 0.50;
    narrow.track_width = 0.32;
    narrow.surface_cost_multiplier[tkp::SurfaceClass::Soil] = 60.0;  // >= forbidden_surface_threshold (50.0)

    tkp::TerrainMap nmap(20, 20, 0.50, 0.0, 0.0);
    for (int iy = 0; iy < nmap.height(); ++iy) {
      for (int ix = 0; ix < nmap.width(); ++ix) {
        auto& c = nmap.at(ix, iy);
        c.valid = true;
        c.surface = tkp::SurfaceClass::Asphalt;
        c.uncertainty = 0.0;
        c.overhead_clearance = 0.40;  // Low canopy everywhere around center cell
      }
    }
    // Make center cell (10, 10) = [5.0, 5.5) x [5.0, 5.5) clear overhead but forbidden Soil surface:
    // Stage-1 must catch SurfaceForbidden immediately before checking perimeter overhead clearance!
    nmap.at(10, 10).overhead_clearance = 5.00;
    nmap.at(10, 10).surface = tkp::SurfaceClass::Soil;

    tkp::HybridAStarOptions hopts;
    hopts.mode = tkp::HybridAStarMode::TerraKinSE2;
    hopts.xy_resolution = 0.50;
    hopts.yaw_bins = 72;
    hopts.step_length = 0.80;
    hopts.traversability_weights = weights;
    hopts.check_overhead_clearance = true;
    const tkp::HybridAStarPlanner planner(hopts);
    const auto dummy_trav = eval.evaluate(nmap, narrow);

    // Clear goal cell region so goal itself is feasible and only Start tests (10, 10).
    for (int iy = 14; iy <= 18; ++iy) {
      for (int ix = 14; ix <= 18; ++ix) {
        nmap.at(ix, iy).overhead_clearance = 5.00;
      }
    }

    for (double yaw : {0.0, 0.25 * kPi, -0.25 * kPi, 0.5 * kPi}) {
      for (double off : {0.02, 0.25, 0.48}) {
        const double sx = 5.0 + off;
        const double sy = 5.0 + off;
        const auto pt = eval.evaluatePose(nmap, narrow, sx, sy, yaw);
        EXPECT_FALSE(pt.feasible);
        EXPECT_EQ(pt.limiting_factor, tkp::LimitingFactor::SurfaceForbidden);

        tkp::PlanRequest req;
        req.start = {sx, sy, yaw, 0.0};
        req.goal = {8.25, 8.25, 0.0, 0.0};
        const auto pres = planner.plan(nmap, dummy_trav, narrow, req);
        EXPECT_FALSE(pres.success);
        EXPECT_NE(pres.message.find("Start pose is infeasible"), std::string::npos);
      }
    }
  }
}

}  // namespace
