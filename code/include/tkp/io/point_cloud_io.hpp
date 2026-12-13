#pragma once

#include "tkp/planning/kinodynamic_planner.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tkp {

struct PointCloudMetadata {
  std::uint64_t point_count = 0;
  double origin_x = 0.0;
  double origin_y = 0.0;
  double origin_z = 0.0;
};

// Loads compact binary .tkpc point cloud exported by code/scripts/laz_to_tkpc.py.
std::vector<TerrainPoint> loadPointCloudTkpc(
    const std::string& path,
    PointCloudMetadata* metadata = nullptr);

// Saves a TerrainMap to a simple binary/CSV grid for plotting and downstream analysis.
void saveTerrainMapCsv(const TerrainMap& terrain, const std::string& csv_path);

// Saves a 2D TraversabilityMap to CSV for visualization.
void saveTraversabilityMapCsv(const TraversabilityMap& trav, const std::string& csv_path);

// Saves a planned SE(2) trajectory to CSV.
void saveTrajectoryCsv(const std::vector<StateSE2>& trajectory, const std::string& csv_path);

}  // namespace tkp

