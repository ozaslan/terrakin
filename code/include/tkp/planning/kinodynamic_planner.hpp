#pragma once

#include "tkp/terrain/terrain_map.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <string>
#include <vector>

namespace tkp {

struct StateSE2 {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double speed = 0.0;
};

struct PlanRequest {
  StateSE2 start;
  StateSE2 goal;
  double timeout_sec = 5.0;
  // Optional planner-independent 2D corridor geodesic reference length (m) used when
  // distance_scaled_budget is active so all planners share the exact same max_expansions integer.
  double reference_corridor_dist_m = 0.0;
};

struct PlanResult {
  bool success = false;
  std::vector<StateSE2> trajectory;
  double path_length = 0.0;
  double total_cost = 0.0;
  double planning_time_ms = 0.0;
  std::string message;
};

class KinodynamicPlanner {
 public:
  virtual ~KinodynamicPlanner() = default;

  virtual std::string name() const = 0;

  virtual PlanResult plan(
      const TerrainMap& terrain,
      const TraversabilityMap& traversability,
      const VehicleModel& vehicle,
      const PlanRequest& request) const = 0;
};

}  // namespace tkp

