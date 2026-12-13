#pragma once

#include "tkp/terrain/terrain_map.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace tkp {

enum class LocomotionType {
  WheeledAckermann,
  WheeledArticulated,
  TrackedSkidSteer
};

std::string toString(LocomotionType locomotion);
LocomotionType locomotionFromString(const std::string& name);

struct VehicleModel {
  std::string name;
  std::string base_type;  // Core archetype key: motorcycle, agv, passenger_car, jeep, truck, custom
  bool is_builtin = false;
  LocomotionType locomotion = LocomotionType::WheeledAckermann;

  double length = 4.5;
  double width = 1.9;
  double height = 1.6;
  double wheelbase = 2.7;
  double track_width = 1.6;
  double ground_clearance = 0.16;
  double cg_height = 0.0;  // If <= 0, defaults to 0.42 * height.
  double max_steering_angle_deg = 0.0;  // If > 0, Ackermann front steering limit (deg).
  double min_turning_radius = 5.5;
  double mass_kg = 1500.0;

  double max_speed = 15.0;
  double max_accel = 2.5;
  double max_pitch_deg = 15.0;
  double max_roll_deg = 12.0;
  double max_step_height = 0.10;
  double max_roughness = 0.05;
  bool active_roll_balance = false;  // True for rider-balanced two-wheeled motorcycles.

  std::unordered_map<SurfaceClass, double> surface_cost_multiplier;

  double surfaceMultiplier(SurfaceClass surface) const;
  double maxPitchRad() const;
  double maxRollRad() const;
  double effectiveCgHeight() const;
  double effectiveMaxSteeringAngleDeg() const;
  void syncTurningRadiusFromSteering();
  // Quasi-static lateral stability angle bound: min(maxRollRad, atan(track_width / (2 * h_cg))),
  // or maxRollRad() when active_roll_balance is true (two-wheeled motorcycles).
  double effectiveRollLimitRad() const;
};

std::vector<VehicleModel> loadVehiclesFromYaml(const std::string& yaml_path);

}  // namespace tkp
