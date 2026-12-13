#include "tkp/vehicle/vehicle_model.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tkp {

namespace {
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
}

std::string toString(LocomotionType locomotion) {
  switch (locomotion) {
    case LocomotionType::WheeledAckermann:
      return "wheeled_ackermann";
    case LocomotionType::WheeledArticulated:
      return "wheeled_articulated";
    case LocomotionType::TrackedSkidSteer:
      return "tracked_skid_steer";
  }
  return "wheeled_ackermann";
}

LocomotionType locomotionFromString(const std::string& name) {
  if (name == "wheeled_ackermann") return LocomotionType::WheeledAckermann;
  if (name == "wheeled_articulated") return LocomotionType::WheeledArticulated;
  if (name == "tracked_skid_steer") return LocomotionType::TrackedSkidSteer;
  throw std::invalid_argument("Unknown locomotion type: " + name);
}

double VehicleModel::surfaceMultiplier(SurfaceClass surface) const {
  const auto it = surface_cost_multiplier.find(surface);
  if (it != surface_cost_multiplier.end()) {
    return it->second;
  }
  const auto unk = surface_cost_multiplier.find(SurfaceClass::Unknown);
  if (unk != surface_cost_multiplier.end()) {
    return unk->second;
  }
  return 1.0;
}

double VehicleModel::maxPitchRad() const {
  return max_pitch_deg * kDegToRad;
}

double VehicleModel::maxRollRad() const {
  return max_roll_deg * kDegToRad;
}

double VehicleModel::effectiveCgHeight() const {
  return (cg_height > 1e-6) ? cg_height : (0.42 * height);
}

double VehicleModel::effectiveMaxSteeringAngleDeg() const {
  if (locomotion == LocomotionType::TrackedSkidSteer) {
    return 90.0;
  }
  if (std::isfinite(max_steering_angle_deg) && max_steering_angle_deg > 1e-3) {
    return std::clamp(max_steering_angle_deg, 1.0, 75.0);
  }
  if (std::isfinite(min_turning_radius) && min_turning_radius > 1e-4 &&
      std::isfinite(wheelbase) && wheelbase > 1e-4) {
    return std::clamp(std::atan(wheelbase / min_turning_radius) / kDegToRad, 1.0, 75.0);
  }
  return 28.0;
}

void VehicleModel::syncTurningRadiusFromSteering() {
  if (locomotion == LocomotionType::TrackedSkidSteer) {
    min_turning_radius = 0.0;
    max_steering_angle_deg = 90.0;
    return;
  }
  const double steer_deg = std::clamp(
      (std::isfinite(max_steering_angle_deg) && max_steering_angle_deg > 1e-3)
          ? max_steering_angle_deg
          : effectiveMaxSteeringAngleDeg(),
      1.0, 75.0);
  max_steering_angle_deg = steer_deg;
  const double wb = (std::isfinite(wheelbase) && wheelbase > 0.05) ? wheelbase : 1.0;
  min_turning_radius = wb / std::tan(steer_deg * kDegToRad);
}

double VehicleModel::effectiveRollLimitRad() const {
  if (active_roll_balance) {
    return maxRollRad();
  }
  const double h_cg = std::max(effectiveCgHeight(), 1e-3);
  // Quasi-static tip-over angle with 0.85 safety factor, capped by rated max_roll_deg.
  const double static_tip = std::atan(track_width / (2.0 * h_cg)) * 0.85;
  return std::min(maxRollRad(), static_tip);
}

std::vector<VehicleModel> loadVehiclesFromYaml(const std::string& yaml_path) {
  const YAML::Node root = YAML::LoadFile(yaml_path);
  if (!root["vehicles"] || !root["vehicles"].IsSequence()) {
    throw std::runtime_error("YAML file does not contain a 'vehicles' sequence: " + yaml_path);
  }

  std::vector<VehicleModel> vehicles;
  for (const auto& node : root["vehicles"]) {
    VehicleModel v;
    v.name = node["name"].as<std::string>();
    v.locomotion = locomotionFromString(node["locomotion"].as<std::string>());
    v.length = node["length"].as<double>();
    v.width = node["width"].as<double>();
    v.height = node["height"].as<double>();
    v.wheelbase = node["wheelbase"].as<double>();
    v.track_width = node["track_width"].as<double>();
    v.ground_clearance = node["ground_clearance"].as<double>();
    if (node["base_type"]) {
      v.base_type = node["base_type"].as<std::string>();
    }
    if (node["cg_height"]) {
      v.cg_height = node["cg_height"].as<double>();
    }
    if (node["max_steering_angle_deg"]) {
      v.max_steering_angle_deg = node["max_steering_angle_deg"].as<double>();
    }
    if (node["active_roll_balance"]) {
      v.active_roll_balance = node["active_roll_balance"].as<bool>();
    }
    v.min_turning_radius = node["min_turning_radius"].as<double>();
    v.mass_kg = node["mass_kg"].as<double>();
    v.max_speed = node["max_speed"].as<double>();
    v.max_accel = node["max_accel"].as<double>();
    v.max_pitch_deg = node["max_pitch_deg"].as<double>();
    v.max_roll_deg = node["max_roll_deg"].as<double>();
    v.max_step_height = node["max_step_height"].as<double>();
    v.max_roughness = node["max_roughness"].as<double>();

    if (node["surface_cost_multiplier"] && node["surface_cost_multiplier"].IsMap()) {
      for (const auto& kv : node["surface_cost_multiplier"]) {
        const SurfaceClass sc = surfaceClassFromString(kv.first.as<std::string>());
        v.surface_cost_multiplier[sc] = kv.second.as<double>();
      }
    }
    vehicles.push_back(std::move(v));
  }
  return vehicles;
}

}  // namespace tkp
