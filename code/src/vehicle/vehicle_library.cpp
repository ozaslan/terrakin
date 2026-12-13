#include "tkp/vehicle/vehicle_library.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace tkp {

namespace {

std::string trimCopy(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string toLowerCopy(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

double finiteClamp(double v, double lo, double hi, double fallback) {
  if (!std::isfinite(v)) return fallback;
  return std::clamp(v, lo, hi);
}

void ensureSurfaceMultipliers(VehicleModel& v) {
  auto setIfMissing = [&](SurfaceClass sc, double val) {
    const auto it = v.surface_cost_multiplier.find(sc);
    if (it == v.surface_cost_multiplier.end() || !std::isfinite(it->second) || it->second <= 0.0) {
      v.surface_cost_multiplier[sc] = val;
    }
  };
  setIfMissing(SurfaceClass::Asphalt, 1.0);
  setIfMissing(SurfaceClass::Gravel, 1.4);
  setIfMissing(SurfaceClass::Soil, 2.2);
  setIfMissing(SurfaceClass::LowVegetation, 3.0);
  setIfMissing(SurfaceClass::Rock, 25.0);
  setIfMissing(SurfaceClass::Obstacle, 1000.0);
  setIfMissing(SurfaceClass::Unknown, 4.0);
}

}  // namespace

std::string VehicleLibrary::normalizeBaseType(const std::string& raw) {
  const std::string low = toLowerCopy(trimCopy(raw));
  if (low == "motorcycle" || low == "motosiklet" || low == "moto") return "motorcycle";
  if (low == "agv" || low == "ugv") return "agv";
  if (low == "passenger_car" || low == "car" || low == "sedan" || low == "binek_otomobil") {
    return "passenger_car";
  }
  if (low == "jeep" || low == "suv" || low == "4x4" || low == "4x4_suv" || low == "4x4 suv" ||
      low == "offroad") {
    return "jeep";
  }
  if (low == "truck" || low == "kamyon" || low == "semi_truck" || low == "rigid_box_truck" ||
      low == "rigid box truck" || low == "box_truck") {
    return "truck";
  }
  return "custom";
}

VehicleModel VehicleLibrary::sanitizeVehicle(const VehicleModel& in, bool force_builtin) {
  VehicleModel v = in;
  v.name = trimCopy(v.name);
  v.base_type = normalizeBaseType(v.base_type);
  v.is_builtin = force_builtin;

  v.length = finiteClamp(v.length, 0.40, 25.0, 4.5);
  v.width = finiteClamp(v.width, 0.30, 5.0, 1.85);
  v.height = finiteClamp(v.height, 0.25, 6.0, 1.50);
  v.wheelbase = finiteClamp(v.wheelbase, 0.20, std::max(0.25, v.length * 0.95), std::min(2.7, v.length * 0.65));
  v.track_width = finiteClamp(v.track_width, 0.12, v.width, std::min(1.6, v.width * 0.85));
  v.ground_clearance = finiteClamp(v.ground_clearance, 0.02, std::max(0.05, v.height * 0.60), 0.16);
  v.cg_height = (!std::isfinite(v.cg_height) || v.cg_height <= 0.0)
                    ? 0.0
                    : std::clamp(v.cg_height, 0.08, std::max(0.10, v.height * 0.90));
  v.mass_kg = finiteClamp(v.mass_kg, 10.0, 120000.0, 1500.0);
  v.max_speed = finiteClamp(v.max_speed, 0.2, 60.0, 15.0);
  v.max_accel = finiteClamp(v.max_accel, 0.1, 15.0, 2.5);
  v.max_pitch_deg = finiteClamp(v.max_pitch_deg, 2.0, 55.0, 15.0);
  v.max_roll_deg = finiteClamp(v.max_roll_deg, 2.0, 55.0, 12.0);
  v.max_step_height = finiteClamp(v.max_step_height, 0.01, 1.20, 0.10);
  v.max_roughness = finiteClamp(v.max_roughness, 0.01, 0.60, 0.05);

  if (v.locomotion == LocomotionType::TrackedSkidSteer) {
    v.max_steering_angle_deg = 90.0;
    v.min_turning_radius = 0.0;
  } else {
    if (std::isfinite(v.max_steering_angle_deg) && v.max_steering_angle_deg > 1e-3) {
      v.max_steering_angle_deg = std::clamp(v.max_steering_angle_deg, 1.0, 75.0);
      v.syncTurningRadiusFromSteering();
    } else if (std::isfinite(v.min_turning_radius) && v.min_turning_radius > 0.1) {
      v.min_turning_radius = std::clamp(v.min_turning_radius, 0.5, 60.0);
      v.max_steering_angle_deg = v.effectiveMaxSteeringAngleDeg();
    } else {
      v.max_steering_angle_deg = 28.0;
      v.syncTurningRadiusFromSteering();
    }
  }

  ensureSurfaceMultipliers(v);
  return v;
}

std::vector<VehicleModel> VehicleLibrary::coreArchetypes() {
  std::vector<VehicleModel> list;
  list.reserve(5);

  // 1. Motorcycle (Motosiklet) — narrow, nimble, active rider lateral balance
  {
    VehicleModel v;
    v.name = "Motorcycle";
    v.base_type = "motorcycle";
    v.is_builtin = true;
    v.locomotion = LocomotionType::WheeledAckermann;
    v.length = 2.15;
    v.width = 0.85;
    v.height = 1.25;
    v.wheelbase = 1.45;
    v.track_width = 0.22;
    v.ground_clearance = 0.20;
    v.cg_height = 0.62;
    v.max_steering_angle_deg = 35.0;
    v.syncTurningRadiusFromSteering();
    v.mass_kg = 210.0;
    v.max_speed = 28.0;
    v.max_accel = 5.5;
    v.max_pitch_deg = 24.0;
    v.max_roll_deg = 20.0;
    v.max_step_height = 0.16;
    v.max_roughness = 0.08;
    v.active_roll_balance = true;
    v.surface_cost_multiplier = {
        {SurfaceClass::Asphalt, 1.0},
        {SurfaceClass::Gravel, 1.25},
        {SurfaceClass::Soil, 1.6},
        {SurfaceClass::LowVegetation, 2.2},
        {SurfaceClass::Rock, 18.0},
        {SurfaceClass::Obstacle, 1000.0},
        {SurfaceClass::Unknown, 3.0},
    };
    list.push_back(sanitizeVehicle(v, true));
  }

  // 2. AGV (Autonomous Ground Vehicle) — compact skid-steer with zero-radius point turn
  {
    VehicleModel v;
    v.name = "AGV";
    v.base_type = "agv";
    v.is_builtin = true;
    v.locomotion = LocomotionType::TrackedSkidSteer;
    v.length = 1.15;
    v.width = 0.80;
    v.height = 0.65;
    v.wheelbase = 0.72;
    v.track_width = 0.68;
    v.ground_clearance = 0.14;
    v.cg_height = 0.30;
    v.max_steering_angle_deg = 90.0;
    v.min_turning_radius = 0.0;
    v.mass_kg = 140.0;
    v.max_speed = 3.5;
    v.max_accel = 1.8;
    v.max_pitch_deg = 22.0;
    v.max_roll_deg = 18.0;
    v.max_step_height = 0.12;
    v.max_roughness = 0.07;
    v.active_roll_balance = false;
    v.surface_cost_multiplier = {
        {SurfaceClass::Asphalt, 1.0},
        {SurfaceClass::Gravel, 1.15},
        {SurfaceClass::Soil, 1.45},
        {SurfaceClass::LowVegetation, 1.8},
        {SurfaceClass::Rock, 12.0},
        {SurfaceClass::Obstacle, 1000.0},
        {SurfaceClass::Unknown, 2.5},
    };
    list.push_back(sanitizeVehicle(v, true));
  }

  // 3. Passenger Car (Binek Otomobil) — road-oriented Ackermann sedan
  {
    VehicleModel v;
    v.name = "Passenger Car";
    v.base_type = "passenger_car";
    v.is_builtin = true;
    v.locomotion = LocomotionType::WheeledAckermann;
    v.length = 4.55;
    v.width = 1.85;
    v.height = 1.48;
    v.wheelbase = 2.72;
    v.track_width = 1.58;
    v.ground_clearance = 0.15;
    v.cg_height = 0.56;
    v.max_steering_angle_deg = 28.0;
    v.syncTurningRadiusFromSteering();
    v.mass_kg = 1550.0;
    v.max_speed = 22.0;
    v.max_accel = 3.0;
    v.max_pitch_deg = 15.0;
    v.max_roll_deg = 12.0;
    v.max_step_height = 0.10;
    v.max_roughness = 0.04;
    v.active_roll_balance = false;
    v.surface_cost_multiplier = {
        {SurfaceClass::Asphalt, 1.0},
        {SurfaceClass::Gravel, 1.4},
        {SurfaceClass::Soil, 2.5},
        {SurfaceClass::LowVegetation, 3.8},
        {SurfaceClass::Rock, 100.0},
        {SurfaceClass::Obstacle, 1000.0},
        {SurfaceClass::Unknown, 4.0},
    };
    list.push_back(sanitizeVehicle(v, true));
  }

  // 4. Jeep (4x4 Off-Road) — high clearance, steep pitch/roll capability
  {
    VehicleModel v;
    v.name = "Jeep";
    v.base_type = "jeep";
    v.is_builtin = true;
    v.locomotion = LocomotionType::WheeledAckermann;
    v.length = 4.78;
    v.width = 1.92;
    v.height = 1.88;
    v.wheelbase = 2.95;
    v.track_width = 1.66;
    v.ground_clearance = 0.28;
    v.cg_height = 0.76;
    v.max_steering_angle_deg = 32.0;
    v.syncTurningRadiusFromSteering();
    v.mass_kg = 2150.0;
    v.max_speed = 20.0;
    v.max_accel = 2.6;
    v.max_pitch_deg = 28.0;
    v.max_roll_deg = 22.0;
    v.max_step_height = 0.26;
    v.max_roughness = 0.14;
    v.active_roll_balance = false;
    v.surface_cost_multiplier = {
        {SurfaceClass::Asphalt, 1.0},
        {SurfaceClass::Gravel, 1.05},
        {SurfaceClass::Soil, 1.2},
        {SurfaceClass::LowVegetation, 1.4},
        {SurfaceClass::Rock, 3.5},
        {SurfaceClass::Obstacle, 1000.0},
        {SurfaceClass::Unknown, 2.0},
    };
    list.push_back(sanitizeVehicle(v, true));
  }

  // 5. Truck (Kamyon) — heavy single-body rigid commercial box truck, tight slope/roll envelope
  {
    VehicleModel v;
    v.name = "Truck";
    v.base_type = "truck";
    v.is_builtin = true;
    v.locomotion = LocomotionType::WheeledAckermann;
    v.length = 9.20;
    v.width = 2.55;
    v.height = 3.65;
    v.wheelbase = 5.20;
    v.track_width = 2.12;
    v.ground_clearance = 0.30;
    v.cg_height = 1.45;
    v.max_steering_angle_deg = 27.0;
    v.syncTurningRadiusFromSteering();
    v.mass_kg = 18000.0;
    v.max_speed = 16.0;
    v.max_accel = 1.2;
    v.max_pitch_deg = 10.0;
    v.max_roll_deg = 7.5;
    v.max_step_height = 0.12;
    v.max_roughness = 0.05;
    v.active_roll_balance = false;
    v.surface_cost_multiplier = {
        {SurfaceClass::Asphalt, 1.0},
        {SurfaceClass::Gravel, 2.0},
        {SurfaceClass::Soil, 80.0},
        {SurfaceClass::LowVegetation, 100.0},
        {SurfaceClass::Rock, 1000.0},
        {SurfaceClass::Obstacle, 1000.0},
        {SurfaceClass::Unknown, 100.0},
    };
    list.push_back(sanitizeVehicle(v, true));
  }

  return list;
}

std::vector<VehicleModel> VehicleLibrary::rigidConferenceFleet() {
  const auto core = coreArchetypes();
  std::vector<VehicleModel> fleet;
  fleet.reserve(4);
  for (const auto& v : core) {
    if (v.base_type == "motorcycle") {
      continue;  // Two-wheeled active-lean dynamics excluded from rigid 4-contact benchmark.
    }
    VehicleModel rv = v;
    if (rv.base_type == "jeep") {
      rv.name = "SUV";
      rv.locomotion = LocomotionType::WheeledAckermann;
    } else if (rv.base_type == "truck") {
      rv.name = "Rigid Box Truck";
      rv.locomotion = LocomotionType::WheeledAckermann;
      rv.active_roll_balance = false;
    }
    fleet.push_back(sanitizeVehicle(rv, true));
  }
  return fleet;
}

VehicleLibrary VehicleLibrary::makeWithCoreArchetypes() {
  VehicleLibrary lib;
  lib.vehicles_ = coreArchetypes();
  lib.core_count_ = lib.vehicles_.size();
  return lib;
}

std::string VehicleLibrary::defaultUserConfigPath() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return (std::filesystem::path(xdg) / "TerraKin" / "vehicle_types.yaml").string();
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return (std::filesystem::path(home) / ".config" / "TerraKin" / "vehicle_types.yaml").string();
  }
  return "vehicle_types.yaml";
}

bool VehicleLibrary::isCoreIndex(std::size_t idx) const {
  return idx < core_count_ && idx < vehicles_.size() && vehicles_[idx].is_builtin;
}

bool VehicleLibrary::isCoreName(const std::string& name) const {
  const std::string key = toLowerCopy(trimCopy(name));
  if (key.empty()) return false;
  for (std::size_t i = 0; i < core_count_ && i < vehicles_.size(); ++i) {
    if (toLowerCopy(vehicles_[i].name) == key) return true;
  }
  return false;
}

bool VehicleLibrary::nameExists(const std::string& name, std::size_t ignore_idx) const {
  const std::string key = toLowerCopy(trimCopy(name));
  if (key.empty()) return false;
  for (std::size_t i = 0; i < vehicles_.size(); ++i) {
    if (i == ignore_idx) continue;
    if (toLowerCopy(vehicles_[i].name) == key) return true;
  }
  return false;
}

std::string VehicleLibrary::suggestVariationName(const std::string& base_name) const {
  const std::string clean = trimCopy(base_name).empty() ? "Custom Vehicle" : trimCopy(base_name);
  for (int k = 1; k <= 999; ++k) {
    const std::string cand = clean + " (Var " + std::to_string(k) + ")";
    if (!nameExists(cand)) return cand;
  }
  return clean + " (Custom)";
}

bool VehicleLibrary::addVariation(const VehicleModel& model, std::size_t* out_index) {
  VehicleModel clean = sanitizeVehicle(model, false);
  if (clean.name.empty() || isCoreName(clean.name) || nameExists(clean.name)) {
    return false;
  }
  vehicles_.push_back(std::move(clean));
  if (out_index != nullptr) *out_index = vehicles_.size() - 1u;
  return true;
}

bool VehicleLibrary::updateUserVariation(std::size_t idx, const VehicleModel& updated) {
  if (idx >= vehicles_.size() || isCoreIndex(idx)) {
    return false;
  }
  VehicleModel clean = sanitizeVehicle(updated, false);
  if (clean.name.empty()) {
    clean.name = vehicles_[idx].name;
  }
  if (isCoreName(clean.name) || nameExists(clean.name, idx)) {
    return false;
  }
  vehicles_[idx] = std::move(clean);
  return true;
}

bool VehicleLibrary::renameUserVariation(std::size_t idx, const std::string& new_name) {
  if (idx >= vehicles_.size() || isCoreIndex(idx)) {
    return false;
  }
  const std::string trimmed = trimCopy(new_name);
  if (trimmed.empty() || isCoreName(trimmed) || nameExists(trimmed, idx)) {
    return false;
  }
  vehicles_[idx].name = trimmed;
  return true;
}

bool VehicleLibrary::deleteUserVariation(std::size_t idx) {
  if (idx >= vehicles_.size() || isCoreIndex(idx)) {
    return false;
  }
  vehicles_.erase(vehicles_.begin() + static_cast<std::ptrdiff_t>(idx));
  return true;
}

bool VehicleLibrary::loadUserVariationsFromYaml(const std::string& path) {
  if (path.empty() || !std::filesystem::exists(path)) {
    return false;
  }
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root || !root.IsMap()) return false;
    const YAML::Node seq = root["vehicles"];
    if (!seq || !seq.IsSequence()) return false;

    for (const auto& node : seq) {
      if (!node.IsMap() || !node["name"]) continue;
      VehicleModel v;
      v.name = trimCopy(node["name"].as<std::string>(""));
      if (v.name.empty() || isCoreName(v.name) || nameExists(v.name)) continue;

      if (node["base_type"]) v.base_type = node["base_type"].as<std::string>("custom");
      if (node["locomotion"]) {
        try {
          v.locomotion = locomotionFromString(node["locomotion"].as<std::string>());
        } catch (...) {
          v.locomotion = LocomotionType::WheeledAckermann;
        }
      }
      if (node["length"]) v.length = node["length"].as<double>(v.length);
      if (node["width"]) v.width = node["width"].as<double>(v.width);
      if (node["height"]) v.height = node["height"].as<double>(v.height);
      if (node["wheelbase"]) v.wheelbase = node["wheelbase"].as<double>(v.wheelbase);
      if (node["track_width"]) v.track_width = node["track_width"].as<double>(v.track_width);
      if (node["ground_clearance"]) v.ground_clearance = node["ground_clearance"].as<double>(v.ground_clearance);
      if (node["cg_height"]) v.cg_height = node["cg_height"].as<double>(v.cg_height);
      if (node["max_steering_angle_deg"]) {
        v.max_steering_angle_deg = node["max_steering_angle_deg"].as<double>(v.max_steering_angle_deg);
      }
      if (node["min_turning_radius"]) {
        v.min_turning_radius = node["min_turning_radius"].as<double>(v.min_turning_radius);
      }
      if (node["mass_kg"]) v.mass_kg = node["mass_kg"].as<double>(v.mass_kg);
      if (node["max_speed"]) v.max_speed = node["max_speed"].as<double>(v.max_speed);
      if (node["max_accel"]) v.max_accel = node["max_accel"].as<double>(v.max_accel);
      if (node["max_pitch_deg"]) v.max_pitch_deg = node["max_pitch_deg"].as<double>(v.max_pitch_deg);
      if (node["max_roll_deg"]) v.max_roll_deg = node["max_roll_deg"].as<double>(v.max_roll_deg);
      if (node["max_step_height"]) v.max_step_height = node["max_step_height"].as<double>(v.max_step_height);
      if (node["max_roughness"]) v.max_roughness = node["max_roughness"].as<double>(v.max_roughness);
      if (node["active_roll_balance"]) {
        v.active_roll_balance = node["active_roll_balance"].as<bool>(false);
      }
      if (node["surface_cost_multiplier"] && node["surface_cost_multiplier"].IsMap()) {
        for (const auto& kv : node["surface_cost_multiplier"]) {
          try {
            const SurfaceClass sc = surfaceClassFromString(kv.first.as<std::string>());
            const double val = kv.second.as<double>();
            if (std::isfinite(val) && val > 0.0) {
              v.surface_cost_multiplier[sc] = val;
            }
          } catch (...) {
          }
        }
      }
      vehicles_.push_back(sanitizeVehicle(v, false));
    }
    return true;
  } catch (...) {
    return false;
  }
}

bool VehicleLibrary::saveUserVariationsToYaml(const std::string& path) const {
  if (path.empty()) return false;
  try {
    const std::filesystem::path dst(path);
    if (const auto parent = dst.parent_path(); !parent.empty()) {
      std::filesystem::create_directories(parent);
    }

    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "version" << YAML::Value << 1;
    out << YAML::Key << "vehicles" << YAML::Value << YAML::BeginSeq;
    for (const auto& v : vehicles_) {
      if (v.is_builtin) continue;  // Never write locked core archetypes into user variations file.
      out << YAML::BeginMap;
      out << YAML::Key << "name" << YAML::Value << v.name;
      out << YAML::Key << "base_type" << YAML::Value << v.base_type;
      out << YAML::Key << "locomotion" << YAML::Value << toString(v.locomotion);
      out << YAML::Key << "length" << YAML::Value << v.length;
      out << YAML::Key << "width" << YAML::Value << v.width;
      out << YAML::Key << "height" << YAML::Value << v.height;
      out << YAML::Key << "wheelbase" << YAML::Value << v.wheelbase;
      out << YAML::Key << "track_width" << YAML::Value << v.track_width;
      out << YAML::Key << "ground_clearance" << YAML::Value << v.ground_clearance;
      out << YAML::Key << "cg_height" << YAML::Value << v.cg_height;
      out << YAML::Key << "max_steering_angle_deg" << YAML::Value << v.max_steering_angle_deg;
      out << YAML::Key << "min_turning_radius" << YAML::Value << v.min_turning_radius;
      out << YAML::Key << "mass_kg" << YAML::Value << v.mass_kg;
      out << YAML::Key << "max_speed" << YAML::Value << v.max_speed;
      out << YAML::Key << "max_accel" << YAML::Value << v.max_accel;
      out << YAML::Key << "max_pitch_deg" << YAML::Value << v.max_pitch_deg;
      out << YAML::Key << "max_roll_deg" << YAML::Value << v.max_roll_deg;
      out << YAML::Key << "max_step_height" << YAML::Value << v.max_step_height;
      out << YAML::Key << "max_roughness" << YAML::Value << v.max_roughness;
      out << YAML::Key << "active_roll_balance" << YAML::Value << v.active_roll_balance;
      if (!v.surface_cost_multiplier.empty()) {
        out << YAML::Key << "surface_cost_multiplier" << YAML::Value << YAML::BeginMap;
        for (int s = 0; s <= static_cast<int>(SurfaceClass::Obstacle); ++s) {
          const auto sc = static_cast<SurfaceClass>(s);
          const auto it = v.surface_cost_multiplier.find(sc);
          if (it != v.surface_cost_multiplier.end() && std::isfinite(it->second)) {
            out << YAML::Key << toString(sc) << YAML::Value << it->second;
          }
        }
        out << YAML::EndMap;
      }
      out << YAML::EndMap;
    }
    out << YAML::EndSeq;
    out << YAML::EndMap;

    const std::filesystem::path tmp = dst.string() + ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
      if (!ofs) return false;
      ofs << out.c_str() << '\n';
      ofs.flush();
      if (!ofs.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
      std::filesystem::remove(tmp, ec);
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace tkp
