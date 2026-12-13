#pragma once

#include "tkp/vehicle/vehicle_model.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace tkp {

// Manages the 5 immutable core ("kemik") vehicle archetypes (Motorcycle, AGV, Passenger Car,
// Jeep, Truck) alongside user-defined vehicle variations and custom types persisted to YAML.
// Core archetypes are strictly locked: attempting to overwrite, rename, or delete them fails,
// and modifying a core archetype always creates a new user variation instead.
class VehicleLibrary {
 public:
  static VehicleLibrary makeWithCoreArchetypes();
  static std::vector<VehicleModel> coreArchetypes();
  // 4-vehicle rigid conference benchmark fleet:
  //   AGV (TrackedSkidSteer), Passenger Car (WheeledAckermann),
  //   SUV (WheeledAckermann), Rigid Box Truck (WheeledAckermann).
  static std::vector<VehicleModel> rigidConferenceFleet();
  static std::string defaultUserConfigPath();
  static std::string normalizeBaseType(const std::string& raw);
  static VehicleModel sanitizeVehicle(const VehicleModel& in, bool force_builtin = false);

  bool loadUserVariationsFromYaml(const std::string& path);
  bool saveUserVariationsToYaml(const std::string& path) const;

  const std::vector<VehicleModel>& vehicles() const { return vehicles_; }
  std::size_t size() const { return vehicles_.size(); }
  std::size_t coreCount() const { return core_count_; }

  bool isCoreIndex(std::size_t idx) const;
  bool isCoreName(const std::string& name) const;
  bool nameExists(const std::string& name, std::size_t ignore_idx = static_cast<std::size_t>(-1)) const;
  std::string suggestVariationName(const std::string& base_name) const;

  // Creates a new user-defined variation (or custom vehicle type). Always marks is_builtin=false.
  // Fails if name is empty or collides (case-insensitively) with any existing/core vehicle name.
  bool addVariation(const VehicleModel& model, std::size_t* out_index = nullptr);

  // Updates an existing USER variation in-place. Strictly rejects locked core archetypes.
  bool updateUserVariation(std::size_t idx, const VehicleModel& updated);

  // Renames an existing USER variation. Strictly rejects locked core archetypes and duplicate names.
  bool renameUserVariation(std::size_t idx, const std::string& new_name);

  // Deletes an existing USER variation. Strictly rejects locked core archetypes.
  bool deleteUserVariation(std::size_t idx);

 private:
  std::vector<VehicleModel> vehicles_;
  std::size_t core_count_ = 0;
};

}  // namespace tkp
