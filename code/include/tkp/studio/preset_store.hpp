#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace tkp::studio {

struct ToolPreset {
  std::string name;
  std::map<std::string, double> numbers;
  std::map<std::string, int> ints;
  std::map<std::string, bool> flags;
  std::map<std::string, std::string> strings;

  double getNumber(const std::string& key, double fallback) const;
  int getInt(const std::string& key, int fallback) const;
  bool getFlag(const std::string& key, bool fallback) const;
  std::string getString(const std::string& key, const std::string& fallback = "") const;
};

class PresetStore {
 public:
  static PresetStore makeDefaults();
  static std::vector<ToolPreset> defaultPresetsFor(const std::string& op_key);
  static std::string defaultUserConfigPath();

  bool loadFromYaml(const std::string& path);
  bool saveToYaml(const std::string& path) const;

  const std::vector<ToolPreset>& presetsFor(const std::string& op_key) const;

  bool updatePreset(const std::string& op_key, std::size_t idx, const ToolPreset& updated);
  bool addPreset(const std::string& op_key, const ToolPreset& preset);
  bool renamePreset(const std::string& op_key, std::size_t idx, const std::string& new_name);
  bool deletePreset(const std::string& op_key, std::size_t idx);
  void resetOperationToDefaults(const std::string& op_key);

 private:
  std::map<std::string, std::vector<ToolPreset>> operations_;
};

}  // namespace tkp::studio
