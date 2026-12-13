#include "tkp/studio/preset_store.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>

namespace tkp::studio {

namespace {

std::string trimName(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

ToolPreset sanitizePreset(const ToolPreset& in) {
  ToolPreset out;
  out.name = trimName(in.name);
  for (const auto& kv : in.numbers) {
    if (!kv.first.empty() && std::isfinite(kv.second)) {
      out.numbers[kv.first] = kv.second;
    }
  }
  for (const auto& kv : in.ints) {
    if (!kv.first.empty()) out.ints[kv.first] = kv.second;
  }
  for (const auto& kv : in.flags) {
    if (!kv.first.empty()) out.flags[kv.first] = kv.second;
  }
  for (const auto& kv : in.strings) {
    if (!kv.first.empty()) out.strings[kv.first] = kv.second;
  }
  return out;
}

const std::vector<std::string>& knownOpKeys() {
  static const std::vector<std::string> kOps = {
      "roi", "voxel", "rising_planes", "height_band", "nogo", "planning"};
  return kOps;
}

}  // namespace

double ToolPreset::getNumber(const std::string& key, double fallback) const {
  const auto it = numbers.find(key);
  if (it != numbers.end() && std::isfinite(it->second)) return it->second;
  return fallback;
}

int ToolPreset::getInt(const std::string& key, int fallback) const {
  const auto it = ints.find(key);
  if (it != ints.end()) return it->second;
  return fallback;
}

bool ToolPreset::getFlag(const std::string& key, bool fallback) const {
  const auto it = flags.find(key);
  if (it != flags.end()) return it->second;
  return fallback;
}

std::string ToolPreset::getString(const std::string& key, const std::string& fallback) const {
  const auto it = strings.find(key);
  if (it != strings.end()) return it->second;
  return fallback;
}

std::vector<ToolPreset> PresetStore::defaultPresetsFor(const std::string& op_key) {
  std::vector<ToolPreset> out;
  if (op_key == "roi") {
    {
      ToolPreset p;
      p.name = "Standard 80×80 m (1.2M)";
      p.strings["mode"] = "center";
      p.numbers["span_xy"] = 80.0;
      p.ints["max_pts"] = 1200000;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Small Patch 40×40 m (500k)";
      p.strings["mode"] = "center";
      p.numbers["span_xy"] = 40.0;
      p.ints["max_pts"] = 500000;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Large Corridor 160×160 m (3.0M)";
      p.strings["mode"] = "center";
      p.numbers["span_xy"] = 160.0;
      p.ints["max_pts"] = 3000000;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Full Map Bounds (5.0M)";
      p.strings["mode"] = "fit_all";
      p.ints["max_pts"] = 5000000;
      out.push_back(std::move(p));
    }
  } else if (op_key == "voxel") {
    {
      ToolPreset p;
      p.name = "Balanced Clean (0.20 m, Centroid)";
      p.numbers["voxel_size"] = 0.20;
      p.ints["mode"] = 0;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Fine Detail (0.08 m, Centroid)";
      p.numbers["voxel_size"] = 0.08;
      p.ints["mode"] = 0;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Ground Preserving (0.25 m, Lowest-Z)";
      p.numbers["voxel_size"] = 0.25;
      p.ints["mode"] = 1;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Coarse Fast Preview (0.50 m, Lowest-Z)";
      p.numbers["voxel_size"] = 0.50;
      p.ints["mode"] = 1;
      out.push_back(std::move(p));
    }
  } else if (op_key == "rising_planes") {
    {
      ToolPreset p;
      p.name = "Balanced 3-Scale (Default)";
      p.ints["scales"] = 3;
      p.numbers["tile_m"] = 4.0;
      p.ints["overlap_pct"] = 50;
      p.numbers["subcell_m"] = 0.50;
      p.numbers["lift"] = 0.25;
      p.numbers["max_slope"] = 30.0;
      p.numbers["gband"] = 0.22;
      p.numbers["canopy"] = 2.00;
      p.flags["raw_polish"] = true;
      p.flags["recenter"] = true;
      p.flags["bridge"] = true;
      p.flags["tile_mesh"] = true;
      p.flags["ground_mesh"] = false;
      p.flags["height_color"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "High-Detail 4-Scale (Campus / Road)";
      p.ints["scales"] = 4;
      p.numbers["tile_m"] = 2.0;
      p.ints["overlap_pct"] = 50;
      p.numbers["subcell_m"] = 0.25;
      p.numbers["lift"] = 0.25;
      p.numbers["max_slope"] = 30.0;
      p.numbers["gband"] = 0.22;
      p.numbers["canopy"] = 2.00;
      p.flags["raw_polish"] = true;
      p.flags["recenter"] = true;
      p.flags["bridge"] = true;
      p.flags["tile_mesh"] = false;
      p.flags["ground_mesh"] = true;
      p.flags["height_color"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Urban Tall Buildings (TUM2TWIN)";
      p.ints["scales"] = 3;
      p.numbers["tile_m"] = 4.0;
      p.ints["overlap_pct"] = 50;
      p.numbers["subcell_m"] = 0.50;
      p.numbers["lift"] = 0.22;
      p.numbers["max_slope"] = 28.0;
      p.numbers["gband"] = 0.20;
      p.numbers["canopy"] = 2.30;
      p.flags["raw_polish"] = true;
      p.flags["recenter"] = true;
      p.flags["bridge"] = true;
      p.flags["tile_mesh"] = false;
      p.flags["ground_mesh"] = true;
      p.flags["height_color"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Dense Bush / Off-Road (GOOSE)";
      p.ints["scales"] = 4;
      p.numbers["tile_m"] = 3.0;
      p.ints["overlap_pct"] = 50;
      p.numbers["subcell_m"] = 0.35;
      p.numbers["lift"] = 0.18;
      p.numbers["max_slope"] = 35.0;
      p.numbers["gband"] = 0.26;
      p.numbers["canopy"] = 2.00;
      p.flags["raw_polish"] = true;
      p.flags["recenter"] = true;
      p.flags["bridge"] = true;
      p.flags["tile_mesh"] = false;
      p.flags["ground_mesh"] = true;
      p.flags["height_color"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Fast Coarse Preview (2-Scale)";
      p.ints["scales"] = 2;
      p.numbers["tile_m"] = 6.0;
      p.ints["overlap_pct"] = 50;
      p.numbers["subcell_m"] = 0.75;
      p.numbers["lift"] = 0.25;
      p.numbers["max_slope"] = 30.0;
      p.numbers["gband"] = 0.25;
      p.numbers["canopy"] = 2.00;
      p.flags["raw_polish"] = false;
      p.flags["recenter"] = false;
      p.flags["bridge"] = true;
      p.flags["tile_mesh"] = true;
      p.flags["ground_mesh"] = false;
      p.flags["height_color"] = false;
      out.push_back(std::move(p));
    }
  } else if (op_key == "height_band") {
    {
      ToolPreset p;
      p.name = "Vehicle Corridor (30–230 cm)";
      p.numbers["min_cm"] = 30.0;
      p.numbers["max_cm"] = 230.0;
      p.flags["invert"] = false;
      p.flags["normal"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Ground Surface (0–25 cm)";
      p.numbers["min_cm"] = 0.0;
      p.numbers["max_cm"] = 25.0;
      p.flags["invert"] = false;
      p.flags["normal"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Low Road & Curb (0–50 cm)";
      p.numbers["min_cm"] = 0.0;
      p.numbers["max_cm"] = 50.0;
      p.flags["invert"] = false;
      p.flags["normal"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Overhead Canopy (230–600 cm)";
      p.numbers["min_cm"] = 230.0;
      p.numbers["max_cm"] = 600.0;
      p.flags["invert"] = false;
      p.flags["normal"] = false;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Slope Roof Clearance h⊥ (30–230 cm)";
      p.numbers["min_cm"] = 30.0;
      p.numbers["max_cm"] = 230.0;
      p.flags["invert"] = false;
      p.flags["normal"] = true;
      out.push_back(std::move(p));
    }
  } else if (op_key == "nogo") {
    {
      ToolPreset p;
      p.name = "Standard UGV (0.25 m, 0.60 m Halo)";
      p.numbers["cell_m"] = 0.25;
      p.numbers["vspan_cm"] = 20.0;
      p.ints["min_pts"] = 3;
      p.ints["min_cluster"] = 3;
      p.numbers["max_slope"] = 24.0;
      p.numbers["inflate_m"] = 0.60;
      p.flags["adaptive"] = true;
      p.flags["occluded"] = false;
      p.flags["show_trav"] = false;
      p.flags["add_cloud"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Tight Bush Path (0.20 m, 0.35 m Halo)";
      p.numbers["cell_m"] = 0.20;
      p.numbers["vspan_cm"] = 25.0;
      p.ints["min_pts"] = 4;
      p.ints["min_cluster"] = 4;
      p.numbers["max_slope"] = 28.0;
      p.numbers["inflate_m"] = 0.35;
      p.flags["adaptive"] = true;
      p.flags["occluded"] = false;
      p.flags["show_trav"] = false;
      p.flags["add_cloud"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Strict Large Vehicle (0.25 m, 1.10 m Halo)";
      p.numbers["cell_m"] = 0.25;
      p.numbers["vspan_cm"] = 15.0;
      p.ints["min_pts"] = 2;
      p.ints["min_cluster"] = 2;
      p.numbers["max_slope"] = 18.0;
      p.numbers["inflate_m"] = 1.10;
      p.flags["adaptive"] = true;
      p.flags["occluded"] = true;
      p.flags["show_trav"] = true;
      p.flags["add_cloud"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Raw Obstacles (No Noise Floor)";
      p.numbers["cell_m"] = 0.20;
      p.numbers["vspan_cm"] = 15.0;
      p.ints["min_pts"] = 2;
      p.ints["min_cluster"] = 2;
      p.numbers["max_slope"] = 25.0;
      p.numbers["inflate_m"] = 0.40;
      p.flags["adaptive"] = false;
      p.flags["occluded"] = false;
      p.flags["show_trav"] = false;
      p.flags["add_cloud"] = true;
      out.push_back(std::move(p));
    }
  } else if (op_key == "planning") {
    {
      ToolPreset p;
      p.name = "Balanced Campus (0.50 m)";
      p.numbers["res_m"] = 0.50;
      p.flags["canopy"] = true;
      p.flags["roofs"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "High Precision (0.30 m)";
      p.numbers["res_m"] = 0.30;
      p.flags["canopy"] = true;
      p.flags["roofs"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Fast Wide Area (0.80 m)";
      p.numbers["res_m"] = 0.80;
      p.flags["canopy"] = true;
      p.flags["roofs"] = true;
      out.push_back(std::move(p));
    }
    {
      ToolPreset p;
      p.name = "Open Off-Road (0.50 m, No Roof Filter)";
      p.numbers["res_m"] = 0.50;
      p.flags["canopy"] = true;
      p.flags["roofs"] = false;
      out.push_back(std::move(p));
    }
  }
  return out;
}

PresetStore PresetStore::makeDefaults() {
  PresetStore s;
  for (const auto& op : knownOpKeys()) {
    s.operations_[op] = defaultPresetsFor(op);
  }
  return s;
}

std::string PresetStore::defaultUserConfigPath() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return (std::filesystem::path(xdg) / "TerraKin" / "studio_presets.yaml").string();
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return (std::filesystem::path(home) / ".config" / "TerraKin" / "studio_presets.yaml").string();
  }
  return "studio_presets.yaml";
}

bool PresetStore::loadFromYaml(const std::string& path) {
  if (path.empty() || !std::filesystem::exists(path)) {
    return false;
  }
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root || !root.IsMap()) return false;
    const YAML::Node ops = root["presets"];
    if (!ops || !ops.IsMap()) return false;

    for (const auto& kv : ops) {
      const std::string op_key = kv.first.as<std::string>("");
      if (op_key.empty() || !kv.second.IsSequence()) continue;

      std::vector<ToolPreset> loaded;
      for (const auto& item : kv.second) {
        if (!item.IsMap() || !item["name"]) continue;
        ToolPreset p;
        p.name = trimName(item["name"].as<std::string>(""));
        if (p.name.empty()) continue;

        if (const auto nums = item["numbers"]; nums && nums.IsMap()) {
          for (const auto& nk : nums) {
            try {
              const std::string k = nk.first.as<std::string>();
              const double v = nk.second.as<double>();
              if (!k.empty() && std::isfinite(v)) p.numbers[k] = v;
            } catch (...) {
            }
          }
        }
        if (const auto ints = item["ints"]; ints && ints.IsMap()) {
          for (const auto& ik : ints) {
            try {
              const std::string k = ik.first.as<std::string>();
              const int v = ik.second.as<int>();
              if (!k.empty()) p.ints[k] = v;
            } catch (...) {
            }
          }
        }
        if (const auto flgs = item["flags"]; flgs && flgs.IsMap()) {
          for (const auto& fk : flgs) {
            try {
              const std::string k = fk.first.as<std::string>();
              const bool v = fk.second.as<bool>();
              if (!k.empty()) p.flags[k] = v;
            } catch (...) {
            }
          }
        }
        if (const auto strs = item["strings"]; strs && strs.IsMap()) {
          for (const auto& sk : strs) {
            try {
              const std::string k = sk.first.as<std::string>();
              const std::string v = sk.second.as<std::string>();
              if (!k.empty()) p.strings[k] = v;
            } catch (...) {
            }
          }
        }
        loaded.push_back(std::move(p));
      }

      if (!loaded.empty()) {
        operations_[op_key] = std::move(loaded);
      }
    }
    return true;
  } catch (...) {
    return false;
  }
}

bool PresetStore::saveToYaml(const std::string& path) const {
  if (path.empty()) return false;
  try {
    const std::filesystem::path dst(path);
    if (const auto parent = dst.parent_path(); !parent.empty()) {
      std::filesystem::create_directories(parent);
    }

    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "version" << YAML::Value << 1;
    out << YAML::Key << "presets" << YAML::Value << YAML::BeginMap;
    for (const auto& op_kv : operations_) {
      out << YAML::Key << op_kv.first << YAML::Value << YAML::BeginSeq;
      for (const auto& p : op_kv.second) {
        out << YAML::BeginMap;
        out << YAML::Key << "name" << YAML::Value << p.name;
        if (!p.numbers.empty()) {
          out << YAML::Key << "numbers" << YAML::Value << YAML::BeginMap;
          for (const auto& kv : p.numbers) {
            if (std::isfinite(kv.second)) out << YAML::Key << kv.first << YAML::Value << kv.second;
          }
          out << YAML::EndMap;
        }
        if (!p.ints.empty()) {
          out << YAML::Key << "ints" << YAML::Value << YAML::BeginMap;
          for (const auto& kv : p.ints) {
            out << YAML::Key << kv.first << YAML::Value << kv.second;
          }
          out << YAML::EndMap;
        }
        if (!p.flags.empty()) {
          out << YAML::Key << "flags" << YAML::Value << YAML::BeginMap;
          for (const auto& kv : p.flags) {
            out << YAML::Key << kv.first << YAML::Value << kv.second;
          }
          out << YAML::EndMap;
        }
        if (!p.strings.empty()) {
          out << YAML::Key << "strings" << YAML::Value << YAML::BeginMap;
          for (const auto& kv : p.strings) {
            out << YAML::Key << kv.first << YAML::Value << kv.second;
          }
          out << YAML::EndMap;
        }
        out << YAML::EndMap;
      }
      out << YAML::EndSeq;
    }
    out << YAML::EndMap;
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

const std::vector<ToolPreset>& PresetStore::presetsFor(const std::string& op_key) const {
  static const std::vector<ToolPreset> kEmpty;
  const auto it = operations_.find(op_key);
  return (it != operations_.end()) ? it->second : kEmpty;
}

bool PresetStore::updatePreset(
    const std::string& op_key, std::size_t idx, const ToolPreset& updated) {
  auto it = operations_.find(op_key);
  if (it == operations_.end() || idx >= it->second.size()) return false;
  ToolPreset clean = sanitizePreset(updated);
  if (clean.name.empty()) clean.name = it->second[idx].name;
  it->second[idx] = std::move(clean);
  return true;
}

bool PresetStore::addPreset(const std::string& op_key, const ToolPreset& preset) {
  if (op_key.empty()) return false;
  ToolPreset clean = sanitizePreset(preset);
  if (clean.name.empty()) return false;
  operations_[op_key].push_back(std::move(clean));
  return true;
}

bool PresetStore::renamePreset(
    const std::string& op_key, std::size_t idx, const std::string& new_name) {
  auto it = operations_.find(op_key);
  if (it == operations_.end() || idx >= it->second.size()) return false;
  const std::string trimmed = trimName(new_name);
  if (trimmed.empty()) return false;
  it->second[idx].name = trimmed;
  return true;
}

bool PresetStore::deletePreset(const std::string& op_key, std::size_t idx) {
  auto it = operations_.find(op_key);
  if (it == operations_.end() || idx >= it->second.size() || it->second.size() <= 1u) {
    return false;
  }
  it->second.erase(it->second.begin() + static_cast<std::ptrdiff_t>(idx));
  return true;
}

void PresetStore::resetOperationToDefaults(const std::string& op_key) {
  auto defs = defaultPresetsFor(op_key);
  if (!defs.empty()) {
    operations_[op_key] = std::move(defs);
  }
}

}  // namespace tkp::studio
