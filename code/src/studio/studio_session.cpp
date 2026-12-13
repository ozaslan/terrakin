#include "tkp/studio/studio_session.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace tkp::studio {

namespace {

std::string trimStr(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string fmtNum(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

std::string configDirPath() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return (std::filesystem::path(xdg) / "TerraKin").string();
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return (std::filesystem::path(home) / ".config" / "TerraKin").string();
  }
  return ".";
}

bool atomicWriteFile(const std::string& path, const std::string& content) {
  try {
    const std::filesystem::path dst(path);
    if (const auto parent = dst.parent_path(); !parent.empty()) {
      std::filesystem::create_directories(parent);
    }
    const std::filesystem::path tmp = dst.string() + ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
      if (!ofs) return false;
      ofs << content;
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

void emitToolPresetMap(YAML::Emitter& out, const ToolPreset& p) {
  out << YAML::BeginMap;
  if (!p.numbers.empty()) {
    out << YAML::Key << "numbers" << YAML::Value << YAML::BeginMap;
    for (const auto& [k, v] : p.numbers) {
      if (std::isfinite(v)) out << YAML::Key << k << YAML::Value << v;
    }
    out << YAML::EndMap;
  }
  if (!p.ints.empty()) {
    out << YAML::Key << "ints" << YAML::Value << YAML::BeginMap;
    for (const auto& [k, v] : p.ints) {
      out << YAML::Key << k << YAML::Value << v;
    }
    out << YAML::EndMap;
  }
  if (!p.flags.empty()) {
    out << YAML::Key << "flags" << YAML::Value << YAML::BeginMap;
    for (const auto& [k, v] : p.flags) {
      out << YAML::Key << k << YAML::Value << v;
    }
    out << YAML::EndMap;
  }
  if (!p.strings.empty()) {
    out << YAML::Key << "strings" << YAML::Value << YAML::BeginMap;
    for (const auto& [k, v] : p.strings) {
      out << YAML::Key << k << YAML::Value << v;
    }
    out << YAML::EndMap;
  }
  out << YAML::EndMap;
}

ToolPreset parseToolPresetMap(const YAML::Node& node) {
  ToolPreset p;
  if (!node || !node.IsMap()) return p;
  if (node["numbers"] && node["numbers"].IsMap()) {
    for (const auto& kv : node["numbers"]) {
      const double v = kv.second.as<double>(0.0);
      if (std::isfinite(v)) p.numbers[kv.first.as<std::string>()] = v;
    }
  }
  if (node["ints"] && node["ints"].IsMap()) {
    for (const auto& kv : node["ints"]) {
      p.ints[kv.first.as<std::string>()] = kv.second.as<int>(0);
    }
  }
  if (node["flags"] && node["flags"].IsMap()) {
    for (const auto& kv : node["flags"]) {
      p.flags[kv.first.as<std::string>()] = kv.second.as<bool>(false);
    }
  }
  if (node["strings"] && node["strings"].IsMap()) {
    for (const auto& kv : node["strings"]) {
      p.strings[kv.first.as<std::string>()] = kv.second.as<std::string>("");
    }
  }
  return p;
}

std::string normalizePathForRecent(const std::string& raw) {
  const std::string trimmed = trimStr(raw);
  if (trimmed.empty()) return "";
  std::error_code ec;
  const std::filesystem::path p(trimmed);
  const auto abs_p = std::filesystem::weakly_canonical(p, ec);
  if (!ec && !abs_p.empty()) return abs_p.string();
  const auto abs2 = std::filesystem::absolute(p, ec);
  return (!ec && !abs2.empty()) ? abs2.string() : trimmed;
}

const PortSpec* findPortSpec(const std::vector<PortSpec>& ports, const std::string& name) {
  for (const auto& p : ports) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

const PipelineStep* findStepById(const PipelineRecipe& recipe, int node_id) {
  for (const auto& st : recipe.steps) {
    if (st.id == node_id) return &st;
  }
  return nullptr;
}

}  // namespace

// ============================================================================
// Port Type Helpers & Validation Summary
// ============================================================================

std::string portTypeName(PortDataType t) {
  switch (t) {
    case PortDataType::Octree: return "Octree";
    case PortDataType::PointCloud: return "PointCloud";
    case PortDataType::GroundSurface: return "GroundSurface";
    case PortDataType::NoGoMap: return "NoGoMap";
    case PortDataType::Mesh: return "Mesh";
    case PortDataType::PlanRun: return "PlanRun";
  }
  return "Unknown";
}

std::string portTypeShortTag(PortDataType t) {
  switch (t) {
    case PortDataType::Octree: return "OCT";
    case PortDataType::PointCloud: return "PTS";
    case PortDataType::GroundSurface: return "SRF";
    case PortDataType::NoGoMap: return "NGO";
    case PortDataType::Mesh: return "MSH";
    case PortDataType::PlanRun: return "PLN";
  }
  return "?";
}

std::size_t PipelineValidationResult::errorCount() const {
  std::size_t c = 0;
  for (const auto& d : diagnostics) {
    if (d.severity == PipelineDiagnostic::Severity::Error) ++c;
  }
  return c;
}

std::size_t PipelineValidationResult::warningCount() const {
  std::size_t c = 0;
  for (const auto& d : diagnostics) {
    if (d.severity == PipelineDiagnostic::Severity::Warning) ++c;
  }
  return c;
}

bool PipelineValidationResult::hasNodeError(int node_id) const {
  for (const auto& d : diagnostics) {
    if (d.severity == PipelineDiagnostic::Severity::Error && d.node_id == node_id) return true;
  }
  return false;
}

std::string PipelineValidationResult::summary() const {
  const std::size_t errs = errorCount();
  if (valid && errs == 0u) {
    std::string order;
    for (std::size_t i = 0; i < execution_order_ids.size(); ++i) {
      if (i > 0u) order += " → ";
      order += "#" + std::to_string(execution_order_ids[i]);
    }
    return "Valid DAG (" + std::to_string(enabled_steps) + " blocks | order: " + order + ")";
  }
  for (const auto& d : diagnostics) {
    if (d.severity == PipelineDiagnostic::Severity::Error) {
      return std::to_string(errs) + " constraint error" + (errs > 1u ? "s" : "") + ": " + d.message;
    }
  }
  return "Invalid pipeline configuration.";
}

// ============================================================================
// SessionState
// ============================================================================

std::string SessionState::defaultUserConfigPath() {
  return (std::filesystem::path(configDirPath()) / "studio_session.yaml").string();
}

void SessionState::addRecentFile(const std::string& path) {
  const std::string norm = normalizePathForRecent(path);
  if (norm.empty()) return;
  recent_files.erase(
      std::remove(recent_files.begin(), recent_files.end(), norm),
      recent_files.end());
  recent_files.insert(recent_files.begin(), norm);
  if (recent_files.size() > kMaxRecentFiles) {
    recent_files.resize(kMaxRecentFiles);
  }
}

void SessionState::removeRecentFile(const std::string& path) {
  const std::string norm = normalizePathForRecent(path);
  recent_files.erase(
      std::remove_if(recent_files.begin(), recent_files.end(), [&](const std::string& s) {
        return s == path || s == norm;
      }),
      recent_files.end());
}

void SessionState::clearRecentFiles() {
  recent_files.clear();
}

bool SessionState::loadFromYaml(const std::string& path) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root || !root.IsMap()) return false;

    SessionState loaded;
    if (root["theme_mode"]) loaded.theme_mode = std::clamp(root["theme_mode"].as<int>(0), 0, 1);
    if (root["active_tool"]) loaded.active_tool = std::clamp(root["active_tool"].as<int>(0), 0, 12);
    if (root["window_width"]) loaded.window_width = std::clamp(root["window_width"].as<int>(1540), 800, 7680);
    if (root["window_height"]) loaded.window_height = std::clamp(root["window_height"].as<int>(930), 600, 4320);
    if (root["window_maximized"]) loaded.window_maximized = root["window_maximized"].as<bool>(false);
    if (root["recipe_dialog_width"]) {
      loaded.recipe_dialog_width = std::clamp(root["recipe_dialog_width"].as<int>(1080), 760, 7680);
    }
    if (root["recipe_dialog_height"]) {
      loaded.recipe_dialog_height = std::clamp(root["recipe_dialog_height"].as<int>(680), 500, 4320);
    }
    if (root["recipe_dialog_maximized"]) {
      loaded.recipe_dialog_maximized = root["recipe_dialog_maximized"].as<bool>(false);
    }

    if (root["viewport_bg"] && root["viewport_bg"].IsSequence() && root["viewport_bg"].size() == 3u) {
      for (std::size_t i = 0; i < 3u; ++i) {
        const float v = root["viewport_bg"][i].as<float>(loaded.viewport_bg[i]);
        loaded.viewport_bg[i] = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : loaded.viewport_bg[i];
      }
    }

    if (root["recent_files"] && root["recent_files"].IsSequence()) {
      for (const auto& item : root["recent_files"]) {
        const std::string s = trimStr(item.as<std::string>(""));
        if (!s.empty() &&
            std::find(loaded.recent_files.begin(), loaded.recent_files.end(), s) == loaded.recent_files.end()) {
          loaded.recent_files.push_back(s);
          if (loaded.recent_files.size() >= kMaxRecentFiles) break;
        }
      }
    }

    if (root["display"] && root["display"].IsMap()) {
      loaded.display = parseToolPresetMap(root["display"]);
    }

    if (root["tool_params"] && root["tool_params"].IsMap()) {
      for (const auto& kv : root["tool_params"]) {
        const std::string key = trimStr(kv.first.as<std::string>(""));
        if (!key.empty() && kv.second.IsMap()) {
          loaded.tool_params[key] = parseToolPresetMap(kv.second);
        }
      }
    }

    *this = std::move(loaded);
    return true;
  } catch (...) {
    return false;
  }
}

bool SessionState::saveToYaml(const std::string& path) const {
  if (path.empty()) return false;
  try {
    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "version" << YAML::Value << 1;
    out << YAML::Key << "theme_mode" << YAML::Value << theme_mode;
    out << YAML::Key << "active_tool" << YAML::Value << active_tool;
    out << YAML::Key << "window_width" << YAML::Value << window_width;
    out << YAML::Key << "window_height" << YAML::Value << window_height;
    out << YAML::Key << "window_maximized" << YAML::Value << window_maximized;
    out << YAML::Key << "recipe_dialog_width" << YAML::Value << recipe_dialog_width;
    out << YAML::Key << "recipe_dialog_height" << YAML::Value << recipe_dialog_height;
    out << YAML::Key << "recipe_dialog_maximized" << YAML::Value << recipe_dialog_maximized;
    out << YAML::Key << "viewport_bg" << YAML::Value << YAML::Flow << YAML::BeginSeq
        << viewport_bg[0] << viewport_bg[1] << viewport_bg[2] << YAML::EndSeq;

    out << YAML::Key << "recent_files" << YAML::Value << YAML::BeginSeq;
    for (const auto& f : recent_files) {
      if (!f.empty()) out << f;
    }
    out << YAML::EndSeq;

    out << YAML::Key << "display" << YAML::Value;
    emitToolPresetMap(out, display);

    out << YAML::Key << "tool_params" << YAML::Value << YAML::BeginMap;
    for (const auto& [op_key, tp] : tool_params) {
      out << YAML::Key << op_key << YAML::Value;
      emitToolPresetMap(out, tp);
    }
    out << YAML::EndMap;

    out << YAML::EndMap;
    return atomicWriteFile(path, std::string(out.c_str()) + "\n");
  } catch (...) {
    return false;
  }
}

// ============================================================================
// RecipeStore — Typed Operation Registry & Constraint Engine
// ============================================================================

const OperationSpec& RecipeStore::sceneSourceSpec() {
  static const OperationSpec kScene = {
      "scene_source",
      "Scene Input (Active Terrain)",
      "Scene Input",
      "Source",
      {},
      {
          {"octree", "Terrain Octree (.tkoc)", PortDataType::Octree, true, "", true},
          {"active_cloud", "Active Cloud Layer", PortDataType::PointCloud, true, "", true},
      }};
  return kScene;
}

const std::vector<OperationSpec>& RecipeStore::operationSpecs() {
  static const std::vector<OperationSpec> kSpecs = {
      {
          "roi",
          "Extract 3D ROI",
          "3D ROI",
          "Source",
          {
              {"octree", "Terrain Octree", PortDataType::Octree, true, "", true},
          },
          {
              {"cloud", "ROI Point Cloud", PortDataType::PointCloud, true, "", true},
          },
      },
      {
          "voxel",
          "Voxel Downsample",
          "Voxel",
          "Preprocess",
          {
              {"cloud", "Input Cloud", PortDataType::PointCloud, true, "", true},
          },
          {
              {"cloud", "Voxelized Cloud", PortDataType::PointCloud, true, "", true},
          },
      },
      {
          "rising_planes",
          "Rising Rigid Support Planes",
          "Rising Planes",
          "Terrain",
          {
              {"cloud", "Input Cloud", PortDataType::PointCloud, true, "", true},
          },
          {
              {"cloud", "Classified Cloud", PortDataType::PointCloud, true, "", true},
              {"surface", "Ground Surface (+σ_z)", PortDataType::GroundSurface, true, "", true},
              {"tile_mesh", "Rigid Tile Mesh", PortDataType::Mesh, true, "tile_mesh", true},
              {"ground_mesh", "Blended Mesh", PortDataType::Mesh, true, "ground_mesh", false},
          },
      },
      {
          "height_band",
          "Extract Height Band",
          "Height Band",
          "Terrain",
          {
              {"cloud", "Source Cloud", PortDataType::PointCloud, true, "", true},
              {"surface", "Ground Surface", PortDataType::GroundSurface, true, "", true},
          },
          {
              {"cloud", "Band Cloud", PortDataType::PointCloud, true, "", true},
          },
      },
      {
          "nogo",
          "Build No-Go Zones & Obstacles",
          "No-Go Zones",
          "Obstacles",
          {
              {"cloud", "Source Cloud", PortDataType::PointCloud, true, "", true},
              {"surface", "Ground Surface", PortDataType::GroundSurface, true, "", true},
          },
          {
              {"nogo_map", "No-Go Zone Map", PortDataType::NoGoMap, true, "", true},
              {"obstacle_cloud", "Verified Obstacles", PortDataType::PointCloud, true, "add_cloud", true},
              {"nogo_mesh", "No-Go 3D Mesh", PortDataType::Mesh, true, "", true},
          },
      },
      {
          "planning",
          "TerraKin Route Planning",
          "TerraKin Plan",
          "Planning",
          {
              {"cloud", "Terrain Cloud", PortDataType::PointCloud, true, "", true},
              {"surface", "Ground Surface", PortDataType::GroundSurface, false, "", true},
              {"nogo_map", "No-Go Map", PortDataType::NoGoMap, false, "", true},
          },
          {
              {"plan", "Planned Routes", PortDataType::PlanRun, true, "", true},
          },
      },
  };
  return kSpecs;
}

const OperationSpec* RecipeStore::findOperationSpec(const std::string& op_key) {
  for (const auto& s : operationSpecs()) {
    if (s.op_key == op_key) return &s;
  }
  return nullptr;
}

std::string RecipeStore::defaultUserConfigPath() {
  return (std::filesystem::path(configDirPath()) / "studio_recipes.yaml").string();
}

std::vector<std::string> RecipeStore::supportedStepKeys() {
  std::vector<std::string> keys;
  for (const auto& s : operationSpecs()) {
    keys.push_back(s.op_key);
  }
  return keys;
}

std::string RecipeStore::stepDisplayTitle(const std::string& op_key) {
  if (const auto* s = findOperationSpec(op_key)) return s->title;
  return op_key;
}

std::string RecipeStore::stepShortTitle(const std::string& op_key) {
  if (const auto* s = findOperationSpec(op_key)) return s->short_title;
  return op_key;
}

std::string RecipeStore::formatPortSignature(const std::string& op_key) {
  const auto* s = findOperationSpec(op_key);
  if (!s) return "";
  std::string ins;
  for (std::size_t i = 0; i < s->inputs.size(); ++i) {
    if (i > 0u) ins += " + ";
    ins += portTypeShortTag(s->inputs[i].type);
    if (!s->inputs[i].required) ins += "?";
  }
  std::string outs;
  for (std::size_t i = 0; i < s->outputs.size(); ++i) {
    if (i > 0u) outs += " + ";
    outs += portTypeShortTag(s->outputs[i].type);
  }
  return "[" + ins + " → " + outs + "]";
}

std::string RecipeStore::formatStepInputsSummary(
    const PipelineRecipe& recipe, const PipelineStep& step) {
  const auto* spec = findOperationSpec(step.op_key);
  if (!spec) return "";
  std::string out;
  for (const auto& in_p : spec->inputs) {
    auto it = step.inputs.find(in_p.name);
    const PortRef ref = (it != step.inputs.end()) ? it->second : PortRef{};
    if (!ref.isConnected() && !in_p.required) continue;
    if (!out.empty()) out += ", ";
    if (!ref.isConnected()) {
      out += in_p.name + "←?";
    } else if (ref.node_id == 0) {
      out += in_p.name + "←Scene." + ref.port;
    } else {
      std::string src_tag = "#" + std::to_string(ref.node_id) + "." + ref.port;
      if (findStepById(recipe, ref.node_id) == nullptr) src_tag += "(!)";
      out += in_p.name + "←" + src_tag;
    }
  }
  return out;
}

bool RecipeStore::isOutputActive(const PipelineStep& step, const std::string& out_port) {
  const auto* spec = findOperationSpec(step.op_key);
  if (!spec) return false;
  const auto* p = findPortSpec(spec->outputs, out_port);
  if (!p) return false;
  if (p->active_flag_key.empty()) return true;
  return step.params.getFlag(p->active_flag_key, p->default_active_flag);
}

int RecipeStore::allocateNextNodeId(const PipelineRecipe& recipe) {
  int max_id = 0;
  for (const auto& st : recipe.steps) {
    max_id = std::max(max_id, st.id);
  }
  return max_id + 1;
}

bool RecipeStore::wouldCreateCycle(
    const PipelineRecipe& recipe, int src_node_id, int dst_node_id) {
  if (src_node_id <= 0 || dst_node_id <= 0) return false;
  if (src_node_id == dst_node_id) return true;

  // Build adjacency list: parent -> children across current recipe edges.
  std::unordered_map<int, std::vector<int>> adj;
  for (const auto& st : recipe.steps) {
    if (st.id <= 0) continue;
    for (const auto& [in_name, ref] : st.inputs) {
      (void)in_name;
      if (ref.isConnected() && ref.node_id > 0) {
        adj[ref.node_id].push_back(st.id);
      }
    }
  }

  // Adding edge (src_node_id -> dst_node_id) creates a cycle iff dst_node_id can already reach src_node_id.
  std::queue<int> q;
  std::unordered_set<int> visited;
  q.push(dst_node_id);
  visited.insert(dst_node_id);
  while (!q.empty()) {
    const int cur = q.front();
    q.pop();
    if (cur == src_node_id) return true;
    auto it = adj.find(cur);
    if (it == adj.end()) continue;
    for (const int nxt : it->second) {
      if (visited.insert(nxt).second) {
        q.push(nxt);
      }
    }
  }
  return false;
}

bool RecipeStore::canConnectPorts(
    const PipelineRecipe& recipe,
    int src_node_id,
    const std::string& src_port,
    int dst_node_id,
    const std::string& dst_port,
    std::string* reason) {
  const auto* dst_step = findStepById(recipe, dst_node_id);
  if (!dst_step) {
    if (reason) *reason = "Target block #" + std::to_string(dst_node_id) + " not found.";
    return false;
  }
  const auto* dst_spec = findOperationSpec(dst_step->op_key);
  const auto* dst_p = dst_spec ? findPortSpec(dst_spec->inputs, dst_port) : nullptr;
  if (!dst_p) {
    if (reason) *reason = "Unknown target input port '" + dst_port + "'.";
    return false;
  }

  const PortSpec* src_p = nullptr;
  if (src_node_id == 0) {
    src_p = findPortSpec(sceneSourceSpec().outputs, src_port);
    if (!src_p) {
      if (reason) *reason = "Unknown Scene Input port '" + src_port + "'.";
      return false;
    }
  } else {
    const auto* src_step = findStepById(recipe, src_node_id);
    if (!src_step) {
      if (reason) *reason = "Source block #" + std::to_string(src_node_id) + " not found.";
      return false;
    }
    if (!src_step->enabled) {
      if (reason) *reason = "Source block #" + std::to_string(src_node_id) + " is disabled.";
      return false;
    }
    const auto* src_spec = findOperationSpec(src_step->op_key);
    src_p = src_spec ? findPortSpec(src_spec->outputs, src_port) : nullptr;
    if (!src_p) {
      if (reason) *reason = "Source block #" + std::to_string(src_node_id) + " has no output '" + src_port + "'.";
      return false;
    }
    if (!isOutputActive(*src_step, src_port)) {
      if (reason) {
        *reason = "Output '" + src_port + "' is turned off by '" + src_p->active_flag_key + "=false'.";
      }
      return false;
    }
  }

  if (src_p->type != dst_p->type) {
    if (reason) {
      *reason = "Type mismatch: " + portTypeName(src_p->type) + " cannot connect to " +
                portTypeName(dst_p->type) + ".";
    }
    return false;
  }

  if (wouldCreateCycle(recipe, src_node_id, dst_node_id)) {
    if (reason) *reason = "Feedback cycle forbidden (DAG must remain acyclic).";
    return false;
  }

  return true;
}

std::vector<CompatibleProducer> RecipeStore::compatibleProducersForNode(
    const PipelineRecipe& recipe,
    int dst_node_id,
    const std::string& input_port_name,
    bool include_inactive) {
  std::vector<CompatibleProducer> out;
  const auto* dst_step = findStepById(recipe, dst_node_id);
  if (!dst_step) return out;
  const auto* dst_spec = findOperationSpec(dst_step->op_key);
  const auto* in_p = dst_spec ? findPortSpec(dst_spec->inputs, input_port_name) : nullptr;
  if (!in_p) return out;

  // Scene Input (#0)
  for (const auto& op : sceneSourceSpec().outputs) {
    if (op.type == in_p->type) {
      out.push_back(CompatibleProducer{
          0, sceneSourceSpec().short_title, op.name, op.label, op.type, true});
    }
  }

  // Any enabled step that wouldn't form a cycle
  for (const auto& st : recipe.steps) {
    if (!st.enabled || st.id == dst_node_id) continue;
    if (wouldCreateCycle(recipe, st.id, dst_node_id)) continue;
    const auto* spec = findOperationSpec(st.op_key);
    if (!spec) continue;
    for (const auto& op : spec->outputs) {
      if (op.type != in_p->type) continue;
      const bool act = isOutputActive(st, op.name);
      if (!act && !include_inactive) continue;
      out.push_back(CompatibleProducer{
          st.id, "#" + std::to_string(st.id) + " " + spec->short_title,
          op.name, op.label, op.type, act});
    }
  }
  return out;
}

bool RecipeStore::canAddOperation(
    const PipelineRecipe& recipe,
    const std::string& op_key,
    std::string* missing_reason) {
  const auto* spec = findOperationSpec(op_key);
  if (!spec) {
    if (missing_reason) *missing_reason = "Unknown operation";
    return false;
  }

  auto hasProducerOfType = [&](PortDataType want) -> bool {
    for (const auto& op : sceneSourceSpec().outputs) {
      if (op.type == want) return true;
    }
    for (const auto& st : recipe.steps) {
      if (!st.enabled) continue;
      const auto* sp = findOperationSpec(st.op_key);
      if (!sp) continue;
      for (const auto& op : sp->outputs) {
        if (op.type == want && isOutputActive(st, op.name)) return true;
      }
    }
    return false;
  };

  std::vector<std::string> missing;
  for (const auto& in_p : spec->inputs) {
    if (!in_p.required) continue;
    if (!hasProducerOfType(in_p.type)) {
      missing.push_back(portTypeName(in_p.type));
    }
  }
  if (!missing.empty()) {
    if (missing_reason) {
      std::string joined;
      for (std::size_t i = 0; i < missing.size(); ++i) {
        if (i > 0u) joined += ", ";
        joined += missing[i];
      }
      *missing_reason = "Requires " + joined + " block first";
    }
    return false;
  }
  return true;
}

bool RecipeStore::computeTopologicalOrder(
    const PipelineRecipe& recipe,
    std::vector<std::size_t>& out_step_indices,
    bool enabled_only,
    std::vector<int>* cycle_node_ids) {
  out_step_indices.clear();
  if (cycle_node_ids) cycle_node_ids->clear();

  std::vector<std::size_t> active_indices;
  std::unordered_map<int, std::size_t> id_to_local;
  for (std::size_t i = 0; i < recipe.steps.size(); ++i) {
    const auto& st = recipe.steps[i];
    if (enabled_only && !st.enabled) continue;
    id_to_local[st.id] = active_indices.size();
    active_indices.push_back(i);
  }

  const std::size_t n = active_indices.size();
  std::vector<int> indeg(n, 0);
  std::vector<std::vector<std::size_t>> adj(n);

  for (std::size_t loc = 0; loc < n; ++loc) {
    const auto& st = recipe.steps[active_indices[loc]];
    std::set<std::size_t> unique_parents;
    for (const auto& [in_name, ref] : st.inputs) {
      (void)in_name;
      if (!ref.isConnected() || ref.node_id <= 0) continue;
      auto pit = id_to_local.find(ref.node_id);
      if (pit == id_to_local.end()) continue;
      if (unique_parents.insert(pit->second).second) {
        adj[pit->second].push_back(loc);
        ++indeg[loc];
      }
    }
  }

  // Deterministic tie-break among ready nodes: left-to-right (pos_x), top-to-bottom (pos_y), then id.
  auto nodeLess = [&](std::size_t a, std::size_t b) {
    const auto& sa = recipe.steps[active_indices[a]];
    const auto& sb = recipe.steps[active_indices[b]];
    const float xa = (sa.pos_x >= 0.0f) ? sa.pos_x : static_cast<float>(active_indices[a]) * 100.0f;
    const float xb = (sb.pos_x >= 0.0f) ? sb.pos_x : static_cast<float>(active_indices[b]) * 100.0f;
    if (std::abs(xa - xb) > 1.0f) return xa < xb;
    const float ya = (sa.pos_y >= 0.0f) ? sa.pos_y : 0.0f;
    const float yb = (sb.pos_y >= 0.0f) ? sb.pos_y : 0.0f;
    if (std::abs(ya - yb) > 1.0f) return ya < yb;
    return sa.id < sb.id;
  };

  std::vector<std::size_t> ready;
  for (std::size_t loc = 0; loc < n; ++loc) {
    if (indeg[loc] == 0) ready.push_back(loc);
  }

  while (!ready.empty()) {
    std::sort(ready.begin(), ready.end(), nodeLess);
    const std::size_t cur = ready.front();
    ready.erase(ready.begin());
    out_step_indices.push_back(active_indices[cur]);
    for (const std::size_t nxt : adj[cur]) {
      if (--indeg[nxt] == 0) {
        ready.push_back(nxt);
      }
    }
  }

  if (out_step_indices.size() != n) {
    if (cycle_node_ids) {
      for (std::size_t loc = 0; loc < n; ++loc) {
        if (indeg[loc] > 0) {
          cycle_node_ids->push_back(recipe.steps[active_indices[loc]].id);
        }
      }
    }
    return false;
  }
  return true;
}

void RecipeStore::autoWireNode(
    const PipelineRecipe& recipe,
    int node_id,
    PipelineStep& step,
    bool overwrite_existing) {
  const auto* spec = findOperationSpec(step.op_key);
  if (!spec) return;

  // Build candidate pool: Scene Input (#0) + all enabled steps in recipe that precede or do not cycle.
  auto collectCandidates = [&](PortDataType want) -> std::vector<CompatibleProducer> {
    std::vector<CompatibleProducer> out;
    for (const auto& op : sceneSourceSpec().outputs) {
      if (op.type == want) {
        out.push_back(CompatibleProducer{
            0, sceneSourceSpec().short_title, op.name, op.label, op.type, true});
      }
    }
    for (const auto& st : recipe.steps) {
      if (!st.enabled || st.id == node_id) continue;
      if (wouldCreateCycle(recipe, st.id, node_id)) continue;
      // Avoid wiring to a step that is itself to the right when both already have positions,
      // unless no leftward producer exists.
      const auto* sp = findOperationSpec(st.op_key);
      if (!sp) continue;
      for (const auto& op : sp->outputs) {
        if (op.type == want && isOutputActive(st, op.name)) {
          out.push_back(CompatibleProducer{
              st.id, "#" + std::to_string(st.id) + " " + sp->short_title,
              op.name, op.label, op.type, true});
        }
      }
    }
    return out;
  };

  auto isValidExisting = [&](const PortSpec& in_p, const PortRef& ref) -> bool {
    if (!ref.isConnected()) return false;
    return canConnectPorts(recipe, ref.node_id, ref.port, node_id, in_p.name, nullptr);
  };

  // Phase 1: Wire GroundSurface first so paired PointCloud picks that producer's full cloud.
  int preferred_surface_node = -1;
  if (const auto* surf_p = findPortSpec(spec->inputs, "surface")) {
    auto it = step.inputs.find("surface");
    if (!overwrite_existing && it != step.inputs.end() && isValidExisting(*surf_p, it->second)) {
      preferred_surface_node = it->second.node_id;
    } else {
      const auto prods = collectCandidates(PortDataType::GroundSurface);
      if (!prods.empty()) {
        step.inputs["surface"] = PortRef{prods.back().node_id, prods.back().port_name};
        preferred_surface_node = prods.back().node_id;
      } else {
        step.inputs["surface"] = PortRef{};
      }
    }
  }

  // Phase 2: Wire all remaining input ports.
  for (const auto& in_p : spec->inputs) {
    if (in_p.name == "surface") continue;
    auto it = step.inputs.find(in_p.name);
    if (!overwrite_existing && it != step.inputs.end() && isValidExisting(in_p, it->second)) {
      continue;
    }
    if (step.op_key == "planning" && in_p.name == "nogo_map" && preferred_surface_node < 0) {
      step.inputs[in_p.name] = PortRef{};
      continue;
    }
    const auto prods = collectCandidates(in_p.type);
    if (prods.empty()) {
      step.inputs[in_p.name] = PortRef{};
      continue;
    }
    if (in_p.type == PortDataType::PointCloud) {
      bool picked = false;
      if (preferred_surface_node > 0) {
        for (const auto& pr : prods) {
          if (pr.node_id == preferred_surface_node && pr.port_name == "cloud") {
            step.inputs[in_p.name] = PortRef{pr.node_id, pr.port_name};
            picked = true;
            break;
          }
        }
      }
      if (!picked) {
        for (auto rit = prods.rbegin(); rit != prods.rend(); ++rit) {
          if (rit->node_id > 0 && rit->port_name == "cloud") {
            step.inputs[in_p.name] = PortRef{rit->node_id, rit->port_name};
            picked = true;
            break;
          }
        }
      }
      if (!picked) {
        step.inputs[in_p.name] = PortRef{prods.back().node_id, prods.back().port_name};
      }
    } else {
      step.inputs[in_p.name] = PortRef{prods.back().node_id, prods.back().port_name};
    }
  }
}

void RecipeStore::ensureNodeIdsAndAutoWire(PipelineRecipe& recipe, bool overwrite_existing) {
  std::set<int> used_ids;
  int next_id = 1;
  for (const auto& st : recipe.steps) {
    if (st.id > 0) next_id = std::max(next_id, st.id + 1);
  }
  for (auto& st : recipe.steps) {
    if (st.id <= 0 || used_ids.count(st.id) > 0u) {
      st.id = next_id++;
    }
    used_ids.insert(st.id);
  }
  // Auto-wire sequentially using only earlier prefix steps so starter linear/branching recipes
  // never wire forward to later steps.
  PipelineRecipe prefix;
  for (std::size_t i = 0; i < recipe.steps.size(); ++i) {
    prefix.steps.push_back(recipe.steps[i]);
    autoWireNode(prefix, recipe.steps[i].id, prefix.steps.back(), overwrite_existing);
    recipe.steps[i].inputs = prefix.steps.back().inputs;
  }

  bool needs_layout = false;
  for (const auto& st : recipe.steps) {
    if (st.pos_x < 0.0f || st.pos_y < 0.0f) {
      needs_layout = true;
      break;
    }
  }
  if (needs_layout) {
    autoLayoutRecipe(recipe);
  }
}

void RecipeStore::autoLayoutRecipe(PipelineRecipe& recipe) {
  std::vector<std::size_t> order;
  computeTopologicalOrder(recipe, order, /*enabled_only=*/false, nullptr);
  // Append any cyclic leftover steps deterministically so every block gets placed.
  std::unordered_set<std::size_t> placed(order.begin(), order.end());
  for (std::size_t i = 0; i < recipe.steps.size(); ++i) {
    if (placed.insert(i).second) order.push_back(i);
  }

  std::unordered_map<int, int> col_of;
  col_of[0] = 0;  // Scene Input sits in column 0
  std::unordered_map<int, int> rows_in_col;

  for (const std::size_t idx : order) {
    auto& st = recipe.steps[idx];
    int col = 1;
    for (const auto& [in_name, ref] : st.inputs) {
      (void)in_name;
      if (!ref.isConnected()) continue;
      auto cit = col_of.find(ref.node_id);
      if (cit != col_of.end()) {
        col = std::max(col, cit->second + 1);
      }
    }
    col_of[st.id] = col;
    const int row = rows_in_col[col]++;
    st.pos_x = 30.0f + static_cast<float>(col) * 230.0f;
    st.pos_y = 30.0f + static_cast<float>(row) * 145.0f;
  }
}

PipelineValidationResult RecipeStore::validateRecipe(const PipelineRecipe& recipe) {
  PipelineValidationResult res;
  std::unordered_map<int, std::size_t> id_to_idx;

  auto addErr = [&](int node_id, const std::string& port, const std::string& msg) {
    res.diagnostics.push_back(PipelineDiagnostic{
        PipelineDiagnostic::Severity::Error, node_id, port, msg});
  };

  for (std::size_t i = 0; i < recipe.steps.size(); ++i) {
    const auto& st = recipe.steps[i];
    if (st.id <= 0) {
      addErr(st.id, "", "Block at index " + std::to_string(i + 1u) + " has invalid node ID.");
    } else if (id_to_idx.count(st.id) > 0u) {
      addErr(st.id, "", "Duplicate block ID #" + std::to_string(st.id) + ".");
    } else {
      id_to_idx[st.id] = i;
    }
  }

  for (std::size_t i = 0; i < recipe.steps.size(); ++i) {
    const auto& st = recipe.steps[i];
    const auto* spec = findOperationSpec(st.op_key);
    if (!spec) {
      if (st.enabled) {
        addErr(st.id, "", "Block #" + std::to_string(st.id) + " has unsupported operation '" + st.op_key + "'.");
      }
      continue;
    }
    if (!st.enabled) continue;
    ++res.enabled_steps;

    for (const auto& in_p : spec->inputs) {
      auto it = st.inputs.find(in_p.name);
      const PortRef ref = (it != st.inputs.end()) ? it->second : PortRef{};
      if (!ref.isConnected()) {
        if (in_p.required) {
          addErr(st.id, in_p.name,
                 "#" + std::to_string(st.id) + " " + spec->short_title + " requires input '" +
                 in_p.name + "' (" + portTypeName(in_p.type) + ").");
        }
        continue;
      }

      if (ref.node_id == 0) {
        const auto* src_p = findPortSpec(sceneSourceSpec().outputs, ref.port);
        if (!src_p) {
          addErr(st.id, in_p.name,
                 "#" + std::to_string(st.id) + "." + in_p.name +
                 " references unknown Scene output '" + ref.port + "'.");
        } else if (src_p->type != in_p.type) {
          addErr(st.id, in_p.name,
                 "Type mismatch on #" + std::to_string(st.id) + "." + in_p.name +
                 ": expected " + portTypeName(in_p.type) + ", got " + portTypeName(src_p->type) + ".");
        }
        continue;
      }

      auto pit = id_to_idx.find(ref.node_id);
      if (pit == id_to_idx.end()) {
        addErr(st.id, in_p.name,
               "#" + std::to_string(st.id) + "." + in_p.name +
               " references missing block #" + std::to_string(ref.node_id) + ".");
        continue;
      }
      const auto& src_step = recipe.steps[pit->second];
      if (src_step.id == st.id) {
        addErr(st.id, in_p.name,
               "Self-loop forbidden on #" + std::to_string(st.id) + " " + spec->short_title + ".");
        continue;
      }
      if (!src_step.enabled) {
        addErr(st.id, in_p.name,
               "#" + std::to_string(st.id) + "." + in_p.name +
               " depends on disabled block #" + std::to_string(src_step.id) +
               " (" + stepShortTitle(src_step.op_key) + ").");
        continue;
      }

      const auto* src_spec = findOperationSpec(src_step.op_key);
      const auto* src_p = src_spec ? findPortSpec(src_spec->outputs, ref.port) : nullptr;
      if (!src_p) {
        addErr(st.id, in_p.name,
               "Block #" + std::to_string(src_step.id) + " has no output port '" + ref.port + "'.");
        continue;
      }
      if (src_p->type != in_p.type) {
        addErr(st.id, in_p.name,
               "Type mismatch on #" + std::to_string(st.id) + "." + in_p.name +
               ": expected " + portTypeName(in_p.type) + ", got " + portTypeName(src_p->type) + ".");
        continue;
      }
      if (!isOutputActive(src_step, ref.port)) {
        addErr(st.id, in_p.name,
               "#" + std::to_string(st.id) + "." + in_p.name + " binds to #" +
               std::to_string(src_step.id) + "." + ref.port +
               ", which is turned off by '" + src_p->active_flag_key + "=false'.");
      }
    }

    // Domain constraint: TerraKin Planning fuses No-Go Map via buildTerrainMapFromRisingSurface,
    // which requires GroundSurface whenever No-Go Map is connected.
    if (st.op_key == "planning") {
      const auto it_ng = st.inputs.find("nogo_map");
      const auto it_sf = st.inputs.find("surface");
      const bool has_ng = (it_ng != st.inputs.end() && it_ng->second.isConnected());
      const bool has_sf = (it_sf != st.inputs.end() && it_sf->second.isConnected());
      if (has_ng && !has_sf) {
        addErr(st.id, "nogo_map",
               "#" + std::to_string(st.id) +
               " TerraKin Plan requires 'surface' (GroundSurface) whenever 'nogo_map' is connected.");
      }
    }
  }

  // Topological sort & directed cycle check across all enabled blocks.
  std::vector<std::size_t> topo_indices;
  std::vector<int> cycle_ids;
  if (!computeTopologicalOrder(recipe, topo_indices, /*enabled_only=*/true, &cycle_ids)) {
    for (const int cid : cycle_ids) {
      addErr(cid, "", "Directed cycle involves block #" + std::to_string(cid) + " (pipelines must be acyclic DAGs).");
    }
  } else {
    for (const std::size_t idx : topo_indices) {
      res.execution_order_ids.push_back(recipe.steps[idx].id);
    }
  }

  if (res.enabled_steps == 0u) {
    addErr(-1, "", "Recipe must contain at least one enabled block.");
  }

  res.valid = (res.errorCount() == 0u);
  return res;
}

// ============================================================================
// RecipeStore — Step Defaults, Summaries & Starter DAG Recipes
// ============================================================================

PipelineStep RecipeStore::makeDefaultStep(const std::string& op_key) {
  PipelineStep st;
  st.op_key = findOperationSpec(op_key) ? op_key : "rising_planes";
  st.enabled = true;
  if (st.op_key == "roi") {
    st.label = "Auto-Center 120 m";
    st.params.strings["roi_mode"] = "auto_center";
    st.params.numbers["span_xy"] = 120.0;
    st.params.ints["max_pts"] = 2000000;
  } else if (st.op_key == "voxel") {
    st.label = "15 cm Centroid";
    st.params.numbers["voxel_size"] = 0.15;
    st.params.ints["mode"] = 0;
  } else if (st.op_key == "rising_planes") {
    st.label = "Balanced 3-Scale";
    st.params.ints["scales"] = 3;
    st.params.numbers["tile_m"] = 4.0;
    st.params.ints["overlap_pct"] = 50;
    st.params.numbers["subcell_m"] = 0.50;
    st.params.numbers["lift"] = 0.25;
    st.params.numbers["max_slope"] = 30.0;
    st.params.numbers["gband"] = 0.22;
    st.params.numbers["canopy"] = 2.00;
    st.params.flags["raw_polish"] = true;
    st.params.flags["recenter"] = true;
    st.params.flags["bridge"] = true;
    st.params.flags["tile_mesh"] = true;
    st.params.flags["ground_mesh"] = false;
    st.params.flags["height_color"] = false;
  } else if (st.op_key == "height_band") {
    st.label = "Obstacles [25..220 cm]";
    st.params.numbers["min_cm"] = 25.0;
    st.params.numbers["max_cm"] = 220.0;
    st.params.flags["invert"] = false;
    st.params.flags["normal"] = false;
  } else if (st.op_key == "nogo") {
    st.label = "Adaptive Road No-Go";
    st.params.numbers["cell_m"] = 0.25;
    st.params.numbers["min_cm"] = 30.0;
    st.params.numbers["max_cm"] = 230.0;
    st.params.numbers["vspan_cm"] = 20.0;
    st.params.ints["min_pts"] = 3;
    st.params.ints["min_cluster"] = 3;
    st.params.numbers["max_slope"] = 24.0;
    st.params.numbers["inflate_m"] = 0.60;
    st.params.flags["adaptive"] = true;
    st.params.flags["occluded"] = false;
    st.params.flags["show_trav"] = false;
    st.params.flags["add_cloud"] = true;
  } else if (st.op_key == "planning") {
    st.label = "Compare 5 Core Vehicles";
    st.params.strings["vehicle"] = "Jeep";
    st.params.ints["mode"] = 1;
    st.params.ints["path_style"] = 0;
    st.params.numbers["res_m"] = 0.50;
    st.params.flags["canopy"] = true;
    st.params.flags["roofs"] = true;
  }
  return st;
}

std::string RecipeStore::summarizeStep(const PipelineStep& step) {
  const auto& p = step.params;
  if (step.op_key == "roi") {
    const std::string mode = p.getString("roi_mode", "auto_center");
    const double pts_m = static_cast<double>(p.getInt("max_pts", 2000000)) / 1e6;
    if (mode == "full_map") return "Full Map Bounds, " + fmtNum(pts_m, 1) + "M pts";
    if (mode == "current_roi") return "Current ROI Box, " + fmtNum(pts_m, 1) + "M pts";
    return "Center " + fmtNum(p.getNumber("span_xy", 120.0), 0) + "m, " + fmtNum(pts_m, 1) + "M pts";
  }
  if (step.op_key == "voxel") {
    return fmtNum(p.getNumber("voxel_size", 0.15), 2) + " m (" +
           (p.getInt("mode", 0) == 1 ? "Lowest-Z" : "Centroid") + ")";
  }
  if (step.op_key == "rising_planes") {
    return std::to_string(p.getInt("scales", 3)) + " scales, L₀=" +
           fmtNum(p.getNumber("tile_m", 4.0), 1) + "m, lift=" +
           fmtNum(p.getNumber("lift", 0.25), 2) + ", slope≤" +
           fmtNum(p.getNumber("max_slope", 30.0), 0) + "°";
  }
  if (step.op_key == "height_band") {
    return std::string(p.getFlag("invert", false) ? "![" : "[") +
           fmtNum(p.getNumber("min_cm", 25.0), 0) + ".." +
           fmtNum(p.getNumber("max_cm", 220.0), 0) + " cm]" +
           (p.getFlag("normal", false) ? " ⊥" : "");
  }
  if (step.op_key == "nogo") {
    return fmtNum(p.getNumber("cell_m", 0.25), 2) + "m, slope≤" +
           fmtNum(p.getNumber("max_slope", 24.0), 0) + "°, infl=" +
           fmtNum(p.getNumber("inflate_m", 0.60), 2) + "m";
  }
  if (step.op_key == "planning") {
    const bool cmp5 = (p.getInt("mode", 0) == 1);
    return (cmp5 ? "All 5 Core Vehicles" : p.getString("vehicle", "Jeep")) +
           ", res=" + fmtNum(p.getNumber("res_m", 0.50), 2) + "m";
  }
  return step.label;
}

RecipeStore RecipeStore::makeDefaults() {
  RecipeStore store;

  // Recipe 1: Campus / Road Standard Pipeline (Multi-output Rising Planes -> Multi-input No-Go)
  {
    PipelineRecipe r;
    r.name = "Campus / Road Terrain -> No-Go";
    r.description = "Extracts a centered 120m ROI, fits 3-scale Rising Planes (cloud + surface), and wires both outputs into adaptive No-Go.";
    r.steps.push_back(makeDefaultStep("roi"));
    r.steps.push_back(makeDefaultStep("rising_planes"));
    r.steps.push_back(makeDefaultStep("nogo"));
    ensureNodeIdsAndAutoWire(r, true);
    autoLayoutRecipe(r);
    store.recipes_.push_back(std::move(r));
  }

  // Recipe 2: Dense Forest / GOOSE Off-Road Pipeline
  {
    PipelineRecipe r;
    r.name = "Dense Forest / GOOSE Off-Road";
    r.description = "Centered 140m ROI -> Lowest-Z Voxel -> Canopy-piercing Rising Planes -> Forest No-Go.";
    auto s_roi = makeDefaultStep("roi");
    s_roi.label = "Center 140 m";
    s_roi.params.numbers["span_xy"] = 140.0;
    s_roi.params.ints["max_pts"] = 2500000;

    auto s_vox = makeDefaultStep("voxel");
    s_vox.label = "12 cm Lowest-Z";
    s_vox.params.numbers["voxel_size"] = 0.12;
    s_vox.params.ints["mode"] = 1;

    auto s_rp = makeDefaultStep("rising_planes");
    s_rp.label = "Forest Canopy";
    s_rp.params.numbers["lift"] = 0.18;
    s_rp.params.numbers["max_slope"] = 34.0;
    s_rp.params.numbers["gband"] = 0.28;
    s_rp.params.flags["ground_mesh"] = true;

    auto s_ng = makeDefaultStep("nogo");
    s_ng.label = "Forest No-Go";
    s_ng.params.numbers["vspan_cm"] = 25.0;
    s_ng.params.numbers["max_slope"] = 26.0;
    s_ng.params.numbers["inflate_m"] = 0.50;

    r.steps = {s_roi, s_vox, s_rp, s_ng};
    ensureNodeIdsAndAutoWire(r, true);
    autoLayoutRecipe(r);
    store.recipes_.push_back(std::move(r));
  }

  // Recipe 3: Urban Branching DAG (Rising Planes fans out to Height Band AND No-Go in parallel!)
  {
    PipelineRecipe r;
    r.name = "Urban Branching: Slice + No-Go";
    r.description = "Rising Planes fans out its cloud & surface into two parallel branches: [25..220 cm] obstacle slice and adaptive No-Go.";
    auto s_roi = makeDefaultStep("roi");
    s_roi.id = 1;
    s_roi.label = "Center 100 m";
    s_roi.params.numbers["span_xy"] = 100.0;
    s_roi.params.ints["max_pts"] = 1500000;

    auto s_rp = makeDefaultStep("rising_planes");
    s_rp.id = 2;
    s_rp.label = "Urban Streets";
    s_rp.params.numbers["tile_m"] = 4.0;
    s_rp.params.numbers["lift"] = 0.25;
    s_rp.params.flags["tile_mesh"] = true;
    s_rp.params.flags["ground_mesh"] = true;

    auto s_hb = makeDefaultStep("height_band");
    s_hb.id = 3;
    auto s_ng = makeDefaultStep("nogo");
    s_ng.id = 4;

    r.steps = {s_roi, s_rp, s_hb, s_ng};
    ensureNodeIdsAndAutoWire(r, true);
    autoLayoutRecipe(r);
    store.recipes_.push_back(std::move(r));
  }

  // Recipe 4: Full Converging DAG -> 5 Core Vehicles Route Comparison
  {
    PipelineRecipe r;
    r.name = "End-to-End Terrain -> 5-Vehicle Plan";
    r.description = "ROI -> Rising Planes -> No-Go Zones, converging cloud + surface + nogo_map into 5-Vehicle TerraKin Planning.";
    auto s_roi = makeDefaultStep("roi");
    s_roi.label = "Current ROI Box";
    s_roi.params.strings["roi_mode"] = "current_roi";
    auto s_rp = makeDefaultStep("rising_planes");
    auto s_ng = makeDefaultStep("nogo");
    s_ng.params.flags["add_cloud"] = false;
    auto s_pl = makeDefaultStep("planning");
    r.steps = {s_roi, s_rp, s_ng, s_pl};
    ensureNodeIdsAndAutoWire(r, true);
    autoLayoutRecipe(r);
    store.recipes_.push_back(std::move(r));
  }

  return store;
}

bool RecipeStore::addRecipe(const PipelineRecipe& recipe, std::size_t* out_idx) {
  PipelineRecipe clean = recipe;
  clean.name = trimStr(clean.name);
  clean.description = trimStr(clean.description);
  if (clean.name.empty()) return false;
  for (const auto& existing : recipes_) {
    if (existing.name == clean.name) return false;
  }
  ensureNodeIdsAndAutoWire(clean, false);
  recipes_.push_back(std::move(clean));
  if (out_idx != nullptr) *out_idx = recipes_.size() - 1u;
  return true;
}

bool RecipeStore::updateRecipe(std::size_t idx, const PipelineRecipe& updated) {
  if (idx >= recipes_.size()) return false;
  PipelineRecipe clean = updated;
  clean.name = trimStr(clean.name);
  clean.description = trimStr(clean.description);
  if (clean.name.empty()) clean.name = recipes_[idx].name;
  for (std::size_t i = 0; i < recipes_.size(); ++i) {
    if (i != idx && recipes_[i].name == clean.name) return false;
  }
  recipes_[idx] = std::move(clean);
  return true;
}

bool RecipeStore::renameRecipe(std::size_t idx, const std::string& new_name) {
  if (idx >= recipes_.size()) return false;
  const std::string clean = trimStr(new_name);
  if (clean.empty()) return false;
  for (std::size_t i = 0; i < recipes_.size(); ++i) {
    if (i != idx && recipes_[i].name == clean) return false;
  }
  recipes_[idx].name = clean;
  return true;
}

bool RecipeStore::deleteRecipe(std::size_t idx) {
  if (idx >= recipes_.size() || recipes_.size() <= 1u) return false;
  recipes_.erase(recipes_.begin() + static_cast<std::ptrdiff_t>(idx));
  return true;
}

void RecipeStore::resetToDefaults() {
  *this = makeDefaults();
}

bool RecipeStore::loadFromYaml(const std::string& path) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    const YAML::Node root = YAML::LoadFile(path);
    if (!root || !root.IsMap() || !root["recipes"] || !root["recipes"].IsSequence()) {
      return false;
    }
    std::vector<PipelineRecipe> parsed;
    for (const auto& rnode : root["recipes"]) {
      if (!rnode.IsMap() || !rnode["name"]) continue;
      PipelineRecipe r;
      r.name = trimStr(rnode["name"].as<std::string>(""));
      if (r.name.empty()) continue;
      if (rnode["description"]) r.description = trimStr(rnode["description"].as<std::string>(""));
      bool has_explicit_wiring = false;
      bool has_positions = true;
      if (rnode["steps"] && rnode["steps"].IsSequence()) {
        for (const auto& snode : rnode["steps"]) {
          if (!snode.IsMap() || !snode["op_key"]) continue;
          const std::string op = trimStr(snode["op_key"].as<std::string>(""));
          if (!findOperationSpec(op)) continue;
          PipelineStep st;
          st.op_key = op;
          if (snode["id"]) st.id = snode["id"].as<int>(0);
          if (snode["label"]) st.label = trimStr(snode["label"].as<std::string>(""));
          if (snode["enabled"]) st.enabled = snode["enabled"].as<bool>(true);
          if (snode["pos"] && snode["pos"].IsSequence() && snode["pos"].size() == 2u) {
            st.pos_x = snode["pos"][0].as<float>(-1.0f);
            st.pos_y = snode["pos"][1].as<float>(-1.0f);
          } else {
            has_positions = false;
          }
          if (snode["params"] && snode["params"].IsMap()) {
            st.params = parseToolPresetMap(snode["params"]);
          }
          if (snode["inputs"] && snode["inputs"].IsMap()) {
            has_explicit_wiring = true;
            for (const auto& ikv : snode["inputs"]) {
              const std::string in_name = trimStr(ikv.first.as<std::string>(""));
              if (in_name.empty() || !ikv.second.IsMap()) continue;
              PortRef ref;
              if (ikv.second["node"]) ref.node_id = ikv.second["node"].as<int>(-1);
              if (ikv.second["port"]) ref.port = trimStr(ikv.second["port"].as<std::string>(""));
              st.inputs[in_name] = std::move(ref);
            }
          }
          r.steps.push_back(std::move(st));
        }
      }
      if (!has_explicit_wiring) {
        ensureNodeIdsAndAutoWire(r, true);
      } else {
        std::set<int> used_ids;
        int next_id = 1;
        for (const auto& st : r.steps) {
          if (st.id > 0) next_id = std::max(next_id, st.id + 1);
        }
        for (auto& st : r.steps) {
          if (st.id <= 0 || used_ids.count(st.id) > 0u) st.id = next_id++;
          used_ids.insert(st.id);
        }
        if (!has_positions) autoLayoutRecipe(r);
      }
      parsed.push_back(std::move(r));
    }
    if (parsed.empty()) return false;
    recipes_ = std::move(parsed);
    return true;
  } catch (...) {
    return false;
  }
}

bool RecipeStore::saveToYaml(const std::string& path) const {
  if (path.empty()) return false;
  try {
    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "version" << YAML::Value << 2;
    out << YAML::Key << "recipes" << YAML::Value << YAML::BeginSeq;
    for (const auto& r : recipes_) {
      out << YAML::BeginMap;
      out << YAML::Key << "name" << YAML::Value << r.name;
      out << YAML::Key << "description" << YAML::Value << r.description;
      out << YAML::Key << "steps" << YAML::Value << YAML::BeginSeq;
      for (const auto& st : r.steps) {
        out << YAML::BeginMap;
        out << YAML::Key << "id" << YAML::Value << st.id;
        out << YAML::Key << "op_key" << YAML::Value << st.op_key;
        out << YAML::Key << "label" << YAML::Value << st.label;
        out << YAML::Key << "enabled" << YAML::Value << st.enabled;
        out << YAML::Key << "pos" << YAML::Value << YAML::Flow << YAML::BeginSeq
            << st.pos_x << st.pos_y << YAML::EndSeq;
        out << YAML::Key << "inputs" << YAML::Value << YAML::BeginMap;
        for (const auto& [in_name, ref] : st.inputs) {
          out << YAML::Key << in_name << YAML::Value << YAML::Flow << YAML::BeginMap
              << YAML::Key << "node" << YAML::Value << ref.node_id
              << YAML::Key << "port" << YAML::Value << ref.port
              << YAML::EndMap;
        }
        out << YAML::EndMap;
        out << YAML::Key << "params" << YAML::Value;
        emitToolPresetMap(out, st.params);
        out << YAML::EndMap;
      }
      out << YAML::EndSeq;
      out << YAML::EndMap;
    }
    out << YAML::EndSeq;
    out << YAML::EndMap;
    return atomicWriteFile(path, std::string(out.c_str()) + "\n");
  } catch (...) {
    return false;
  }
}

}  // namespace tkp::studio
