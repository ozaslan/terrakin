#pragma once

#include "tkp/studio/preset_store.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace tkp::studio {

// Persistent user session state saved automatically across tkp_studio runs:
// recent terrain files, UI theme, viewport background, display/EDL/GPU settings,
// active tool, selected vehicle, path style, and every active tool's parameter values.
struct SessionState {
  static constexpr std::size_t kMaxRecentFiles = 10u;

  std::vector<std::string> recent_files;
  int theme_mode = 0;   // 0 = LightEngineering, 1 = GraphiteDark
  int active_tool = 0;  // ToolId integer value
  std::array<float, 3> viewport_bg = {0.85f, 0.87f, 0.90f};  // Light Studio Gray default
  int window_width = 1540;
  int window_height = 930;
  bool window_maximized = false;
  int recipe_dialog_width = 1080;
  int recipe_dialog_height = 680;
  bool recipe_dialog_maximized = false;

  ToolPreset display;
  std::map<std::string, ToolPreset> tool_params;

  static std::string defaultUserConfigPath();

  bool loadFromYaml(const std::string& path);
  bool saveToYaml(const std::string& path) const;

  void addRecentFile(const std::string& path);
  void removeRecentFile(const std::string& path);
  void clearRecentFiles();
};

// ============================================================================
// Strongly-Typed Multi-Input / Multi-Output Pipeline DAG Model & Constraints
// ============================================================================

enum class PortDataType {
  Octree = 0,         // Out-of-core .tkoc Octree store
  PointCloud = 1,     // 3D point cloud layer (std::vector<OctreeVertex>)
  GroundSurface = 2,  // Fitted scale-space Rising Rigid Support Planes (+ local sigma_z)
  NoGoMap = 3,        // Adaptive No-Go & verified obstacle grid (+ EDT clearance)
  Mesh = 4,           // 3D triangle mesh visualization output
  PlanRun = 5         // Planned SE(2) trajectories + physical audit + 3D replay
};

std::string portTypeName(PortDataType t);
std::string portTypeShortTag(PortDataType t);

// Describes one typed input or output port on a pipeline operation.
struct PortSpec {
  std::string name;               // Stable machine key (e.g. "cloud", "surface", "nogo_map")
  std::string label;              // Human label (e.g. "Ground Surface")
  PortDataType type = PortDataType::PointCloud;
  bool required = true;           // For input ports: must be wired when step is enabled
  std::string active_flag_key;    // For output ports: optional bool param gating this output
  bool default_active_flag = true;
};

// Declarative multi-input / multi-output contract for one pipeline operation.
struct OperationSpec {
  std::string op_key;
  std::string title;
  std::string short_title;
  std::string category;
  std::vector<PortSpec> inputs;
  std::vector<PortSpec> outputs;
};

// Reference to a specific upstream producer port:
//   node_id == -1 : unconnected (allowed only for optional input ports)
//   node_id ==  0 : implicit Scene Input source node (active .tkoc / active cloud)
//   node_id >=  1 : explicit upstream PipelineStep::id
struct PortRef {
  int node_id = -1;
  std::string port;

  bool isConnected() const { return node_id >= 0 && !port.empty(); }
  bool operator==(const PortRef& o) const { return node_id == o.node_id && port == o.port; }
  bool operator!=(const PortRef& o) const { return !(*this == o); }
};

// One block inside a Simulink-style terrain-independent typed DAG recipe.
struct PipelineStep {
  int id = 0;                            // Stable positive ID within recipe (0 reserved for Scene Input)
  std::string op_key;                    // "roi", "voxel", "rising_planes", "height_band", "nogo", "planning"
  std::string label;                     // Optional human note / preset tag
  bool enabled = true;
  float pos_x = -1.0f;                   // Canvas 2D position (< 0 triggers auto-layout)
  float pos_y = -1.0f;
  ToolPreset params;                     // Self-contained parameters for this node
  std::map<std::string, PortRef> inputs; // input_port_name -> upstream PortRef
};

struct PipelineRecipe {
  std::string name;
  std::string description;
  std::vector<PipelineStep> steps;
};

struct PipelineDiagnostic {
  enum class Severity { Error, Warning };
  Severity severity = Severity::Error;
  int node_id = -1;
  std::string port_name;
  std::string message;
};

struct PipelineValidationResult {
  bool valid = true;
  std::size_t enabled_steps = 0;
  std::vector<PipelineDiagnostic> diagnostics;
  std::vector<int> execution_order_ids;  // Topological execution order of enabled nodes

  std::size_t errorCount() const;
  std::size_t warningCount() const;
  bool hasNodeError(int node_id) const;
  std::string summary() const;
};

struct CompatibleProducer {
  int node_id = 0;
  std::string node_title;
  std::string port_name;
  std::string port_label;
  PortDataType type = PortDataType::PointCloud;
  bool active = true;
};

// Manages terrain-independent reusable typed DAG recipes, Simulink-style port
// constraints, topological execution scheduling, auto-layout, and YAML persistence.
class RecipeStore {
 public:
  static RecipeStore makeDefaults();
  static std::string defaultUserConfigPath();

  // Operation & port contract registry
  static const OperationSpec& sceneSourceSpec();
  static const std::vector<OperationSpec>& operationSpecs();
  static const OperationSpec* findOperationSpec(const std::string& op_key);
  static std::vector<std::string> supportedStepKeys();
  static std::string stepDisplayTitle(const std::string& op_key);
  static std::string stepShortTitle(const std::string& op_key);
  static PipelineStep makeDefaultStep(const std::string& op_key);
  static std::string summarizeStep(const PipelineStep& step);
  static std::string formatPortSignature(const std::string& op_key);
  static std::string formatStepInputsSummary(const PipelineRecipe& recipe, const PipelineStep& step);

  // Typed DAG constraint engine, cycle checks, topological sort & layout
  static bool isOutputActive(const PipelineStep& step, const std::string& out_port);
  static int allocateNextNodeId(const PipelineRecipe& recipe);
  static bool wouldCreateCycle(const PipelineRecipe& recipe, int src_node_id, int dst_node_id);
  static bool canConnectPorts(
      const PipelineRecipe& recipe,
      int src_node_id,
      const std::string& src_port,
      int dst_node_id,
      const std::string& dst_port,
      std::string* reason = nullptr);
  static std::vector<CompatibleProducer> compatibleProducersForNode(
      const PipelineRecipe& recipe,
      int dst_node_id,
      const std::string& input_port_name,
      bool include_inactive = false);
  static bool canAddOperation(
      const PipelineRecipe& recipe,
      const std::string& op_key,
      std::string* missing_reason = nullptr);
  static bool computeTopologicalOrder(
      const PipelineRecipe& recipe,
      std::vector<std::size_t>& out_step_indices,
      bool enabled_only = true,
      std::vector<int>* cycle_node_ids = nullptr);
  static void autoWireNode(
      const PipelineRecipe& recipe,
      int node_id,
      PipelineStep& step,
      bool overwrite_existing = false);
  static void ensureNodeIdsAndAutoWire(PipelineRecipe& recipe, bool overwrite_existing = false);
  static void autoLayoutRecipe(PipelineRecipe& recipe);
  static PipelineValidationResult validateRecipe(const PipelineRecipe& recipe);

  bool loadFromYaml(const std::string& path);
  bool saveToYaml(const std::string& path) const;

  const std::vector<PipelineRecipe>& recipes() const { return recipes_; }
  std::size_t size() const { return recipes_.size(); }

  bool addRecipe(const PipelineRecipe& recipe, std::size_t* out_idx = nullptr);
  bool updateRecipe(std::size_t idx, const PipelineRecipe& updated);
  bool renameRecipe(std::size_t idx, const std::string& new_name);
  bool deleteRecipe(std::size_t idx);
  void resetToDefaults();

 private:
  std::vector<PipelineRecipe> recipes_;
};

}  // namespace tkp::studio
