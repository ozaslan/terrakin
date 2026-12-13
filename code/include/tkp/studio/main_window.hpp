#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/proc/ortho_bev.hpp"
#include "tkp/proc/point_cloud_ops.hpp"
#include "tkp/proc/rising_plane_ground.hpp"
#include "tkp/proc/swept_volume_audit.hpp"
#include "tkp/proc/synthetic_city.hpp"
#include "tkp/studio/bev_inspector.hpp"
#include "tkp/studio/pipeline_recipe_dialog.hpp"
#include "tkp/studio/point_cloud_viewport.hpp"
#include "tkp/studio/preset_store.hpp"
#include "tkp/studio/scene_layer_tree.hpp"
#include "tkp/studio/studio_session.hpp"
#include "tkp/studio/theme.hpp"
#include "tkp/studio/vehicle_studio_dialog.hpp"
#include "tkp/terrain/terrain_map.hpp"
#include "tkp/vehicle/vehicle_library.hpp"
#include "tkp/vehicle/vehicle_model.hpp"

#include <QButtonGroup>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QMainWindow>
#include <QMenu>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QResizeEvent>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTableWidget>
#include <QTimer>
#include <QTreeWidget>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tkp::studio {

enum class LayerKind {
  None = 0,
  OctreeBase = 1,
  Cloud = 2,
  Mesh = 3,
  PlanRun = 4,
  RoiBox = 5,
  BevStack = 6,
  RunGroup = 7
};

enum class ToolId {
  RoiExtract = 0,
  CityGen = 1,
  GroundGrow = 2,
  OrthoBev = 3,
  Voxel = 4,
  Normals = 5,
  GroundSeg = 6,
  Ransac = 7,
  Clusters = 8,
  Mesh25D = 9,
  Poisson3D = 10,
  TerraKinPlan = 11,
  RisingPlane = 12
};

struct BevLayerRecord {
  std::uint32_t id = 0;
  std::string name;
  std::string params_summary;
  std::shared_ptr<OrthoBevStack> bev;
  std::vector<OctreeVertex> source_vertices;
};

struct CloudLayerRecord {
  std::uint32_t id = 0;
  std::string name;
  std::string params_summary;
  std::vector<OctreeVertex> vertices;
  bool visible = true;
  int color_mode_override = -1;
  Eigen::Vector3f tint = Eigen::Vector3f(0.25f, 0.78f, 0.96f);
  float point_size_scale = 1.0f;
};

struct MeshLayerRecord {
  std::uint32_t id = 0;
  std::string name;
  std::string params_summary;
  TriangleMesh mesh;
  bool visible = true;
  bool wireframe = false;
  bool use_solid_color = true;
  Eigen::Vector3f solid_color = Eigen::Vector3f(0.32f, 0.68f, 0.96f);
  float opacity = 0.88f;
};

struct PlanRowMetrics {
  std::string method;
  bool ok = false;
  std::string status_tag = "NO";
  double length_m = 0.0;
  double feas_pct = 0.0;
  double max_roll_deg = 0.0;
  double min_belly_m = 0.0;
  double time_ms = 0.0;
  bool swept_audited = false;
  double swept_volume_m3 = 0.0;
  std::size_t intruding_pts = 0;
  double intersected_volume_m3 = 0.0;
  double intersection_ratio_pct = 0.0;
  double max_penetration_m = 0.0;
};

struct PlanTrajectoryReplay {
  std::string label;
  VehicleModel vehicle;
  Eigen::Vector3f color = Eigen::Vector3f(0.18f, 0.96f, 0.42f);
  std::vector<StateSE2> states;
  std::vector<Eigen::Vector3f> ground_points;
  std::vector<Eigen::Vector3f> ground_normals;
  std::vector<float> steer_rad;
  std::vector<float> pitch_deg;
  std::vector<float> roll_deg;
  std::vector<float> belly_m;
  std::vector<float> overhead_m;
  std::vector<std::uint8_t> feasible;
  std::vector<std::string> limit_reason;
};

struct PlanRunRecord {
  std::uint32_t id = 0;
  std::string name;
  std::string params_summary;
  std::uint32_t source_cloud_id = 0;
  std::uint32_t run_group_id = 0;
  std::string swept_summary;
  PathLayerVisual visual;
  std::vector<PlanRowMetrics> rows;
  std::vector<PlanTrajectoryReplay> replays;
};

struct RunGroupRecord {
  std::uint32_t id = 0;
  std::string name;
  std::string kind;  // "Plan", "Recipe", "RisingPlanes", "NoGo", "GroundGrow", "BEV"
  std::vector<std::uint32_t> cloud_ids;
  std::vector<std::uint32_t> mesh_ids;
  std::vector<std::uint32_t> plan_ids;
};

struct RoiBoxRecord {
  std::uint32_t id = 0;
  std::string name;
  RoiBoxVisual visual;
};

class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(QWidget* parent = nullptr);
  ~MainWindow() override;

  bool openFile(const std::string& path);
  bool shouldStartMaximized() const { return session_state_.window_maximized; }

 protected:
  bool eventFilter(QObject* obj, QEvent* event) override;
  void closeEvent(QCloseEvent* event) override;
  void resizeEvent(QResizeEvent* event) override;
  void changeEvent(QEvent* event) override;

 private slots:
  // File, View, Theme & Layout actions
  void onOpenFileDialog();
  void onSaveSelectedCloudTkoc();
  void onExportSelectedMeshObj();
  void onSaveScreenshot();
  void onToggleTheme();
  void onRedockAllPanels();
  void onShowQuickGuide();
  void onShowAbout();

  // GIMP-style Tool Palette selection & quick-run
  void selectTool(ToolId tool);
  void onRunActiveTool();

  // Scene Tree & Multi-layer management
  void onTreeSelectionChanged();
  void onTreeItemChanged(QTreeWidgetItem* item, int column);
  void onTreeContextMenu(const QPoint& pos);
  void onRenameSelectedLayer();
  void onDeleteSelectedLayer();
  void onDuplicateSelectedLayer();
  void onToggleSelectedVisibility();
  void onSetAllMeshesVisible(bool visible);
  void onClearDerivedLayers();
  void onRunGroupShowClicked();
  void onRunGroupHideClicked();
  void onRunGroupSoloClicked();

  // Per-layer inspector changes
  void onCloudInspectorChanged();
  void onPickCloudTintColor();
  void onSetSelectedAsActiveCloud();
  void onMeshInspectorChanged();
  void onPickMeshColor();

  // ROI multiplicity
  void onAddRoiBox();
  void onRoiSpinChanged();
  void onFitRoiToCloud();
  void onCenterRoi80m();
  void onExtractRoi();

  // C++17 Multi-layer Processing & Planning operations
  void onStartPickStartCone();
  void onStartPickGoalCone();
  void onRunSyntheticCityGen();
  void onRunSeededGroundGrow();
  void onRunOrthoBev();
  void onOpenBevLabDialog();
  void onProjectBevTo3D(std::uint32_t bev_id, bool scalar_is_edt, bool create_mesh);
  void onRunVoxelization();
  void onRunNormalEstimation();
  void onRunGroundSegmentation();
  void onRunRansacPlanes();
  void onRunEuclideanClustering();
  void onRunTerrainMesh25D();
  void onRunPoissonMesh3D();
  void onRunTerraKinPlanning();
  void onRunSweptVolumeAudit();
  void onOpenVehicleStudio();
  void onOpenPipelineRecipeDialog();
  void onRunRisingRigidPlanes();
  void onRisingHeightFilterPreviewChanged();
  void onExtractRisingHeightBand();
  void onBuildNoGoZones();

  void onViewportPointPicked(bool is_goal, float x, float y, float z);
  void onStatsUpdated(const ViewportStats& stats);

 private:
  void buildUi();
  void buildMenusAndToolbar();
  void buildSceneAndDisplayDock();
  void buildGimpToolboxDock();
  void installDockTitleBar(QDockWidget* dock, const QString& title, Qt::DockWidgetArea default_area);
  void loadVehiclesConfig();
  void refreshVehicleCombo(int select_index = -1);
  void loadAndApplySessionState();
  void saveSessionState();
  void recordRecentFile(const std::string& path);
  void rebuildRecentFilesMenu();
  void rebuildQuickRecipesMenu();
  void startRecipeExecution(const PipelineRecipe& recipe);
  void advanceRecipeExecution();
  void abortRecipeExecution(const std::string& reason);
  void applyStepParamsToUi(const PipelineStep& step);
  void applyTheme(ThemeMode mode);
  void setBusy(bool busy, const std::string& status_msg);
  void appendLog(const std::string& msg);
  void launchWorker(const std::string& label, std::function<void()> task);
  void joinWorker();

  std::uint32_t allocateLayerId() { return next_layer_id_++; }
  Eigen::Vector3f nextDistinctColor();
  std::uint32_t createRunGroup(const std::string& name, const std::string& kind);
  void registerLayerInRunGroup(std::uint32_t run_id, LayerKind kind, std::uint32_t layer_id);
  void pruneLayerFromRunGroups(LayerKind kind, std::uint32_t layer_id);
  void setRunGroupVisibility(std::uint32_t run_id, bool visible, int category_filter = 0);
  void soloRunGroup(std::uint32_t run_id);
  void deleteRunGroupAndVisuals(std::uint32_t run_id);
  Qt::CheckState computeRunGroupCheckState(const RunGroupRecord& rg) const;
  std::size_t countRunGroupVisuals(const RunGroupRecord& rg) const;
  void refreshRunGroupCombo(std::uint32_t select_run_id = 0u);
  void syncTreeCheckStatesFromModel();
  std::uint32_t currentSelectedRunGroupId() const;

  void rebuildSceneTree(LayerKind select_kind = LayerKind::None, std::uint32_t select_id = 0);
  void refreshLayerInspector();
  void refreshActiveCloudBanner();
  void populatePlanTable(const std::vector<PlanRowMetrics>& rows);
  void bindReplayPlanRun(std::uint32_t plan_id);
  void runSweptVolumeAuditForPlan(std::uint32_t plan_id);
  void applySweptAuditLayers(
      std::uint32_t plan_id,
      const std::vector<SweptVolumeAuditResult>& audits,
      const std::string& cloud_name);
  void updateReplayVehicleVisual();
  void stopReplayPlayback();
  void syncRoiSpinboxesFromActiveRoi();
  void syncAllRoiBoxesToViewport();
  void centerRoiBox(double span_xy);
  void updateStartGoalPreview();
  void updateConeTelemetryLabels();
  void setPickButtonsChecked(ViewportPickMode mode);
  void refreshToolbarIcons();
  void applyViewportBackground(const std::array<float, 3>& rgb, bool save_session = true);
  QWidget* makePresetBar(
      QWidget* parent,
      const std::string& op_key,
      std::function<void(const ToolPreset&)> apply_fn,
      std::function<ToolPreset()> capture_fn);

  CloudLayerRecord* activeCloudLayer();
  const CloudLayerRecord* activeCloudLayer() const;
  RoiBoxRecord* activeRoiRecord();

  PointCloudViewport* viewport_ = nullptr;
  QDockWidget* left_dock_ = nullptr;
  QDockWidget* right_dock_ = nullptr;
  ThemeMode theme_mode_ = ThemeMode::LightEngineering;
  QAction* act_theme_light_ = nullptr;
  QAction* act_theme_dark_ = nullptr;
  QAction* act_theme_toggle_ = nullptr;
  std::vector<QAction*> bg_preset_actions_;
  QAction* act_drop_start_ = nullptr;
  QAction* act_drop_goal_ = nullptr;
  std::vector<std::pair<QAction*, std::string>> toolbar_icon_actions_;

  // Data & Multi-layer scene state
  std::shared_ptr<OctreeStore> store_;
  bool octree_visible_ = true;
  std::string octree_name_;

  std::uint32_t next_layer_id_ = 1;
  int palette_cursor_ = 0;
  std::vector<std::uint32_t> cloud_order_;
  std::unordered_map<std::uint32_t, CloudLayerRecord> cloud_layers_;
  std::uint32_t active_cloud_id_ = 0;

  std::vector<std::uint32_t> mesh_order_;
  std::unordered_map<std::uint32_t, MeshLayerRecord> mesh_layers_;

  std::vector<std::uint32_t> plan_order_;
  std::unordered_map<std::uint32_t, PlanRunRecord> plan_runs_;

  std::vector<std::uint32_t> roi_order_;
  std::unordered_map<std::uint32_t, RoiBoxRecord> roi_boxes_;
  std::uint32_t active_roi_id_ = 0;

  std::vector<std::uint32_t> bev_order_;
  std::unordered_map<std::uint32_t, BevLayerRecord> bev_layers_;
  BevInspectorDialog* bev_dialog_ = nullptr;

  std::vector<std::uint32_t> run_group_order_;
  std::unordered_map<std::uint32_t, RunGroupRecord> run_groups_;
  std::uint32_t active_recipe_run_group_id_ = 0;

  LayerKind selected_kind_ = LayerKind::None;
  std::uint32_t selected_id_ = 0;
  ToolId active_tool_ = ToolId::RoiExtract;

  ConeLandingResult start_cone_;
  ConeLandingResult goal_cone_;
  std::shared_ptr<RisingPlaneResult> last_rising_surface_;
  std::shared_ptr<NoGoZoneMap> last_nogo_map_;
  std::uint32_t last_rising_cloud_id_ = 0;
  std::uint32_t active_replay_plan_id_ = 0;

  VehicleLibrary vehicle_library_;
  std::string vehicle_file_path_;
  std::vector<VehicleModel> vehicles_;
  std::atomic<bool> busy_{false};
  std::thread worker_thread_;

  // Status bar
  QLabel* lbl_status_ = nullptr;
  QLabel* lbl_stats_ = nullptr;
  QProgressBar* progress_bar_ = nullptr;

  // Scene Tree + Run Visibility Controls + Layer Inspector
  QComboBox* cmb_run_group_ = nullptr;
  QToolButton* btn_run_show_ = nullptr;
  QToolButton* btn_run_hide_ = nullptr;
  QToolButton* btn_run_solo_ = nullptr;
  QToolButton* btn_run_filter_ = nullptr;
  SceneLayerTreeWidget* tree_scene_ = nullptr;
  QTreeWidgetItem* root_octree_ = nullptr;
  QTreeWidgetItem* root_runs_ = nullptr;
  QTreeWidgetItem* root_clouds_ = nullptr;
  QTreeWidgetItem* root_meshes_ = nullptr;
  QTreeWidgetItem* root_plans_ = nullptr;
  QTreeWidgetItem* root_rois_ = nullptr;
  QTreeWidgetItem* root_bevs_ = nullptr;
  bool updating_tree_ = false;

  QStackedWidget* stack_inspector_ = nullptr;
  QLabel* lbl_insp_none_ = nullptr;
  QLabel* lbl_insp_octree_ = nullptr;

  QLabel* lbl_insp_cloud_info_ = nullptr;
  QComboBox* cmb_cloud_color_mode_ = nullptr;
  QDoubleSpinBox* spn_cloud_size_scale_ = nullptr;
  QPushButton* btn_cloud_tint_ = nullptr;
  QPushButton* btn_cloud_set_active_ = nullptr;

  QLabel* lbl_insp_mesh_info_ = nullptr;
  QCheckBox* chk_mesh_wire_ = nullptr;
  QCheckBox* chk_mesh_solid_ = nullptr;
  QPushButton* btn_mesh_color_ = nullptr;
  QSlider* sld_mesh_opacity_ = nullptr;
  QLabel* lbl_mesh_opacity_val_ = nullptr;

  QLabel* lbl_insp_plan_info_ = nullptr;
  QLabel* lbl_insp_roi_info_ = nullptr;
  QLabel* lbl_insp_bev_info_ = nullptr;
  QLabel* lbl_insp_run_info_ = nullptr;

  // Global Display & Streaming controls
  QCheckBox* chk_show_grid_ = nullptr;
  QComboBox* cmb_viewport_bg_ = nullptr;
  QComboBox* cmb_color_mode_ = nullptr;
  QDoubleSpinBox* spn_point_size_ = nullptr;
  QCheckBox* chk_round_splats_ = nullptr;
  QCheckBox* chk_attenuate_size_ = nullptr;
  QCheckBox* chk_edl_ = nullptr;
  QDoubleSpinBox* spn_edl_strength_ = nullptr;
  QDoubleSpinBox* spn_edl_radius_ = nullptr;
  QSpinBox* spn_interactive_k_ = nullptr;
  QSpinBox* spn_idle_k_ = nullptr;
  QSpinBox* spn_vram_mb_ = nullptr;

  // GIMP-style Right Toolbox + Context-Sensitive Tool Options
  QLabel* lbl_active_cloud_banner_ = nullptr;
  QCheckBox* chk_keep_previous_ = nullptr;
  QButtonGroup* tool_group_ = nullptr;
  QStackedWidget* stack_tool_options_ = nullptr;

  QDoubleSpinBox* spn_roi_min_x_ = nullptr;
  QDoubleSpinBox* spn_roi_min_y_ = nullptr;
  QDoubleSpinBox* spn_roi_min_z_ = nullptr;
  QDoubleSpinBox* spn_roi_max_x_ = nullptr;
  QDoubleSpinBox* spn_roi_max_y_ = nullptr;
  QDoubleSpinBox* spn_roi_max_z_ = nullptr;
  QSpinBox* spn_roi_max_pts_ = nullptr;

  // Construction Cone & Seeded Surfel Ground Grow controls
  QPushButton* btn_grow_drop_start_ = nullptr;
  QPushButton* btn_grow_drop_goal_ = nullptr;
  QPushButton* btn_plan_drop_start_ = nullptr;
  QPushButton* btn_plan_drop_goal_ = nullptr;
  QCheckBox* chk_cone_drop_lowest_ = nullptr;
  QDoubleSpinBox* spn_cone_radius_ = nullptr;
  QLabel* lbl_start_cone_info_ = nullptr;
  QLabel* lbl_goal_cone_info_ = nullptr;
  QDoubleSpinBox* spn_grow_cell_ = nullptr;
  QDoubleSpinBox* spn_grow_step_ = nullptr;
  QDoubleSpinBox* spn_grow_angle_ = nullptr;
  QDoubleSpinBox* spn_grow_slope_ = nullptr;
  QDoubleSpinBox* spn_grow_rough_ = nullptr;
  QSpinBox* spn_grow_bridge_ = nullptr;
  QDoubleSpinBox* spn_grow_margin_ = nullptr;
  QCheckBox* chk_grow_mesh_ = nullptr;
  QCheckBox* chk_grow_wave_color_ = nullptr;

  // Orthographic Multi-Channel BEV Image Lab controls
  QDoubleSpinBox* spn_bev_gsd_ = nullptr;
  QSpinBox* spn_bev_hole_iters_ = nullptr;
  QCheckBox* chk_bev_bilateral_ = nullptr;
  QDoubleSpinBox* spn_bev_depth_edge_ = nullptr;
  QDoubleSpinBox* spn_bev_norm_edge_ = nullptr;
  QDoubleSpinBox* spn_bev_max_slope_ = nullptr;
  QDoubleSpinBox* spn_bev_max_rough_ = nullptr;
  QSpinBox* spn_bev_morph_close_ = nullptr;
  QSpinBox* spn_bev_morph_open_ = nullptr;
  QSpinBox* spn_bev_road_close_ = nullptr;
  QDoubleSpinBox* spn_bev_max_hole_area_ = nullptr;
  QCheckBox* chk_bev_auto_project_ = nullptr;
  QCheckBox* chk_bev_auto_mesh_ = nullptr;

  // Synthetic 3D City & LiDAR Generator controls
  QSpinBox* spn_city_seed_ = nullptr;
  QDoubleSpinBox* spn_city_size_ = nullptr;
  QSpinBox* spn_city_blocks_ = nullptr;
  QDoubleSpinBox* spn_city_slope_ = nullptr;
  QDoubleSpinBox* spn_city_alley_ = nullptr;
  QDoubleSpinBox* spn_city_curb_ = nullptr;
  QDoubleSpinBox* spn_city_bump_ = nullptr;
  QDoubleSpinBox* spn_city_bridge_ = nullptr;
  QDoubleSpinBox* spn_city_bldg_dens_ = nullptr;
  QSpinBox* spn_city_trees_ = nullptr;
  QSpinBox* spn_city_cars_ = nullptr;
  QDoubleSpinBox* spn_city_pts_m2_ = nullptr;
  QDoubleSpinBox* spn_city_noise_cm_ = nullptr;
  QCheckBox* chk_city_roundabout_ = nullptr;
  QCheckBox* chk_city_auto_cones_ = nullptr;

  QDoubleSpinBox* spn_voxel_size_ = nullptr;
  QComboBox* cmb_voxel_mode_ = nullptr;
  QDoubleSpinBox* spn_normal_radius_ = nullptr;
  QCheckBox* chk_normal_lmeds_ = nullptr;
  QDoubleSpinBox* spn_ground_res_ = nullptr;
  QCheckBox* chk_ground_roofs_ = nullptr;
  QDoubleSpinBox* spn_ransac_dist_ = nullptr;
  QSpinBox* spn_ransac_planes_ = nullptr;
  QDoubleSpinBox* spn_cluster_tol_ = nullptr;
  QSpinBox* spn_cluster_min_ = nullptr;
  QCheckBox* chk_cluster_obs_only_ = nullptr;
  QDoubleSpinBox* spn_mesh25d_res_ = nullptr;
  QDoubleSpinBox* spn_mesh25d_jump_ = nullptr;
  QSpinBox* spn_poisson_dim_ = nullptr;
  QDoubleSpinBox* spn_poisson_alpha_ = nullptr;
  QSpinBox* spn_poisson_band_ = nullptr;

  QComboBox* cmb_vehicle_ = nullptr;
  QComboBox* cmb_plan_mode_ = nullptr;
  QComboBox* cmb_path_style_ = nullptr;
  QDoubleSpinBox* spn_start_x_ = nullptr;
  QDoubleSpinBox* spn_start_y_ = nullptr;
  QDoubleSpinBox* spn_start_yaw_ = nullptr;
  QDoubleSpinBox* spn_goal_x_ = nullptr;
  QDoubleSpinBox* spn_goal_y_ = nullptr;
  QDoubleSpinBox* spn_goal_yaw_ = nullptr;
  QDoubleSpinBox* spn_plan_res_ = nullptr;
  QCheckBox* chk_plan_canopy_ = nullptr;
  QCheckBox* chk_plan_roofs_ = nullptr;
  QTableWidget* tbl_plan_results_ = nullptr;
  QComboBox* cmb_replay_traj_ = nullptr;
  QSlider* sld_replay_ = nullptr;
  QPushButton* btn_replay_play_ = nullptr;
  QLabel* lbl_replay_telemetry_ = nullptr;
  QTimer* replay_timer_ = nullptr;

  // Swept 3D Occupied Volume & Point-Cloud Intrusion Audit controls
  QComboBox* cmb_swept_scope_ = nullptr;
  QDoubleSpinBox* spn_swept_voxel_ = nullptr;
  QCheckBox* chk_swept_clearance_ = nullptr;
  QCheckBox* chk_swept_auto_ = nullptr;
  QPushButton* btn_swept_audit_ = nullptr;
  QLabel* lbl_swept_summary_ = nullptr;

  // Scale-Space Rising Rigid Support Plane controls
  QSpinBox* spn_rp_scales_ = nullptr;
  QDoubleSpinBox* spn_rp_tile_ = nullptr;
  QSpinBox* spn_rp_overlap_ = nullptr;
  QDoubleSpinBox* spn_rp_subcell_ = nullptr;
  QDoubleSpinBox* spn_rp_lift_ = nullptr;
  QDoubleSpinBox* spn_rp_max_slope_ = nullptr;
  QDoubleSpinBox* spn_rp_gband_ = nullptr;
  QDoubleSpinBox* spn_rp_canopy_ = nullptr;
  QCheckBox* chk_rp_raw_polish_ = nullptr;
  QCheckBox* chk_rp_recenter_ = nullptr;
  QCheckBox* chk_rp_bridge_ = nullptr;
  QCheckBox* chk_rp_tile_mesh_ = nullptr;
  QCheckBox* chk_rp_ground_mesh_ = nullptr;
  QCheckBox* chk_rp_height_color_ = nullptr;

  // Height-Above-Surface Point Band Filter controls
  QLabel* lbl_rp_surface_status_ = nullptr;
  QDoubleSpinBox* spn_rp_filt_min_cm_ = nullptr;
  QDoubleSpinBox* spn_rp_filt_max_cm_ = nullptr;
  QCheckBox* chk_rp_filt_live_ = nullptr;
  QCheckBox* chk_rp_filt_invert_ = nullptr;
  QCheckBox* chk_rp_filt_normal_ = nullptr;
  QPushButton* btn_rp_filt_extract_ = nullptr;

  // Adaptive No-Go Zone & Verified Obstacle Generator controls
  QDoubleSpinBox* spn_nogo_cell_ = nullptr;
  QDoubleSpinBox* spn_nogo_vspan_cm_ = nullptr;
  QSpinBox* spn_nogo_min_pts_ = nullptr;
  QSpinBox* spn_nogo_min_cluster_ = nullptr;
  QDoubleSpinBox* spn_nogo_max_slope_ = nullptr;
  QDoubleSpinBox* spn_nogo_inflate_ = nullptr;
  QCheckBox* chk_nogo_adaptive_ = nullptr;
  QCheckBox* chk_nogo_occluded_ = nullptr;
  QCheckBox* chk_nogo_show_trav_ = nullptr;
  QCheckBox* chk_nogo_add_cloud_ = nullptr;
  QPushButton* btn_nogo_build_ = nullptr;

  QPlainTextEdit* txt_log_ = nullptr;
  std::vector<QPushButton*> action_buttons_;
  QMenu* menu_recent_files_ = nullptr;
  QMenu* menu_run_recipes_ = nullptr;
  PresetStore preset_store_;
  std::string preset_file_path_;
  SessionState session_state_;
  std::string session_file_path_;
  RecipeStore recipe_store_;
  std::string recipe_file_path_;
  std::array<float, 3> viewport_bg_ = {0.85f, 0.87f, 0.90f};
  struct RecipeArtifactBus {
    std::map<std::pair<int, std::string>, std::uint32_t> clouds;
    std::map<std::pair<int, std::string>, std::shared_ptr<RisingPlaneResult>> surfaces;
    std::map<std::pair<int, std::string>, std::shared_ptr<NoGoZoneMap>> nogos;
    std::map<std::pair<int, std::string>, std::uint32_t> meshes;
    std::map<std::pair<int, std::string>, std::uint32_t> plans;
    void clear() {
      clouds.clear();
      surfaces.clear();
      nogos.clear();
      meshes.clear();
      plans.clear();
    }
  };

  struct StepInputOverride {
    bool active = false;
    int node_id = 0;
    std::uint32_t cloud_id = 0;
    std::shared_ptr<RisingPlaneResult> surface;
    std::shared_ptr<NoGoZoneMap> nogo;
  };

  bool session_loaded_ = false;
  QTimer geometry_save_timer_;
  bool recipe_running_ = false;
  bool recipe_step_launched_ = false;
  int active_recipe_node_id_ = 0;
  std::string active_recipe_name_;
  std::vector<PipelineStep> pending_recipe_steps_;
  std::size_t pending_recipe_cursor_ = 0;
  RecipeArtifactBus recipe_bus_;
  StepInputOverride recipe_step_override_;
};

}  // namespace tkp::studio
