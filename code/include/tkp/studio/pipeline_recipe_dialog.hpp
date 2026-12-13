#pragma once

#include "tkp/studio/preset_store.hpp"
#include "tkp/studio/studio_session.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPointF>
#include <QPolygonF>
#include <QPushButton>
#include <QRectF>
#include <QSpinBox>
#include <QStackedWidget>
#include <QToolButton>
#include <QWidget>

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace tkp::studio {

// Draggable MATLAB Simulink-style block palette list.
class DraggableBlockList : public QListWidget {
  Q_OBJECT

 public:
  static constexpr const char* kMimeType = "application/x-terrakind-pipeline-op";
  explicit DraggableBlockList(QWidget* parent = nullptr);

 protected:
  void startDrag(Qt::DropActions supportedActions) override;
};

// Interactive 2D MATLAB Simulink-style typed multi-port block diagram canvas.
// Supports dragging blocks from the library, moving blocks in 2D, dragging wires
// between typed output/input ports with real-time type & cycle constraint checks,
// selecting/deleting wires and blocks, and panning.
class PipelineCanvasWidget : public QWidget {
  Q_OBJECT

 public:
  enum class PortSide : int {
    Left = 0,
    Right = 1,
    Top = 2,
    Bottom = 3
  };

  struct PortPlacement {
    QPointF pos;
    QPointF normal = QPointF(1.0, 0.0);
    bool overflowed = false;
  };

  explicit PipelineCanvasWidget(QWidget* parent = nullptr);

  void setRecipe(PipelineRecipe* recipe, const PipelineValidationResult& validation);
  void setSelectedNodeId(int node_id);
  int selectedNodeId() const { return selected_node_id_; }
  void resetView();
  void zoomHome();
  void zoomIn();
  void zoomOut();
  void fitToView(bool tight = false);
  void setPanMode(bool enabled);
  bool panMode() const { return pan_mode_; }
  double zoomFactor() const { return zoom_; }
  QPointF panOffset() const { return pan_offset_; }
  void recomputePortLayouts(bool reset_hysteresis = false);

  // Read-only layout accessors (also used by unit tests)
  PortSide nodeInputSide(int node_id) const;
  PortSide nodeOutputSide(int node_id) const;
  PortPlacement portPlacementWorld(int node_id, const std::string& port_name, bool is_output) const;
  std::vector<QPolygonF> portLabelPolygonsWorld(int node_id) const;
  double totalWireTension() const;

 signals:
  void blockDropped(const QString& op_key, const QPointF& canvas_pos);
  void nodeSelected(int node_id);
  void nodeMoved(int node_id, const QPointF& new_pos);
  void portConnected(int src_node_id, const QString& src_port, int dst_node_id, const QString& dst_port);
  void portDisconnected(int dst_node_id, const QString& dst_port);
  void deleteSelectedRequested(int node_id, int wire_dst_node, const QString& wire_dst_port);
  void toggleEnableRequested(int node_id);
  void autoWireNodeRequested(int node_id);
  void autoLayoutRequested();
  void hoverStatusChanged(const QString& text, bool is_error);
  void zoomChanged(double zoom);

 protected:
  void paintEvent(QPaintEvent* event) override;
  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseReleaseEvent(QMouseEvent* event) override;
  void mouseDoubleClickEvent(QMouseEvent* event) override;
  void wheelEvent(QWheelEvent* event) override;
  void contextMenuEvent(QContextMenuEvent* event) override;
  void keyPressEvent(QKeyEvent* event) override;
  void dragEnterEvent(QDragEnterEvent* event) override;
  void dragMoveEvent(QDragMoveEvent* event) override;
  void dragLeaveEvent(QDragLeaveEvent* event) override;
  void dropEvent(QDropEvent* event) override;

 private:
  struct PortHit {
    bool valid = false;
    int node_id = -1;
    std::string port_name;
    bool is_output = false;
    PortDataType type = PortDataType::PointCloud;
    QPointF world_pos;
  };

  struct WireHit {
    bool valid = false;
    int src_node_id = -1;
    std::string src_port;
    int dst_node_id = -1;
    std::string dst_port;
  };

  struct NodeSideAssignment {
    PortSide in_side = PortSide::Left;
    PortSide out_side = PortSide::Right;
    bool in_before_out = true;
  };

  struct PortKey {
    int node_id = 0;
    bool is_output = false;
    std::string port_name;
    bool operator==(const PortKey& o) const {
      return node_id == o.node_id && is_output == o.is_output && port_name == o.port_name;
    }
  };

  struct PortKeyHash {
    std::size_t operator()(const PortKey& k) const {
      std::size_t h = std::hash<int>{}(k.node_id);
      h ^= (std::hash<bool>{}(k.is_output) + 0x9e3779b9u + (h << 6) + (h >> 2));
      h ^= (std::hash<std::string>{}(k.port_name) + 0x9e3779b9u + (h << 6) + (h >> 2));
      return h;
    }
  };

  struct ComputedPortLabel {
    QPointF socket_pos;
    QPointF anchor;
    double width = 0.0;
    double height = 13.5;
    double angle_deg = 0.0;   // 0 = horizontal, -45 = top angled, +45 = bottom angled
    bool inside_card = false;
    bool align_right = false;
    bool needs_leader = false;
    QString text;
    QColor port_col;
    QColor text_col;
    QRectF inside_rect;
    QPolygonF world_poly;
  };

  QPointF screenToWorld(const QPointF& s) const { return (s - pan_offset_) / zoom_; }
  QPointF worldToScreen(const QPointF& w) const { return w * zoom_ + pan_offset_; }
  void zoomAtScreenPoint(double new_zoom, const QPointF& anchor_screen);
  std::vector<ComputedPortLabel> computePortLabelsForNode(
      int node_id, const QFont& port_font, bool dark) const;

  QRectF nodeRectWorld(int node_id) const;
  const OperationSpec* nodeSpec(int node_id) const;
  void buildPlacementsForNode(
      int node_id,
      const NodeSideAssignment& assign,
      std::unordered_map<PortKey, PortPlacement, PortKeyHash>& out_map) const;
  QPointF portPosWorld(int node_id, const std::string& port_name, bool is_output) const;
  QPointF portNormalWorld(int node_id, const std::string& port_name, bool is_output) const;
  PortHit hitTestPort(const QPointF& world_pt, double radius = 13.0) const;
  int hitTestNode(const QPointF& world_pt) const;
  WireHit hitTestWire(const QPointF& world_pt, double thresh = 8.0) const;

  PipelineRecipe* recipe_ = nullptr;
  PipelineValidationResult validation_;
  double zoom_ = 1.0;
  QPointF pan_offset_ = QPointF(16.0, 16.0);
  QPointF scene_node_pos_ = QPointF(24.0, 36.0);
  bool pan_mode_ = false;
  std::unordered_map<int, NodeSideAssignment> node_sides_;
  std::unordered_map<PortKey, PortPlacement, PortKeyHash> port_placements_;

  int selected_node_id_ = -1;
  WireHit selected_wire_;

  // Interactive drag states
  bool dragging_node_ = false;
  int drag_node_id_ = -1;
  QPointF drag_node_offset_;

  bool panning_ = false;
  QPointF pan_start_mouse_;
  QPointF pan_start_offset_;

  bool wiring_ = false;
  PortHit wire_anchor_;
  QPointF wire_cursor_world_;
  PortHit wire_hover_target_;
  bool wire_hover_ok_ = false;
  QString wire_hover_msg_;

  bool drop_preview_active_ = false;
  QString drop_preview_op_;
  QPointF drop_preview_world_;
};

class PipelineRecipeDialog : public QDialog {
  Q_OBJECT

 public:
  explicit PipelineRecipeDialog(
      RecipeStore* store,
      std::string recipe_file_path,
      const PresetStore* preset_store,
      const std::vector<std::string>& vehicle_names,
      QWidget* parent = nullptr);

  int selectedRecipeIndex() const;
  PipelineCanvasWidget* canvasWidget() const { return canvas_; }

  void applyInitialGeometry(int w, int h, bool maximized);
  QSize lastNormalSize() const { return last_normal_size_; }
  bool wasMaximized() const { return was_maximized_; }

 signals:
  void recipesChanged();
  void runRecipeRequested(const PipelineRecipe& recipe);

 protected:
  void resizeEvent(QResizeEvent* event) override;
  void changeEvent(QEvent* event) override;

 private slots:
  void onRecipeSelectionChanged(int idx);
  void onNewRecipe();
  void onDuplicateRecipe();
  void onRenameRecipe();
  void onDeleteRecipe();
  void onResetRecipes();
  void onRecipeDescEdited();

  void onBlockDropped(const QString& op_key, const QPointF& world_pos);
  void onBlockLibraryDoubleClicked(QListWidgetItem* item);
  void onCanvasNodeSelected(int node_id);
  void onCanvasNodeMoved(int node_id, const QPointF& new_pos);
  void onCanvasPortConnected(int src_id, const QString& src_port, int dst_id, const QString& dst_port);
  void onCanvasPortDisconnected(int dst_id, const QString& dst_port);
  void onDeleteSelected(int node_id, int wire_dst_node, const QString& wire_dst_port);
  void onToggleNodeEnabled(int node_id);
  void onAutoLayout();
  void onAutoWireAll();
  void onAutoWireSingleNode(int node_id);

  void onApplyPresetToStep(int combo_idx);
  void onStepParamsEdited();
  void onStepEnabledToggled(bool checked);
  void onRunSelectedRecipe();

 private:
  void buildUi();
  void rebuildRecipeCombo(int select_row = -1);
  void refreshAllViews();
  void rebuildPortConnectionsUi();
  void loadSelectedBlockIntoInspector();
  void saveAndNotify();
  PipelineRecipe* currentRecipe();
  PipelineStep* findSelectedStep();

  RecipeStore* store_ = nullptr;
  std::string recipe_file_path_;
  const PresetStore* preset_store_ = nullptr;
  std::vector<std::string> vehicle_names_;
  bool syncing_ = false;
  int selected_node_id_ = -1;
  PipelineValidationResult last_validation_;

  // Top recipe bar
  QComboBox* cmb_recipes_ = nullptr;
  QLineEdit* edt_recipe_desc_ = nullptr;

  // Left: draggable Simulink block library
  DraggableBlockList* lst_library_ = nullptr;

  // Center: Simulink interactive canvas + hover status
  PipelineCanvasWidget* canvas_ = nullptr;
  QLabel* lbl_canvas_hint_ = nullptr;

  // Right: selected block header, typed port wiring, outputs & parameters
  QLabel* lbl_step_hdr_ = nullptr;
  QCheckBox* chk_step_enabled_ = nullptr;
  QPushButton* btn_del_block_ = nullptr;
  QWidget* port_box_ = nullptr;
  QFormLayout* port_form_ = nullptr;
  QLabel* lbl_outputs_info_ = nullptr;
  QComboBox* cmb_step_preset_ = nullptr;
  QStackedWidget* stack_params_ = nullptr;

  // Page 1: ROI
  QComboBox* cmb_roi_mode_ = nullptr;
  QDoubleSpinBox* spn_roi_span_ = nullptr;
  QSpinBox* spn_roi_max_pts_ = nullptr;

  // Page 2: Voxel
  QDoubleSpinBox* spn_vox_size_ = nullptr;
  QComboBox* cmb_vox_mode_ = nullptr;

  // Page 3: Rising Planes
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

  // Page 4: Height Band
  QDoubleSpinBox* spn_hb_min_cm_ = nullptr;
  QDoubleSpinBox* spn_hb_max_cm_ = nullptr;
  QCheckBox* chk_hb_invert_ = nullptr;
  QCheckBox* chk_hb_normal_ = nullptr;

  // Page 5: No-Go Zones
  QDoubleSpinBox* spn_ng_cell_ = nullptr;
  QDoubleSpinBox* spn_ng_min_cm_ = nullptr;
  QDoubleSpinBox* spn_ng_max_cm_ = nullptr;
  QDoubleSpinBox* spn_ng_vspan_cm_ = nullptr;
  QSpinBox* spn_ng_min_pts_ = nullptr;
  QSpinBox* spn_ng_min_cluster_ = nullptr;
  QDoubleSpinBox* spn_ng_max_slope_ = nullptr;
  QDoubleSpinBox* spn_ng_inflate_ = nullptr;
  QCheckBox* chk_ng_adaptive_ = nullptr;
  QCheckBox* chk_ng_occluded_ = nullptr;
  QCheckBox* chk_ng_show_trav_ = nullptr;
  QCheckBox* chk_ng_add_cloud_ = nullptr;

  // Page 6: TerraKin Plan
  QComboBox* cmb_pl_mode_ = nullptr;
  QComboBox* cmb_pl_vehicle_ = nullptr;
  QComboBox* cmb_pl_path_style_ = nullptr;
  QDoubleSpinBox* spn_pl_res_ = nullptr;
  QCheckBox* chk_pl_canopy_ = nullptr;
  QCheckBox* chk_pl_roofs_ = nullptr;

  // Footer
  QLabel* lbl_validation_ = nullptr;
  QPushButton* btn_run_ = nullptr;

  QSize last_normal_size_ = QSize(1080, 680);
  bool was_maximized_ = false;
};

}  // namespace tkp::studio
