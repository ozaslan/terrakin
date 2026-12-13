#pragma once

#include "tkp/octree/octree_store.hpp"
#include "tkp/planning/kinodynamic_planner.hpp"
#include "tkp/proc/point_cloud_ops.hpp"

#include <Eigen/Core>
#include <QImage>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLWidget>
#include <QPoint>
#include <QTimer>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tkp::studio {

enum class PathRenderStyle : int {
  TeslaRibbonChevrons = 0,  // Luminous terrain-draped strip + side rails + forward '>' chevrons
  WheelTracksArrows = 1,    // Vehicle-width dual tire lanes + center '>' arrows
  NeonGlowCore = 2,         // High-contrast glowing spine + soft halo + forward chevrons
  DashedLineFootprint = 3   // Tactical dashed centerline + bold '>' arrows + vehicle edge rails
};

struct RenderTrajectory {
  std::string label;
  Eigen::Vector3f color = Eigen::Vector3f(0.26f, 0.76f, 1.00f);
  float width_m = 1.45f;
  float ground_offset_m = 0.09f;
  std::vector<Eigen::Vector3f> points;
  std::vector<Eigen::Vector3f> normals;
};

struct PathLayerVisual {
  std::uint32_t id = 0;
  bool visible = true;
  std::vector<RenderTrajectory> trajectories;
  bool has_start = false;
  Eigen::Vector3f start_pos = Eigen::Vector3f::Zero();
  float start_yaw = 0.0f;
  bool has_goal = false;
  Eigen::Vector3f goal_pos = Eigen::Vector3f::Zero();
  float goal_yaw = 0.0f;
};

struct RoiBoxVisual {
  std::uint32_t id = 0;
  bool visible = true;
  bool active = false;
  Eigen::Vector3f bmin = Eigen::Vector3f(-10.0f, -10.0f, 0.0f);
  Eigen::Vector3f bmax = Eigen::Vector3f(10.0f, 10.0f, 5.0f);
  Eigen::Vector3f color = Eigen::Vector3f(0.15f, 0.88f, 0.95f);
};

struct VehiclePoseVisual {
  bool active = false;
  std::string base_type;  // motorcycle, agv, passenger_car, jeep, truck, custom
  Eigen::Vector3f position = Eigen::Vector3f::Zero();
  Eigen::Vector3f normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  float yaw_rad = 0.0f;
  float length = 4.5f;
  float width = 1.9f;
  float height = 1.5f;
  float wheelbase = 2.7f;
  float track_width = 1.6f;
  float ground_clearance = 0.16f;
  float steer_angle_rad = 0.0f;
  bool feasible = true;
  Eigen::Vector3f color = Eigen::Vector3f(0.18f, 0.96f, 0.42f);
};

struct ViewportStats {
  std::uint64_t rendered_points = 0;
  std::uint64_t rendered_triangles = 0;
  std::size_t visible_nodes = 0;
  std::size_t cached_nodes = 0;
  double vram_mb = 0.0;
  double fps = 0.0;
  bool refining = false;
};

enum class ViewportPickMode {
  None = 0,
  PickStartCone = 1,
  PickGoalCone = 2
};

// Native QOpenGLWidget integrated directly into QMainWindow's single Wayland/X11 surface
// so HiDPI fractional scaling, maximization, and mouse picking stay 1:1 with zero subsurface drift.
class PointCloudViewport : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
  Q_OBJECT

 public:
  explicit PointCloudViewport(QWidget* parent = nullptr);
  ~PointCloudViewport() override;

  void setPickMode(ViewportPickMode mode);
  ViewportPickMode pickMode() const { return pick_mode_; }

  // Optional continuous ground-surface height callback (e.g., fitted RisingPlaneResult)
  // used for sub-millimeter ray-surface picking even when ground clouds are hidden or under canopy.
  void setGroundSurfaceQuery(
      std::function<bool(double, double, double&)> query,
      const Eigen::Vector3f& bmin,
      const Eigen::Vector3f& bmax);
  void clearGroundSurfaceQuery();

  // Exact 3D picking at logical viewport coordinates (sx, sy); exposed for unit testing.
  bool pickPointAt(float sx, float sy, Eigen::Vector3f& out_pt, bool prefer_ground = true);
  Eigen::Matrix4f viewMatrix() const { return computeViewMatrix(); }
  Eigen::Matrix4f projMatrix() const { return computeProjMatrix(); }

  void setOctreeStore(std::shared_ptr<OctreeStore> store);
  void setShowOctree(bool show);

  void upsertCloudLayer(
      std::uint32_t id,
      const std::vector<OctreeVertex>& vertices,
      bool visible,
      int color_mode_override,
      const Eigen::Vector3f& tint,
      float point_size_scale);
  void updateCloudLayerStyle(
      std::uint32_t id,
      bool visible,
      int color_mode_override,
      const Eigen::Vector3f& tint,
      float point_size_scale,
      float opacity = -1.0f);
  void setCloudLayerOpacity(std::uint32_t id, float opacity);
  void setCloudLayerScalarFilter(
      std::uint32_t id,
      int mode,
      float min_val,
      float max_val);
  void removeCloudLayer(std::uint32_t id);
  void clearCloudLayers();

  void upsertMeshLayer(
      std::uint32_t id,
      const TriangleMesh& mesh,
      bool visible,
      bool wireframe,
      bool use_solid_color,
      const Eigen::Vector3f& solid_color,
      float opacity);
  void updateMeshLayerStyle(
      std::uint32_t id,
      bool visible,
      bool wireframe,
      bool use_solid_color,
      const Eigen::Vector3f& solid_color,
      float opacity);
  void removeMeshLayer(std::uint32_t id);
  void clearMeshLayers();

  void upsertPathLayer(const PathLayerVisual& layer);
  void setPathLayerVisible(std::uint32_t id, bool visible);
  void removePathLayer(std::uint32_t id);
  void clearPathLayers();
  void setPathRenderStyle(PathRenderStyle style);
  PathRenderStyle pathRenderStyle() const { return path_render_style_; }

  void setPreviewStartGoal(
      bool has_start, const Eigen::Vector3f& start_pos, float start_yaw,
      const Eigen::Vector3f& start_normal,
      bool has_goal, const Eigen::Vector3f& goal_pos, float goal_yaw,
      const Eigen::Vector3f& goal_normal);

  void setVehiclePoseVisual(const VehiclePoseVisual& vis);

  void upsertRoiBox(const RoiBoxVisual& box);
  void removeRoiBox(std::uint32_t id);
  void clearRoiBoxes();

  void setShowGridAxes(bool show);
  void setColorMode(int mode);
  void setPointSize(float px);
  void setRoundSplats(bool round);
  void setAttenuatePointSize(bool attenuate);
  void setEdlEnabled(bool enabled);
  void setEdlStrength(float strength);
  void setEdlRadius(float radius);
  void setPointBudgets(std::uint64_t interactive_pts, std::uint64_t idle_pts);
  void setVramBudgetMb(std::size_t mb);
  void setBackgroundColor(float r, float g, float b);

  void resetCameraToBounds();
  void focusCameraOnBox(const Eigen::Vector3f& bmin, const Eigen::Vector3f& bmax);
  // RViz-style 'F' key: sets the 3D point directly under the mouse cursor as orbit/zoom pivot.
  bool focusPivotUnderCursor();
  void setCameraTopDown();
  void setCameraIsometric();
  void setCameraSide();
  void setCameraOrbit(
      const Eigen::Vector3f& target,
      float distance,
      float yaw_rad,
      float pitch_rad);
  // Forces a clean OpenGL redraw and reads back the FBO into a QImage (works in headless offscreen mode).
  QImage renderOffscreenSnapshot();

 signals:
  void statsUpdated(const ViewportStats& stats);
  void pointPicked(bool is_goal, float x, float y, float z);
  void pivotChanged(float x, float y, float z);
  void glInfoReady(const QString& info);

 protected:
  void initializeGL() override;
  void resizeGL(int w, int h) override;
  void paintGL() override;

  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseReleaseEvent(QMouseEvent* event) override;
  void wheelEvent(QWheelEvent* event) override;
  void keyPressEvent(QKeyEvent* event) override;
  void leaveEvent(QEvent* event) override;

 private:
  struct GpuNode {
    GLuint vao = 0;
    GLuint vbo = 0;
    std::uint32_t point_count = 0;
    std::size_t byte_size = 0;
    std::uint64_t last_used_frame = 0;
  };

  struct CloudLayerGpu {
    std::vector<OctreeVertex> vertices;
    bool visible = true;
    int color_mode_override = -1;
    Eigen::Vector3f tint = Eigen::Vector3f(0.30f, 0.78f, 0.96f);
    float point_size_scale = 1.0f;
    float opacity = 1.0f;
    float z_min = 0.0f;
    float z_max = 1.0f;
    float scalar_min = 0.0f;
    float scalar_max = 1.0f;
    int scalar_filter_mode = 0;  // 0=off, 1=keep [min,max], 2=keep outside [min,max]
    float scalar_filter_min = -1e9f;
    float scalar_filter_max = 1e9f;
    bool dirty = true;
    GLuint vao = 0;
    GLuint vbo = 0;
    std::uint32_t point_count = 0;
    std::size_t byte_size = 0;
  };

  struct MeshLayerGpu {
    TriangleMesh mesh;
    Eigen::Vector3f bmin = Eigen::Vector3f::Zero();
    Eigen::Vector3f bmax = Eigen::Vector3f::Zero();
    bool has_bounds = false;
    bool visible = true;
    bool wireframe = false;
    bool use_solid_color = false;
    Eigen::Vector3f solid_color = Eigen::Vector3f(0.35f, 0.72f, 0.95f);
    float opacity = 1.0f;
    bool dirty = true;
    GLuint vao = 0;
    GLuint vbo_pos = 0;
    GLuint vbo_norm = 0;
    GLuint vbo_col = 0;
    GLuint ebo = 0;
    std::uint32_t index_count = 0;
    std::size_t byte_size = 0;
  };

  struct LoadedNodePayload {
    std::uint64_t generation = 0;
    std::uint32_t node_id = 0;
    std::vector<OctreeVertex> vertices;
  };

  struct LineVertex {
    float x, y, z;
    float r, g, b;
  };

  struct RibbonVertex {
    float x, y, z;
    float u, v;
    float r, g, b;
    float width;
  };

  GLuint compileShader(GLenum type, const char* src);
  GLuint linkProgram(const char* vert_src, const char* frag_src);
  void recreateEdlFbo(int w, int h);
  void destroyEdlFbo();
  void clearGpuNodeCache();
  void destroyCloudLayerGpu(CloudLayerGpu& layer);
  void destroyMeshLayerGpu(MeshLayerGpu& layer);
  void evictLruNodesIfNeeded();
  void uploadPendingNodes();
  void uploadDirtyCloudLayers();
  void uploadDirtyMeshLayers();
  void rebuildOverlayLines();
  void rebuildPathRibbons();
  void rebuildVehicleMesh();
  void recomputeSceneBoundsIfNeeded();

  void startIoWorker();
  void stopIoWorker();
  void ioWorkerLoop();
  void requestNodeAsync(std::uint32_t node_id);

  Eigen::Matrix4f computeViewMatrix() const;
  Eigen::Matrix4f computeProjMatrix() const;
  Eigen::Vector3f cameraPosition() const;
  bool computePickRay(float sx, float sy, Eigen::Vector3f& out_ro, Eigen::Vector3f& out_rd) const;
  bool raycastVisibleMeshes(
      const Eigen::Vector3f& ro, const Eigen::Vector3f& rd,
      Eigen::Vector3f& out_pt, float& out_t) const;
  bool raycastGroundSurface(
      const Eigen::Vector3f& ro, const Eigen::Vector3f& rd,
      Eigen::Vector3f& out_pt, float& out_t) const;
  bool readPointCloudDepthAt(
      float sx, float sy, int logical_half_radius,
      Eigen::Vector3f& out_pt, float& out_t, float& out_px_dist);
  bool pickPointFromScreen(float sx, float sy, Eigen::Vector3f& out_pt, bool prefer_ground = true);

  bool gl_ready_ = false;
  float max_line_width_ = 1.0f;
  GLuint prog_point_ = 0;
  GLuint prog_edl_ = 0;
  GLuint prog_mesh_ = 0;
  GLuint prog_line_ = 0;
  GLuint prog_ribbon_ = 0;
  GLuint empty_vao_ = 0;

  struct UniformLocs {
    GLint pt_view = -1;
    GLint pt_proj = -1;
    GLint pt_psz = -1;
    GLint pt_cmode = -1;
    GLint pt_tint = -1;
    GLint pt_zmin = -1;
    GLint pt_zmax = -1;
    GLint pt_smin = -1;
    GLint pt_smax = -1;
    GLint pt_sfmode = -1;
    GLint pt_sfmin = -1;
    GLint pt_sfmax = -1;
    GLint pt_vh = -1;
    GLint pt_att = -1;
    GLint pt_rnd = -1;
    GLint pt_alpha = -1;

    GLint edl_color_tex = -1;
    GLint edl_depth_tex = -1;
    GLint edl_texel_size = -1;
    GLint edl_strength = -1;
    GLint edl_radius = -1;
    GLint edl_enabled = -1;

    GLint mesh_view = -1;
    GLint mesh_proj = -1;
    GLint mesh_use_solid = -1;
    GLint mesh_solid = -1;
    GLint mesh_alpha = -1;

    GLint line_mvp = -1;

    GLint ribbon_mvp = -1;
    GLint ribbon_style = -1;
  } uloc_{};

  GLuint edl_fbo_ = 0;
  GLuint edl_color_tex_ = 0;
  GLuint edl_depth_tex_ = 0;
  GLuint edl_rbo_depth_ = 0;
  int fbo_w_ = 0;
  int fbo_h_ = 0;

  std::shared_ptr<OctreeStore> store_;
  std::uint64_t store_generation_ = 1;
  std::unordered_map<std::uint32_t, GpuNode> gpu_cache_;
  std::size_t gpu_cache_bytes_ = 0;
  std::size_t vram_budget_bytes_ = 256ull * 1024ull * 1024ull;
  std::uint64_t frame_counter_ = 0;

  std::thread io_thread_;
  std::mutex io_mutex_;
  std::condition_variable io_cv_;
  bool io_stop_ = false;
  std::deque<std::pair<std::uint64_t, std::uint32_t>> io_requests_;
  std::unordered_set<std::uint32_t> io_in_flight_;
  std::deque<LoadedNodePayload> io_ready_;

  std::vector<std::uint32_t> cloud_order_;
  std::unordered_map<std::uint32_t, CloudLayerGpu> cloud_layers_;
  std::vector<std::uint32_t> mesh_order_;
  std::unordered_map<std::uint32_t, MeshLayerGpu> mesh_layers_;
  std::vector<std::uint32_t> path_order_;
  std::unordered_map<std::uint32_t, PathLayerVisual> path_layers_;
  std::vector<std::uint32_t> roi_order_;
  std::unordered_map<std::uint32_t, RoiBoxVisual> roi_boxes_;

  bool preview_has_start_ = false;
  Eigen::Vector3f preview_start_pos_ = Eigen::Vector3f::Zero();
  float preview_start_yaw_ = 0.0f;
  Eigen::Vector3f preview_start_normal_ = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  bool preview_has_goal_ = false;
  Eigen::Vector3f preview_goal_pos_ = Eigen::Vector3f::Zero();
  float preview_goal_yaw_ = 0.0f;
  Eigen::Vector3f preview_goal_normal_ = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  VehiclePoseVisual vehicle_pose_vis_;
  ViewportPickMode pick_mode_ = ViewportPickMode::None;
  bool hover_pick_valid_ = false;
  Eigen::Vector3f hover_pick_pos_ = Eigen::Vector3f::Zero();

  std::function<bool(double, double, double&)> ground_surface_query_;
  Eigen::Vector3f ground_surface_bmin_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f ground_surface_bmax_ = Eigen::Vector3f::Zero();
  bool has_ground_surface_query_ = false;

  bool lines_dirty_ = true;
  GLuint line_vao_ = 0;
  GLuint line_vbo_ = 0;
  std::uint32_t line_vertex_count_ = 0;

  bool path_ribbons_dirty_ = true;
  PathRenderStyle path_render_style_ = PathRenderStyle::TeslaRibbonChevrons;
  GLuint ribbon_vao_ = 0;
  GLuint ribbon_vbo_ = 0;
  std::uint32_t ribbon_vertex_count_ = 0;

  bool veh_mesh_dirty_ = true;
  GLuint veh_vao_ = 0;
  GLuint veh_vbo_pos_ = 0;
  GLuint veh_vbo_norm_ = 0;
  GLuint veh_vbo_col_ = 0;
  GLuint veh_ebo_ = 0;
  std::uint32_t veh_index_count_ = 0;

  Eigen::Vector3f scene_min_ = Eigen::Vector3f(-10.0f, -10.0f, 0.0f);
  Eigen::Vector3f scene_max_ = Eigen::Vector3f(10.0f, 10.0f, 5.0f);
  float octree_scalar_min_ = 0.0f;
  float octree_scalar_max_ = 1.0f;

  bool show_octree_ = true;
  bool show_grid_axes_ = true;
  int color_mode_ = 1;
  float point_size_ = 2.5f;
  bool round_splats_ = true;
  bool attenuate_size_ = false;
  bool edl_enabled_ = true;
  float edl_strength_ = 1.2f;
  float edl_radius_ = 1.5f;
  std::uint64_t interactive_budget_ = 400000;
  std::uint64_t idle_budget_ = 2000000;
  Eigen::Vector3f bg_color_ = Eigen::Vector3f(0.85f, 0.87f, 0.90f);

  Eigen::Vector3f cam_target_ = Eigen::Vector3f::Zero();
  float cam_distance_ = 60.0f;
  float cam_yaw_rad_ = -0.785398f;
  float cam_pitch_rad_ = 0.62f;
  float cam_fov_deg_ = 45.0f;

  QPoint last_mouse_pos_;
  QPoint hover_mouse_pos_ = QPoint(-1, -1);
  bool has_hover_mouse_ = false;
  bool show_pivot_marker_ = false;
  QTimer pivot_marker_timer_;
  Qt::MouseButton active_button_ = Qt::NoButton;
  bool is_interacting_ = false;
  QTimer idle_timer_;
  QTimer stream_pump_timer_;
  std::int64_t last_fps_ms_ = 0;
  std::int64_t last_stats_emit_ms_ = 0;
  int fps_frame_accum_ = 0;
  double measured_fps_ = 0.0;
};

}  // namespace tkp::studio
