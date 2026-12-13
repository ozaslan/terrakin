#include "tkp/studio/point_cloud_viewport.hpp"

#include "tkp/studio/gl_shaders.hpp"

#include <Eigen/Geometry>
#include <QCursor>
#include <QDateTime>
#include <QGuiApplication>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QOpenGLContext>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <queue>

namespace tkp::studio {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

struct FrustumPlanes {
  std::array<Eigen::Vector4f, 6> p;

  static FrustumPlanes fromViewProj(const Eigen::Matrix4f& vp) {
    FrustumPlanes f;
    f.p[0] = vp.row(3) + vp.row(0);
    f.p[1] = vp.row(3) - vp.row(0);
    f.p[2] = vp.row(3) + vp.row(1);
    f.p[3] = vp.row(3) - vp.row(1);
    f.p[4] = vp.row(3) + vp.row(2);
    f.p[5] = vp.row(3) - vp.row(2);
    for (auto& pl : f.p) {
      const float n = pl.head<3>().norm();
      if (n > 1e-7f) {
        pl /= n;
      }
    }
    return f;
  }

  bool intersectsAabb(const float bmin[3], const float bmax[3]) const {
    for (const auto& pl : p) {
      const float px = (pl.x() >= 0.0f) ? bmax[0] : bmin[0];
      const float py = (pl.y() >= 0.0f) ? bmax[1] : bmin[1];
      const float pz = (pl.z() >= 0.0f) ? bmax[2] : bmin[2];
      if (pl.x() * px + pl.y() * py + pl.z() * pz + pl.w() < 0.0f) {
        return false;
      }
    }
    return true;
  }
};

float distancePointToAabb(const Eigen::Vector3f& pt, const float bmin[3], const float bmax[3]) {
  const float dx = std::max({bmin[0] - pt.x(), 0.0f, pt.x() - bmax[0]});
  const float dy = std::max({bmin[1] - pt.y(), 0.0f, pt.y() - bmax[1]});
  const float dz = std::max({bmin[2] - pt.z(), 0.0f, pt.z() - bmax[2]});
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void setupOctreeVertexAttribs(QOpenGLFunctions_3_3_Core& gl) {
  const GLsizei stride = static_cast<GLsizei>(sizeof(OctreeVertex));
  gl.glEnableVertexAttribArray(0);
  gl.glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(0));
  gl.glEnableVertexAttribArray(1);
  gl.glVertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, GL_TRUE, stride, reinterpret_cast<void*>(12));
  gl.glEnableVertexAttribArray(2);
  gl.glVertexAttribIPointer(2, 1, GL_UNSIGNED_BYTE, stride, reinterpret_cast<void*>(15));
  gl.glEnableVertexAttribArray(3);
  gl.glVertexAttribPointer(3, 3, GL_BYTE, GL_TRUE, stride, reinterpret_cast<void*>(16));
  gl.glEnableVertexAttribArray(4);
  gl.glVertexAttribPointer(4, 1, GL_UNSIGNED_BYTE, GL_TRUE, stride, reinterpret_cast<void*>(19));
  gl.glEnableVertexAttribArray(5);
  gl.glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(20));
}

}  // namespace

PointCloudViewport::PointCloudViewport(QWidget* parent)
    : QOpenGLWidget(parent) {
  setMouseTracking(true);
  setFocusPolicy(Qt::StrongFocus);
  setUpdateBehavior(QOpenGLWidget::NoPartialUpdate);

  idle_timer_.setSingleShot(true);
  idle_timer_.setInterval(160);
  connect(&idle_timer_, &QTimer::timeout, this, [this]() {
    is_interacting_ = false;
    update();
  });

  pivot_marker_timer_.setSingleShot(true);
  pivot_marker_timer_.setInterval(2200);
  connect(&pivot_marker_timer_, &QTimer::timeout, this, [this]() {
    show_pivot_marker_ = false;
    lines_dirty_ = true;
    update();
  });

  stream_pump_timer_.setInterval(30);
  connect(&stream_pump_timer_, &QTimer::timeout, this, [this]() {
    bool has_ready = false;
    {
      std::lock_guard<std::mutex> lk(io_mutex_);
      has_ready = !io_ready_.empty();
    }
    if (has_ready && isVisible()) {
      update();
    }
  });
  stream_pump_timer_.start();
  startIoWorker();
}

PointCloudViewport::~PointCloudViewport() {
  stopIoWorker();
  if (gl_ready_ && context() != nullptr && isValid()) {
    makeCurrent();
    clearGpuNodeCache();
    for (auto& kv : cloud_layers_) destroyCloudLayerGpu(kv.second);
    cloud_layers_.clear();
    for (auto& kv : mesh_layers_) destroyMeshLayerGpu(kv.second);
    mesh_layers_.clear();
    destroyEdlFbo();
    if (line_vbo_) glDeleteBuffers(1, &line_vbo_);
    if (line_vao_) glDeleteVertexArrays(1, &line_vao_);
    if (ribbon_vbo_) glDeleteBuffers(1, &ribbon_vbo_);
    if (ribbon_vao_) glDeleteVertexArrays(1, &ribbon_vao_);
    if (veh_ebo_) glDeleteBuffers(1, &veh_ebo_);
    if (veh_vbo_col_) glDeleteBuffers(1, &veh_vbo_col_);
    if (veh_vbo_norm_) glDeleteBuffers(1, &veh_vbo_norm_);
    if (veh_vbo_pos_) glDeleteBuffers(1, &veh_vbo_pos_);
    if (veh_vao_) glDeleteVertexArrays(1, &veh_vao_);
    if (empty_vao_) glDeleteVertexArrays(1, &empty_vao_);
    if (prog_point_) glDeleteProgram(prog_point_);
    if (prog_edl_) glDeleteProgram(prog_edl_);
    if (prog_mesh_) glDeleteProgram(prog_mesh_);
    if (prog_line_) glDeleteProgram(prog_line_);
    if (prog_ribbon_) glDeleteProgram(prog_ribbon_);
    doneCurrent();
  }
}

void PointCloudViewport::destroyCloudLayerGpu(CloudLayerGpu& layer) {
  if (layer.vbo) { glDeleteBuffers(1, &layer.vbo); layer.vbo = 0; }
  if (layer.vao) { glDeleteVertexArrays(1, &layer.vao); layer.vao = 0; }
  layer.point_count = 0;
  layer.byte_size = 0;
}

void PointCloudViewport::destroyMeshLayerGpu(MeshLayerGpu& layer) {
  if (layer.ebo) { glDeleteBuffers(1, &layer.ebo); layer.ebo = 0; }
  if (layer.vbo_col) { glDeleteBuffers(1, &layer.vbo_col); layer.vbo_col = 0; }
  if (layer.vbo_norm) { glDeleteBuffers(1, &layer.vbo_norm); layer.vbo_norm = 0; }
  if (layer.vbo_pos) { glDeleteBuffers(1, &layer.vbo_pos); layer.vbo_pos = 0; }
  if (layer.vao) { glDeleteVertexArrays(1, &layer.vao); layer.vao = 0; }
  layer.index_count = 0;
  layer.byte_size = 0;
}

void PointCloudViewport::startIoWorker() {
  io_stop_ = false;
  io_thread_ = std::thread(&PointCloudViewport::ioWorkerLoop, this);
}

void PointCloudViewport::stopIoWorker() {
  {
    std::lock_guard<std::mutex> lk(io_mutex_);
    io_stop_ = true;
    io_requests_.clear();
    io_in_flight_.clear();
  }
  io_cv_.notify_all();
  if (io_thread_.joinable()) {
    io_thread_.join();
  }
}

void PointCloudViewport::ioWorkerLoop() {
  while (true) {
    std::pair<std::uint64_t, std::uint32_t> req{0, 0};
    std::shared_ptr<OctreeStore> local_store;
    {
      std::unique_lock<std::mutex> lk(io_mutex_);
      io_cv_.wait(lk, [&]() { return io_stop_ || !io_requests_.empty(); });
      if (io_stop_) return;
      req = io_requests_.front();
      io_requests_.pop_front();
      local_store = store_;
    }

    if (!local_store || !local_store->isOpen()) {
      std::lock_guard<std::mutex> lk(io_mutex_);
      if (req.first == store_generation_) {
        io_in_flight_.erase(req.second);
      }
      continue;
    }

    LoadedNodePayload payload;
    payload.generation = req.first;
    payload.node_id = req.second;
    const bool ok = local_store->readNodeVertices(req.second, payload.vertices);

    {
      std::lock_guard<std::mutex> lk(io_mutex_);
      if (payload.generation == store_generation_) {
        if (ok) {
          io_ready_.push_back(std::move(payload));
        } else {
          io_in_flight_.erase(req.second);
        }
      }
    }
  }
}

void PointCloudViewport::requestNodeAsync(std::uint32_t node_id) {
  std::lock_guard<std::mutex> lk(io_mutex_);
  if (io_in_flight_.count(node_id) > 0 || io_requests_.size() > 64) return;
  io_in_flight_.insert(node_id);
  io_requests_.emplace_back(store_generation_, node_id);
  io_cv_.notify_one();
}

void PointCloudViewport::setOctreeStore(std::shared_ptr<OctreeStore> store) {
  {
    std::lock_guard<std::mutex> lk(io_mutex_);
    ++store_generation_;
    store_ = std::move(store);
    io_requests_.clear();
    io_in_flight_.clear();
    io_ready_.clear();
  }

  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    clearGpuNodeCache();
    doneCurrent();
  }

  if (store_ && store_->isOpen()) {
    const auto& hdr = store_->header();
    scene_min_ = Eigen::Vector3f(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2]);
    scene_max_ = Eigen::Vector3f(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2]);
    octree_scalar_min_ = hdr.scalar_min;
    octree_scalar_max_ =
        (hdr.scalar_max > hdr.scalar_min) ? hdr.scalar_max : (hdr.scalar_min + 1.0f);
    lines_dirty_ = true;
    resetCameraToBounds();
  }
  update();
}

void PointCloudViewport::setShowOctree(bool show) {
  show_octree_ = show;
  update();
}

void PointCloudViewport::recomputeSceneBoundsIfNeeded() {
  if (store_ && store_->isOpen()) return;
  Eigen::Vector3f bmin(
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity());
  Eigen::Vector3f bmax(
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity());
  bool any = false;
  for (const auto& kv : cloud_layers_) {
    for (const auto& v : kv.second.vertices) {
      if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
      bmin.x() = std::min(bmin.x(), v.x);
      bmin.y() = std::min(bmin.y(), v.y);
      bmin.z() = std::min(bmin.z(), v.z);
      bmax.x() = std::max(bmax.x(), v.x);
      bmax.y() = std::max(bmax.y(), v.y);
      bmax.z() = std::max(bmax.z(), v.z);
      any = true;
    }
  }
  if (any) {
    scene_min_ = bmin;
    scene_max_ = bmax;
    lines_dirty_ = true;
  }
}

void PointCloudViewport::upsertCloudLayer(
    std::uint32_t id,
    const std::vector<OctreeVertex>& vertices,
    bool visible,
    int color_mode_override,
    const Eigen::Vector3f& tint,
    float point_size_scale) {
  const bool is_new = (cloud_layers_.count(id) == 0);
  auto& layer = cloud_layers_[id];
  if (is_new) cloud_order_.push_back(id);
  layer.vertices = vertices;
  layer.visible = visible;
  layer.color_mode_override = color_mode_override;
  layer.tint = tint;
  layer.point_size_scale = std::clamp(point_size_scale, 0.25f, 4.0f);

  float zmin = std::numeric_limits<float>::infinity();
  float zmax = -std::numeric_limits<float>::infinity();
  float smin = std::numeric_limits<float>::infinity();
  float smax = -std::numeric_limits<float>::infinity();
  std::vector<float> z_samples;
  const std::size_t z_step = std::max<std::size_t>(1u, vertices.size() / 32768u);
  z_samples.reserve(std::min<std::size_t>(vertices.size(), 40000u));
  for (std::size_t vi = 0; vi < vertices.size(); ++vi) {
    const auto& v = vertices[vi];
    if (std::isfinite(v.z)) {
      zmin = std::min(zmin, v.z);
      zmax = std::max(zmax, v.z);
      if ((vi % z_step) == 0u) z_samples.push_back(v.z);
    }
    if (std::isfinite(v.scalar) && std::abs(v.scalar) < 1e5f) {
      smin = std::min(smin, v.scalar);
      smax = std::max(smax, v.scalar);
    }
  }
  if (z_samples.size() >= 64u) {
    const std::size_t i_lo = static_cast<std::size_t>(0.02 * static_cast<double>(z_samples.size() - 1u));
    const std::size_t i_hi = static_cast<std::size_t>(0.98 * static_cast<double>(z_samples.size() - 1u));
    std::nth_element(z_samples.begin(), z_samples.begin() + static_cast<std::ptrdiff_t>(i_lo), z_samples.end());
    const float zp_lo = z_samples[i_lo];
    std::nth_element(z_samples.begin(), z_samples.begin() + static_cast<std::ptrdiff_t>(i_hi), z_samples.end());
    const float zp_hi = z_samples[i_hi];
    if (zp_hi > zp_lo + 0.35f) {
      zmin = zp_lo;
      zmax = zp_hi;
    }
  }
  layer.z_min = std::isfinite(zmin) ? zmin : scene_min_.z();
  layer.z_max = (std::isfinite(zmax) && zmax > layer.z_min) ? zmax : (layer.z_min + 1.0f);
  layer.scalar_min = std::isfinite(smin) ? smin : 0.0f;
  layer.scalar_max = (std::isfinite(smax) && smax > layer.scalar_min) ? smax : (layer.scalar_min + 1.0f);
  layer.dirty = true;

  recomputeSceneBoundsIfNeeded();
  update();
}

void PointCloudViewport::updateCloudLayerStyle(
    std::uint32_t id,
    bool visible,
    int color_mode_override,
    const Eigen::Vector3f& tint,
    float point_size_scale,
    float opacity) {
  auto it = cloud_layers_.find(id);
  if (it == cloud_layers_.end()) return;
  it->second.visible = visible;
  it->second.color_mode_override = color_mode_override;
  it->second.tint = tint;
  it->second.point_size_scale = std::clamp(point_size_scale, 0.25f, 4.0f);
  if (opacity >= 0.0f) {
    it->second.opacity = std::clamp(opacity, 0.03f, 1.0f);
  }
  update();
}

void PointCloudViewport::setCloudLayerOpacity(std::uint32_t id, float opacity) {
  auto it = cloud_layers_.find(id);
  if (it == cloud_layers_.end()) return;
  it->second.opacity = std::clamp(opacity, 0.03f, 1.0f);
  update();
}

void PointCloudViewport::setCloudLayerScalarFilter(
    std::uint32_t id,
    int mode,
    float min_val,
    float max_val) {
  auto it = cloud_layers_.find(id);
  if (it == cloud_layers_.end()) return;
  if (!std::isfinite(min_val) || !std::isfinite(max_val)) {
    it->second.scalar_filter_mode = 0;
    it->second.scalar_filter_min = -1e9f;
    it->second.scalar_filter_max = 1e9f;
  } else {
    it->second.scalar_filter_mode = std::clamp(mode, 0, 2);
    it->second.scalar_filter_min = std::min(min_val, max_val);
    it->second.scalar_filter_max = std::max(min_val, max_val);
  }
  update();
}

void PointCloudViewport::removeCloudLayer(std::uint32_t id) {
  auto it = cloud_layers_.find(id);
  if (it == cloud_layers_.end()) return;
  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    destroyCloudLayerGpu(it->second);
    doneCurrent();
  }
  cloud_layers_.erase(it);
  cloud_order_.erase(std::remove(cloud_order_.begin(), cloud_order_.end(), id), cloud_order_.end());
  update();
}

void PointCloudViewport::clearCloudLayers() {
  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    for (auto& kv : cloud_layers_) destroyCloudLayerGpu(kv.second);
    doneCurrent();
  }
  cloud_layers_.clear();
  cloud_order_.clear();
  update();
}

void PointCloudViewport::upsertMeshLayer(
    std::uint32_t id,
    const TriangleMesh& mesh,
    bool visible,
    bool wireframe,
    bool use_solid_color,
    const Eigen::Vector3f& solid_color,
    float opacity) {
  const bool is_new = (mesh_layers_.count(id) == 0);
  auto& layer = mesh_layers_[id];
  if (is_new) mesh_order_.push_back(id);
  layer.mesh = mesh;
  layer.has_bounds = false;
  if (!mesh.vertices.empty()) {
    Eigen::Vector3f mn(
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity());
    Eigen::Vector3f mx(
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity());
    for (const auto& v : mesh.vertices) {
      if (!v.allFinite()) continue;
      mn = mn.cwiseMin(v);
      mx = mx.cwiseMax(v);
      layer.has_bounds = true;
    }
    if (layer.has_bounds) {
      layer.bmin = mn;
      layer.bmax = mx;
    }
  }
  layer.visible = visible;
  layer.wireframe = wireframe;
  layer.use_solid_color = use_solid_color;
  layer.solid_color = solid_color;
  layer.opacity = std::clamp(opacity, 0.05f, 1.0f);
  layer.dirty = true;
  update();
}

void PointCloudViewport::updateMeshLayerStyle(
    std::uint32_t id,
    bool visible,
    bool wireframe,
    bool use_solid_color,
    const Eigen::Vector3f& solid_color,
    float opacity) {
  auto it = mesh_layers_.find(id);
  if (it == mesh_layers_.end()) return;
  it->second.visible = visible;
  it->second.wireframe = wireframe;
  it->second.use_solid_color = use_solid_color;
  it->second.solid_color = solid_color;
  it->second.opacity = std::clamp(opacity, 0.05f, 1.0f);
  update();
}

void PointCloudViewport::removeMeshLayer(std::uint32_t id) {
  auto it = mesh_layers_.find(id);
  if (it == mesh_layers_.end()) return;
  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    destroyMeshLayerGpu(it->second);
    doneCurrent();
  }
  mesh_layers_.erase(it);
  mesh_order_.erase(std::remove(mesh_order_.begin(), mesh_order_.end(), id), mesh_order_.end());
  update();
}

void PointCloudViewport::clearMeshLayers() {
  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    for (auto& kv : mesh_layers_) destroyMeshLayerGpu(kv.second);
    doneCurrent();
  }
  mesh_layers_.clear();
  mesh_order_.clear();
  update();
}

void PointCloudViewport::upsertPathLayer(const PathLayerVisual& layer) {
  if (path_layers_.count(layer.id) == 0) path_order_.push_back(layer.id);
  path_layers_[layer.id] = layer;
  lines_dirty_ = true;
  path_ribbons_dirty_ = true;
  update();
}

void PointCloudViewport::setPathLayerVisible(std::uint32_t id, bool visible) {
  auto it = path_layers_.find(id);
  if (it == path_layers_.end()) return;
  it->second.visible = visible;
  lines_dirty_ = true;
  path_ribbons_dirty_ = true;
  update();
}

void PointCloudViewport::removePathLayer(std::uint32_t id) {
  path_layers_.erase(id);
  path_order_.erase(std::remove(path_order_.begin(), path_order_.end(), id), path_order_.end());
  lines_dirty_ = true;
  path_ribbons_dirty_ = true;
  update();
}

void PointCloudViewport::clearPathLayers() {
  path_layers_.clear();
  path_order_.clear();
  lines_dirty_ = true;
  path_ribbons_dirty_ = true;
  update();
}

void PointCloudViewport::setPathRenderStyle(PathRenderStyle style) {
  const int v = std::clamp(static_cast<int>(style), 0, 3);
  path_render_style_ = static_cast<PathRenderStyle>(v);
  update();
}

void PointCloudViewport::setPickMode(ViewportPickMode mode) {
  pick_mode_ = mode;
  if (mode == ViewportPickMode::None) {
    if (hover_pick_valid_) {
      hover_pick_valid_ = false;
      lines_dirty_ = true;
      update();
    }
    unsetCursor();
  } else {
    setCursor(Qt::CrossCursor);
  }
}

void PointCloudViewport::setGroundSurfaceQuery(
    std::function<bool(double, double, double&)> query,
    const Eigen::Vector3f& bmin,
    const Eigen::Vector3f& bmax) {
  ground_surface_query_ = std::move(query);
  ground_surface_bmin_ = bmin;
  ground_surface_bmax_ = bmax;
  has_ground_surface_query_ = static_cast<bool>(ground_surface_query_);
}

void PointCloudViewport::clearGroundSurfaceQuery() {
  ground_surface_query_ = nullptr;
  has_ground_surface_query_ = false;
}

bool PointCloudViewport::pickPointAt(
    float sx, float sy, Eigen::Vector3f& out_pt, bool prefer_ground) {
  return pickPointFromScreen(sx, sy, out_pt, prefer_ground);
}

void PointCloudViewport::setPreviewStartGoal(
    bool has_start, const Eigen::Vector3f& start_pos, float start_yaw,
    const Eigen::Vector3f& start_normal,
    bool has_goal, const Eigen::Vector3f& goal_pos, float goal_yaw,
    const Eigen::Vector3f& goal_normal) {
  preview_has_start_ = has_start;
  preview_start_pos_ = start_pos;
  preview_start_yaw_ = start_yaw;
  preview_start_normal_ =
      (start_normal.norm() > 1e-4f) ? start_normal.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  preview_has_goal_ = has_goal;
  preview_goal_pos_ = goal_pos;
  preview_goal_yaw_ = goal_yaw;
  preview_goal_normal_ =
      (goal_normal.norm() > 1e-4f) ? goal_normal.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  lines_dirty_ = true;
  update();
}

void PointCloudViewport::setVehiclePoseVisual(const VehiclePoseVisual& vis) {
  vehicle_pose_vis_ = vis;
  lines_dirty_ = true;
  veh_mesh_dirty_ = true;
  update();
}

void PointCloudViewport::upsertRoiBox(const RoiBoxVisual& box) {
  if (roi_boxes_.count(box.id) == 0) roi_order_.push_back(box.id);
  RoiBoxVisual clean = box;
  clean.bmin = box.bmin.cwiseMin(box.bmax);
  clean.bmax = box.bmin.cwiseMax(box.bmax);
  roi_boxes_[box.id] = clean;
  lines_dirty_ = true;
  update();
}

void PointCloudViewport::removeRoiBox(std::uint32_t id) {
  roi_boxes_.erase(id);
  roi_order_.erase(std::remove(roi_order_.begin(), roi_order_.end(), id), roi_order_.end());
  lines_dirty_ = true;
  update();
}

void PointCloudViewport::clearRoiBoxes() {
  roi_boxes_.clear();
  roi_order_.clear();
  lines_dirty_ = true;
  update();
}

void PointCloudViewport::setShowGridAxes(bool show) { show_grid_axes_ = show; lines_dirty_ = true; update(); }
void PointCloudViewport::setColorMode(int mode) { color_mode_ = mode; update(); }
void PointCloudViewport::setPointSize(float px) { point_size_ = std::clamp(px, 1.0f, 12.0f); update(); }
void PointCloudViewport::setRoundSplats(bool round) { round_splats_ = round; update(); }
void PointCloudViewport::setAttenuatePointSize(bool attenuate) { attenuate_size_ = attenuate; update(); }
void PointCloudViewport::setEdlEnabled(bool enabled) { edl_enabled_ = enabled; update(); }
void PointCloudViewport::setEdlStrength(float strength) { edl_strength_ = std::max(0.0f, strength); update(); }
void PointCloudViewport::setEdlRadius(float radius) { edl_radius_ = std::clamp(radius, 0.5f, 4.0f); update(); }
void PointCloudViewport::setBackgroundColor(float r, float g, float b) {
  bg_color_ = Eigen::Vector3f(r, g, b);
  lines_dirty_ = true;
  update();
}

void PointCloudViewport::setPointBudgets(std::uint64_t interactive_pts, std::uint64_t idle_pts) {
  interactive_budget_ = std::max<std::uint64_t>(20000, interactive_pts);
  idle_budget_ = std::max<std::uint64_t>(interactive_budget_, idle_pts);
  update();
}

void PointCloudViewport::setVramBudgetMb(std::size_t mb) {
  vram_budget_bytes_ = std::max<std::size_t>(32, mb) * 1024ull * 1024ull;
  if (gl_ready_ && context() != nullptr) {
    makeCurrent();
    evictLruNodesIfNeeded();
    doneCurrent();
  }
  update();
}

void PointCloudViewport::resetCameraToBounds() {
  focusCameraOnBox(scene_min_, scene_max_);
  cam_yaw_rad_ = -0.785398f;
  cam_pitch_rad_ = 0.62f;
  update();
}

void PointCloudViewport::focusCameraOnBox(const Eigen::Vector3f& bmin, const Eigen::Vector3f& bmax) {
  cam_target_ = 0.5f * (bmin + bmax);
  const float diag = std::max(2.0f, (bmax - bmin).norm());
  cam_distance_ = diag * 0.98f;
  update();
}

bool PointCloudViewport::focusPivotUnderCursor() {
  // Prefer native pointer motion coordinates (exact on Wayland where QCursor::pos() is restricted),
  // then fall back to global cursor mapping, last hover position, or viewport center.
  auto inside = [this](const QPoint& p) {
    return p.x() >= 0 && p.y() >= 0 && p.x() < width() && p.y() < height();
  };
  QPoint pt(-1, -1);
  if (has_hover_mouse_ && inside(hover_mouse_pos_)) {
    pt = hover_mouse_pos_;
  } else {
    const QPoint gp = mapFromGlobal(QCursor::pos());
    if (inside(gp)) {
      pt = gp;
    } else if (inside(hover_mouse_pos_)) {
      pt = hover_mouse_pos_;
    } else {
      pt = QPoint(width() / 2, height() / 2);
    }
  }

  Eigen::Vector3f hit;
  if (!pickPointFromScreen(static_cast<float>(pt.x()), static_cast<float>(pt.y()), hit, false)) {
    return false;
  }

  // Keep smooth distance relative to current camera eye, centering orbit/zoom pivot on hit point (RViz 'F').
  const Eigen::Vector3f eye = cameraPosition();
  const float cur_dist = (eye - hit).norm();
  cam_target_ = hit;
  cam_distance_ = std::clamp(cur_dist, 2.0f, 8000.0f);
  show_pivot_marker_ = true;
  lines_dirty_ = true;
  pivot_marker_timer_.start();
  emit pivotChanged(hit.x(), hit.y(), hit.z());
  update();
  return true;
}

void PointCloudViewport::setCameraTopDown() { cam_pitch_rad_ = 1.54f; cam_yaw_rad_ = -0.5f * kPiF; update(); }
void PointCloudViewport::setCameraIsometric() { cam_yaw_rad_ = -0.785398f; cam_pitch_rad_ = 0.62f; update(); }
void PointCloudViewport::setCameraSide() { cam_yaw_rad_ = 0.0f; cam_pitch_rad_ = 0.12f; update(); }

void PointCloudViewport::setCameraOrbit(
    const Eigen::Vector3f& target,
    float distance,
    float yaw_rad,
    float pitch_rad) {
  cam_target_ = target;
  cam_distance_ = std::clamp(distance, 2.0f, 8000.0f);
  cam_yaw_rad_ = yaw_rad;
  cam_pitch_rad_ = std::clamp(pitch_rad, -1.55f, 1.55f);
  update();
}

QImage PointCloudViewport::renderOffscreenSnapshot() {
  // grabFramebuffer() triggers makeCurrent() + paintGL() and reads directly from the GL FBO,
  // yielding exact hardware/offscreen OpenGL 3.3 Core pixels without window-system blits.
  return grabFramebuffer();
}

GLuint PointCloudViewport::compileShader(GLenum type, const char* src) {
  const GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[1024];
    glGetShaderInfoLog(s, sizeof(log), nullptr, log);
    std::cerr << "[tkp_studio] Shader compile error: " << log << '\n';
  }
  return s;
}

GLuint PointCloudViewport::linkProgram(const char* vert_src, const char* frag_src) {
  const GLuint vs = compileShader(GL_VERTEX_SHADER, vert_src);
  const GLuint fs = compileShader(GL_FRAGMENT_SHADER, frag_src);
  const GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  glLinkProgram(prog);
  GLint ok = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[1024];
    glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    std::cerr << "[tkp_studio] Program link error: " << log << '\n';
  }
  glDeleteShader(vs);
  glDeleteShader(fs);
  return prog;
}

void PointCloudViewport::destroyEdlFbo() {
  if (edl_rbo_depth_) { glDeleteRenderbuffers(1, &edl_rbo_depth_); edl_rbo_depth_ = 0; }
  if (edl_depth_tex_) { glDeleteTextures(1, &edl_depth_tex_); edl_depth_tex_ = 0; }
  if (edl_color_tex_) { glDeleteTextures(1, &edl_color_tex_); edl_color_tex_ = 0; }
  if (edl_fbo_) { glDeleteFramebuffers(1, &edl_fbo_); edl_fbo_ = 0; }
  fbo_w_ = 0;
  fbo_h_ = 0;
}

void PointCloudViewport::recreateEdlFbo(int w, int h) {
  w = std::max(1, w);
  h = std::max(1, h);
  if (w == fbo_w_ && h == fbo_h_ && edl_fbo_ != 0) return;
  destroyEdlFbo();
  fbo_w_ = w;
  fbo_h_ = h;

  glGenFramebuffers(1, &edl_fbo_);
  glBindFramebuffer(GL_FRAMEBUFFER, edl_fbo_);

  glGenTextures(1, &edl_color_tex_);
  glBindTexture(GL_TEXTURE_2D, edl_color_tex_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, edl_color_tex_, 0);

  glGenTextures(1, &edl_depth_tex_);
  glBindTexture(GL_TEXTURE_2D, edl_depth_tex_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w, h, 0, GL_RED, GL_FLOAT, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, edl_depth_tex_, 0);

  glGenRenderbuffers(1, &edl_rbo_depth_);
  glBindRenderbuffer(GL_RENDERBUFFER, edl_rbo_depth_);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);
  glFramebufferRenderbuffer(
      GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, edl_rbo_depth_);

  const GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
  glDrawBuffers(2, bufs);
  glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());
}

void PointCloudViewport::clearGpuNodeCache() {
  for (auto& kv : gpu_cache_) {
    if (kv.second.vbo) glDeleteBuffers(1, &kv.second.vbo);
    if (kv.second.vao) glDeleteVertexArrays(1, &kv.second.vao);
  }
  gpu_cache_.clear();
  gpu_cache_bytes_ = 0;
}

void PointCloudViewport::evictLruNodesIfNeeded() {
  if (gpu_cache_bytes_ <= vram_budget_bytes_) return;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> lru;
  lru.reserve(gpu_cache_.size());
  for (const auto& kv : gpu_cache_) {
    if (kv.first == 0u) continue;
    lru.emplace_back(kv.second.last_used_frame, kv.first);
  }
  std::sort(lru.begin(), lru.end());

  const std::size_t target = (vram_budget_bytes_ * 85ull) / 100ull;
  for (const auto& item : lru) {
    if (gpu_cache_bytes_ <= target) break;
    auto it = gpu_cache_.find(item.second);
    if (it != gpu_cache_.end()) {
      gpu_cache_bytes_ -= it->second.byte_size;
      if (it->second.vbo) glDeleteBuffers(1, &it->second.vbo);
      if (it->second.vao) glDeleteVertexArrays(1, &it->second.vao);
      gpu_cache_.erase(it);
    }
  }
}

void PointCloudViewport::uploadPendingNodes() {
  constexpr int kMaxUploadsPerFrame = 4;
  for (int u = 0; u < kMaxUploadsPerFrame; ++u) {
    LoadedNodePayload payload;
    bool stale = false;
    {
      std::lock_guard<std::mutex> lk(io_mutex_);
      if (io_ready_.empty()) break;
      payload = std::move(io_ready_.front());
      io_ready_.pop_front();
      if (payload.generation == store_generation_) {
        io_in_flight_.erase(payload.node_id);
      } else {
        stale = true;
      }
    }
    if (stale || payload.vertices.empty()) continue;
    if (gpu_cache_.count(payload.node_id) > 0) continue;

    GpuNode gn;
    gn.point_count = static_cast<std::uint32_t>(payload.vertices.size());
    gn.byte_size = payload.vertices.size() * sizeof(OctreeVertex);
    gn.last_used_frame = frame_counter_;

    glGenVertexArrays(1, &gn.vao);
    glGenBuffers(1, &gn.vbo);
    glBindVertexArray(gn.vao);
    glBindBuffer(GL_ARRAY_BUFFER, gn.vbo);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(gn.byte_size),
        payload.vertices.data(),
        GL_STATIC_DRAW);
    setupOctreeVertexAttribs(*this);
    glBindVertexArray(0);

    gpu_cache_bytes_ += gn.byte_size;
    gpu_cache_.emplace(payload.node_id, gn);
  }
  evictLruNodesIfNeeded();
}

void PointCloudViewport::uploadDirtyCloudLayers() {
  for (const std::uint32_t id : cloud_order_) {
    auto it = cloud_layers_.find(id);
    if (it == cloud_layers_.end() || !it->second.dirty) continue;
    auto& layer = it->second;
    layer.dirty = false;
    layer.point_count = static_cast<std::uint32_t>(layer.vertices.size());
    layer.byte_size = layer.vertices.size() * sizeof(OctreeVertex);

    if (layer.vao == 0) {
      glGenVertexArrays(1, &layer.vao);
      glGenBuffers(1, &layer.vbo);
    }
    glBindVertexArray(layer.vao);
    glBindBuffer(GL_ARRAY_BUFFER, layer.vbo);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(layer.byte_size),
        layer.vertices.empty() ? nullptr : layer.vertices.data(),
        GL_DYNAMIC_DRAW);
    setupOctreeVertexAttribs(*this);
    glBindVertexArray(0);
  }
}

void PointCloudViewport::uploadDirtyMeshLayers() {
  for (const std::uint32_t id : mesh_order_) {
    auto it = mesh_layers_.find(id);
    if (it == mesh_layers_.end() || !it->second.dirty) continue;
    auto& layer = it->second;
    layer.dirty = false;
    const std::size_t n_verts = layer.mesh.vertices.size();
    bool indices_valid = (n_verts > 0u);
    if (indices_valid) {
      for (const std::uint32_t idx : layer.mesh.indices) {
        if (static_cast<std::size_t>(idx) >= n_verts) {
          indices_valid = false;
          break;
        }
      }
    }
    layer.index_count = indices_valid ? static_cast<std::uint32_t>(layer.mesh.indices.size()) : 0u;
    layer.byte_size =
        n_verts * sizeof(Eigen::Vector3f) * 3u +
        static_cast<std::size_t>(layer.index_count) * sizeof(std::uint32_t);

    if (layer.vao == 0) {
      glGenVertexArrays(1, &layer.vao);
      glGenBuffers(1, &layer.vbo_pos);
      glGenBuffers(1, &layer.vbo_norm);
      glGenBuffers(1, &layer.vbo_col);
      glGenBuffers(1, &layer.ebo);
    }
    glBindVertexArray(layer.vao);

    glBindBuffer(GL_ARRAY_BUFFER, layer.vbo_pos);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(n_verts * sizeof(Eigen::Vector3f)),
        layer.mesh.vertices.empty() ? nullptr : layer.mesh.vertices.data(),
        GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    std::vector<Eigen::Vector3f> fallback_norms;
    const Eigen::Vector3f* norm_ptr = nullptr;
    if (n_verts > 0u) {
      if (layer.mesh.normals.size() == n_verts) {
        norm_ptr = layer.mesh.normals.data();
      } else {
        fallback_norms.assign(n_verts, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
        norm_ptr = fallback_norms.data();
      }
    }
    glBindBuffer(GL_ARRAY_BUFFER, layer.vbo_norm);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(n_verts * sizeof(Eigen::Vector3f)),
        norm_ptr,
        GL_STATIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    std::vector<Eigen::Vector3f> fallback_cols;
    const Eigen::Vector3f* col_ptr = nullptr;
    if (n_verts > 0u) {
      if (layer.mesh.colors.size() == n_verts) {
        col_ptr = layer.mesh.colors.data();
      } else {
        fallback_cols.assign(n_verts, layer.solid_color);
        col_ptr = fallback_cols.data();
      }
    }
    glBindBuffer(GL_ARRAY_BUFFER, layer.vbo_col);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(n_verts * sizeof(Eigen::Vector3f)),
        col_ptr,
        GL_STATIC_DRAW);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, layer.ebo);
    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(static_cast<std::size_t>(layer.index_count) * sizeof(std::uint32_t)),
        (layer.index_count == 0u) ? nullptr : layer.mesh.indices.data(),
        GL_STATIC_DRAW);

    glBindVertexArray(0);
  }
}

void PointCloudViewport::rebuildOverlayLines() {
  if (!lines_dirty_) return;
  lines_dirty_ = false;
  std::vector<LineVertex> verts;
  verts.reserve(2048);

  auto addSeg = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c) {
    verts.push_back(LineVertex{a.x(), a.y(), a.z(), c.x(), c.y(), c.z()});
    verts.push_back(LineVertex{b.x(), b.y(), b.z(), c.x(), c.y(), c.z()});
  };

  auto addConeBeacon = [&](const Eigen::Vector3f& pos, float yaw,
                           const Eigen::Vector3f& normal, const Eigen::Vector3f& col) {
    const Eigen::Vector3f N =
        (normal.norm() > 1e-4f) ? normal.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    Eigen::Vector3f T1 = (std::abs(N.z()) < 0.9f)
                             ? N.cross(Eigen::Vector3f(0.0f, 0.0f, 1.0f)).normalized()
                             : N.cross(Eigen::Vector3f(1.0f, 0.0f, 0.0f)).normalized();
    const Eigen::Vector3f T2 = N.cross(T1).normalized();

    // 3D Construction Cone sitting flush on the landed local ground tangent plane.
    const float r_base = 0.65f;
    const float r_mid = 0.36f;
    const float h_mid = 0.85f;
    const float h_tip = 1.95f;
    const Eigen::Vector3f tip = pos + h_tip * N;
    const float bg_lum_cone = 0.299f * bg_color_.x() + 0.587f * bg_color_.y() + 0.114f * bg_color_.z();
    const Eigen::Vector3f stripe_col =
        (bg_lum_cone >= 0.55f) ? Eigen::Vector3f(0.14f, 0.18f, 0.26f)
                               : Eigen::Vector3f(0.98f, 0.98f, 0.98f);

    constexpr int kSegs = 12;
    for (int i = 0; i < kSegs; ++i) {
      const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kSegs);
      const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(kSegs);
      const Eigen::Vector3f b0 = pos + r_base * (std::cos(a0) * T1 + std::sin(a0) * T2);
      const Eigen::Vector3f b1 = pos + r_base * (std::cos(a1) * T1 + std::sin(a1) * T2);
      const Eigen::Vector3f m0 = pos + h_mid * N + r_mid * (std::cos(a0) * T1 + std::sin(a0) * T2);
      const Eigen::Vector3f m1 = pos + h_mid * N + r_mid * (std::cos(a1) * T1 + std::sin(a1) * T2);
      addSeg(b0, b1, col);
      addSeg(m0, m1, stripe_col);
      if ((i % 2) == 0) {
        addSeg(b0, tip, col);
      }
    }
    // Tall pin + normal indicator so cone stays visible from high altitude.
    addSeg(tip, pos + 4.8f * N, col);

    // Heading arrow projected onto the local ground tangent plane.
    Eigen::Vector3f hdir(std::cos(yaw), std::sin(yaw), 0.0f);
    hdir = hdir - hdir.dot(N) * N;
    if (hdir.norm() > 1e-4f) {
      hdir.normalize();
      const Eigen::Vector3f arrow_start = pos + 0.25f * N;
      const Eigen::Vector3f arrow_end = arrow_start + 3.2f * hdir;
      const Eigen::Vector3f side = N.cross(hdir).normalized();
      addSeg(arrow_start, arrow_end, stripe_col);
      addSeg(arrow_end, arrow_end - 0.65f * hdir + 0.35f * side, stripe_col);
      addSeg(arrow_end, arrow_end - 0.65f * hdir - 0.35f * side, stripe_col);
    }
  };

  if (show_grid_axes_) {
    const float z0 = scene_min_.z();
    const float span = std::max({scene_max_.x() - scene_min_.x(),
                                 scene_max_.y() - scene_min_.y(), 20.0f});
    const float ax_len = std::clamp(span * 0.12f, 5.0f, 35.0f);
    const Eigen::Vector3f orig(scene_min_.x(), scene_min_.y(), z0);
    addSeg(orig, orig + Eigen::Vector3f(ax_len, 0.0f, 0.0f), Eigen::Vector3f(0.95f, 0.28f, 0.25f));
    addSeg(orig, orig + Eigen::Vector3f(0.0f, ax_len, 0.0f), Eigen::Vector3f(0.28f, 0.90f, 0.35f));
    addSeg(orig, orig + Eigen::Vector3f(0.0f, 0.0f, ax_len), Eigen::Vector3f(0.30f, 0.62f, 0.98f));

    const float step = (span > 250.0f) ? 25.0f : ((span > 80.0f) ? 10.0f : 5.0f);
    const float bg_lum = 0.299f * bg_color_.x() + 0.587f * bg_color_.y() + 0.114f * bg_color_.z();
    const Eigen::Vector3f gcol =
        (bg_lum >= 0.55f)
            ? Eigen::Vector3f((bg_color_ - Eigen::Vector3f(0.13f, 0.13f, 0.13f)).cwiseMax(0.0f))
            : Eigen::Vector3f((bg_color_ + Eigen::Vector3f(0.16f, 0.17f, 0.18f)).cwiseMin(1.0f));
    const float gx0 = std::floor(scene_min_.x() / step) * step;
    const float gx1 = std::ceil(scene_max_.x() / step) * step;
    const float gy0 = std::floor(scene_min_.y() / step) * step;
    const float gy1 = std::ceil(scene_max_.y() / step) * step;
    for (float x = gx0; x <= gx1 + 1e-3f; x += step) {
      addSeg(Eigen::Vector3f(x, gy0, z0), Eigen::Vector3f(x, gy1, z0), gcol);
    }
    for (float y = gy0; y <= gy1 + 1e-3f; y += step) {
      addSeg(Eigen::Vector3f(gx0, y, z0), Eigen::Vector3f(gx1, y, z0), gcol);
    }
  }

  for (const std::uint32_t id : roi_order_) {
    const auto it = roi_boxes_.find(id);
    if (it == roi_boxes_.end() || !it->second.visible) continue;
    const auto& box = it->second;
    const Eigen::Vector3f c = box.active ? Eigen::Vector3f(0.12f, 0.92f, 1.0f) : box.color;
    const float x0 = box.bmin.x(), y0 = box.bmin.y(), z0 = box.bmin.z();
    const float x1 = box.bmax.x(), y1 = box.bmax.y(), z1 = box.bmax.z();
    const Eigen::Vector3f p000(x0, y0, z0), p100(x1, y0, z0), p110(x1, y1, z0), p010(x0, y1, z0);
    const Eigen::Vector3f p001(x0, y0, z1), p101(x1, y0, z1), p111(x1, y1, z1), p011(x0, y1, z1);
    addSeg(p000, p100, c); addSeg(p100, p110, c); addSeg(p110, p010, c); addSeg(p010, p000, c);
    addSeg(p001, p101, c); addSeg(p101, p111, c); addSeg(p111, p011, c); addSeg(p011, p001, c);
    addSeg(p000, p001, c); addSeg(p100, p101, c); addSeg(p110, p111, c); addSeg(p010, p011, c);
  }

  for (const std::uint32_t id : path_order_) {
    const auto it = path_layers_.find(id);
    if (it == path_layers_.end() || !it->second.visible) continue;
    const auto& pl = it->second;
    if (pl.has_start) {
      addConeBeacon(pl.start_pos, pl.start_yaw, Eigen::Vector3f(0.0f, 0.0f, 1.0f),
                    Eigen::Vector3f(0.10f, 0.92f, 0.72f));
    }
    if (pl.has_goal) {
      addConeBeacon(pl.goal_pos, pl.goal_yaw, Eigen::Vector3f(0.0f, 0.0f, 1.0f),
                    Eigen::Vector3f(1.0f, 0.42f, 0.14f));
    }
  }

  if (preview_has_start_) {
    addConeBeacon(preview_start_pos_, preview_start_yaw_, preview_start_normal_,
                  Eigen::Vector3f(0.10f, 0.95f, 0.80f));
  }
  if (preview_has_goal_) {
    addConeBeacon(preview_goal_pos_, preview_goal_yaw_, preview_goal_normal_,
                  Eigen::Vector3f(1.0f, 0.42f, 0.14f));
  }

  // Live 3D landing target reticle while Drop Start / Goal Cone picking mode is active.
  if (hover_pick_valid_ && pick_mode_ != ViewportPickMode::None) {
    const Eigen::Vector3f hcol = (pick_mode_ == ViewportPickMode::PickGoalCone)
                                     ? Eigen::Vector3f(1.0f, 0.56f, 0.18f)
                                     : Eigen::Vector3f(0.16f, 0.98f, 0.84f);
    const float hr = std::clamp(cam_distance_ * 0.022f, 0.45f, 3.2f);
    const Eigen::Vector3f hp = hover_pick_pos_ + Eigen::Vector3f(0.0f, 0.0f, 0.08f);
    addSeg(hp - Eigen::Vector3f(hr, 0.0f, 0.0f), hp + Eigen::Vector3f(hr, 0.0f, 0.0f), hcol);
    addSeg(hp - Eigen::Vector3f(0.0f, hr, 0.0f), hp + Eigen::Vector3f(0.0f, hr, 0.0f), hcol);
    addSeg(hp, hp + Eigen::Vector3f(0.0f, 0.0f, hr * 1.4f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
    constexpr int kSegs = 16;
    for (int i = 0; i < kSegs; ++i) {
      const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kSegs);
      const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(kSegs);
      addSeg(hp + hr * 0.85f * Eigen::Vector3f(std::cos(a0), std::sin(a0), 0.0f),
             hp + hr * 0.85f * Eigen::Vector3f(std::cos(a1), std::sin(a1), 0.0f), hcol);
    }
  }

  // Subtle ground-clearance drop pins + footprint ring under the solid 3D vehicle mesh.
  if (vehicle_pose_vis_.active) {
    const auto& vp = vehicle_pose_vis_;
    const Eigen::Vector3f U =
        (vp.normal.norm() > 1e-4f) ? vp.normal.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    Eigen::Vector3f F(std::cos(vp.yaw_rad), std::sin(vp.yaw_rad), 0.0f);
    F = F - F.dot(U) * U;
    if (F.norm() < 1e-4f) {
      F = Eigen::Vector3f(1.0f, 0.0f, 0.0f) - U.x() * U;
    }
    F.normalize();
    const Eigen::Vector3f L = U.cross(F).normalized();

    auto toW = [&](float lx, float ly, float lz) -> Eigen::Vector3f {
      return vp.position + lx * F + ly * L + lz * U;
    };

    const float hl = std::max(0.25f, 0.5f * vp.length);
    const float hw = std::max(0.15f, 0.5f * vp.width);
    const float hh = std::max(0.25f, vp.height);
    const float gc = std::clamp(vp.ground_clearance, 0.02f, hh * 0.65f);
    const float bg_lum_veh = 0.299f * bg_color_.x() + 0.587f * bg_color_.y() + 0.114f * bg_color_.z();
    const Eigen::Vector3f col_outline =
        vp.feasible
            ? ((bg_lum_veh >= 0.55f) ? Eigen::Vector3f(0.06f, 0.58f, 0.34f)
                                     : Eigen::Vector3f(1.0f, 0.98f, 0.72f))
            : ((bg_lum_veh >= 0.55f) ? Eigen::Vector3f(0.88f, 0.14f, 0.16f)
                                     : Eigen::Vector3f(1.0f, 0.25f, 0.25f));

    const Eigen::Vector3f g00 = toW(-hl, -hw, 0.03f);
    const Eigen::Vector3f g10 = toW(+hl, -hw, 0.03f);
    const Eigen::Vector3f g11 = toW(+hl, +hw, 0.03f);
    const Eigen::Vector3f g01 = toW(-hl, +hw, 0.03f);
    addSeg(g00, g10, col_outline);
    addSeg(g10, g11, col_outline);
    addSeg(g11, g01, col_outline);
    addSeg(g01, g00, col_outline);
    addSeg(g00, toW(-hl, -hw, gc), col_outline);
    addSeg(g10, toW(+hl, -hw, gc), col_outline);
    addSeg(g11, toW(+hl, +hw, gc), col_outline);
    addSeg(g01, toW(-hl, +hw, gc), col_outline);
  }

  // RViz-style 3D pivot crosshair + elevated focal pin rendered briefly when pressing 'F'.
  if (show_pivot_marker_) {
    const float r = std::clamp(cam_distance_ * 0.045f, 0.45f, 7.0f);
    const Eigen::Vector3f p = cam_target_;
    const Eigen::Vector3f col_p(1.0f, 0.88f, 0.12f);
    const Eigen::Vector3f col_hi(1.0f, 0.98f, 0.55f);
    addSeg(p - Eigen::Vector3f(r, 0.0f, 0.0f), p + Eigen::Vector3f(r, 0.0f, 0.0f), col_p);
    addSeg(p - Eigen::Vector3f(0.0f, r, 0.0f), p + Eigen::Vector3f(0.0f, r, 0.0f), col_p);
    addSeg(p - Eigen::Vector3f(0.0f, 0.0f, 0.5f * r), p + Eigen::Vector3f(0.0f, 0.0f, 1.6f * r), col_hi);
    constexpr int kRing = 20;
    for (int i = 0; i < kRing; ++i) {
      const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kRing);
      const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(kRing);
      const Eigen::Vector3f lift(0.0f, 0.0f, 0.08f * r);
      addSeg(p + lift + 0.70f * r * Eigen::Vector3f(std::cos(a0), std::sin(a0), 0.0f),
             p + lift + 0.70f * r * Eigen::Vector3f(std::cos(a1), std::sin(a1), 0.0f), col_p);
    }
  }

  line_vertex_count_ = static_cast<std::uint32_t>(verts.size());
  if (line_vao_ == 0) {
    glGenVertexArrays(1, &line_vao_);
    glGenBuffers(1, &line_vbo_);
  }
  glBindVertexArray(line_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, line_vbo_);
  glBufferData(
      GL_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(verts.size() * sizeof(LineVertex)),
      verts.empty() ? nullptr : verts.data(),
      GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(LineVertex), reinterpret_cast<void*>(0));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(
      1, 3, GL_FLOAT, GL_FALSE, sizeof(LineVertex), reinterpret_cast<void*>(3 * sizeof(float)));
  glBindVertexArray(0);
}

void PointCloudViewport::rebuildPathRibbons() {
  if (!path_ribbons_dirty_) return;
  path_ribbons_dirty_ = false;

  std::vector<RibbonVertex> verts;
  verts.reserve(2048);

  for (const std::uint32_t id : path_order_) {
    const auto it = path_layers_.find(id);
    if (it == path_layers_.end() || !it->second.visible) continue;
    const auto& pl = it->second;

    for (const auto& traj : pl.trajectories) {
      if (traj.points.size() < 2u) continue;

      const float width = std::isfinite(traj.width_m) ? std::clamp(traj.width_m, 0.45f, 4.0f) : 1.45f;
      const float half_w = 0.5f * width;
      const float lift = std::isfinite(traj.ground_offset_m)
                             ? std::clamp(traj.ground_offset_m, 0.03f, 2.0f)
                             : 0.09f;
      const bool has_normals = (traj.normals.size() == traj.points.size());

      // Deduplicate coincident stations (e.g. AGV in-place rotations) so tangents never degenerate.
      std::vector<Eigen::Vector3f> pts;
      std::vector<Eigen::Vector3f> norms;
      pts.reserve(traj.points.size());
      norms.reserve(traj.points.size());
      for (std::size_t i = 0; i < traj.points.size(); ++i) {
        const Eigen::Vector3f& p = traj.points[i];
        if (!p.allFinite()) continue;
        if (!pts.empty() && (p - pts.back()).head<2>().norm() < 0.02f) continue;
        Eigen::Vector3f n = has_normals ? traj.normals[i] : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        if (!n.allFinite() || n.norm() < 1e-4f) {
          n = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        } else {
          n.normalize();
          if (n.z() < 0.0f) n = -n;
        }
        pts.push_back(p);
        norms.push_back(n);
      }
      if (pts.size() < 2u) continue;

      const std::size_t n = pts.size();
      std::vector<RibbonVertex> left_v(n);
      std::vector<RibbonVertex> right_v(n);
      float arc_s = 0.0f;

      for (std::size_t i = 0; i < n; ++i) {
        if (i > 0u) {
          arc_s += (pts[i] - pts[i - 1u]).norm();
        }
        const Eigen::Vector3f& U = norms[i];

        Eigen::Vector3f t_prev = Eigen::Vector3f::Zero();
        Eigen::Vector3f t_next = Eigen::Vector3f::Zero();
        if (i > 0u) {
          Eigen::Vector3f d = pts[i] - pts[i - 1u];
          d -= d.dot(U) * U;
          if (d.norm() > 1e-5f) t_prev = d.normalized();
        }
        if (i + 1u < n) {
          Eigen::Vector3f d = pts[i + 1u] - pts[i];
          d -= d.dot(U) * U;
          if (d.norm() > 1e-5f) t_next = d.normalized();
        }

        Eigen::Vector3f T = t_prev + t_next;
        float miter = 1.0f;
        if (T.norm() > 1e-4f) {
          T.normalize();
          if (t_prev.norm() > 0.5f && t_next.norm() > 0.5f) {
            const float cos_half = std::sqrt(std::max(0.15f, 0.5f * (1.0f + t_prev.dot(t_next))));
            miter = std::clamp(1.0f / cos_half, 1.0f, 1.38f);
          }
        } else if (t_next.norm() > 0.5f) {
          T = t_next;
        } else if (t_prev.norm() > 0.5f) {
          T = t_prev;
        } else {
          T = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
        }

        Eigen::Vector3f L = U.cross(T);
        if (L.norm() < 1e-5f) {
          L = Eigen::Vector3f(-T.y(), T.x(), 0.0f);
        }
        if (L.norm() > 1e-5f) L.normalize();

        const Eigen::Vector3f center = pts[i] + lift * U;
        const Eigen::Vector3f pl_pos = center + (half_w * miter) * L;
        const Eigen::Vector3f pr_pos = center - (half_w * miter) * L;

        left_v[i] = RibbonVertex{
            pl_pos.x(), pl_pos.y(), pl_pos.z(),
            +1.0f, arc_s,
            traj.color.x(), traj.color.y(), traj.color.z(),
            width};
        right_v[i] = RibbonVertex{
            pr_pos.x(), pr_pos.y(), pr_pos.z(),
            -1.0f, arc_s,
            traj.color.x(), traj.color.y(), traj.color.z(),
            width};
      }

      for (std::size_t i = 1u; i < n; ++i) {
        verts.push_back(right_v[i - 1u]);
        verts.push_back(left_v[i - 1u]);
        verts.push_back(left_v[i]);

        verts.push_back(right_v[i - 1u]);
        verts.push_back(left_v[i]);
        verts.push_back(right_v[i]);
      }
    }
  }

  ribbon_vertex_count_ = static_cast<std::uint32_t>(verts.size());
  if (ribbon_vao_ == 0) {
    glGenVertexArrays(1, &ribbon_vao_);
    glGenBuffers(1, &ribbon_vbo_);
  }
  glBindVertexArray(ribbon_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, ribbon_vbo_);
  glBufferData(
      GL_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(verts.size() * sizeof(RibbonVertex)),
      verts.empty() ? nullptr : verts.data(),
      GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex), reinterpret_cast<void*>(0));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(
      1, 2, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex), reinterpret_cast<void*>(3 * sizeof(float)));
  glEnableVertexAttribArray(2);
  glVertexAttribPointer(
      2, 3, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex), reinterpret_cast<void*>(5 * sizeof(float)));
  glEnableVertexAttribArray(3);
  glVertexAttribPointer(
      3, 1, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex), reinterpret_cast<void*>(8 * sizeof(float)));
  glBindVertexArray(0);
}

void PointCloudViewport::rebuildVehicleMesh() {
  if (!veh_mesh_dirty_) return;
  veh_mesh_dirty_ = false;

  std::vector<Eigen::Vector3f> pos;
  std::vector<Eigen::Vector3f> norm;
  std::vector<Eigen::Vector3f> col;
  std::vector<std::uint32_t> idx;

  if (vehicle_pose_vis_.active) {
    const auto& vp = vehicle_pose_vis_;
    const Eigen::Vector3f U =
        (vp.normal.norm() > 1e-4f) ? vp.normal.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    Eigen::Vector3f F(std::cos(vp.yaw_rad), std::sin(vp.yaw_rad), 0.0f);
    F = F - F.dot(U) * U;
    if (F.norm() < 1e-4f) {
      F = Eigen::Vector3f(1.0f, 0.0f, 0.0f) - U.x() * U;
    }
    F.normalize();
    const Eigen::Vector3f L = U.cross(F).normalized();

    auto toW = [&](float lx, float ly, float lz) -> Eigen::Vector3f {
      return vp.position + lx * F + ly * L + lz * U;
    };
    auto dirW = [&](float lx, float ly, float lz) -> Eigen::Vector3f {
      const Eigen::Vector3f d = lx * F + ly * L + lz * U;
      const float nl = d.norm();
      return (nl > 1e-5f) ? (d / nl) : U;
    };

    auto addQuad = [&](const Eigen::Vector3f& p0, const Eigen::Vector3f& p1,
                       const Eigen::Vector3f& p2, const Eigen::Vector3f& p3,
                       const Eigen::Vector3f& n_hint, const Eigen::Vector3f& c) {
      Eigen::Vector3f n = (p1 - p0).cross(p2 - p0);
      if (n.norm() < 1e-6f) n = n_hint;
      else n.normalize();
      if (n.dot(n_hint) < 0.0f) n = -n;
      const std::uint32_t base = static_cast<std::uint32_t>(pos.size());
      pos.push_back(p0); pos.push_back(p1); pos.push_back(p2); pos.push_back(p3);
      norm.push_back(n); norm.push_back(n); norm.push_back(n); norm.push_back(n);
      col.push_back(c); col.push_back(c); col.push_back(c); col.push_back(c);
      idx.push_back(base + 0u); idx.push_back(base + 1u); idx.push_back(base + 2u);
      idx.push_back(base + 0u); idx.push_back(base + 2u); idx.push_back(base + 3u);
    };

    auto addTri = [&](const Eigen::Vector3f& p0, const Eigen::Vector3f& p1,
                      const Eigen::Vector3f& p2, const Eigen::Vector3f& n_hint,
                      const Eigen::Vector3f& c) {
      Eigen::Vector3f n = (p1 - p0).cross(p2 - p0);
      if (n.norm() < 1e-6f) n = n_hint;
      else n.normalize();
      if (n.dot(n_hint) < 0.0f) n = -n;
      const std::uint32_t base = static_cast<std::uint32_t>(pos.size());
      pos.push_back(p0); pos.push_back(p1); pos.push_back(p2);
      norm.push_back(n); norm.push_back(n); norm.push_back(n);
      col.push_back(c); col.push_back(c); col.push_back(c);
      idx.push_back(base + 0u); idx.push_back(base + 1u); idx.push_back(base + 2u);
    };

    // Axis-aligned box in local vehicle frame [x0, x1] x [y0, y1] x [z0, z1].
    auto addBox = [&](float x0, float x1, float y0, float y1, float z0, float z1,
                      const Eigen::Vector3f& c) {
      const Eigen::Vector3f p000 = toW(x0, y0, z0);
      const Eigen::Vector3f p100 = toW(x1, y0, z0);
      const Eigen::Vector3f p110 = toW(x1, y1, z0);
      const Eigen::Vector3f p010 = toW(x0, y1, z0);
      const Eigen::Vector3f p001 = toW(x0, y0, z1);
      const Eigen::Vector3f p101 = toW(x1, y0, z1);
      const Eigen::Vector3f p111 = toW(x1, y1, z1);
      const Eigen::Vector3f p011 = toW(x0, y1, z1);
      addQuad(p001, p101, p111, p011, U, c);  // Top
      addQuad(p000, p010, p110, p100, -U, c * 0.72f);  // Bottom
      addQuad(p100, p110, p111, p101, F, c * 0.96f);  // Front
      addQuad(p000, p001, p011, p010, -F, c * 0.88f);  // Rear
      addQuad(p010, p011, p111, p110, L, c * 0.92f);  // Left
      addQuad(p000, p100, p101, p001, -L, c * 0.92f);  // Right
    };

    // Sloped trapezoidal greenhouse / cabin in local frame.
    auto addCabin = [&](float bx0, float bx1, float tx0, float tx1,
                        float by, float ty, float z0, float z1,
                        const Eigen::Vector3f& glass_c, const Eigen::Vector3f& roof_c) {
      const Eigen::Vector3f b00 = toW(bx0, -by, z0);
      const Eigen::Vector3f b10 = toW(bx1, -by, z0);
      const Eigen::Vector3f b11 = toW(bx1, +by, z0);
      const Eigen::Vector3f b01 = toW(bx0, +by, z0);
      const Eigen::Vector3f t00 = toW(tx0, -ty, z1);
      const Eigen::Vector3f t10 = toW(tx1, -ty, z1);
      const Eigen::Vector3f t11 = toW(tx1, +ty, z1);
      const Eigen::Vector3f t01 = toW(tx0, +ty, z1);
      addQuad(t00, t10, t11, t01, U, roof_c);  // Roof
      addQuad(b10, b11, t11, t10, dirW(0.8f, 0.0f, 0.6f), glass_c);  // Windshield
      addQuad(b00, t00, t01, b01, dirW(-0.8f, 0.0f, 0.6f), glass_c);  // Rear glass
      addQuad(b01, t01, t11, b11, dirW(0.0f, 0.9f, 0.3f), glass_c);  // Left glass
      addQuad(b00, b10, t10, t00, dirW(0.0f, -0.9f, 0.3f), glass_c);  // Right glass
    };

    // Solid 3D cylindrical wheel (steerable around U axis).
    auto addWheel = [&](float wx, float wy, float radius, float tire_w, float steer_rad) {
      const float cs = std::cos(steer_rad);
      const float sn = std::sin(steer_rad);
      const Eigen::Vector3f wf = cs * F + sn * L;
      const Eigen::Vector3f wl = -sn * F + cs * L;
      const Eigen::Vector3f wc = toW(wx, wy, radius);
      const float hw_t = 0.5f * tire_w;
      const Eigen::Vector3f tire_col(0.14f, 0.16f, 0.19f);
      const Eigen::Vector3f rim_col(0.76f, 0.80f, 0.86f);
      constexpr int kSegs = 12;
      for (int i = 0; i < kSegs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kSegs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(kSegs);
        const Eigen::Vector3f r0 = std::cos(a0) * wf + std::sin(a0) * U;
        const Eigen::Vector3f r1 = std::cos(a1) * wf + std::sin(a1) * U;
        const Eigen::Vector3f o0 = wc + radius * r0 + hw_t * wl;
        const Eigen::Vector3f o1 = wc + radius * r1 + hw_t * wl;
        const Eigen::Vector3f i0 = wc + radius * r0 - hw_t * wl;
        const Eigen::Vector3f i1 = wc + radius * r1 - hw_t * wl;
        addQuad(i0, i1, o1, o0, (r0 + r1).normalized(), tire_col);  // Tread
        addTri(wc + hw_t * wl, o0, o1, wl, (i % 2 == 0) ? rim_col : tire_col * 1.4f);  // Left hub
        addTri(wc - hw_t * wl, i1, i0, -wl, (i % 2 == 0) ? rim_col : tire_col * 1.4f);  // Right hub
      }
    };

    const float len = std::max(0.50f, vp.length);
    const float wid = std::max(0.30f, vp.width);
    const float hh = std::max(0.30f, vp.height);
    const float hl = 0.5f * len;
    const float hw = 0.5f * wid;
    const float gc = std::clamp(vp.ground_clearance, 0.02f, hh * 0.55f);
    const float hwb = std::clamp(0.5f * vp.wheelbase, 0.10f, hl * 0.90f);
    const float htw = std::clamp(0.5f * vp.track_width, 0.05f, hw);

    // Bright, high-contrast Tesla-style metallic body palette (turns vivid crimson if infeasible).
    const Eigen::Vector3f raw_body =
        vp.feasible ? (vp.color * 0.65f + Eigen::Vector3f(0.35f, 0.35f, 0.35f))
                    : Eigen::Vector3f(1.00f, 0.22f, 0.22f);
    const Eigen::Vector3f accent_col =
        vp.feasible ? (vp.color * 0.85f + Eigen::Vector3f(0.15f, 0.15f, 0.15f))
                    : Eigen::Vector3f(0.95f, 0.12f, 0.12f);
    const Eigen::Vector3f glass_col(0.14f, 0.22f, 0.32f);
    const Eigen::Vector3f dark_trim(0.18f, 0.20f, 0.24f);
    const Eigen::Vector3f head_light(1.00f, 0.98f, 0.72f);
    const Eigen::Vector3f tail_light(1.00f, 0.18f, 0.16f);

    const std::string& bt = vp.base_type;
    const bool is_moto = (bt == "motorcycle" || vp.track_width < 0.35f);
    const bool is_agv = (bt == "agv");
    const bool is_truck = (bt == "truck" || len >= 7.0f);
    const bool is_jeep = (bt == "jeep");

    float arrow_z = hh + 0.06f;

    if (is_moto) {
      const float wr = std::clamp(0.31f, 0.20f, hh * 0.32f);
      const float bw = std::max(0.20f, wid * 0.38f);
      addWheel(+hwb, 0.0f, wr, 0.16f, vp.steer_angle_rad);
      addWheel(-hwb, 0.0f, wr, 0.18f, 0.0f);
      // Frame + engine core
      addBox(-hl * 0.72f, +hl * 0.62f, -bw * 0.5f, +bw * 0.5f, gc, gc + (hh - gc) * 0.52f, raw_body);
      // Front fairing & windscreen
      addCabin(+hl * 0.15f, +hl * 0.78f, +hl * 0.10f, +hl * 0.52f,
               bw * 0.58f, bw * 0.42f, gc + (hh - gc) * 0.48f, hh * 0.94f, glass_col, accent_col);
      // Handlebar
      addBox(+hl * 0.28f, +hl * 0.38f, -hw * 0.92f, +hw * 0.92f, hh * 0.72f, hh * 0.78f, dark_trim);
      // Seat
      addBox(-hl * 0.62f, +hl * 0.10f, -bw * 0.48f, +bw * 0.48f, hh * 0.52f, hh * 0.64f, dark_trim);
      // Headlight & taillight
      addBox(+hl * 0.76f, +hl * 0.84f, -0.09f, +0.09f, hh * 0.56f, hh * 0.68f, head_light);
      addBox(-hl * 0.78f, -hl * 0.72f, -0.08f, +0.08f, hh * 0.52f, hh * 0.62f, tail_light);
    } else if (is_agv) {
      const float track_h = std::clamp(gc * 1.8f + 0.10f, 0.18f, hh * 0.52f);
      const float track_w = std::clamp(wid * 0.24f, 0.12f, 0.28f);
      const float deck_z0 = gc;
      const float deck_z1 = gc + (hh - gc) * 0.64f;
      // Left & right armored track pods
      addBox(-hl * 0.92f, +hl * 0.92f, +hw - track_w, +hw, 0.01f, track_h, dark_trim);
      addBox(-hl * 0.92f, +hl * 0.92f, -hw, -hw + track_w, 0.01f, track_h, dark_trim);
      // Central chassis deck
      addBox(-hl * 0.88f, +hl * 0.88f, -hw + track_w * 0.6f, +hw - track_w * 0.6f, deck_z0, deck_z1, raw_body);
      // Sensor turret + LiDAR dome
      addBox(-hl * 0.22f, +hl * 0.28f, -hw * 0.36f, +hw * 0.36f, deck_z1, hh * 0.92f, accent_col);
      addBox(-hl * 0.10f, +hl * 0.14f, -hw * 0.18f, +hw * 0.18f, hh * 0.92f, hh, glass_col);
      // Front LED bar & rear tail bar
      addBox(+hl * 0.86f, +hl * 0.93f, -hw * 0.55f, +hw * 0.55f, deck_z0 + 0.06f, deck_z1 - 0.04f, head_light);
      addBox(-hl * 0.93f, -hl * 0.86f, -hw * 0.50f, +hw * 0.50f, deck_z0 + 0.06f, deck_z1 - 0.06f, tail_light);
    } else if (is_truck) {
      const float wr = std::clamp(gc * 1.45f + 0.12f, 0.38f, 0.56f);
      const float tw_tire = std::clamp(wid * 0.13f, 0.24f, 0.36f);
      const float wheel_y = std::max(0.25f, std::min(htw, hw - 0.5f * tw_tire));
      addWheel(+hwb, +wheel_y, wr, tw_tire, vp.steer_angle_rad);
      addWheel(+hwb, -wheel_y, wr, tw_tire, vp.steer_angle_rad);
      addWheel(-hwb, +wheel_y, wr, tw_tire, 0.0f);
      addWheel(-hwb, -wheel_y, wr, tw_tire, 0.0f);
      if (len > 7.5f) {
        addWheel(-hwb + 1.35f, +wheel_y, wr, tw_tire, 0.0f);
        addWheel(-hwb + 1.35f, -wheel_y, wr, tw_tire, 0.0f);
      }
      const float cab_split = hl * 0.38f;
      // Chassis rails
      addBox(-hl * 0.96f, +hl * 0.96f, -hw * 0.88f, +hw * 0.88f, gc, gc + 0.42f, dark_trim);
      // Forward cab + windshield
      addBox(cab_split, +hl * 0.98f, -hw * 0.95f, +hw * 0.95f, gc + 0.35f, hh * 0.56f, accent_col);
      addCabin(cab_split, +hl * 0.96f, cab_split + 0.08f, +hl * 0.88f,
               hw * 0.94f, hw * 0.88f, hh * 0.56f, hh * 0.86f, glass_col, accent_col);
      // High-visibility cargo box behind cab
      const Eigen::Vector3f cargo_col =
          vp.feasible ? Eigen::Vector3f(0.92f, 0.94f, 0.97f) : Eigen::Vector3f(0.96f, 0.28f, 0.28f);
      addBox(-hl * 0.98f, cab_split - 0.18f, -hw, +hw, gc + 0.42f, hh, cargo_col);
      // Colored side visibility stripe along cargo box
      addBox(-hl * 0.99f, cab_split - 0.17f, -hw - 0.02f, +hw + 0.02f, hh * 0.48f, hh * 0.62f, accent_col);
      // Headlights & taillights
      addBox(+hl * 0.96f, +hl * 1.01f, +hw * 0.48f, +hw * 0.88f, gc + 0.42f, gc + 0.68f, head_light);
      addBox(+hl * 0.96f, +hl * 1.01f, -hw * 0.88f, -hw * 0.48f, gc + 0.42f, gc + 0.68f, head_light);
      addBox(-hl * 1.01f, -hl * 0.96f, +hw * 0.50f, +hw * 0.90f, gc + 0.44f, gc + 0.72f, tail_light);
      addBox(-hl * 1.01f, -hl * 0.96f, -hw * 0.90f, -hw * 0.50f, gc + 0.44f, gc + 0.72f, tail_light);
    } else {
      // Passenger Car (sedan), Jeep (4x4), or Custom 4-wheel vehicle
      const float wr = std::clamp(gc * 1.15f + 0.17f, 0.26f, std::min(0.48f, hh * 0.34f));
      const float tw_tire = std::clamp(wid * 0.14f, 0.18f, 0.32f);
      const float wheel_y = std::max(0.18f, std::min(htw, hw - 0.5f * tw_tire));
      addWheel(+hwb, +wheel_y, wr, tw_tire, vp.steer_angle_rad);
      addWheel(+hwb, -wheel_y, wr, tw_tire, vp.steer_angle_rad);
      addWheel(-hwb, +wheel_y, wr, tw_tire, 0.0f);
      addWheel(-hwb, -wheel_y, wr, tw_tire, 0.0f);

      const float belt_z = gc + (hh - gc) * (is_jeep ? 0.52f : 0.48f);
      // Lower body shell
      addBox(-hl * 0.96f, +hl * 0.98f, -hw * 0.96f, +hw * 0.96f, gc, belt_z, raw_body);
      // Front & rear bumpers
      addBox(+hl * 0.95f, +hl * 1.01f, -hw * 0.92f, +hw * 0.92f, gc, gc + (belt_z - gc) * 0.42f, dark_trim);
      addBox(-hl * 1.01f, -hl * 0.95f, -hw * 0.92f, +hw * 0.92f, gc, gc + (belt_z - gc) * 0.42f, dark_trim);

      if (is_jeep) {
        // Upright boxy off-road cabin + roof rack + rear spare tire
        addCabin(-hl * 0.84f, +hl * 0.26f, -hl * 0.78f, +hl * 0.14f,
                 hw * 0.90f, hw * 0.84f, belt_z, hh * 0.96f, glass_col, accent_col);
        addBox(-hl * 0.76f, +hl * 0.12f, -hw * 0.76f, +hw * 0.76f, hh * 0.96f, hh, dark_trim);
        addBox(-hl * 1.06f, -hl * 0.92f, -0.32f, +0.32f, gc + 0.25f, belt_z + 0.28f, dark_trim);
      } else {
        // Sleek aerodynamic sedan greenhouse
        addCabin(-hl * 0.68f, +hl * 0.42f, -hl * 0.44f, +hl * 0.10f,
                 hw * 0.88f, hw * 0.76f, belt_z, hh, glass_col, raw_body);
      }
      // Headlights & taillights
      const float lz0 = gc + (belt_z - gc) * 0.54f;
      const float lz1 = belt_z - 0.04f;
      addBox(+hl * 0.96f, +hl * 1.01f, +hw * 0.44f, +hw * 0.88f, lz0, lz1, head_light);
      addBox(+hl * 0.96f, +hl * 1.01f, -hw * 0.88f, -hw * 0.44f, lz0, lz1, head_light);
      addBox(-hl * 1.01f, -hl * 0.96f, +hw * 0.44f, +hw * 0.88f, lz0, lz1, tail_light);
      addBox(-hl * 1.01f, -hl * 0.96f, -hw * 0.88f, -hw * 0.44f, lz0, lz1, tail_light);
    }

    // Crisp luminous forward chevron arrow sitting cleanly above the vehicle roof.
    const float aw = std::clamp(hw * 0.55f, 0.20f, 0.75f);
    const float al = std::clamp(hl * 0.55f, 0.35f, 1.40f);
    const Eigen::Vector3f arrow_c =
        vp.feasible ? Eigen::Vector3f(1.00f, 0.97f, 0.48f) : Eigen::Vector3f(1.00f, 0.82f, 0.20f);
    addTri(toW(+al, 0.0f, arrow_z), toW(-al * 0.55f, +aw, arrow_z),
           toW(-al * 0.15f, 0.0f, arrow_z), U, arrow_c);
    addTri(toW(+al, 0.0f, arrow_z), toW(-al * 0.15f, 0.0f, arrow_z),
           toW(-al * 0.55f, -aw, arrow_z), U, arrow_c);
  }

  veh_index_count_ = static_cast<std::uint32_t>(idx.size());
  if (veh_vao_ == 0) {
    glGenVertexArrays(1, &veh_vao_);
    glGenBuffers(1, &veh_vbo_pos_);
    glGenBuffers(1, &veh_vbo_norm_);
    glGenBuffers(1, &veh_vbo_col_);
    glGenBuffers(1, &veh_ebo_);
  }
  glBindVertexArray(veh_vao_);

  glBindBuffer(GL_ARRAY_BUFFER, veh_vbo_pos_);
  glBufferData(
      GL_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(pos.size() * sizeof(Eigen::Vector3f)),
      pos.empty() ? nullptr : pos.data(),
      GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

  glBindBuffer(GL_ARRAY_BUFFER, veh_vbo_norm_);
  glBufferData(
      GL_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(norm.size() * sizeof(Eigen::Vector3f)),
      norm.empty() ? nullptr : norm.data(),
      GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

  glBindBuffer(GL_ARRAY_BUFFER, veh_vbo_col_);
  glBufferData(
      GL_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(col.size() * sizeof(Eigen::Vector3f)),
      col.empty() ? nullptr : col.data(),
      GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(2);
  glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, veh_ebo_);
  glBufferData(
      GL_ELEMENT_ARRAY_BUFFER,
      static_cast<GLsizeiptr>(idx.size() * sizeof(std::uint32_t)),
      idx.empty() ? nullptr : idx.data(),
      GL_DYNAMIC_DRAW);

  glBindVertexArray(0);
}

Eigen::Vector3f PointCloudViewport::cameraPosition() const {
  const float cp = std::cos(cam_pitch_rad_);
  const float sp = std::sin(cam_pitch_rad_);
  const float cy = std::cos(cam_yaw_rad_);
  const float sy = std::sin(cam_yaw_rad_);
  return cam_target_ + cam_distance_ * Eigen::Vector3f(cp * cy, cp * sy, sp);
}

Eigen::Matrix4f PointCloudViewport::computeViewMatrix() const {
  const Eigen::Vector3f eye = cameraPosition();
  const Eigen::Vector3f f = (cam_target_ - eye).normalized();
  const Eigen::Vector3f up_world(0.0f, 0.0f, 1.0f);
  Eigen::Vector3f s = f.cross(up_world);
  if (s.norm() < 1e-5f) s = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
  else s.normalize();
  const Eigen::Vector3f u = s.cross(f);

  Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
  m(0, 0) = s.x(); m(0, 1) = s.y(); m(0, 2) = s.z(); m(0, 3) = -s.dot(eye);
  m(1, 0) = u.x(); m(1, 1) = u.y(); m(1, 2) = u.z(); m(1, 3) = -u.dot(eye);
  m(2, 0) = -f.x(); m(2, 1) = -f.y(); m(2, 2) = -f.z(); m(2, 3) = f.dot(eye);
  return m;
}

Eigen::Matrix4f PointCloudViewport::computeProjMatrix() const {
  const float aspect = static_cast<float>(std::max(1, width())) /
                       static_cast<float>(std::max(1, height()));
  const float fov_rad = cam_fov_deg_ * kPiF / 180.0f;
  const float f = 1.0f / std::tan(0.5f * fov_rad);
  const float diag = std::max(10.0f, (scene_max_ - scene_min_).norm());
  const float znear = std::clamp(cam_distance_ * 0.002f, 0.10f, 2.0f);
  const float zfar = std::max(cam_distance_ + diag * 3.0f, 1000.0f);

  Eigen::Matrix4f m = Eigen::Matrix4f::Zero();
  m(0, 0) = f / aspect;
  m(1, 1) = f;
  m(2, 2) = (zfar + znear) / (znear - zfar);
  m(2, 3) = (2.0f * zfar * znear) / (znear - zfar);
  m(3, 2) = -1.0f;
  return m;
}

void PointCloudViewport::initializeGL() {
  if (!initializeOpenGLFunctions()) {
    std::cerr << "[tkp_studio] Failed to initialize OpenGL 3.3 Core functions.\n";
    return;
  }
  gl_ready_ = true;

  const char* gl_rend = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  const char* gl_ver = reinterpret_cast<const char*>(glGetString(GL_VERSION));
  const QString info = QString("Platform: %1 | GPU: %2 | OpenGL: %3")
                           .arg(QGuiApplication::platformName())
                           .arg(gl_rend ? gl_rend : "unknown")
                           .arg(gl_ver ? gl_ver : "unknown");
  emit glInfoReady(info);

  prog_point_ = linkProgram(shaders::kPointVert, shaders::kPointFrag);
  prog_edl_ = linkProgram(shaders::kEdlVert, shaders::kEdlFrag);
  prog_mesh_ = linkProgram(shaders::kMeshVert, shaders::kMeshFrag);
  prog_line_ = linkProgram(shaders::kLineVert, shaders::kLineFrag);
  prog_ribbon_ = linkProgram(shaders::kRibbonVert, shaders::kRibbonFrag);
  glGenVertexArrays(1, &empty_vao_);

  uloc_.pt_view = glGetUniformLocation(prog_point_, "uView");
  uloc_.pt_proj = glGetUniformLocation(prog_point_, "uProj");
  uloc_.pt_psz = glGetUniformLocation(prog_point_, "uPointSize");
  uloc_.pt_cmode = glGetUniformLocation(prog_point_, "uColorMode");
  uloc_.pt_tint = glGetUniformLocation(prog_point_, "uLayerTint");
  uloc_.pt_zmin = glGetUniformLocation(prog_point_, "uZMin");
  uloc_.pt_zmax = glGetUniformLocation(prog_point_, "uZMax");
  uloc_.pt_smin = glGetUniformLocation(prog_point_, "uScalarMin");
  uloc_.pt_smax = glGetUniformLocation(prog_point_, "uScalarMax");
  uloc_.pt_sfmode = glGetUniformLocation(prog_point_, "uScalarFilterMode");
  uloc_.pt_sfmin = glGetUniformLocation(prog_point_, "uScalarFilterMin");
  uloc_.pt_sfmax = glGetUniformLocation(prog_point_, "uScalarFilterMax");
  uloc_.pt_vh = glGetUniformLocation(prog_point_, "uViewportHeight");
  uloc_.pt_att = glGetUniformLocation(prog_point_, "uAttenuateSize");
  uloc_.pt_rnd = glGetUniformLocation(prog_point_, "uRoundSplats");
  uloc_.pt_alpha = glGetUniformLocation(prog_point_, "uPointAlpha");

  uloc_.edl_color_tex = glGetUniformLocation(prog_edl_, "uColorTex");
  uloc_.edl_depth_tex = glGetUniformLocation(prog_edl_, "uDepthTex");
  uloc_.edl_texel_size = glGetUniformLocation(prog_edl_, "uTexelSize");
  uloc_.edl_strength = glGetUniformLocation(prog_edl_, "uEdlStrength");
  uloc_.edl_radius = glGetUniformLocation(prog_edl_, "uEdlRadius");
  uloc_.edl_enabled = glGetUniformLocation(prog_edl_, "uEdlEnabled");

  uloc_.mesh_view = glGetUniformLocation(prog_mesh_, "uView");
  uloc_.mesh_proj = glGetUniformLocation(prog_mesh_, "uProj");
  uloc_.mesh_use_solid = glGetUniformLocation(prog_mesh_, "uUseSolidColor");
  uloc_.mesh_solid = glGetUniformLocation(prog_mesh_, "uSolidColor");
  uloc_.mesh_alpha = glGetUniformLocation(prog_mesh_, "uAlpha");

  uloc_.line_mvp = glGetUniformLocation(prog_line_, "uMVP");

  uloc_.ribbon_mvp = glGetUniformLocation(prog_ribbon_, "uMVP");
  uloc_.ribbon_style = glGetUniformLocation(prog_ribbon_, "uPathStyle");

  glEnable(GL_PROGRAM_POINT_SIZE);
  glEnable(GL_DEPTH_TEST);

  const qreal dpr = devicePixelRatioF();
  recreateEdlFbo(
      std::max(1, static_cast<int>(std::round(width() * dpr))),
      std::max(1, static_cast<int>(std::round(height() * dpr))));
}

void PointCloudViewport::resizeGL(int w, int h) {
  if (!gl_ready_) return;
  const qreal dpr = devicePixelRatioF();
  recreateEdlFbo(
      std::max(1, static_cast<int>(std::round(w * dpr))),
      std::max(1, static_cast<int>(std::round(h * dpr))));
}

void PointCloudViewport::paintGL() {
  if (!gl_ready_) return;
  ++frame_counter_;

  // QOpenGLWidget binds defaultFramebufferObject() and sets GL_VIEWPORT to its exact backing
  // FBO pixel dimensions right before paintGL(). Reading it directly guarantees 1:1 matching
  // across fractional HiDPI scales, resizes, and window maximization.
  const qreal dpr = devicePixelRatioF();
  GLint cur_vp[4] = {0, 0, 0, 0};
  glGetIntegerv(GL_VIEWPORT, cur_vp);
  const int fb_w = (cur_vp[2] > 0)
                       ? static_cast<int>(cur_vp[2])
                       : std::max(1, static_cast<int>(std::round(width() * dpr)));
  const int fb_h = (cur_vp[3] > 0)
                       ? static_cast<int>(cur_vp[3])
                       : std::max(1, static_cast<int>(std::round(height() * dpr)));
  recreateEdlFbo(fb_w, fb_h);

  uploadPendingNodes();
  uploadDirtyCloudLayers();
  uploadDirtyMeshLayers();
  rebuildOverlayLines();
  rebuildPathRibbons();
  rebuildVehicleMesh();

  const Eigen::Matrix4f view = computeViewMatrix();
  const Eigen::Matrix4f proj = computeProjMatrix();
  const Eigen::Matrix4f vp = proj * view;
  const Eigen::Vector3f eye = cameraPosition();

  // Pass 1: Render point clouds into EDL FBO.
  glBindFramebuffer(GL_FRAMEBUFFER, edl_fbo_);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glViewport(0, 0, fb_w, fb_h);
  glEnable(GL_DEPTH_TEST);
  glDepthMask(GL_TRUE);

  const GLfloat bg_c[4] = {bg_color_.x(), bg_color_.y(), bg_color_.z(), 1.0f};
  const GLfloat bg_d[4] = {-1000.0f, 0.0f, 0.0f, 0.0f};
  glClearBufferfv(GL_COLOR, 0, bg_c);
  glClearBufferfv(GL_COLOR, 1, bg_d);
  glClear(GL_DEPTH_BUFFER_BIT);

  std::uint64_t rendered_points = 0;
  std::uint64_t rendered_triangles = 0;
  std::size_t visible_nodes = 0;
  bool requested_any = false;

  glUseProgram(prog_point_);
  const GLint u_view = uloc_.pt_view;
  const GLint u_proj = uloc_.pt_proj;
  const GLint u_psz = uloc_.pt_psz;
  const GLint u_cmode = uloc_.pt_cmode;
  const GLint u_tint = uloc_.pt_tint;
  const GLint u_zmin = uloc_.pt_zmin;
  const GLint u_zmax = uloc_.pt_zmax;
  const GLint u_smin = uloc_.pt_smin;
  const GLint u_smax = uloc_.pt_smax;
  const GLint u_sfmode = uloc_.pt_sfmode;
  const GLint u_sfmin = uloc_.pt_sfmin;
  const GLint u_sfmax = uloc_.pt_sfmax;
  const GLint u_vh = uloc_.pt_vh;
  const GLint u_att = uloc_.pt_att;
  const GLint u_rnd = uloc_.pt_rnd;
  const GLint u_palpha = uloc_.pt_alpha;

  glUniformMatrix4fv(u_view, 1, GL_FALSE, view.data());
  glUniformMatrix4fv(u_proj, 1, GL_FALSE, proj.data());
  glUniform1f(u_vh, static_cast<float>(fb_h));
  glUniform1i(u_att, attenuate_size_ ? 1 : 0);
  glUniform1i(u_rnd, round_splats_ ? 1 : 0);
  glUniform1f(u_palpha, 1.0f);
  glUniform1i(u_sfmode, 0);
  glUniform1f(u_sfmin, -1e9f);
  glUniform1f(u_sfmax, 1e9f);

  if (show_octree_ && store_ && store_->isOpen() && !store_->nodes().empty()) {
    glUniform1f(u_psz, point_size_ * static_cast<float>(dpr));
    glUniform1i(u_cmode, color_mode_);
    glUniform3f(u_tint, 0.72f, 0.78f, 0.85f);
    glUniform1f(u_zmin, scene_min_.z());
    glUniform1f(u_zmax, std::max(scene_max_.z(), scene_min_.z() + 0.5f));
    glUniform1f(u_smin, octree_scalar_min_);
    glUniform1f(u_smax, octree_scalar_max_);

    const auto& nodes = store_->nodes();
    const FrustumPlanes frustum = FrustumPlanes::fromViewProj(vp);
    const std::uint64_t budget = is_interacting_ ? interactive_budget_ : idle_budget_;
    const float proj_scale =
        static_cast<float>(fb_h) / (2.0f * std::tan(0.5f * cam_fov_deg_ * kPiF / 180.0f));

    struct QueueItem {
      float priority;
      std::uint32_t node_id;
      bool operator<(const QueueItem& o) const { return priority < o.priority; }
    };

    auto computePriority = [&](const OctreeNodeMeta& m) -> float {
      const float dx = m.bbox_max[0] - m.bbox_min[0];
      const float dy = m.bbox_max[1] - m.bbox_min[1];
      const float dz = m.bbox_max[2] - m.bbox_min[2];
      const float radius = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
      const float dist = std::max(0.5f, distancePointToAabb(eye, m.bbox_min, m.bbox_max));
      return (radius / dist) * proj_scale;
    };

    std::priority_queue<QueueItem> pq;
    if (frustum.intersectsAabb(nodes[0].bbox_min, nodes[0].bbox_max)) {
      pq.push(QueueItem{1e9f, 0u});
    }

    int new_reqs = 0;
    while (!pq.empty() && rendered_points < budget) {
      const QueueItem cur = pq.top();
      pq.pop();
      const auto& meta = nodes[cur.node_id];

      auto it = gpu_cache_.find(cur.node_id);
      if (it != gpu_cache_.end()) {
        it->second.last_used_frame = frame_counter_;
        glBindVertexArray(it->second.vao);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(it->second.point_count));
        rendered_points += it->second.point_count;
        ++visible_nodes;
      } else if (new_reqs < 8) {
        requestNodeAsync(cur.node_id);
        requested_any = true;
        ++new_reqs;
      }

      if (cur.node_id == 0u || cur.priority > 48.0f) {
        for (int c = 0; c < 8; ++c) {
          const int cid = meta.children[c];
          if (cid < 0) continue;
          const auto& cm = nodes[static_cast<std::size_t>(cid)];
          if (!frustum.intersectsAabb(cm.bbox_min, cm.bbox_max)) continue;
          pq.push(QueueItem{computePriority(cm), static_cast<std::uint32_t>(cid)});
        }
      }
    }
    glBindVertexArray(0);
  }

  // Use GL_LEQUAL for overlay cloud layers so co-located highlight clouds (e.g. IntrusionPts,
  // VerifiedObstacles, HeightBand) win depth ties cleanly over the base scene cloud.
  glDepthFunc(GL_LEQUAL);
  for (const std::uint32_t id : cloud_order_) {
    const auto it = cloud_layers_.find(id);
    if (it == cloud_layers_.end()) continue;
    const auto& layer = it->second;
    if (!layer.visible || layer.point_count == 0 || layer.vao == 0) continue;
    if (layer.opacity < 0.99f) continue;  // Translucent clouds render post-ribbon without EDL darkening.

    const int eff_mode = (layer.color_mode_override >= 0) ? layer.color_mode_override : color_mode_;
    const bool band_remap =
        (layer.scalar_filter_mode == 1) && (layer.scalar_filter_max > layer.scalar_filter_min + 1e-4f);
    glUniform1f(u_psz, point_size_ * layer.point_size_scale * static_cast<float>(dpr));
    glUniform1i(u_cmode, eff_mode);
    glUniform3f(u_tint, layer.tint.x(), layer.tint.y(), layer.tint.z());
    glUniform1f(u_zmin, layer.z_min);
    glUniform1f(u_zmax, layer.z_max);
    glUniform1f(u_smin, band_remap ? layer.scalar_filter_min : layer.scalar_min);
    glUniform1f(u_smax, band_remap ? layer.scalar_filter_max : layer.scalar_max);
    glUniform1i(u_sfmode, layer.scalar_filter_mode);
    glUniform1f(u_sfmin, layer.scalar_filter_min);
    glUniform1f(u_sfmax, layer.scalar_filter_max);

    glBindVertexArray(layer.vao);
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(layer.point_count));
    rendered_points += layer.point_count;
  }
  glDepthFunc(GL_LESS);
  glBindVertexArray(0);

  // Pass 2: Eye-Dome Lighting (EDL) composite + depth blit into default swapchain framebuffer.
  // Explicitly clear the recycled swapchain backbuffer (RGB + opaque alpha=1.0 + depth/stencil)
  // before compositing so Wayland/Mesa Intel Iris never leaks stale backbuffer contents.
  glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glDepthMask(GL_TRUE);
  glClearColor(bg_color_.x(), bg_color_.y(), bg_color_.z(), 1.0f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

  glViewport(0, 0, fb_w, fb_h);
  glDisable(GL_DEPTH_TEST);
  glDepthMask(GL_FALSE);

  glUseProgram(prog_edl_);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, edl_color_tex_);
  glUniform1i(uloc_.edl_color_tex, 0);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, edl_depth_tex_);
  glUniform1i(uloc_.edl_depth_tex, 1);
  glUniform2f(
      uloc_.edl_texel_size,
      1.0f / static_cast<float>(fb_w),
      1.0f / static_cast<float>(fb_h));
  glUniform1f(uloc_.edl_strength, edl_strength_);
  glUniform1f(uloc_.edl_radius, edl_radius_ * static_cast<float>(dpr));
  glUniform1i(uloc_.edl_enabled, edl_enabled_ ? 1 : 0);

  glBindVertexArray(empty_vao_);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindVertexArray(0);
  glBindTexture(GL_TEXTURE_2D, 0);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, 0);

  glDepthMask(GL_TRUE);
  glBindFramebuffer(GL_READ_FRAMEBUFFER, edl_fbo_);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, defaultFramebufferObject());
  glBlitFramebuffer(0, 0, fb_w, fb_h, 0, 0, fb_w, fb_h, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
  glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());

  glEnable(GL_DEPTH_TEST);
  glDepthMask(GL_TRUE);

  // Pass 3: Multi-layer surface meshes (opaque first, then translucent).
  if (!mesh_order_.empty()) {
    glUseProgram(prog_mesh_);
    glUniformMatrix4fv(uloc_.mesh_view, 1, GL_FALSE, view.data());
    glUniformMatrix4fv(uloc_.mesh_proj, 1, GL_FALSE, proj.data());
    const GLint u_use_solid = uloc_.mesh_use_solid;
    const GLint u_solid = uloc_.mesh_solid;
    const GLint u_alpha = uloc_.mesh_alpha;

    auto drawMeshPass = [&](bool translucent_pass) {
      if (translucent_pass) {
        glEnable(GL_BLEND);
        // Preserve opaque destination alpha=1.0 on Wayland RGBA8 subsurfaces so Mutter/compositor
        // never alpha-blends translucent mesh pixels against underlying/stale surfaces.
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
        glDepthMask(GL_FALSE);
      }
      for (const std::uint32_t id : mesh_order_) {
        const auto it = mesh_layers_.find(id);
        if (it == mesh_layers_.end()) continue;
        const auto& m = it->second;
        if (!m.visible || m.index_count == 0 || m.vao == 0) continue;
        if ((m.opacity < 0.99f) != translucent_pass) continue;

        glUniform1i(u_use_solid, m.use_solid_color ? 1 : 0);
        glUniform3f(u_solid, m.solid_color.x(), m.solid_color.y(), m.solid_color.z());
        glUniform1f(u_alpha, m.opacity);

        glBindVertexArray(m.vao);
        if (m.wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(m.index_count), GL_UNSIGNED_INT, nullptr);
        if (m.wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        rendered_triangles += (m.index_count / 3u);
      }
      glBindVertexArray(0);
      if (translucent_pass) {
        glDepthMask(GL_TRUE);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDisable(GL_BLEND);
      }
    };

    drawMeshPass(false);
    drawMeshPass(true);
  }

  // Pass 3.5: Terrain-draped autonomous path ribbons (Tesla strip + chevrons, wheel tracks, neon, dashed).
  if (ribbon_vertex_count_ > 0 && ribbon_vao_ != 0 && prog_ribbon_ != 0) {
    glUseProgram(prog_ribbon_);
    glUniformMatrix4fv(uloc_.ribbon_mvp, 1, GL_FALSE, vp.data());
    glUniform1i(uloc_.ribbon_style, static_cast<int>(path_render_style_));
    glEnable(GL_BLEND);
    // Preserve opaque destination alpha=1.0 on Wayland RGBA8 subsurfaces.
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
    glDepthMask(GL_FALSE);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(-2.0f, -2.0f);
    glBindVertexArray(ribbon_vao_);
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(ribbon_vertex_count_));
    glBindVertexArray(0);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_BLEND);
  }

  // Pass 3.75: Solid shaded 3D animated vehicle mesh along active route replay.
  if (veh_index_count_ > 0 && veh_vao_ != 0 && prog_mesh_ != 0) {
    glUseProgram(prog_mesh_);
    glUniformMatrix4fv(uloc_.mesh_view, 1, GL_FALSE, view.data());
    glUniformMatrix4fv(uloc_.mesh_proj, 1, GL_FALSE, proj.data());
    glUniform1i(uloc_.mesh_use_solid, 0);
    glUniform3f(uloc_.mesh_solid, 1.0f, 1.0f, 1.0f);
    glUniform1f(uloc_.mesh_alpha, 1.0f);
    glBindVertexArray(veh_vao_);
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(veh_index_count_), GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
  }

  // Pass 3.8: Translucent alpha-blended point cloud layers (e.g. z-elevation colored clouds without EDL blackening,
  // allowing underlying trajectories and 3D swept volumes to shine clearly through overhanging tree canopy).
  bool any_translucent_cloud = false;
  for (const std::uint32_t id : cloud_order_) {
    const auto it = cloud_layers_.find(id);
    if (it != cloud_layers_.end() && it->second.visible && it->second.point_count > 0 &&
        it->second.vao != 0 && it->second.opacity < 0.99f) {
      any_translucent_cloud = true;
      break;
    }
  }
  if (any_translucent_cloud) {
    glUseProgram(prog_point_);
    glUniformMatrix4fv(u_view, 1, GL_FALSE, view.data());
    glUniformMatrix4fv(u_proj, 1, GL_FALSE, proj.data());
    glUniform1f(u_vh, static_cast<float>(fb_h));
    glUniform1i(u_att, attenuate_size_ ? 1 : 0);
    glUniform1i(u_rnd, 1);

    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);

    for (const std::uint32_t id : cloud_order_) {
      const auto it = cloud_layers_.find(id);
      if (it == cloud_layers_.end()) continue;
      const auto& layer = it->second;
      if (!layer.visible || layer.point_count == 0 || layer.vao == 0 || layer.opacity >= 0.99f) {
        continue;
      }
      const int eff_mode = (layer.color_mode_override >= 0) ? layer.color_mode_override : color_mode_;
      const bool band_remap =
          (layer.scalar_filter_mode == 1) && (layer.scalar_filter_max > layer.scalar_filter_min + 1e-4f);
      glUniform1f(u_psz, point_size_ * layer.point_size_scale * static_cast<float>(dpr));
      glUniform1i(u_cmode, eff_mode);
      glUniform3f(u_tint, layer.tint.x(), layer.tint.y(), layer.tint.z());
      glUniform1f(u_zmin, layer.z_min);
      glUniform1f(u_zmax, layer.z_max);
      glUniform1f(u_smin, band_remap ? layer.scalar_filter_min : layer.scalar_min);
      glUniform1f(u_smax, band_remap ? layer.scalar_filter_max : layer.scalar_max);
      glUniform1i(u_sfmode, layer.scalar_filter_mode);
      glUniform1f(u_sfmin, layer.scalar_filter_min);
      glUniform1f(u_sfmax, layer.scalar_filter_max);
      glUniform1f(u_palpha, layer.opacity);

      glBindVertexArray(layer.vao);
      glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(layer.point_count));
      rendered_points += layer.point_count;
    }

    glBindVertexArray(0);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_BLEND);
  }

  // Pass 4: 3D Overlay lines (OpenGL 3.3 Core strictly permits line width 1.0).
  if (line_vertex_count_ > 0 && line_vao_ != 0) {
    glUseProgram(prog_line_);
    glUniformMatrix4fv(uloc_.line_mvp, 1, GL_FALSE, vp.data());
    glLineWidth(1.0f);
    glBindVertexArray(line_vao_);
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(line_vertex_count_));
    glBindVertexArray(0);
  }

  glUseProgram(0);

  std::size_t total_vram = gpu_cache_bytes_;
  for (const auto& kv : cloud_layers_) total_vram += kv.second.byte_size;
  for (const auto& kv : mesh_layers_) total_vram += kv.second.byte_size;

  const std::int64_t now_ms = QDateTime::currentMSecsSinceEpoch();
  ++fps_frame_accum_;
  if (last_fps_ms_ == 0) {
    last_fps_ms_ = now_ms;
  } else if (now_ms - last_fps_ms_ >= 400) {
    measured_fps_ = 1000.0 * static_cast<double>(fps_frame_accum_) /
                    static_cast<double>(now_ms - last_fps_ms_);
    fps_frame_accum_ = 0;
    last_fps_ms_ = now_ms;
  }

  if (now_ms - last_stats_emit_ms_ >= 180 || !is_interacting_) {
    last_stats_emit_ms_ = now_ms;
    ViewportStats stats;
    stats.rendered_points = rendered_points;
    stats.rendered_triangles = rendered_triangles;
    stats.visible_nodes = visible_nodes;
    stats.cached_nodes = gpu_cache_.size();
    stats.vram_mb = static_cast<double>(total_vram) / (1024.0 * 1024.0);
    stats.fps = measured_fps_;
    stats.refining = requested_any || is_interacting_;
    emit statsUpdated(stats);
  }
}

bool PointCloudViewport::computePickRay(
    float sx, float sy, Eigen::Vector3f& out_ro, Eigen::Vector3f& out_rd) const {
  const float w = static_cast<float>(std::max(1, width()));
  const float h = static_cast<float>(std::max(1, height()));
  const float ndc_x = (2.0f * (sx + 0.5f)) / w - 1.0f;
  const float ndc_y = 1.0f - (2.0f * (sy + 0.5f)) / h;
  const float aspect = w / h;
  const float f = 1.0f / std::tan(0.5f * cam_fov_deg_ * kPiF / 180.0f);

  // Build ray directly in camera view space to avoid float32 conditioning loss from proj.inverse().
  const Eigen::Vector3f eye = cameraPosition();
  const Eigen::Vector3f fwd = (cam_target_ - eye).normalized();
  Eigen::Vector3f right = fwd.cross(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
  if (right.norm() < 1e-5f) right = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
  else right.normalize();
  const Eigen::Vector3f up = right.cross(fwd);

  const Eigen::Vector3f dir = fwd + (ndc_x * aspect / f) * right + (ndc_y / f) * up;
  const float dlen = dir.norm();
  if (!std::isfinite(dlen) || dlen < 1e-6f) return false;
  out_ro = eye;
  out_rd = dir / dlen;
  return true;
}

namespace {

bool intersectRayAabb(
    const Eigen::Vector3f& ro,
    const Eigen::Vector3f& rd,
    const Eigen::Vector3f& bmin,
    const Eigen::Vector3f& bmax,
    float& out_tmin,
    float& out_tmax) {
  float tmin = -std::numeric_limits<float>::infinity();
  float tmax = std::numeric_limits<float>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    const float d = rd[axis];
    if (std::abs(d) < 1e-8f) {
      if (ro[axis] < bmin[axis] || ro[axis] > bmax[axis]) return false;
    } else {
      float t1 = (bmin[axis] - ro[axis]) / d;
      float t2 = (bmax[axis] - ro[axis]) / d;
      if (t1 > t2) std::swap(t1, t2);
      tmin = std::max(tmin, t1);
      tmax = std::min(tmax, t2);
      if (tmin > tmax) return false;
    }
  }
  if (tmax < 0.05f) return false;
  out_tmin = std::max(0.05f, tmin);
  out_tmax = tmax;
  return true;
}

}  // namespace

bool PointCloudViewport::raycastVisibleMeshes(
    const Eigen::Vector3f& ro, const Eigen::Vector3f& rd,
    Eigen::Vector3f& out_pt, float& out_t) const {
  float best_t = std::numeric_limits<float>::infinity();
  bool hit = false;

  for (const std::uint32_t id : mesh_order_) {
    const auto it = mesh_layers_.find(id);
    if (it == mesh_layers_.end()) continue;
    const auto& layer = it->second;
    if (!layer.visible || !layer.has_bounds) continue;
    const auto& verts = layer.mesh.vertices;
    const auto& inds = layer.mesh.indices;
    if (verts.empty() || inds.size() < 3u) continue;

    float box_t0 = 0.0f, box_t1 = 0.0f;
    if (!intersectRayAabb(ro, rd, layer.bmin, layer.bmax, box_t0, box_t1)) continue;
    if (box_t0 >= best_t) continue;

    const std::size_t n_tris = inds.size() / 3u;
    const std::size_t nv = verts.size();
    for (std::size_t ti = 0; ti < n_tris; ++ti) {
      const std::uint32_t i0 = inds[ti * 3u + 0u];
      const std::uint32_t i1 = inds[ti * 3u + 1u];
      const std::uint32_t i2 = inds[ti * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

      const Eigen::Vector3f& v0 = verts[i0];
      const Eigen::Vector3f e1 = verts[i1] - v0;
      const Eigen::Vector3f e2 = verts[i2] - v0;
      const Eigen::Vector3f pvec = rd.cross(e2);
      const float det = e1.dot(pvec);
      if (std::abs(det) < 1e-8f) continue;

      const float inv_det = 1.0f / det;
      const Eigen::Vector3f tvec = ro - v0;
      const float u = tvec.dot(pvec) * inv_det;
      if (u < -1e-5f || u > 1.0f + 1e-5f) continue;

      const Eigen::Vector3f qvec = tvec.cross(e1);
      const float v = rd.dot(qvec) * inv_det;
      if (v < -1e-5f || u + v > 1.0f + 1e-5f) continue;

      const float t = e2.dot(qvec) * inv_det;
      if (t > 0.05f && t < best_t) {
        best_t = t;
        hit = true;
      }
    }
  }

  if (hit) {
    out_t = best_t;
    out_pt = ro + best_t * rd;
    return true;
  }
  return false;
}

bool PointCloudViewport::raycastGroundSurface(
    const Eigen::Vector3f& ro, const Eigen::Vector3f& rd,
    Eigen::Vector3f& out_pt, float& out_t) const {
  if (!has_ground_surface_query_ || !ground_surface_query_) return false;

  const Eigen::Vector3f pad(0.5f, 0.5f, 2.5f);
  float t0 = 0.0f, t1 = 0.0f;
  if (!intersectRayAabb(ro, rd, ground_surface_bmin_ - pad, ground_surface_bmax_ + pad, t0, t1)) {
    return false;
  }

  const float span = std::max(0.1f, t1 - t0);
  const float dt = std::clamp(span / 320.0f, 0.12f, 0.75f);
  const int steps = std::max(2, static_cast<int>(std::ceil(span / dt)));

  bool has_prev = false;
  float t_prev = t0;
  double h_prev = 0.0;

  bool has_near = false;
  float near_t = 0.0f;
  double near_abs_h = 0.40;
  double near_zg = 0.0;

  for (int i = 0; i <= steps; ++i) {
    const float t = std::min(t1, t0 + static_cast<float>(i) * dt);
    const Eigen::Vector3f p = ro + t * rd;
    double zg = 0.0;
    if (!ground_surface_query_(static_cast<double>(p.x()), static_cast<double>(p.y()), zg) ||
        !std::isfinite(zg)) {
      has_prev = false;
      continue;
    }
    const double h = static_cast<double>(p.z()) - zg;

    if (has_prev && h_prev >= 0.0 && h <= 0.0) {
      float lo = t_prev;
      float hi = t;
      double zg_mid = zg;
      for (int it = 0; it < 14; ++it) {
        const float mid = 0.5f * (lo + hi);
        const Eigen::Vector3f pm = ro + mid * rd;
        double zm = 0.0;
        if (!ground_surface_query_(static_cast<double>(pm.x()), static_cast<double>(pm.y()), zm) ||
            !std::isfinite(zm)) {
          break;
        }
        zg_mid = zm;
        if (static_cast<double>(pm.z()) >= zm) lo = mid;
        else hi = mid;
      }
      const float th = 0.5f * (lo + hi);
      const Eigen::Vector3f ph = ro + th * rd;
      double zf = zg_mid;
      ground_surface_query_(static_cast<double>(ph.x()), static_cast<double>(ph.y()), zf);
      out_t = th;
      out_pt = Eigen::Vector3f(ph.x(), ph.y(), static_cast<float>(std::isfinite(zf) ? zf : ph.z()));
      return true;
    }

    if (std::abs(h) < near_abs_h) {
      has_near = true;
      near_abs_h = std::abs(h);
      near_t = t;
      near_zg = zg;
    }
    has_prev = true;
    t_prev = t;
    h_prev = h;
  }

  if (has_near) {
    const Eigen::Vector3f ph = ro + near_t * rd;
    out_t = near_t;
    out_pt = Eigen::Vector3f(ph.x(), ph.y(), static_cast<float>(near_zg));
    return true;
  }
  return false;
}

bool PointCloudViewport::readPointCloudDepthAt(
    float sx, float sy, int logical_half_radius,
    Eigen::Vector3f& out_pt, float& out_t, float& out_px_dist) {
  if (!gl_ready_ || context() == nullptr || edl_fbo_ == 0 || fbo_w_ <= 0 || fbo_h_ <= 0) {
    return false;
  }
  const float w = static_cast<float>(std::max(1, width()));
  const float h = static_cast<float>(std::max(1, height()));
  const float u = std::clamp((sx + 0.5f) / w, 0.0f, 1.0f);
  const float v_top = std::clamp((sy + 0.5f) / h, 0.0f, 1.0f);

  const int px = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(fbo_w_))), 0, fbo_w_ - 1);
  const int py = std::clamp(
      static_cast<int>(std::floor((1.0f - v_top) * static_cast<float>(fbo_h_))), 0, fbo_h_ - 1);

  const float scale_px = static_cast<float>(fbo_h_) / h;
  const int kHalf = std::max(1, static_cast<int>(std::round(logical_half_radius * scale_px)));
  const int x0 = std::max(0, px - kHalf);
  const int y0 = std::max(0, py - kHalf);
  const int x1 = std::min(fbo_w_ - 1, px + kHalf);
  const int y1 = std::min(fbo_h_ - 1, py + kHalf);
  const int rw = x1 - x0 + 1;
  const int rh = y1 - y0 + 1;

  std::vector<float> patch(static_cast<std::size_t>(rw * rh), -1000.0f);
  makeCurrent();
  glBindFramebuffer(GL_READ_FRAMEBUFFER, edl_fbo_);
  glReadBuffer(GL_COLOR_ATTACHMENT1);
  glReadPixels(x0, y0, rw, rh, GL_RED, GL_FLOAT, patch.data());
  glReadBuffer(GL_COLOR_ATTACHMENT0);
  glBindFramebuffer(GL_READ_FRAMEBUFFER, defaultFramebufferObject());
  doneCurrent();

  float best_log_d = 1e9f;
  int best_r2 = 100000000;
  int best_hx = px;
  int best_hy = py;
  bool hit = false;
  for (int j = 0; j < rh; ++j) {
    for (int i = 0; i < rw; ++i) {
      const float ld = patch[static_cast<std::size_t>(j * rw + i)];
      if (ld <= -500.0f || !std::isfinite(ld)) continue;
      const int hx = x0 + i;
      const int hy = y0 + j;
      const int r2 = (hx - px) * (hx - px) + (hy - py) * (hy - py);
      if (!hit || r2 < best_r2 || (r2 == best_r2 && ld < best_log_d)) {
        hit = true;
        best_r2 = r2;
        best_log_d = ld;
        best_hx = hx;
        best_hy = hy;
      }
    }
  }
  if (!hit) return false;

  const float ndc_x = (2.0f * (static_cast<float>(best_hx) + 0.5f)) / static_cast<float>(fbo_w_) - 1.0f;
  const float ndc_y = (2.0f * (static_cast<float>(best_hy) + 0.5f)) / static_cast<float>(fbo_h_) - 1.0f;
  const float f = 1.0f / std::tan(0.5f * cam_fov_deg_ * kPiF / 180.0f);
  const float aspect = w / h;
  const float d_eye = std::exp2(best_log_d);
  const Eigen::Vector4f p_view(
      ndc_x * d_eye * aspect / f,
      ndc_y * d_eye / f,
      -d_eye,
      1.0f);
  const Eigen::Vector4f p_world = computeViewMatrix().inverse() * p_view;
  out_pt = p_world.head<3>();
  out_t = (out_pt - cameraPosition()).norm();
  out_px_dist = std::sqrt(static_cast<float>(best_r2)) / std::max(1.0f, scale_px);
  return true;
}

bool PointCloudViewport::pickPointFromScreen(
    float sx, float sy, Eigen::Vector3f& out_pt, bool prefer_ground) {
  Eigen::Vector3f ro, rd;
  if (!computePickRay(sx, sy, ro, rd)) return false;

  // Stage 1: When dropping Start/Goal cones and a fitted RisingPlaneResult ground surface exists,
  // intersect the exact camera ray with the continuous ground surface first. This hits the exact
  // clicked road pixel even when ground clouds are hidden (post-NoGo) or under tree canopy.
  Eigen::Vector3f surf_pt = Eigen::Vector3f::Zero();
  float surf_t = std::numeric_limits<float>::infinity();
  const bool hit_surf = raycastGroundSurface(ro, rd, surf_pt, surf_t);
  if (prefer_ground && hit_surf) {
    out_pt = surf_pt;
    return true;
  }

  // Stage 2: Exact raycast against all visible surface meshes (opaque & translucent RigidTiles,
  // BlendedGround, NoGo, Mesh25D, Poisson3D) + tight GPU point cloud readback (3 logical px).
  Eigen::Vector3f mesh_pt = Eigen::Vector3f::Zero();
  float mesh_t = std::numeric_limits<float>::infinity();
  const bool hit_mesh = raycastVisibleMeshes(ro, rd, mesh_pt, mesh_t);

  Eigen::Vector3f cloud_pt = Eigen::Vector3f::Zero();
  float cloud_t = std::numeric_limits<float>::infinity();
  float cloud_px = 1e9f;
  const bool hit_cloud_tight = readPointCloudDepthAt(sx, sy, 3, cloud_pt, cloud_t, cloud_px);

  if (hit_mesh && hit_cloud_tight) {
    // If both mesh and tight point splat hit, prefer the closer visible surface (favoring exact
    // r=0 mesh hit over an off-center splat when prefer_ground is enabled).
    if (prefer_ground && cloud_px > 1.5f) {
      out_pt = mesh_pt;
    } else {
      out_pt = (cloud_t < mesh_t - 0.05f) ? cloud_pt : mesh_pt;
    }
    return true;
  }
  if (hit_mesh) {
    out_pt = mesh_pt;
    return true;
  }
  if (hit_cloud_tight) {
    out_pt = cloud_pt;
    return true;
  }
  if (hit_surf) {
    out_pt = surf_pt;
    return true;
  }

  // Stage 3: Wider point-cloud search (9 logical px) for sparse raw point clouds with no mesh.
  if (readPointCloudDepthAt(sx, sy, 9, cloud_pt, cloud_t, cloud_px)) {
    out_pt = cloud_pt;
    return true;
  }

  // Stage 4: Empty-sky fallback — intersect horizontal plane at cam_target_.z() (current focal
  // terrain height, NOT scene_min_.z() which may lie 20 m below the road due to outliers/valleys).
  const float z_plane = cam_target_.z();
  if (std::abs(rd.z()) >= 1e-5f) {
    const float t = (z_plane - ro.z()) / rd.z();
    if (t > 0.05f) {
      out_pt = ro + t * rd;
      return true;
    }
  }

  // Secondary fallback (when looking horizontally/upward over empty sky): camera-facing plane through cam_target_.
  const Eigen::Vector3f fwd = (cam_target_ - cameraPosition()).normalized();
  const float denom = rd.dot(fwd);
  if (std::abs(denom) > 1e-5f) {
    const float t = (cam_target_ - ro).dot(fwd) / denom;
    if (t > 0.5f) {
      out_pt = ro + t * rd;
      return true;
    }
  }
  return false;
}

void PointCloudViewport::mousePressEvent(QMouseEvent* event) {
  // Note: Do NOT call requestActivate() on an embedded QOpenGLWindow under Wayland,
  // because activating the child subsurface splits wl_keyboard focus away from QMainWindow.
  hover_mouse_pos_ = event->pos();
  has_hover_mouse_ = true;
  const bool explicit_pick = (pick_mode_ != ViewportPickMode::None && event->button() == Qt::LeftButton);
  const bool modifier_pick = (event->button() == Qt::LeftButton &&
                              (event->modifiers() & (Qt::ShiftModifier | Qt::ControlModifier)));
  if (explicit_pick || modifier_pick) {
    Eigen::Vector3f pt;
    const QPointF lp = event->localPos();
    if (pickPointFromScreen(static_cast<float>(lp.x()), static_cast<float>(lp.y()), pt, true)) {
      const bool is_goal = explicit_pick
                               ? (pick_mode_ == ViewportPickMode::PickGoalCone)
                               : ((event->modifiers() & Qt::ControlModifier) != 0);
      hover_pick_valid_ = false;
      lines_dirty_ = true;
      emit pointPicked(is_goal, pt.x(), pt.y(), pt.z());
    }
    return;
  }
  last_mouse_pos_ = event->pos();
  active_button_ = event->button();
  is_interacting_ = true;
}

void PointCloudViewport::mouseMoveEvent(QMouseEvent* event) {
  hover_mouse_pos_ = event->pos();
  has_hover_mouse_ = true;
  const QPoint delta = event->pos() - last_mouse_pos_;
  last_mouse_pos_ = event->pos();

  if (active_button_ == Qt::NoButton && pick_mode_ != ViewportPickMode::None) {
    Eigen::Vector3f ro, rd, hp;
    float ht = 0.0f;
    const QPointF lp = event->localPos();
    bool ok = false;
    if (computePickRay(static_cast<float>(lp.x()), static_cast<float>(lp.y()), ro, rd)) {
      if (raycastGroundSurface(ro, rd, hp, ht)) {
        ok = true;
      } else if (raycastVisibleMeshes(ro, rd, hp, ht)) {
        ok = true;
      } else if (std::abs(rd.z()) >= 1e-5f) {
        const float t = (cam_target_.z() - ro.z()) / rd.z();
        if (t > 0.05f) {
          hp = ro + t * rd;
          ok = true;
        }
      }
    }
    if (ok) {
      hover_pick_valid_ = true;
      hover_pick_pos_ = hp;
      lines_dirty_ = true;
      update();
    } else if (hover_pick_valid_) {
      hover_pick_valid_ = false;
      lines_dirty_ = true;
      update();
    }
    return;
  }

  if (active_button_ == Qt::LeftButton) {
    cam_yaw_rad_ -= static_cast<float>(delta.x()) * 0.0075f;
    cam_pitch_rad_ = std::clamp(
        cam_pitch_rad_ + static_cast<float>(delta.y()) * 0.0075f, -1.54f, 1.54f);
    is_interacting_ = true;
    idle_timer_.start();
    update();
  } else if (active_button_ == Qt::RightButton || active_button_ == Qt::MiddleButton) {
    const Eigen::Vector3f eye = cameraPosition();
    const Eigen::Vector3f f = (cam_target_ - eye).normalized();
    Eigen::Vector3f right = f.cross(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
    if (right.norm() < 1e-5f) right = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
    else right.normalize();
    const Eigen::Vector3f up = right.cross(f);
    const float pan_scale = cam_distance_ * 0.0014f;
    cam_target_ -= right * (static_cast<float>(delta.x()) * pan_scale);
    cam_target_ += up * (static_cast<float>(delta.y()) * pan_scale);
    is_interacting_ = true;
    idle_timer_.start();
    update();
  }
}

void PointCloudViewport::mouseReleaseEvent(QMouseEvent* event) {
  Q_UNUSED(event);
  active_button_ = Qt::NoButton;
  idle_timer_.start();
}

void PointCloudViewport::wheelEvent(QWheelEvent* event) {
  hover_mouse_pos_ = event->position().toPoint();
  has_hover_mouse_ = true;
  const float steps = static_cast<float>(event->angleDelta().y()) / 120.0f;
  const float factor = std::pow(0.86f, steps);
  cam_distance_ = std::clamp(cam_distance_ * factor, 1.0f, 8000.0f);
  is_interacting_ = true;
  idle_timer_.start();
  update();
}

void PointCloudViewport::keyPressEvent(QKeyEvent* event) {
  const Qt::KeyboardModifiers mods =
      event->modifiers() & (Qt::ControlModifier | Qt::AltModifier | Qt::MetaModifier | Qt::ShiftModifier);
  if (event->key() == Qt::Key_F && mods == Qt::NoModifier) {
    focusPivotUnderCursor();
  } else if (event->key() == Qt::Key_R && mods == Qt::NoModifier) {
    resetCameraToBounds();
  } else if (event->key() == Qt::Key_1 && mods == Qt::NoModifier) {
    setCameraIsometric();
  } else if (event->key() == Qt::Key_2 && mods == Qt::NoModifier) {
    setCameraTopDown();
  } else if (event->key() == Qt::Key_3 && mods == Qt::NoModifier) {
    setCameraSide();
  } else {
    QOpenGLWidget::keyPressEvent(event);
  }
}

void PointCloudViewport::leaveEvent(QEvent* event) {
  has_hover_mouse_ = false;
  if (hover_pick_valid_) {
    hover_pick_valid_ = false;
    lines_dirty_ = true;
    update();
  }
  QOpenGLWidget::leaveEvent(event);
}

}  // namespace tkp::studio
