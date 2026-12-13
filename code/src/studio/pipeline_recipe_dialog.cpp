#include "tkp/studio/pipeline_recipe_dialog.hpp"

#include <QContextMenuEvent>
#include <QDrag>
#include <QDragEnterEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QKeyEvent>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <QResizeEvent>
#include <QScreen>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace tkp::studio {

namespace {

constexpr double kBlockW = 204.0;
constexpr double kBlockHeaderH = 26.0;
constexpr double kPortRowH = 21.0;
constexpr double kBlockFootH = 18.0;
constexpr double kCornerR = 9.0;
constexpr double kGridSnap = 10.0;
constexpr double kMinZoom = 0.25;
constexpr double kMaxZoom = 4.00;
constexpr double kPiD = 3.14159265358979323846;

QFont makePortLabelFont(const QFont& base) {
  QFont f = base;
  f.setBold(false);
  f.setPixelSize(10);
  f.setHintingPreference(QFont::PreferNoHinting);
  return f;
}

QDoubleSpinBox* mkDbl(double mn, double mx, double val, double step, int dec = 2) {
  auto* s = new QDoubleSpinBox();
  s->setRange(mn, mx);
  s->setSingleStep(step);
  s->setDecimals(dec);
  s->setValue(val);
  return s;
}

QSpinBox* mkInt(int mn, int mx, int val, int step = 1) {
  auto* s = new QSpinBox();
  s->setRange(mn, mx);
  s->setSingleStep(step);
  s->setValue(val);
  return s;
}

int pageIndexForOp(const std::string& op) {
  if (op == "roi") return 1;
  if (op == "voxel") return 2;
  if (op == "rising_planes") return 3;
  if (op == "height_band") return 4;
  if (op == "nogo") return 5;
  if (op == "planning") return 6;
  return 0;
}

QColor colorForPortType(PortDataType t) {
  switch (t) {
    case PortDataType::Octree: return QColor(92, 130, 198);        // Slate Blue
    case PortDataType::PointCloud: return QColor(24, 174, 214);    // Bright Cyan
    case PortDataType::GroundSurface: return QColor(34, 178, 108); // Emerald
    case PortDataType::NoGoMap: return QColor(232, 92, 62);        // Crimson Orange
    case PortDataType::Mesh: return QColor(154, 104, 224);         // Violet
    case PortDataType::PlanRun: return QColor(62, 126, 242);       // Electric Blue
  }
  return QColor(140, 148, 160);
}

QColor colorForCategory(const std::string& cat) {
  if (cat == "Source") return QColor(58, 104, 164);
  if (cat == "Preprocess") return QColor(32, 136, 148);
  if (cat == "Terrain") return QColor(34, 142, 92);
  if (cat == "Obstacles") return QColor(196, 78, 52);
  if (cat == "Planning") return QColor(54, 98, 206);
  return QColor(96, 104, 118);
}

QPixmap makeColorDotIcon(const QColor& col, int sz = 12) {
  QPixmap pm(sz, sz);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);
  p.setPen(QPen(col.darker(135), 1.2));
  p.setBrush(col);
  p.drawRoundedRect(1, 1, sz - 2, sz - 2, 3, 3);
  return pm;
}

PipelineCanvasWidget::PortSide oppositeSide(PipelineCanvasWidget::PortSide s) {
  using S = PipelineCanvasWidget::PortSide;
  switch (s) {
    case S::Left: return S::Right;
    case S::Right: return S::Left;
    case S::Top: return S::Bottom;
    case S::Bottom: return S::Top;
  }
  return S::Right;
}

// Clockwise arc-length parameterization of a rounded rectangle boundary (corner radius R).
// Returns the exact perimeter point, its unit outward normal, and whether s has wrapped
// onto a rounded corner arc or adjacent edge relative to the home edge.
struct PerimeterSample {
  QPointF pos;
  QPointF normal;
  bool on_corner_or_other_edge = false;
};

struct RoundedRectMetric {
  double x = 0.0;
  double y = 0.0;
  double w = 0.0;
  double h = 0.0;
  double r = 0.0;
  double l_top = 0.0;
  double l_right = 0.0;
  double l_bot = 0.0;
  double l_left = 0.0;
  double l_arc = 0.0;
  double perim = 1.0;

  static RoundedRectMetric fromRect(const QRectF& rect, double radius) {
    RoundedRectMetric m;
    m.x = rect.left();
    m.y = rect.top();
    m.w = std::max(4.0, rect.width());
    m.h = std::max(4.0, rect.height());
    m.r = std::clamp(radius, 1.0, std::min(m.w, m.h) * 0.45);
    m.l_top = std::max(0.0, m.w - 2.0 * m.r);
    m.l_right = std::max(0.0, m.h - 2.0 * m.r);
    m.l_bot = m.l_top;
    m.l_left = m.l_right;
    m.l_arc = 0.5 * kPiD * m.r;
    m.perim = std::max(1.0, m.l_top + m.l_right + m.l_bot + m.l_left + 4.0 * m.l_arc);
    return m;
  }

  double sideStart(PipelineCanvasWidget::PortSide side) const {
    using S = PipelineCanvasWidget::PortSide;
    switch (side) {
      case S::Top: return 0.0;
      case S::Right: return l_top + l_arc;
      case S::Bottom: return l_top + l_right + 2.0 * l_arc;
      case S::Left: return l_top + l_right + l_bot + 3.0 * l_arc;
    }
    return 0.0;
  }

  double sideLength(PipelineCanvasWidget::PortSide side) const {
    using S = PipelineCanvasWidget::PortSide;
    return (side == S::Top || side == S::Bottom) ? l_top : l_right;
  }

  double sideMid(PipelineCanvasWidget::PortSide side) const {
    return sideStart(side) + 0.5 * sideLength(side);
  }

  PerimeterSample sample(double s_raw, PipelineCanvasWidget::PortSide home_side) const {
    double s = std::fmod(s_raw, perim);
    if (s < 0.0) s += perim;

    const double home_s0 = sideStart(home_side);
    const double home_s1 = home_s0 + sideLength(home_side);
    const bool inside_straight = (s >= home_s0 - 1e-6 && s <= home_s1 + 1e-6);

    PerimeterSample out;
    out.on_corner_or_other_edge = !inside_straight;

    double cursor = 0.0;
    // 0: Top straight
    if (s < cursor + l_top) {
      const double u = s - cursor;
      out.pos = QPointF(x + r + u, y);
      out.normal = QPointF(0.0, -1.0);
      return out;
    }
    cursor += l_top;
    // 1: Top-Right corner arc (-pi/2 -> 0)
    if (s < cursor + l_arc) {
      const double th = -0.5 * kPiD + (s - cursor) / r;
      out.pos = QPointF(x + w - r + r * std::cos(th), y + r + r * std::sin(th));
      out.normal = QPointF(std::cos(th), std::sin(th));
      return out;
    }
    cursor += l_arc;
    // 2: Right straight
    if (s < cursor + l_right) {
      const double u = s - cursor;
      out.pos = QPointF(x + w, y + r + u);
      out.normal = QPointF(1.0, 0.0);
      return out;
    }
    cursor += l_right;
    // 3: Bottom-Right corner arc (0 -> pi/2)
    if (s < cursor + l_arc) {
      const double th = (s - cursor) / r;
      out.pos = QPointF(x + w - r + r * std::cos(th), y + h - r + r * std::sin(th));
      out.normal = QPointF(std::cos(th), std::sin(th));
      return out;
    }
    cursor += l_arc;
    // 4: Bottom straight
    if (s < cursor + l_bot) {
      const double u = s - cursor;
      out.pos = QPointF(x + w - r - u, y + h);
      out.normal = QPointF(0.0, 1.0);
      return out;
    }
    cursor += l_bot;
    // 5: Bottom-Left corner arc (pi/2 -> pi)
    if (s < cursor + l_arc) {
      const double th = 0.5 * kPiD + (s - cursor) / r;
      out.pos = QPointF(x + r + r * std::cos(th), y + h - r + r * std::sin(th));
      out.normal = QPointF(std::cos(th), std::sin(th));
      return out;
    }
    cursor += l_arc;
    // 6: Left straight
    if (s < cursor + l_left) {
      const double u = s - cursor;
      out.pos = QPointF(x, y + h - r - u);
      out.normal = QPointF(-1.0, 0.0);
      return out;
    }
    cursor += l_left;
    // 7: Top-Left corner arc (pi -> 3pi/2)
    const double th = kPiD + (s - cursor) / r;
    out.pos = QPointF(x + r + r * std::cos(th), y + r + r * std::sin(th));
    out.normal = QPointF(std::cos(th), std::sin(th));
    return out;
  }
};

QPainterPath makeBezierWire(
    const QPointF& a, const QPointF& n_a, const QPointF& b, const QPointF& n_b) {
  const double dist = std::hypot(b.x() - a.x(), b.y() - a.y());
  const double handle = std::clamp(0.45 * dist, 28.0, 145.0);
  const QPointF c1 = a + handle * n_a;
  const QPointF c2 = b + handle * n_b;
  QPainterPath path(a);
  path.cubicTo(c1, c2, b);
  return path;
}

// Analytical cubic Bézier tension energy: combines chord length, exit/entry tangent alignment
// with outward port normals, and closed-form second-derivative bending energy int |B''(t)|^2 dt.
double computeWireTension(
    const QPointF& a, const QPointF& n_a, const QPointF& b, const QPointF& n_b) {
  const double dx = b.x() - a.x();
  const double dy = b.y() - a.y();
  const double dist = std::hypot(dx, dy);
  const double inv_d = (dist > 1e-4) ? (1.0 / dist) : 0.0;
  const double ux = dx * inv_d;
  const double uy = dy * inv_d;

  const double dot_out = n_a.x() * ux + n_a.y() * uy;
  const double dot_in = -(n_b.x() * ux + n_b.y() * uy);

  const double handle = std::clamp(0.45 * dist, 28.0, 145.0);
  const QPointF c1 = a + handle * n_a;
  const QPointF c2 = b + handle * n_b;
  const QPointF A = c2 - 2.0 * c1 + a;
  const QPointF B = b - 2.0 * c2 + c1;
  const double bend_sq =
      (A.x() * A.x() + A.y() * A.y()) +
      (A.x() * B.x() + A.y() * B.y()) +
      (B.x() * B.x() + B.y() * B.y());
  const double bend_norm = std::sqrt(std::max(0.0, bend_sq));

  return dist + 165.0 * (1.0 - dot_out) + 165.0 * (1.0 - dot_in) + 0.35 * bend_norm;
}

double distanceToWire(
    const QPointF& pt, const QPointF& a, const QPointF& n_a, const QPointF& b, const QPointF& n_b) {
  const QPainterPath path = makeBezierWire(a, n_a, b, n_b);
  double best = 1e9;
  constexpr int kSamples = 24;
  for (int i = 0; i <= kSamples; ++i) {
    const QPointF q = path.pointAtPercent(static_cast<double>(i) / static_cast<double>(kSamples));
    const double d = std::hypot(pt.x() - q.x(), pt.y() - q.y());
    if (d < best) best = d;
  }
  return best;
}

double snapGrid(double v) {
  return std::round(v / kGridSnap) * kGridSnap;
}

}  // namespace

// ============================================================================
// DraggableBlockList
// ============================================================================

DraggableBlockList::DraggableBlockList(QWidget* parent) : QListWidget(parent) {
  setDragEnabled(true);
  setSelectionMode(QAbstractItemView::SingleSelection);
  setSpacing(3);
  setMouseTracking(true);
}

void DraggableBlockList::startDrag(Qt::DropActions /*supportedActions*/) {
  auto* item = currentItem();
  if (!item) return;
  const QString op_key = item->data(Qt::UserRole).toString();
  if (op_key.isEmpty()) return;

  auto* mime = new QMimeData();
  mime->setData(kMimeType, op_key.toUtf8());
  mime->setText(op_key);

  auto* drag = new QDrag(this);
  drag->setMimeData(mime);

  // Render a crisp miniature Simulink block drag ghost.
  const auto* spec = RecipeStore::findOperationSpec(op_key.toStdString());
  const QColor hdr = spec ? colorForCategory(spec->category) : QColor(64, 110, 178);
  QPixmap pm(176, 44);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);
  p.setPen(QPen(hdr.darker(120), 1.5));
  p.setBrush(QColor(248, 250, 254, 232));
  p.drawRoundedRect(1, 1, 174, 42, 6, 6);
  p.setBrush(hdr);
  p.setPen(Qt::NoPen);
  p.drawRoundedRect(2, 2, 172, 18, 5, 5);
  p.setPen(Qt::white);
  QFont f = p.font();
  f.setPointSize(8);
  f.setBold(true);
  p.setFont(f);
  p.drawText(QRect(8, 2, 160, 18), Qt::AlignVCenter | Qt::AlignLeft,
             QString::fromStdString(RecipeStore::stepShortTitle(op_key.toStdString())));
  p.setPen(QColor(52, 62, 76));
  f.setBold(false);
  f.setPointSize(7);
  p.setFont(f);
  p.drawText(QRect(8, 22, 160, 18), Qt::AlignVCenter | Qt::AlignLeft,
             QString::fromUtf8(RecipeStore::formatPortSignature(op_key.toStdString()).c_str()));
  p.end();

  drag->setPixmap(pm);
  drag->setHotSpot(QPoint(88, 22));
  drag->exec(Qt::CopyAction);
}

// ============================================================================
// PipelineCanvasWidget (MATLAB Simulink-style interactive block canvas)
// ============================================================================

PipelineCanvasWidget::PipelineCanvasWidget(QWidget* parent) : QWidget(parent) {
  setAcceptDrops(true);
  setMouseTracking(true);
  setFocusPolicy(Qt::StrongFocus);
  setMinimumSize(320, 260);
}

void PipelineCanvasWidget::setRecipe(
    PipelineRecipe* recipe, const PipelineValidationResult& validation) {
  recipe_ = recipe;
  validation_ = validation;
  if (!recipe_) {
    selected_node_id_ = -1;
    selected_wire_ = WireHit{};
    node_sides_.clear();
    port_placements_.clear();
  } else if (selected_node_id_ > 0) {
    bool found = false;
    for (const auto& st : recipe_->steps) {
      if (st.id == selected_node_id_) { found = true; break; }
    }
    if (!found) selected_node_id_ = -1;
  }
  recomputePortLayouts(/*reset_hysteresis=*/false);
  update();
}

void PipelineCanvasWidget::setSelectedNodeId(int node_id) {
  selected_node_id_ = node_id;
  if (node_id >= 0) selected_wire_ = WireHit{};
  update();
}

void PipelineCanvasWidget::resetView() {
  zoom_ = 1.0;
  pan_offset_ = QPointF(16.0, 16.0);
  scene_node_pos_ = QPointF(24.0, 36.0);
  recomputePortLayouts(/*reset_hysteresis=*/true);
  emit zoomChanged(zoom_);
  update();
}

void PipelineCanvasWidget::zoomHome() {
  zoom_ = 1.0;
  pan_offset_ = QPointF(16.0, 16.0);
  emit zoomChanged(zoom_);
  update();
}

void PipelineCanvasWidget::zoomAtScreenPoint(double new_zoom, const QPointF& anchor_screen) {
  const double clamped = std::clamp(new_zoom, kMinZoom, kMaxZoom);
  const QPointF w_anchor = screenToWorld(anchor_screen);
  zoom_ = clamped;
  pan_offset_ = anchor_screen - w_anchor * zoom_;
  emit zoomChanged(zoom_);
  update();
}

void PipelineCanvasWidget::zoomIn() {
  zoomAtScreenPoint(zoom_ * 1.20, QPointF(0.5 * width(), 0.5 * height()));
}

void PipelineCanvasWidget::zoomOut() {
  zoomAtScreenPoint(zoom_ / 1.20, QPointF(0.5 * width(), 0.5 * height()));
}

void PipelineCanvasWidget::fitToView(bool tight) {
  if (!recipe_) return;
  if (port_placements_.empty()) {
    recomputePortLayouts(/*reset_hysteresis=*/false);
  }
  auto accumulateNode = [&](int nid, QRectF& acc) {
    const QRectF r = nodeRectWorld(nid);
    if (!r.isNull()) acc = acc.isNull() ? r : acc.united(r);
    for (const auto& poly : portLabelPolygonsWorld(nid)) {
      const QRectF pr = poly.boundingRect();
      if (!pr.isNull()) acc = acc.isNull() ? pr : acc.united(pr);
    }
  };
  QRectF bounds;
  accumulateNode(0, bounds);
  for (const auto& st : recipe_->steps) {
    accumulateNode(st.id, bounds);
  }
  if (bounds.isNull()) return;

  // Small extra breathing room for port chevrons / selection halo.
  const double extra = tight ? 6.0 : 14.0;
  bounds.adjust(-extra, -extra, extra, extra);

  const double pad = tight ? 8.0 : 38.0;
  const double max_z = tight ? 3.50 : 1.50;
  const double avail_w = std::max(40.0, static_cast<double>(width()) - 2.0 * pad);
  const double avail_h = std::max(40.0, static_cast<double>(height()) - 2.0 * pad);
  const double zx = avail_w / std::max(1.0, bounds.width());
  const double zy = avail_h / std::max(1.0, bounds.height());
  zoom_ = std::clamp(std::min(zx, zy), kMinZoom, max_z);
  pan_offset_ = QPointF(0.5 * static_cast<double>(width()), 0.5 * static_cast<double>(height())) -
                bounds.center() * zoom_;
  emit zoomChanged(zoom_);
  update();
}

void PipelineCanvasWidget::setPanMode(bool enabled) {
  pan_mode_ = enabled;
  if (!panning_ && !dragging_node_ && !wiring_) {
    setCursor(pan_mode_ ? Qt::OpenHandCursor : Qt::ArrowCursor);
  }
}

const OperationSpec* PipelineCanvasWidget::nodeSpec(int node_id) const {
  if (node_id == 0) return &RecipeStore::sceneSourceSpec();
  if (!recipe_) return nullptr;
  for (const auto& st : recipe_->steps) {
    if (st.id == node_id) return RecipeStore::findOperationSpec(st.op_key);
  }
  return nullptr;
}

QRectF PipelineCanvasWidget::nodeRectWorld(int node_id) const {
  if (node_id == 0) {
    const auto& s = RecipeStore::sceneSourceSpec();
    const double h = kBlockHeaderH + static_cast<double>(s.outputs.size()) * kPortRowH + kBlockFootH;
    return QRectF(scene_node_pos_.x(), scene_node_pos_.y(), 168.0, h);
  }
  if (!recipe_) return QRectF();
  for (const auto& st : recipe_->steps) {
    if (st.id != node_id) continue;
    const auto* spec = RecipeStore::findOperationSpec(st.op_key);
    const std::size_t rows = spec ? std::max<std::size_t>(
                                        1u, std::max(spec->inputs.size(), spec->outputs.size()))
                                  : 1u;
    const double h = kBlockHeaderH + static_cast<double>(rows) * kPortRowH + kBlockFootH;
    return QRectF(st.pos_x, st.pos_y, kBlockW, h);
  }
  return QRectF();
}

void PipelineCanvasWidget::buildPlacementsForNode(
    int node_id,
    const NodeSideAssignment& assign,
    std::unordered_map<PortKey, PortPlacement, PortKeyHash>& out_map) const {
  const QRectF r = nodeRectWorld(node_id);
  const OperationSpec* spec = nodeSpec(node_id);
  if (r.isNull() || !spec) return;

  const RoundedRectMetric rm = RoundedRectMetric::fromRect(r, kCornerR);
  const std::size_t n_in = spec->inputs.size();
  const std::size_t n_out = spec->outputs.size();

  auto placeGroupAlongSide = [&](const std::vector<PortSpec>& ports, bool is_output, PortSide side) {
    const std::size_t n = ports.size();
    if (n == 0u) return;

    // Classic Left/Right body alignment when not sharing the edge with the opposite group.
    if (side == PortSide::Left || side == PortSide::Right) {
      const double x = (side == PortSide::Right) ? r.right() : r.left();
      const QPointF nrm(side == PortSide::Right ? 1.0 : -1.0, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        const double y = r.top() + kBlockHeaderH + (static_cast<double>(i) + 0.5) * kPortRowH;
        out_map[PortKey{node_id, is_output, ports[i].name}] =
            PortPlacement{QPointF(x, y), nrm, false};
      }
      return;
    }

    // Top or Bottom edge: center group along the edge; if wide, fan cleanly around the rounded corners.
    const double s_mid = rm.sideMid(side);
    const double l_edge = rm.sideLength(side);
    const double step = (n > 1u) ? std::clamp((l_edge - 24.0) / static_cast<double>(n - 1u), 24.0, 44.0) : 0.0;
    const double span = step * static_cast<double>(n > 0u ? n - 1u : 0u);
    const double dir = (side == PortSide::Top) ? 1.0 : -1.0;  // Left-to-right visual order on both Top & Bottom
    for (std::size_t i = 0; i < n; ++i) {
      const double off = -0.5 * span + static_cast<double>(i) * step;
      const PerimeterSample smp = rm.sample(s_mid + dir * off, side);
      out_map[PortKey{node_id, is_output, ports[i].name}] =
          PortPlacement{smp.pos, smp.normal, smp.on_corner_or_other_edge};
    }
  };

  if (n_in > 0u && n_out > 0u && assign.in_side == assign.out_side) {
    // Both input and output groups share the same minimum-tension edge:
    // keep each group contiguous, split them cleanly across the edge midpoint, and spread
    // outward around the rounded corners (overflowing onto adjacent edges when needed).
    const PortSide side = assign.in_side;
    const double s_mid = rm.sideMid(side);
    const double l_edge = rm.sideLength(side);
    constexpr double kPortStep = 22.0;
    const double half_gap = std::max(15.0, std::min(30.0, 0.20 * l_edge));

    const auto& grp_ccw = assign.in_before_out ? spec->inputs : spec->outputs;
    const bool ccw_is_out = !assign.in_before_out;
    const auto& grp_cw = assign.in_before_out ? spec->outputs : spec->inputs;
    const bool cw_is_out = assign.in_before_out;

    for (std::size_t i = 0; i < grp_ccw.size(); ++i) {
      const double s = s_mid - half_gap - (static_cast<double>(i) + 0.5) * kPortStep;
      const PerimeterSample smp = rm.sample(s, side);
      out_map[PortKey{node_id, ccw_is_out, grp_ccw[i].name}] =
          PortPlacement{smp.pos, smp.normal, smp.on_corner_or_other_edge};
    }
    for (std::size_t i = 0; i < grp_cw.size(); ++i) {
      const double s = s_mid + half_gap + (static_cast<double>(i) + 0.5) * kPortStep;
      const PerimeterSample smp = rm.sample(s, side);
      out_map[PortKey{node_id, cw_is_out, grp_cw[i].name}] =
          PortPlacement{smp.pos, smp.normal, smp.on_corner_or_other_edge};
    }
  } else {
    placeGroupAlongSide(spec->inputs, false, assign.in_side);
    placeGroupAlongSide(spec->outputs, true, assign.out_side);
  }
}

void PipelineCanvasWidget::recomputePortLayouts(bool reset_hysteresis) {
  port_placements_.clear();
  if (!recipe_) {
    node_sides_.clear();
    return;
  }

  std::vector<int> all_nodes;
  all_nodes.push_back(0);
  for (const auto& st : recipe_->steps) {
    all_nodes.push_back(st.id);
  }

  if (reset_hysteresis) {
    node_sides_.clear();
  }

  // Prune stale node IDs and initialize missing nodes to classic Left/Right.
  std::unordered_map<int, NodeSideAssignment> next_sides;
  for (const int nid : all_nodes) {
    if (auto it = node_sides_.find(nid); it != node_sides_.end()) {
      next_sides[nid] = it->second;
    } else {
      next_sides[nid] = NodeSideAssignment{PortSide::Left, PortSide::Right, true};
    }
  }
  node_sides_ = std::move(next_sides);

  // Collect all active wires once for fast coordinate descent.
  struct WireEdge {
    int src_id;
    std::string src_port;
    int dst_id;
    std::string dst_port;
  };
  std::vector<WireEdge> wires;
  for (const auto& st : recipe_->steps) {
    for (const auto& [in_name, ref] : st.inputs) {
      if (!ref.isConnected()) continue;
      wires.push_back(WireEdge{ref.node_id, ref.port, st.id, in_name});
    }
  }

  // Build initial port placements for all nodes.
  for (const int nid : all_nodes) {
    buildPlacementsForNode(nid, node_sides_[nid], port_placements_);
  }

  constexpr std::array<PortSide, 4> kSides = {
      PortSide::Left, PortSide::Right, PortSide::Top, PortSide::Bottom};
  constexpr double kHysteresisBonus = 14.0;

  // 3-pass coordinate descent over all blocks to globally minimize Bézier wire tension
  // while keeping each block's input ports together as one group and output ports together.
  for (int pass = 0; pass < 3; ++pass) {
    bool any_changed = false;
    for (const int nid : all_nodes) {
      const OperationSpec* spec = nodeSpec(nid);
      if (!spec) continue;

      bool has_in_wires = false;
      bool has_out_wires = false;
      std::vector<std::size_t> incident;
      for (std::size_t wi = 0; wi < wires.size(); ++wi) {
        if (wires[wi].dst_id == nid) {
          has_in_wires = true;
          incident.push_back(wi);
        }
        if (wires[wi].src_id == nid) {
          has_out_wires = true;
          incident.push_back(wi);
        }
      }

      if (!has_in_wires && !has_out_wires) {
        const NodeSideAssignment def{PortSide::Left, PortSide::Right, true};
        if (node_sides_[nid].in_side != def.in_side || node_sides_[nid].out_side != def.out_side) {
          node_sides_[nid] = def;
          buildPlacementsForNode(nid, def, port_placements_);
        }
        continue;
      }

      // Build candidate states respecting group coherence.
      std::vector<NodeSideAssignment> cands;
      if (has_in_wires && has_out_wires) {
        cands.reserve(20);
        for (const PortSide is : kSides) {
          for (const PortSide os : kSides) {
            if (is == os) {
              cands.push_back(NodeSideAssignment{is, os, true});
              cands.push_back(NodeSideAssignment{is, os, false});
            } else {
              cands.push_back(NodeSideAssignment{is, os, true});
            }
          }
        }
      } else if (has_out_wires) {
        cands.reserve(4);
        for (const PortSide os : kSides) {
          cands.push_back(NodeSideAssignment{oppositeSide(os), os, true});
        }
      } else {
        cands.reserve(4);
        for (const PortSide is : kSides) {
          cands.push_back(NodeSideAssignment{is, oppositeSide(is), true});
        }
      }

      const NodeSideAssignment prev = node_sides_[nid];
      NodeSideAssignment best = prev;
      double best_cost = std::numeric_limits<double>::infinity();

      std::unordered_map<PortKey, PortPlacement, PortKeyHash> scratch;
      scratch.reserve(spec->inputs.size() + spec->outputs.size());

      for (const auto& cand : cands) {
        scratch.clear();
        buildPlacementsForNode(nid, cand, scratch);

        double cost = 0.0;
        for (const std::size_t wi : incident) {
          const auto& w = wires[wi];
          const PortKey sk{w.src_id, true, w.src_port};
          const PortKey dk{w.dst_id, false, w.dst_port};
          const PortPlacement& sp =
              (w.src_id == nid && scratch.count(sk)) ? scratch.at(sk) : port_placements_[sk];
          const PortPlacement& dp =
              (w.dst_id == nid && scratch.count(dk)) ? scratch.at(dk) : port_placements_[dk];
          cost += computeWireTension(sp.pos, sp.normal, dp.pos, dp.normal);
        }

        // Tiny tie-breakers only; real geometric tension savings (100-600+) always dominate.
        if (cand.in_side == cand.out_side && !spec->inputs.empty() && !spec->outputs.empty()) {
          cost += 6.0;
        }
        if (cand.in_side != PortSide::Left || cand.out_side != PortSide::Right) {
          cost += 2.0;
        }
        if (!reset_hysteresis &&
            cand.in_side == prev.in_side &&
            cand.out_side == prev.out_side &&
            cand.in_before_out == prev.in_before_out) {
          cost -= kHysteresisBonus;
        }

        if (cost < best_cost) {
          best_cost = cost;
          best = cand;
        }
      }

      if (best.in_side != prev.in_side || best.out_side != prev.out_side ||
          best.in_before_out != prev.in_before_out) {
        node_sides_[nid] = best;
        buildPlacementsForNode(nid, best, port_placements_);
        any_changed = true;
      }
    }
    if (!any_changed) break;
  }
}

PipelineCanvasWidget::PortSide PipelineCanvasWidget::nodeInputSide(int node_id) const {
  if (auto it = node_sides_.find(node_id); it != node_sides_.end()) return it->second.in_side;
  return PortSide::Left;
}

PipelineCanvasWidget::PortSide PipelineCanvasWidget::nodeOutputSide(int node_id) const {
  if (auto it = node_sides_.find(node_id); it != node_sides_.end()) return it->second.out_side;
  return PortSide::Right;
}

PipelineCanvasWidget::PortPlacement PipelineCanvasWidget::portPlacementWorld(
    int node_id, const std::string& port_name, bool is_output) const {
  const PortKey key{node_id, is_output, port_name};
  if (auto it = port_placements_.find(key); it != port_placements_.end()) {
    return it->second;
  }
  const QRectF r = nodeRectWorld(node_id);
  return PortPlacement{
      r.isNull() ? QPointF() : r.center(),
      QPointF(is_output ? 1.0 : -1.0, 0.0),
      false};
}

double PipelineCanvasWidget::totalWireTension() const {
  if (!recipe_) return 0.0;
  double total = 0.0;
  for (const auto& st : recipe_->steps) {
    for (const auto& [in_name, ref] : st.inputs) {
      if (!ref.isConnected()) continue;
      const PortPlacement sp = portPlacementWorld(ref.node_id, ref.port, true);
      const PortPlacement dp = portPlacementWorld(st.id, in_name, false);
      total += computeWireTension(sp.pos, sp.normal, dp.pos, dp.normal);
    }
  }
  return total;
}

QPointF PipelineCanvasWidget::portPosWorld(
    int node_id, const std::string& port_name, bool is_output) const {
  return portPlacementWorld(node_id, port_name, is_output).pos;
}

QPointF PipelineCanvasWidget::portNormalWorld(
    int node_id, const std::string& port_name, bool is_output) const {
  return portPlacementWorld(node_id, port_name, is_output).normal;
}

std::vector<PipelineCanvasWidget::ComputedPortLabel>
PipelineCanvasWidget::computePortLabelsForNode(
    int node_id, const QFont& port_font, bool dark) const {
  std::vector<ComputedPortLabel> result;
  const QRectF r = nodeRectWorld(node_id);
  const OperationSpec* spec = nodeSpec(node_id);
  if (r.isNull() || !spec) return result;

  const PipelineStep* step_ptr = nullptr;
  if (node_id > 0 && recipe_) {
    for (const auto& st : recipe_->steps) {
      if (st.id == node_id) { step_ptr = &st; break; }
    }
  }
  const bool enabled = (step_ptr == nullptr) || step_ptr->enabled;
  const PortSide in_side = nodeInputSide(node_id);
  const PortSide out_side = nodeOutputSide(node_id);
  const bool shared_edge = (!spec->inputs.empty() && !spec->outputs.empty() && in_side == out_side);

  const QColor text_main = dark ? QColor(232, 237, 245) : QColor(34, 42, 54);
  const QColor text_dim = dark ? QColor(152, 162, 178) : QColor(102, 114, 130);
  const QFontMetricsF fm(port_font);
  constexpr double kPillH = 13.5;
  constexpr double kLaneGap = 3.5;

  struct RawPort {
    PortPlacement pl;
    QString text;
    QColor pcol;
    QColor tcol;
  };
  std::vector<RawPort> inside_left;
  std::vector<RawPort> inside_right;
  std::vector<ComputedPortLabel> outer_top;
  std::vector<ComputedPortLabel> outer_bot;
  std::vector<ComputedPortLabel> outer_left;
  std::vector<ComputedPortLabel> outer_right;

  auto classifyPort = [&](const PortPlacement& pl, const QString& text,
                          const QColor& pcol, const QColor& tcol) {
    const bool clean_left_body =
        !shared_edge && !pl.overflowed && pl.normal.x() < -0.85 &&
        pl.pos.y() >= r.top() + kBlockHeaderH + 3.0 &&
        pl.pos.y() <= r.bottom() - kBlockFootH - 3.0;
    const bool clean_right_body =
        !shared_edge && !pl.overflowed && pl.normal.x() > 0.85 &&
        pl.pos.y() >= r.top() + kBlockHeaderH + 3.0 &&
        pl.pos.y() <= r.bottom() - kBlockFootH - 3.0;

    if (clean_left_body) {
      inside_left.push_back(RawPort{pl, text, pcol, tcol});
      return;
    }
    if (clean_right_body) {
      inside_right.push_back(RawPort{pl, text, pcol, tcol});
      return;
    }

    ComputedPortLabel c;
    c.socket_pos = pl.pos;
    c.text = text;
    c.port_col = pcol;
    c.text_col = tcol;
    c.width = fm.horizontalAdvance(text) + 8.5;
    c.height = kPillH;
    c.inside_card = false;

    if (pl.normal.y() < -0.55) {
      c.angle_deg = -45.0;
      c.anchor = pl.pos + 12.5 * pl.normal;
      // Clamp Y BEFORE sorting & 1D lane relaxation so lane spacing is strictly preserved
      // and the rotated pill always clears the 6.6 px socket halo above the block card.
      c.anchor.setY(std::min(c.anchor.y(), r.top() - 12.5));
      outer_top.push_back(std::move(c));
    } else if (pl.normal.y() > 0.55) {
      c.angle_deg = 45.0;
      c.anchor = pl.pos + 12.5 * pl.normal;
      c.anchor.setY(std::max(c.anchor.y(), r.bottom() + 12.5));
      outer_bot.push_back(std::move(c));
    } else if (pl.normal.x() < 0.0) {
      c.angle_deg = 0.0;
      c.align_right = true;
      c.anchor = QPointF(pl.pos.x() - 11.0, pl.pos.y());
      outer_left.push_back(std::move(c));
    } else {
      c.angle_deg = 0.0;
      c.align_right = false;
      c.anchor = QPointF(pl.pos.x() + 11.0, pl.pos.y());
      outer_right.push_back(std::move(c));
    }
  };

  for (const auto& ip : spec->inputs) {
    const PortPlacement pl = portPlacementWorld(node_id, ip.name, false);
    const QColor pcol = colorForPortType(ip.type);
    const bool connected =
        step_ptr && step_ptr->inputs.count(ip.name) && step_ptr->inputs.at(ip.name).isConnected();
    const bool missing_req = enabled && ip.required && !connected;
    const QString lbl = QString::fromStdString(ip.name + (ip.required ? "*" : ""));
    classifyPort(pl, lbl, pcol, missing_req ? QColor(214, 44, 44) : text_main);
  }

  for (const auto& op : spec->outputs) {
    const PortPlacement pl = portPlacementWorld(node_id, op.name, true);
    const bool active = (step_ptr == nullptr) || RecipeStore::isOutputActive(*step_ptr, op.name);
    QColor pcol = colorForPortType(op.type);
    if (!active || !enabled) pcol.setAlpha(95);
    const QString olbl = QString::fromStdString(op.name + (active ? "" : " (off)"));
    classifyPort(pl, olbl, pcol, active ? text_main : text_dim);
  }

  // 1) Resolve inside Left/Right row pairs with a strict >= 8 px center gutter (zero overlap).
  const double inner_left = r.left() + 9.0;
  const double inner_right = r.right() - 9.0;
  const double inner_avail = std::max(40.0, inner_right - inner_left);
  constexpr double kCenterGutter = 8.0;

  auto findMatchingY = [](const std::vector<RawPort>& vec, double y) -> int {
    for (std::size_t i = 0; i < vec.size(); ++i) {
      if (std::abs(vec[i].pl.pos.y() - y) < 8.0) return static_cast<int>(i);
    }
    return -1;
  };

  for (const auto& lp : inside_left) {
    const int ridx = findMatchingY(inside_right, lp.pl.pos.y());
    const double wL = static_cast<double>(fm.horizontalAdvance(lp.text)) + 2.0;
    double box_w = inner_avail;
    if (ridx >= 0) {
      const double wR = static_cast<double>(fm.horizontalAdvance(inside_right[static_cast<std::size_t>(ridx)].text)) + 2.0;
      const double usable = std::max(24.0, inner_avail - kCenterGutter);
      if (wL + wR <= usable) {
        box_w = wL;
      } else {
        box_w = std::clamp(usable * (wL / std::max(1.0, wL + wR)), 32.0, usable - 32.0);
      }
    }
    ComputedPortLabel c;
    c.socket_pos = lp.pl.pos;
    c.inside_card = true;
    c.align_right = false;
    c.text = fm.elidedText(lp.text, Qt::ElideRight, static_cast<int>(std::floor(box_w + 1.0)));
    c.port_col = lp.pcol;
    c.text_col = lp.tcol;
    c.inside_rect = QRectF(inner_left, lp.pl.pos.y() - 7.0, box_w, 14.0);
    c.world_poly = QPolygonF(c.inside_rect);
    result.push_back(std::move(c));
  }

  for (const auto& rp : inside_right) {
    const int lidx = findMatchingY(inside_left, rp.pl.pos.y());
    const double wR = static_cast<double>(fm.horizontalAdvance(rp.text)) + 2.0;
    double box_w = inner_avail;
    if (lidx >= 0) {
      const double wL = static_cast<double>(fm.horizontalAdvance(inside_left[static_cast<std::size_t>(lidx)].text)) + 2.0;
      const double usable = std::max(24.0, inner_avail - kCenterGutter);
      if (wL + wR <= usable) {
        box_w = wR;
      } else {
        const double left_w = std::clamp(usable * (wL / std::max(1.0, wL + wR)), 32.0, usable - 32.0);
        box_w = std::max(24.0, usable - left_w);
      }
    }
    ComputedPortLabel c;
    c.socket_pos = rp.pl.pos;
    c.inside_card = true;
    c.align_right = true;
    c.text = fm.elidedText(rp.text, Qt::ElideRight, static_cast<int>(std::floor(box_w + 1.0)));
    c.port_col = rp.pcol;
    c.text_col = rp.tcol;
    c.inside_rect = QRectF(inner_right - box_w, rp.pl.pos.y() - 7.0, box_w, 14.0);
    c.world_poly = QPolygonF(c.inside_rect);
    result.push_back(std::move(c));
  }

  // Helper to construct exact oriented world-space bounding polygon for an outer pill.
  auto makeOuterPoly = [](const ComputedPortLabel& c) -> QPolygonF {
    const double rad = c.angle_deg * kPiD / 180.0;
    const double cs = std::cos(rad);
    const double sn = std::sin(rad);
    const double x0 = c.align_right ? -c.width : 0.0;
    const double x1 = c.align_right ? 0.0 : c.width;
    const double y0 = -0.5 * c.height;
    const double y1 = 0.5 * c.height;
    auto xf = [&](double lx, double ly) -> QPointF {
      return QPointF(c.anchor.x() + lx * cs - ly * sn, c.anchor.y() + lx * sn + ly * cs);
    };
    QPolygonF poly;
    poly << xf(x0, y0) << xf(x1, y0) << xf(x1, y1) << xf(x0, y1);
    return poly;
  };

  // 2) Active 1D lane relaxation for 45-degree angled Top labels (lane = (x + y) / sqrt(2)).
  if (!outer_top.empty()) {
    constexpr double kInvSqrt2 = 0.7071067811865475;
    constexpr double kSqrt2 = 1.4142135623730951;
    std::sort(outer_top.begin(), outer_top.end(), [](const auto& a, const auto& b) {
      return (a.anchor.x() + a.anchor.y()) < (b.anchor.x() + b.anchor.y());
    });
    const double min_lane = kPillH + kLaneGap;
    double mean_before = 0.0;
    for (const auto& c : outer_top) mean_before += c.anchor.x();
    mean_before /= static_cast<double>(outer_top.size());

    for (std::size_t i = 1u; i < outer_top.size(); ++i) {
      const double l_prev = (outer_top[i - 1u].anchor.x() + outer_top[i - 1u].anchor.y()) * kInvSqrt2;
      const double l_cur = (outer_top[i].anchor.x() + outer_top[i].anchor.y()) * kInvSqrt2;
      if (l_cur - l_prev < min_lane) {
        outer_top[i].anchor.rx() += (min_lane - (l_cur - l_prev)) * kSqrt2;
      }
    }
    double mean_after = 0.0;
    for (const auto& c : outer_top) mean_after += c.anchor.x();
    mean_after /= static_cast<double>(outer_top.size());
    const double shift = mean_before - mean_after;
    for (auto& c : outer_top) {
      c.anchor.rx() += shift;
      c.needs_leader = (std::hypot(c.anchor.x() - c.socket_pos.x(),
                                   c.anchor.y() - c.socket_pos.y()) > 15.0);
      c.world_poly = makeOuterPoly(c);
      result.push_back(std::move(c));
    }
  }

  // 3) Active 1D lane relaxation for +45-degree angled Bottom labels (lane = (x - y) / sqrt(2)).
  if (!outer_bot.empty()) {
    constexpr double kInvSqrt2 = 0.7071067811865475;
    constexpr double kSqrt2 = 1.4142135623730951;
    std::sort(outer_bot.begin(), outer_bot.end(), [](const auto& a, const auto& b) {
      return (a.anchor.x() - a.anchor.y()) < (b.anchor.x() - b.anchor.y());
    });
    const double min_lane = kPillH + kLaneGap;
    double mean_before = 0.0;
    for (const auto& c : outer_bot) mean_before += c.anchor.x();
    mean_before /= static_cast<double>(outer_bot.size());

    for (std::size_t i = 1u; i < outer_bot.size(); ++i) {
      const double l_prev = (outer_bot[i - 1u].anchor.x() - outer_bot[i - 1u].anchor.y()) * kInvSqrt2;
      const double l_cur = (outer_bot[i].anchor.x() - outer_bot[i].anchor.y()) * kInvSqrt2;
      if (l_cur - l_prev < min_lane) {
        outer_bot[i].anchor.rx() += (min_lane - (l_cur - l_prev)) * kSqrt2;
      }
    }
    double mean_after = 0.0;
    for (const auto& c : outer_bot) mean_after += c.anchor.x();
    mean_after /= static_cast<double>(outer_bot.size());
    const double shift = mean_before - mean_after;
    for (auto& c : outer_bot) {
      c.anchor.rx() += shift;
      c.needs_leader = (std::hypot(c.anchor.x() - c.socket_pos.x(),
                                   c.anchor.y() - c.socket_pos.y()) > 15.0);
      c.world_poly = makeOuterPoly(c);
      result.push_back(std::move(c));
    }
  }

  // 4) Active vertical relaxation for outer Left / Right pills (keeps zones cleanly disjoint).
  auto relaxVerticalSide = [&](std::vector<ComputedPortLabel>& side_vec) {
    if (side_vec.empty()) return;
    std::sort(side_vec.begin(), side_vec.end(), [](const auto& a, const auto& b) {
      return a.anchor.y() < b.anchor.y();
    });
    const double min_dy = kPillH + kLaneGap;
    double mean_before = 0.0;
    for (const auto& c : side_vec) mean_before += c.anchor.y();
    mean_before /= static_cast<double>(side_vec.size());

    for (std::size_t i = 1u; i < side_vec.size(); ++i) {
      if (side_vec[i].anchor.y() - side_vec[i - 1u].anchor.y() < min_dy) {
        side_vec[i].anchor.setY(side_vec[i - 1u].anchor.y() + min_dy);
      }
    }
    double mean_after = 0.0;
    for (const auto& c : side_vec) mean_after += c.anchor.y();
    mean_after /= static_cast<double>(side_vec.size());
    const double shift = mean_before - mean_after;
    for (auto& c : side_vec) {
      c.anchor.ry() += shift;
    }
    // Keep horizontal outer pills clear of Top (-45 deg) and Bottom (+45 deg) zones if present.
    if (!outer_top.empty() && !side_vec.empty()) {
      const double min_top_y = r.top() + 2.0 + 0.5 * kPillH;
      if (side_vec.front().anchor.y() < min_top_y) {
        const double push = min_top_y - side_vec.front().anchor.y();
        for (auto& c : side_vec) c.anchor.ry() += push;
      }
    }
    if (!outer_bot.empty() && !side_vec.empty()) {
      const double max_bot_y = r.bottom() - 2.0 - 0.5 * kPillH;
      if (side_vec.back().anchor.y() > max_bot_y) {
        const double push = side_vec.back().anchor.y() - max_bot_y;
        for (auto& c : side_vec) c.anchor.ry() -= push;
      }
    }
    for (auto& c : side_vec) {
      c.needs_leader = (std::abs(c.anchor.y() - c.socket_pos.y()) > 2.5);
      c.world_poly = makeOuterPoly(c);
      result.push_back(std::move(c));
    }
  };

  relaxVerticalSide(outer_left);
  relaxVerticalSide(outer_right);
  return result;
}

std::vector<QPolygonF> PipelineCanvasWidget::portLabelPolygonsWorld(int node_id) const {
  const QFont fp = makePortLabelFont(font());
  const auto labels = computePortLabelsForNode(node_id, fp, false);
  std::vector<QPolygonF> polys;
  polys.reserve(labels.size());
  for (const auto& l : labels) {
    polys.push_back(l.world_poly);
  }
  return polys;
}

PipelineCanvasWidget::PortHit PipelineCanvasWidget::hitTestPort(
    const QPointF& world_pt, double radius) const {
  PortHit best;
  double best_d = radius;

  auto checkNodePorts = [&](int nid, const OperationSpec& spec) {
    for (const auto& op : spec.outputs) {
      const QPointF pos = portPosWorld(nid, op.name, true);
      const double d = std::hypot(world_pt.x() - pos.x(), world_pt.y() - pos.y());
      if (d <= best_d) {
        best_d = d;
        best = PortHit{true, nid, op.name, true, op.type, pos};
      }
    }
    for (const auto& ip : spec.inputs) {
      const QPointF pos = portPosWorld(nid, ip.name, false);
      const double d = std::hypot(world_pt.x() - pos.x(), world_pt.y() - pos.y());
      if (d <= best_d) {
        best_d = d;
        best = PortHit{true, nid, ip.name, false, ip.type, pos};
      }
    }
  };

  checkNodePorts(0, RecipeStore::sceneSourceSpec());
  if (recipe_) {
    for (const auto& st : recipe_->steps) {
      if (const auto* spec = RecipeStore::findOperationSpec(st.op_key)) {
        checkNodePorts(st.id, *spec);
      }
    }
  }
  return best;
}

int PipelineCanvasWidget::hitTestNode(const QPointF& world_pt) const {
  if (recipe_) {
    for (auto it = recipe_->steps.rbegin(); it != recipe_->steps.rend(); ++it) {
      if (nodeRectWorld(it->id).contains(world_pt)) return it->id;
    }
  }
  if (nodeRectWorld(0).contains(world_pt)) return 0;
  return -1;
}

PipelineCanvasWidget::WireHit PipelineCanvasWidget::hitTestWire(
    const QPointF& world_pt, double thresh) const {
  WireHit best;
  double best_d = thresh;
  if (!recipe_) return best;
  for (const auto& st : recipe_->steps) {
    for (const auto& [in_name, ref] : st.inputs) {
      if (!ref.isConnected()) continue;
      const PortPlacement sp = portPlacementWorld(ref.node_id, ref.port, true);
      const PortPlacement dp = portPlacementWorld(st.id, in_name, false);
      const double d = distanceToWire(world_pt, sp.pos, sp.normal, dp.pos, dp.normal);
      if (d <= best_d) {
        best_d = d;
        best = WireHit{true, ref.node_id, ref.port, st.id, in_name};
      }
    }
  }
  return best;
}

void PipelineCanvasWidget::paintEvent(QPaintEvent* /*event*/) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing, true);
  p.setRenderHint(QPainter::TextAntialiasing, true);

  const bool dark = palette().window().color().lightness() < 128;
  const QColor bg = dark ? QColor(30, 34, 42) : QColor(246, 249, 253);
  const QColor grid_minor = dark ? QColor(42, 48, 58) : QColor(229, 235, 243);
  const QColor grid_major = dark ? QColor(54, 62, 74) : QColor(210, 219, 232);
  const QColor card_bg = dark ? QColor(44, 50, 62) : QColor(255, 255, 255);
  const QColor card_border = dark ? QColor(86, 98, 118) : QColor(178, 190, 206);
  const QColor text_dim = dark ? QColor(152, 162, 178) : QColor(102, 114, 130);

  // 1) Simulink-style blueprint grid background (tracks zoom & pan cleanly in screen space)
  p.fillRect(rect(), bg);
  const double step_w = 20.0;
  const QPointF w0 = screenToWorld(QPointF(0.0, 0.0));
  const QPointF w1 = screenToWorld(QPointF(width(), height()));
  const int gx0 = static_cast<int>(std::floor(w0.x() / step_w));
  const int gx1 = static_cast<int>(std::ceil(w1.x() / step_w));
  const int gy0 = static_cast<int>(std::floor(w0.y() / step_w));
  const int gy1 = static_cast<int>(std::ceil(w1.y() / step_w));
  for (int gx = gx0; gx <= gx1; ++gx) {
    const bool maj = (gx % 5 == 0);
    if (!maj && zoom_ < 0.55) continue;
    const double sx = static_cast<double>(gx) * step_w * zoom_ + pan_offset_.x();
    p.setPen(QPen(maj ? grid_major : grid_minor, 1.0));
    p.drawLine(QPointF(sx, 0.0), QPointF(sx, static_cast<double>(height())));
  }
  for (int gy = gy0; gy <= gy1; ++gy) {
    const bool maj = (gy % 5 == 0);
    if (!maj && zoom_ < 0.55) continue;
    const double sy = static_cast<double>(gy) * step_w * zoom_ + pan_offset_.y();
    p.setPen(QPen(maj ? grid_major : grid_minor, 1.0));
    p.drawLine(QPointF(0.0, sy), QPointF(static_cast<double>(width()), sy));
  }
  p.setPen(QPen(card_border, 1.0));
  p.drawRect(rect().adjusted(0, 0, -1, -1));

  if (!recipe_) return;
  if (!wiring_ && port_placements_.empty()) {
    recomputePortLayouts(/*reset_hysteresis=*/false);
  }

  p.save();
  p.translate(pan_offset_);
  // Uniform linear scale transform: blocks, ports, wires, and port label text scale strictly
  // linearly with zoom_ (1:1 proportion, never super-linear).
  p.scale(zoom_, zoom_);

  // 2) Draw existing typed Bézier signal wires (normal-aligned, never filled)
  for (const auto& st : recipe_->steps) {
    const auto* dst_spec = RecipeStore::findOperationSpec(st.op_key);
    if (!dst_spec) continue;
    for (const auto& in_p : dst_spec->inputs) {
      auto it = st.inputs.find(in_p.name);
      if (it == st.inputs.end() || !it->second.isConnected()) continue;
      const PortRef& ref = it->second;
      const PortPlacement sp = portPlacementWorld(ref.node_id, ref.port, true);
      const PortPlacement dp = portPlacementWorld(st.id, in_p.name, false);
      const QPointF a = sp.pos;
      const QPointF b = dp.pos;

      std::string err;
      bool wire_ok =
          !st.enabled ||
          RecipeStore::canConnectPorts(*recipe_, ref.node_id, ref.port, st.id, in_p.name, &err);
      if (wire_ok && st.enabled) {
        for (const auto& d : validation_.diagnostics) {
          if (d.severity == PipelineDiagnostic::Severity::Error &&
              d.node_id == st.id && d.port_name == in_p.name) {
            wire_ok = false;
            break;
          }
        }
      }
      const bool is_sel =
          selected_wire_.valid && selected_wire_.dst_node_id == st.id &&
          selected_wire_.dst_port == in_p.name;

      QColor wcol = wire_ok ? colorForPortType(in_p.type) : QColor(224, 54, 54);
      if (!st.enabled) wcol.setAlpha(105);

      const QPainterPath path = makeBezierWire(a, sp.normal, b, dp.normal);
      p.setBrush(Qt::NoBrush);
      if (is_sel) {
        p.strokePath(path, QPen(QColor(255, 196, 42, 185), 6.5, Qt::SolidLine, Qt::RoundCap));
      }
      QPen wpen(wcol, is_sel ? 3.0 : 2.3, wire_ok ? Qt::SolidLine : Qt::DashLine, Qt::RoundCap);
      p.strokePath(path, wpen);

      // Normal-aligned Simulink signal arrowhead right at the destination socket rim
      const QPointF fwd = -dp.normal;
      const QPointF perp(-fwd.y(), fwd.x());
      const QPointF tip = b + 5.8 * dp.normal;
      QPolygonF arrow;
      arrow << tip
            << (tip - 7.5 * fwd - 4.0 * perp)
            << (tip - 7.5 * fwd + 4.0 * perp);
      p.setBrush(wcol);
      p.setPen(Qt::NoPen);
      p.drawPolygon(arrow);
    }
  }

  // 3) Helper to render one Simulink block (Scene Input #0 or any PipelineStep)
  auto drawBlock = [&](int nid, const OperationSpec& spec, const PipelineStep* step_ptr) {
    const QRectF r = nodeRectWorld(nid);
    const bool enabled = (step_ptr == nullptr) || step_ptr->enabled;
    const bool selected = (nid == selected_node_id_);
    const bool has_err = (nid > 0) && validation_.hasNodeError(nid);

    // Subtle drop shadow
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, dark ? 72 : 28));
    p.drawRoundedRect(r.translated(2.5, 3.5), kCornerR, kCornerR);

    // Selection or error outer halo
    if (selected) {
      p.setPen(QPen(QColor(46, 152, 255), 2.8));
      p.setBrush(Qt::NoBrush);
      p.drawRoundedRect(r.adjusted(-2.5, -2.5, 2.5, 2.5), kCornerR + 2.0, kCornerR + 2.0);
    } else if (has_err) {
      p.setPen(QPen(QColor(224, 52, 52), 2.4));
      p.setBrush(Qt::NoBrush);
      p.drawRoundedRect(r.adjusted(-2.0, -2.0, 2.0, 2.0), kCornerR + 1.5, kCornerR + 1.5);
    }

    // Block body
    QColor body = card_bg;
    if (!enabled) body.setAlpha(dark ? 155 : 185);
    p.setBrush(body);
    p.setPen(QPen(has_err ? QColor(220, 58, 58) : card_border, 1.3));
    p.drawRoundedRect(r, kCornerR, kCornerR);

    // Header bar (clipped to top rounded corners)
    QColor hdr = (nid == 0) ? QColor(54, 72, 98) : colorForCategory(spec.category);
    if (!enabled) hdr = hdr.darker(145);
    QPainterPath hdr_path;
    hdr_path.addRoundedRect(QRectF(r.left(), r.top(), r.width(), kBlockHeaderH), kCornerR, kCornerR);
    QPainterPath clip_bottom;
    clip_bottom.addRect(QRectF(r.left(), r.top() + kBlockHeaderH - kCornerR, r.width(), kCornerR));
    p.setBrush(hdr);
    p.setPen(Qt::NoPen);
    p.drawPath(hdr_path.united(clip_bottom));

    // Title text
    QFont ft = p.font();
    ft.setPointSize(8);
    ft.setBold(true);
    p.setFont(ft);
    p.setPen(Qt::white);
    const QString title =
        (nid == 0)
            ? QString::fromStdString(spec.short_title)
            : QString::fromStdString("#" + std::to_string(nid) + " " + spec.short_title +
                                     (enabled ? "" : " [OFF]"));
    p.drawText(QRectF(r.left() + 10, r.top() + 1, r.width() - (has_err ? 28 : 16), kBlockHeaderH - 2),
               Qt::AlignVCenter | Qt::AlignLeft, title);

    // Error badge in header
    if (has_err) {
      const QRectF bdg(r.right() - 20, r.top() + 5, 16, 16);
      p.setBrush(QColor(224, 48, 48));
      p.setPen(QPen(Qt::white, 1.0));
      p.drawEllipse(bdg);
      p.setPen(Qt::white);
      p.drawText(bdg, Qt::AlignCenter, "!");
    }

    // Footer parameter mini-summary
    QFont ff = p.font();
    ff.setBold(false);
    ff.setPointSize(7);
    p.setFont(ff);
    p.setPen(text_dim);
    const QString sub =
        (step_ptr == nullptr)
            ? QString("Active .tkoc / Cloud")
            : QString::fromUtf8(RecipeStore::summarizeStep(*step_ptr).c_str());
    p.drawText(QRectF(r.left() + 8, r.bottom() - kBlockFootH, r.width() - 16, kBlockFootH - 2),
               Qt::AlignVCenter | Qt::AlignLeft,
               p.fontMetrics().elidedText(sub, Qt::ElideRight, static_cast<int>(r.width() - 16)));

    // Input ports (moving together as a coherent group)
    for (std::size_t i = 0; i < spec.inputs.size(); ++i) {
      const auto& ip = spec.inputs[i];
      const PortPlacement pl = portPlacementWorld(nid, ip.name, false);
      const QPointF pt = pl.pos;
      const QColor pcol = colorForPortType(ip.type);
      const bool connected =
          step_ptr && step_ptr->inputs.count(ip.name) && step_ptr->inputs.at(ip.name).isConnected();

      // Highlight magnetic compatible targets while user drags a wire from an output port!
      bool highlight_ok = false;
      bool highlight_bad = false;
      if (wiring_ && wire_anchor_.is_output) {
        if (RecipeStore::canConnectPorts(*recipe_, wire_anchor_.node_id, wire_anchor_.port_name,
                                         nid, ip.name, nullptr)) {
          highlight_ok = true;
        } else if (wire_hover_target_.valid && !wire_hover_target_.is_output &&
                   wire_hover_target_.node_id == nid && wire_hover_target_.port_name == ip.name) {
          highlight_bad = true;
        }
      }

      if (highlight_ok) {
        p.setPen(QPen(pcol, 2.2));
        p.setBrush(QColor(pcol.red(), pcol.green(), pcol.blue(), 65));
        p.drawEllipse(pt, 10.5, 10.5);
      } else if (highlight_bad) {
        p.setPen(QPen(QColor(232, 48, 48), 2.2));
        p.setBrush(QColor(232, 48, 48, 55));
        p.drawEllipse(pt, 10.5, 10.5);
      }

      // Subtle contrast halo so sockets on the Top header bar or rounded corners stay crisp
      p.setPen(Qt::NoPen);
      p.setBrush(card_bg);
      p.drawEllipse(pt, 6.6, 6.6);

      const bool missing_req = enabled && ip.required && !connected;
      p.setPen(QPen(missing_req ? QColor(224, 48, 48) : pcol.darker(130), 1.6));
      p.setBrush((connected || ip.required) ? (missing_req ? QColor(255, 226, 226) : pcol) : card_bg);
      p.drawEllipse(pt, 5.2, 5.2);
    }

    // Output ports (moving together as a coherent group; chevron aligned with outward normal)
    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
      const auto& op = spec.outputs[i];
      const PortPlacement pl = portPlacementWorld(nid, op.name, true);
      const QPointF pt = pl.pos;
      const QPointF nrm = pl.normal;
      const QPointF tan(-nrm.y(), nrm.x());
      const bool active = (step_ptr == nullptr) || RecipeStore::isOutputActive(*step_ptr, op.name);
      QColor pcol = colorForPortType(op.type);
      if (!active || !enabled) pcol.setAlpha(95);

      bool highlight_ok = false;
      if (wiring_ && !wire_anchor_.is_output) {
        if (RecipeStore::canConnectPorts(*recipe_, nid, op.name,
                                         wire_anchor_.node_id, wire_anchor_.port_name, nullptr)) {
          highlight_ok = true;
        }
      }
      if (highlight_ok) {
        p.setPen(QPen(pcol, 2.2));
        p.setBrush(QColor(pcol.red(), pcol.green(), pcol.blue(), 65));
        p.drawEllipse(pt, 10.5, 10.5);
      }

      QPolygonF chev;
      chev << (pt - 4.8 * nrm - 4.8 * tan)
           << (pt + 6.2 * nrm)
           << (pt - 4.8 * nrm + 4.8 * tan);
      p.setPen(QPen(pcol.darker(130), active ? 1.4 : 1.0, active ? Qt::SolidLine : Qt::DashLine));
      p.setBrush(active ? pcol : card_bg);
      p.drawPolygon(chev);
    }

    // Collision-resolved port labels (inside card with center gutter on classic Left/Right,
    // 45-degree angled pills on Top/Bottom, and vertically-relaxed pills on outer sides).
    // Fixed world-space pixel size (10 px, PreferNoHinting) under uniform p.scale(zoom_, zoom_)
    // ensures port label text grows strictly 1:1 linearly with zoom (never super-linearly).
    const QFont fp = makePortLabelFont(p.font());
    p.setFont(fp);
    const auto labels = computePortLabelsForNode(nid, fp, dark);
    for (const auto& lbl : labels) {
      if (lbl.inside_card) {
        p.setPen(lbl.text_col);
        p.drawText(lbl.inside_rect,
                   Qt::AlignVCenter | (lbl.align_right ? Qt::AlignRight : Qt::AlignLeft),
                   lbl.text);
        continue;
      }

      if (lbl.needs_leader) {
        p.setPen(QPen(QColor(lbl.port_col.red(), lbl.port_col.green(), lbl.port_col.blue(), 145),
                      0.9, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(lbl.socket_pos, lbl.anchor);
      }

      p.save();
      p.translate(lbl.anchor);
      if (std::abs(lbl.angle_deg) > 1e-3) {
        p.rotate(lbl.angle_deg);
      }
      const double x0 = lbl.align_right ? -lbl.width : 0.0;
      const QRectF pill(x0, -0.5 * lbl.height, lbl.width, lbl.height);
      QColor pill_bg = card_bg;
      pill_bg.setAlpha(dark ? 228 : 238);
      p.setBrush(pill_bg);
      p.setPen(QPen(QColor(lbl.port_col.red(), lbl.port_col.green(), lbl.port_col.blue(), 165), 0.9));
      p.drawRoundedRect(pill, 4.0, 4.0);
      p.setPen(lbl.text_col);
      p.drawText(pill, Qt::AlignCenter, lbl.text);
      p.restore();
    }
  };

  drawBlock(0, RecipeStore::sceneSourceSpec(), nullptr);
  for (const auto& st : recipe_->steps) {
    if (const auto* spec = RecipeStore::findOperationSpec(st.op_key)) {
      drawBlock(st.id, *spec, &st);
    }
  }

  // 4) Live wire being dragged by the user (aligned with real port normals)
  if (wiring_) {
    const QPointF p_end = wire_hover_target_.valid ? wire_hover_target_.world_pos : wire_cursor_world_;
    const QPointF anchor_n = portNormalWorld(
        wire_anchor_.node_id, wire_anchor_.port_name, wire_anchor_.is_output);
    QPointF end_n;
    if (wire_hover_target_.valid) {
      end_n = portNormalWorld(
          wire_hover_target_.node_id, wire_hover_target_.port_name, wire_hover_target_.is_output);
    } else {
      const QPointF d = wire_anchor_.world_pos - p_end;
      const double dl = std::hypot(d.x(), d.y());
      end_n = (dl > 1e-3) ? (d / dl) : -anchor_n;
    }
    const QPointF a = wire_anchor_.is_output ? wire_anchor_.world_pos : p_end;
    const QPointF n_a = wire_anchor_.is_output ? anchor_n : end_n;
    const QPointF b = wire_anchor_.is_output ? p_end : wire_anchor_.world_pos;
    const QPointF n_b = wire_anchor_.is_output ? end_n : anchor_n;
    QColor col = colorForPortType(wire_anchor_.type);
    if (wire_hover_target_.valid && !wire_hover_ok_) {
      col = QColor(232, 52, 52);
    }
    p.setBrush(Qt::NoBrush);
    p.strokePath(makeBezierWire(a, n_a, b, n_b), QPen(col, 2.8, Qt::DashLine, Qt::RoundCap));
  }

  // 5) Drop ghost preview while dragging a block from the library
  if (drop_preview_active_) {
    const QRectF gr(snapGrid(drop_preview_world_.x() - kBlockW * 0.5),
                    snapGrid(drop_preview_world_.y() - 36.0),
                    kBlockW, 74.0);
    p.setPen(QPen(QColor(46, 152, 255), 2.0, Qt::DashLine));
    p.setBrush(QColor(46, 152, 255, 36));
    p.drawRoundedRect(gr, 7, 7);
    p.setPen(QColor(46, 152, 255));
    p.drawText(gr, Qt::AlignCenter,
               "+ Drop " + QString::fromStdString(RecipeStore::stepShortTitle(drop_preview_op_.toStdString())));
  }

  p.restore();
}

void PipelineCanvasWidget::mousePressEvent(QMouseEvent* event) {
  setFocus(Qt::MouseFocusReason);
  const QPointF world_pt = screenToWorld(event->localPos());

  if (event->button() == Qt::MiddleButton ||
      (pan_mode_ && event->button() == Qt::LeftButton)) {
    panning_ = true;
    pan_start_mouse_ = event->localPos();
    pan_start_offset_ = pan_offset_;
    setCursor(Qt::ClosedHandCursor);
    return;
  }
  if (event->button() != Qt::LeftButton) return;

  // 1) Port hit -> start interactive Simulink wire drag!
  const double port_tol = std::clamp(13.0 / zoom_, 7.0, 26.0);
  const PortHit ph = hitTestPort(world_pt, port_tol);
  if (ph.valid) {
    wiring_ = true;
    wire_anchor_ = ph;
    wire_cursor_world_ = world_pt;
    wire_hover_target_ = PortHit{};
    wire_hover_ok_ = false;
    setCursor(Qt::CrossCursor);
    emit hoverStatusChanged(
        QString::fromStdString(
            std::string("Wiring ") + portTypeName(ph.type) + " (" +
            (ph.is_output ? "drag to a glowing input port" : "drag to a glowing output port, or drop on canvas to disconnect") +
            ")"),
        false);
    update();
    return;
  }

  // 2) Node body hit -> select & begin dragging block in 2D
  const int hit_nid = hitTestNode(world_pt);
  if (hit_nid >= 0) {
    selected_node_id_ = hit_nid;
    selected_wire_ = WireHit{};
    emit nodeSelected(hit_nid);
    dragging_node_ = true;
    drag_node_id_ = hit_nid;
    drag_node_offset_ = world_pt - nodeRectWorld(hit_nid).topLeft();
    setCursor(Qt::SizeAllCursor);
    update();
    return;
  }

  // 3) Wire hit -> select wire (Delete key disconnects it)
  const double wire_tol = std::clamp(8.0 / zoom_, 5.0, 18.0);
  const WireHit wh = hitTestWire(world_pt, wire_tol);
  if (wh.valid) {
    selected_wire_ = wh;
    selected_node_id_ = -1;
    emit nodeSelected(-1);
    emit hoverStatusChanged(
        QString::fromStdString(
            "Selected wire #" + std::to_string(wh.src_node_id) + "." + wh.src_port +
            " → #" + std::to_string(wh.dst_node_id) + "." + wh.dst_port + " (press Delete to disconnect)"),
        false);
    update();
    return;
  }

  // 4) Empty canvas hit -> start panning
  selected_wire_ = WireHit{};
  panning_ = true;
  pan_start_mouse_ = event->localPos();
  pan_start_offset_ = pan_offset_;
  setCursor(Qt::ClosedHandCursor);
  update();
}

void PipelineCanvasWidget::mouseMoveEvent(QMouseEvent* event) {
  const QPointF world_pt = screenToWorld(event->localPos());

  if (panning_) {
    pan_offset_ = pan_start_offset_ + (event->localPos() - pan_start_mouse_);
    update();
    return;
  }

  if (dragging_node_) {
    const QPointF raw = world_pt - drag_node_offset_;
    const QPointF snapped(std::max(10.0, snapGrid(raw.x())), std::max(10.0, snapGrid(raw.y())));
    if (drag_node_id_ == 0) {
      scene_node_pos_ = snapped;
    } else if (recipe_) {
      for (auto& st : recipe_->steps) {
        if (st.id == drag_node_id_) {
          st.pos_x = static_cast<float>(snapped.x());
          st.pos_y = static_cast<float>(snapped.y());
          break;
        }
      }
    }
    recomputePortLayouts(/*reset_hysteresis=*/false);
    update();
    return;
  }

  if (wiring_ && recipe_) {
    wire_cursor_world_ = world_pt;
    const PortHit target = hitTestPort(world_pt, std::clamp(15.0 / zoom_, 8.0, 28.0));
    wire_hover_target_ = PortHit{};
    wire_hover_ok_ = false;
    wire_hover_msg_.clear();

    if (target.valid && target.is_output != wire_anchor_.is_output) {
      const PortHit& src = wire_anchor_.is_output ? wire_anchor_ : target;
      const PortHit& dst = wire_anchor_.is_output ? target : wire_anchor_;
      std::string reason;
      wire_hover_target_ = target;
      wire_hover_ok_ = RecipeStore::canConnectPorts(
          *recipe_, src.node_id, src.port_name, dst.node_id, dst.port_name, &reason);
      if (wire_hover_ok_) {
        wire_hover_msg_ = QString::fromStdString(
            "✓ Connect " +
            (src.node_id == 0 ? std::string("Scene") : ("#" + std::to_string(src.node_id))) +
            "." + src.port_name + " → #" + std::to_string(dst.node_id) + "." + dst.port_name +
            " (" + portTypeName(src.type) + ")");
      } else {
        wire_hover_msg_ = QString::fromStdString("✖ Blocked: " + reason);
      }
      emit hoverStatusChanged(wire_hover_msg_, !wire_hover_ok_);
    } else {
      emit hoverStatusChanged(
          QString::fromStdString("Dragging " + portTypeName(wire_anchor_.type) + " wire..."), false);
    }
    update();
    return;
  }

  // Passive cursor cue over ports or pan mode
  if (pan_mode_) {
    setCursor(Qt::OpenHandCursor);
  } else {
    const PortHit ph = hitTestPort(world_pt, std::clamp(13.0 / zoom_, 7.0, 26.0));
    setCursor(ph.valid ? Qt::CrossCursor : Qt::ArrowCursor);
  }
}

void PipelineCanvasWidget::mouseReleaseEvent(QMouseEvent* event) {
  if (panning_) {
    panning_ = false;
    setCursor(pan_mode_ ? Qt::OpenHandCursor : Qt::ArrowCursor);
    return;
  }

  if (dragging_node_) {
    dragging_node_ = false;
    setCursor(Qt::ArrowCursor);
    if (drag_node_id_ > 0 && recipe_) {
      for (const auto& st : recipe_->steps) {
        if (st.id == drag_node_id_) {
          emit nodeMoved(drag_node_id_, QPointF(st.pos_x, st.pos_y));
          break;
        }
      }
    }
    drag_node_id_ = -1;
    update();
    return;
  }

  if (wiring_ && event->button() == Qt::LeftButton) {
    const PortHit anchor = wire_anchor_;
    const PortHit target = wire_hover_target_;
    const bool ok = wire_hover_ok_;
    const QString msg = wire_hover_msg_;
    wiring_ = false;
    wire_hover_target_ = PortHit{};
    setCursor(Qt::ArrowCursor);

    if (target.valid && ok) {
      const PortHit& src = anchor.is_output ? anchor : target;
      const PortHit& dst = anchor.is_output ? target : anchor;
      emit portConnected(src.node_id, QString::fromStdString(src.port_name),
                         dst.node_id, QString::fromStdString(dst.port_name));
      emit hoverStatusChanged(msg, false);
    } else if (target.valid && !ok) {
      emit hoverStatusChanged(msg, true);
    } else if (!anchor.is_output && anchor.node_id > 0) {
      // Dropped an input-port drag on empty canvas -> disconnect that input port.
      emit portDisconnected(anchor.node_id, QString::fromStdString(anchor.port_name));
      emit hoverStatusChanged(
          QString::fromStdString("Disconnected #" + std::to_string(anchor.node_id) + "." + anchor.port_name),
          false);
    }
    update();
  }
}

void PipelineCanvasWidget::mouseDoubleClickEvent(QMouseEvent* event) {
  const int nid = hitTestNode(screenToWorld(event->localPos()));
  if (nid > 0) {
    emit toggleEnableRequested(nid);
  }
}

void PipelineCanvasWidget::wheelEvent(QWheelEvent* event) {
  const double steps = static_cast<double>(event->angleDelta().y()) / 120.0;
  if (std::abs(steps) < 1e-4) {
    event->ignore();
    return;
  }
  const double factor = std::pow(1.15, steps);
  zoomAtScreenPoint(zoom_ * factor, event->position());
  event->accept();
}

void PipelineCanvasWidget::contextMenuEvent(QContextMenuEvent* event) {
  if (!recipe_) return;
  const QPointF world_pt = screenToWorld(QPointF(event->pos()));
  QMenu menu(this);

  const PortHit ph = hitTestPort(world_pt, std::clamp(13.0 / zoom_, 7.0, 26.0));
  if (ph.valid && !ph.is_output && ph.node_id > 0) {
    auto* act = menu.addAction(
        QString::fromStdString("Disconnect input '" + ph.port_name + "'"));
    connect(act, &QAction::triggered, this, [this, ph]() {
      emit portDisconnected(ph.node_id, QString::fromStdString(ph.port_name));
    });
    menu.exec(event->globalPos());
    return;
  }

  const WireHit wh = hitTestWire(world_pt, std::clamp(8.0 / zoom_, 5.0, 18.0));
  if (wh.valid) {
    auto* act = menu.addAction("Disconnect Wire");
    connect(act, &QAction::triggered, this, [this, wh]() {
      emit portDisconnected(wh.dst_node_id, QString::fromStdString(wh.dst_port));
    });
    menu.exec(event->globalPos());
    return;
  }

  const int nid = hitTestNode(world_pt);
  if (nid > 0) {
    selected_node_id_ = nid;
    emit nodeSelected(nid);
    auto* a_en = menu.addAction("Toggle Enable / Disable");
    auto* a_aw = menu.addAction("Auto-Wire This Block");
    menu.addSeparator();
    auto* a_del = menu.addAction("Delete Block");
    connect(a_en, &QAction::triggered, this, [this, nid]() { emit toggleEnableRequested(nid); });
    connect(a_aw, &QAction::triggered, this, [this, nid]() { emit autoWireNodeRequested(nid); });
    connect(a_del, &QAction::triggered, this, [this, nid]() {
      emit deleteSelectedRequested(nid, -1, QString());
    });
    menu.exec(event->globalPos());
    return;
  }

  auto* add_m = menu.addMenu("Add Block Here");
  for (const auto& sp : RecipeStore::operationSpecs()) {
    auto* act = add_m->addAction(
        QString::fromUtf8((sp.short_title + "  " + RecipeStore::formatPortSignature(sp.op_key)).c_str()));
    connect(act, &QAction::triggered, this, [this, op = sp.op_key, world_pt]() {
      emit blockDropped(QString::fromStdString(op), world_pt);
    });
  }
  menu.addSeparator();
  auto* a_fit = menu.addAction("Fit View (F)");
  auto* a_tight = menu.addAction("Tight Fit (T)");
  auto* a_home = menu.addAction("Home 100% (Home)");
  connect(a_fit, &QAction::triggered, this, [this]() { fitToView(false); });
  connect(a_tight, &QAction::triggered, this, [this]() { fitToView(true); });
  connect(a_home, &QAction::triggered, this, &PipelineCanvasWidget::zoomHome);
  menu.addSeparator();
  auto* a_lay = menu.addAction("Auto-Layout Diagram");
  connect(a_lay, &QAction::triggered, this, &PipelineCanvasWidget::autoLayoutRequested);
  menu.exec(event->globalPos());
}

void PipelineCanvasWidget::keyPressEvent(QKeyEvent* event) {
  if (event->key() == Qt::Key_Delete || event->key() == Qt::Key_Backspace) {
    if (selected_wire_.valid) {
      emit deleteSelectedRequested(-1, selected_wire_.dst_node_id,
                                   QString::fromStdString(selected_wire_.dst_port));
      selected_wire_ = WireHit{};
      return;
    }
    if (selected_node_id_ > 0) {
      emit deleteSelectedRequested(selected_node_id_, -1, QString());
      return;
    }
  } else if (event->key() == Qt::Key_Plus || event->key() == Qt::Key_Equal) {
    zoomIn();
    return;
  } else if (event->key() == Qt::Key_Minus || event->key() == Qt::Key_Underscore) {
    zoomOut();
    return;
  } else if (event->key() == Qt::Key_F) {
    fitToView(false);
    return;
  } else if (event->key() == Qt::Key_T) {
    fitToView(true);
    return;
  } else if (event->key() == Qt::Key_Home || event->key() == Qt::Key_0) {
    zoomHome();
    return;
  }
  QWidget::keyPressEvent(event);
}

void PipelineCanvasWidget::dragEnterEvent(QDragEnterEvent* event) {
  if (event->mimeData()->hasFormat(DraggableBlockList::kMimeType)) {
    drop_preview_active_ = true;
    drop_preview_op_ = QString::fromUtf8(event->mimeData()->data(DraggableBlockList::kMimeType));
    drop_preview_world_ = screenToWorld(event->posF());
    event->acceptProposedAction();
    update();
  }
}

void PipelineCanvasWidget::dragMoveEvent(QDragMoveEvent* event) {
  if (event->mimeData()->hasFormat(DraggableBlockList::kMimeType)) {
    drop_preview_world_ = screenToWorld(event->posF());
    event->acceptProposedAction();
    update();
  }
}

void PipelineCanvasWidget::dragLeaveEvent(QDragLeaveEvent* /*event*/) {
  drop_preview_active_ = false;
  update();
}

void PipelineCanvasWidget::dropEvent(QDropEvent* event) {
  drop_preview_active_ = false;
  if (!event->mimeData()->hasFormat(DraggableBlockList::kMimeType)) return;
  const QString op_key = QString::fromUtf8(event->mimeData()->data(DraggableBlockList::kMimeType));
  const QPointF wp = screenToWorld(event->posF());
  const QPointF snapped(std::max(10.0, snapGrid(wp.x() - kBlockW * 0.5)),
                        std::max(10.0, snapGrid(wp.y() - 36.0)));
  event->acceptProposedAction();
  emit blockDropped(op_key, snapped);
  update();
}

// ============================================================================
// PipelineRecipeDialog
// ============================================================================

PipelineRecipeDialog::PipelineRecipeDialog(
    RecipeStore* store,
    std::string recipe_file_path,
    const PresetStore* preset_store,
    const std::vector<std::string>& vehicle_names,
    QWidget* parent)
    : QDialog(parent),
      store_(store),
      recipe_file_path_(std::move(recipe_file_path)),
      preset_store_(preset_store),
      vehicle_names_(vehicle_names) {
  setWindowTitle("TerraKin Pipeline Recipe Builder — Typed Multi-I/O Block Diagram");
  resize(1080, 680);
  last_normal_size_ = QSize(1080, 680);
  buildUi();
  rebuildRecipeCombo(0);
}

void PipelineRecipeDialog::applyInitialGeometry(int w, int h, bool maximized) {
  int rw = std::clamp(w, 760, 7680);
  int rh = std::clamp(h, 500, 4320);
  if (const QScreen* scr = QGuiApplication::primaryScreen()) {
    const QRect avail = scr->availableGeometry();
    if (avail.width() > 800 && avail.height() > 600) {
      rw = std::min(rw, avail.width());
      rh = std::min(rh, avail.height());
    }
  }
  last_normal_size_ = QSize(rw, rh);
  was_maximized_ = maximized;
  resize(rw, rh);
  if (maximized) {
    setWindowState(windowState() | Qt::WindowMaximized);
  } else {
    setWindowState(windowState() & ~Qt::WindowMaximized);
  }
}

void PipelineRecipeDialog::resizeEvent(QResizeEvent* event) {
  QDialog::resizeEvent(event);
  if (isVisible()) {
    was_maximized_ = isMaximized();
    if (!isMaximized() && !isMinimized() && width() >= 760 && height() >= 500) {
      last_normal_size_ = size();
    }
  }
}

void PipelineRecipeDialog::changeEvent(QEvent* event) {
  QDialog::changeEvent(event);
  if (event && event->type() == QEvent::WindowStateChange && isVisible()) {
    was_maximized_ = isMaximized();
    if (!isMaximized() && !isMinimized() && width() >= 760 && height() >= 500) {
      last_normal_size_ = size();
    }
  }
}

int PipelineRecipeDialog::selectedRecipeIndex() const {
  return cmb_recipes_ ? cmb_recipes_->currentIndex() : -1;
}

PipelineRecipe* PipelineRecipeDialog::currentRecipe() {
  if (!store_ || !cmb_recipes_) return nullptr;
  const int idx = cmb_recipes_->currentIndex();
  if (idx < 0 || static_cast<std::size_t>(idx) >= store_->size()) return nullptr;
  return const_cast<PipelineRecipe*>(&store_->recipes()[static_cast<std::size_t>(idx)]);
}

PipelineStep* PipelineRecipeDialog::findSelectedStep() {
  auto* r = currentRecipe();
  if (!r || selected_node_id_ <= 0) return nullptr;
  for (auto& st : r->steps) {
    if (st.id == selected_node_id_) return &st;
  }
  return nullptr;
}

void PipelineRecipeDialog::buildUi() {
  auto* root = new QVBoxLayout(this);
  root->setContentsMargins(10, 8, 10, 8);
  root->setSpacing(6);

  // ===== TOP COMPACT RECIPE BAR =====
  auto* top_bar = new QHBoxLayout();
  top_bar->setSpacing(6);
  top_bar->addWidget(new QLabel("Recipe:", this));

  cmb_recipes_ = new QComboBox(this);
  cmb_recipes_->setObjectName("cmb_recipes");
  cmb_recipes_->setMinimumWidth(260);
  connect(cmb_recipes_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &PipelineRecipeDialog::onRecipeSelectionChanged);
  top_bar->addWidget(cmb_recipes_);

  auto* btn_rmenu = new QToolButton(this);
  btn_rmenu->setText(QString::fromUtf8("⋯"));
  btn_rmenu->setPopupMode(QToolButton::InstantPopup);
  btn_rmenu->setFixedWidth(30);
  btn_rmenu->setToolTip(QString::fromUtf8("Tarif yönetimi: Yeni, Kopyala, Yeniden Adlandır, Sil veya Varsayılanları Geri Yükle."));
  auto* rmenu = new QMenu(btn_rmenu);
  connect(rmenu->addAction("+ New Blank Recipe"), &QAction::triggered, this, &PipelineRecipeDialog::onNewRecipe);
  connect(rmenu->addAction("Duplicate Current"), &QAction::triggered, this, &PipelineRecipeDialog::onDuplicateRecipe);
  connect(rmenu->addAction("Rename Current..."), &QAction::triggered, this, &PipelineRecipeDialog::onRenameRecipe);
  auto* act_del_rec = rmenu->addAction("Delete Current");
  connect(act_del_rec, &QAction::triggered, this, &PipelineRecipeDialog::onDeleteRecipe);
  rmenu->addSeparator();
  connect(rmenu->addAction("Reset Built-In Starter Recipes"), &QAction::triggered, this, &PipelineRecipeDialog::onResetRecipes);
  connect(rmenu, &QMenu::aboutToShow, this, [this, act_del_rec]() {
    act_del_rec->setEnabled(store_ && store_->size() > 1u);
  });
  btn_rmenu->setMenu(rmenu);
  top_bar->addWidget(btn_rmenu);

  top_bar->addSpacing(8);
  top_bar->addWidget(new QLabel("Notes:", this));
  edt_recipe_desc_ = new QLineEdit(this);
  edt_recipe_desc_->setPlaceholderText("Optional terrain-independent workflow notes...");
  connect(edt_recipe_desc_, &QLineEdit::editingFinished, this, &PipelineRecipeDialog::onRecipeDescEdited);
  top_bar->addWidget(edt_recipe_desc_, 1);
  root->addLayout(top_bar);

  // ===== MAIN 3-ZONE SPLITTER (Block Library | Simulink Canvas | Block Inspector) =====
  auto* split = new QSplitter(Qt::Horizontal, this);
  split->setChildrenCollapsible(false);

  // ----- LEFT: Draggable Block Library + Port Legend -----
  auto* lib_box = new QGroupBox("Block Library (Drag to Canvas)", split);
  lib_box->setMinimumWidth(185);
  auto* lib_lay = new QVBoxLayout(lib_box);
  lib_lay->setContentsMargins(6, 8, 6, 6);
  lib_lay->setSpacing(6);

  lst_library_ = new DraggableBlockList(lib_box);
  lst_library_->setObjectName("lst_library");
  for (const auto& sp : RecipeStore::operationSpecs()) {
    const QString txt = QString::fromUtf8(
        (sp.short_title + "\n" + RecipeStore::formatPortSignature(sp.op_key)).c_str());
    auto* item = new QListWidgetItem(makeColorDotIcon(colorForCategory(sp.category)), txt, lst_library_);
    item->setData(Qt::UserRole, QString::fromStdString(sp.op_key));
    item->setToolTip(QString::fromUtf8(
        (sp.title + " — " + RecipeStore::formatPortSignature(sp.op_key) +
         "\nTuvale sürükleyip bırakın veya çift tıklayarak ekleyin.").c_str()));
  }
  connect(lst_library_, &QListWidget::itemDoubleClicked,
          this, &PipelineRecipeDialog::onBlockLibraryDoubleClicked);
  lib_lay->addWidget(lst_library_, 1);

  auto* lbl_tip = new QLabel(
      QString::fromUtf8(
          "• Sürükle-bırak: soldan blok çekin.\n"
          "• Kablolama: sağ çıkış okundan sol giriş soketine sürükleyin.\n"
          "• Kısıtlar: yalnız uyumlu tip ve döngüsüz bağlara izin verilir."),
      lib_box);
  lbl_tip->setProperty("role", "toolhint");
  lbl_tip->setWordWrap(true);
  lib_lay->addWidget(lbl_tip);

  // Compact typed port color legend
  auto* leg_box = new QGroupBox("Port Data Types", lib_box);
  auto* leg_grid = new QGridLayout(leg_box);
  leg_grid->setContentsMargins(6, 6, 6, 6);
  leg_grid->setSpacing(4);
  const std::vector<PortDataType> all_types = {
      PortDataType::Octree, PortDataType::PointCloud, PortDataType::GroundSurface,
      PortDataType::NoGoMap, PortDataType::Mesh, PortDataType::PlanRun};
  for (std::size_t i = 0; i < all_types.size(); ++i) {
    auto* l = new QLabel(
        QString::fromStdString(portTypeShortTag(all_types[i]) + " " + portTypeName(all_types[i])),
        leg_box);
    l->setStyleSheet(QString("font-size: 11px; color: %1; font-weight: 600;")
                         .arg(colorForPortType(all_types[i]).darker(115).name()));
    leg_grid->addWidget(l, static_cast<int>(i / 2u), static_cast<int>(i % 2u));
  }
  lib_lay->addWidget(leg_box);

  // ----- CENTER: Interactive Simulink Canvas -----
  auto* center_w = new QWidget(split);
  auto* center_lay = new QVBoxLayout(center_w);
  center_lay->setContentsMargins(0, 0, 0, 0);
  center_lay->setSpacing(4);

  auto* cbar = new QHBoxLayout();
  cbar->setSpacing(3);
  auto mkMiniBtn = [&](const QString& label, const char* tip) {
    auto* b = new QToolButton(center_w);
    b->setText(label);
    b->setAutoRaise(false);
    b->setToolTip(QString::fromUtf8(tip));
    b->setStyleSheet(
        "QToolButton { padding: 2px 6px; font-size: 11px; min-height: 20px; }"
        "QToolButton:checked { background-color: #2e98ff; color: white; border-radius: 3px; }");
    return b;
  };

  auto* btn_layout = mkMiniBtn("Layout", "Blokları topolojik akış sütunlarına göre düzenli hizalar.");
  auto* btn_autowire = mkMiniBtn("Wire", "Bağlanmamış veya bozuk portları en uygun üst akış çıkışlarına bağlar.");
  auto* btn_del_sel = mkMiniBtn("Del", "Seçili bloğu veya kabloyu siler (Delete tuşu).");
  connect(btn_layout, &QToolButton::clicked, this, &PipelineRecipeDialog::onAutoLayout);
  connect(btn_autowire, &QToolButton::clicked, this, &PipelineRecipeDialog::onAutoWireAll);
  connect(btn_del_sel, &QToolButton::clicked, this, [this]() {
    if (selected_node_id_ > 0) onDeleteSelected(selected_node_id_, -1, QString());
  });
  cbar->addWidget(btn_layout);
  cbar->addWidget(btn_autowire);
  cbar->addWidget(btn_del_sel);

  auto* sep = new QFrame(center_w);
  sep->setFrameShape(QFrame::VLine);
  sep->setFrameShadow(QFrame::Sunken);
  cbar->addWidget(sep);

  auto* btn_zout = mkMiniBtn(QString::fromUtf8("−"), "Uzaklaştır (- tuşu veya fare tekerleği aşağı).");
  auto* btn_zin = mkMiniBtn("+", "Yakınlaştır (+ tuşu veya fare tekerleği yukarı; port metinleri birebir doğrusal büyür).");
  auto* btn_pan = mkMiniBtn("Pan", "Kaydırma modu: etkinleştirildiğinde tuvalin herhangi bir yerinden sol sürükleme ile gezinin (her zaman orta tuş veya boş alanda sürükleme ile de çalışır).");
  btn_pan->setCheckable(true);
  auto* btn_fit = mkMiniBtn("Fit", "Tüm blokları ve port etiketlerini rahat kenar boşluğuyla tuvale sığdırır (Kısayol: F).");
  auto* btn_tight = mkMiniBtn("Tight", "Blokları ve port etiketlerini minimum kenar boşluğuyla sıkıca tuvale yaklaştırır (Kısayol: T).");
  auto* btn_home = mkMiniBtn("Home 100%", "Yakınlaştırmayı %100 ve konumu başlangıca sıfırlar (Kısayol: Home veya 0).");
  btn_zout->setObjectName("btn_canvas_zoom_out");
  btn_zin->setObjectName("btn_canvas_zoom_in");
  btn_home->setObjectName("btn_canvas_home");
  btn_fit->setObjectName("btn_canvas_fit");
  btn_tight->setObjectName("btn_canvas_tight");
  btn_pan->setObjectName("btn_canvas_pan");

  cbar->addWidget(btn_zout);
  cbar->addWidget(btn_zin);
  cbar->addWidget(btn_pan);
  cbar->addWidget(btn_fit);
  cbar->addWidget(btn_tight);
  cbar->addWidget(btn_home);

  lbl_canvas_hint_ = new QLabel(
      QString::fromUtf8("Wheel: zoom | Drag: move/pan"), center_w);
  lbl_canvas_hint_->setProperty("role", "toolhint");
  lbl_canvas_hint_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  lbl_canvas_hint_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  cbar->addWidget(lbl_canvas_hint_, 1);
  center_lay->addLayout(cbar);

  canvas_ = new PipelineCanvasWidget(center_w);
  canvas_->setObjectName("pipeline_canvas");
  connect(btn_zin, &QToolButton::clicked, canvas_, &PipelineCanvasWidget::zoomIn);
  connect(btn_zout, &QToolButton::clicked, canvas_, &PipelineCanvasWidget::zoomOut);
  connect(btn_pan, &QToolButton::toggled, canvas_, &PipelineCanvasWidget::setPanMode);
  connect(btn_fit, &QToolButton::clicked, canvas_, [this]() { canvas_->fitToView(false); });
  connect(btn_tight, &QToolButton::clicked, canvas_, [this]() { canvas_->fitToView(true); });
  connect(btn_home, &QToolButton::clicked, canvas_, &PipelineCanvasWidget::zoomHome);
  connect(canvas_, &PipelineCanvasWidget::zoomChanged, btn_home, [btn_home](double z) {
    btn_home->setText(QString("Home %1%").arg(static_cast<int>(std::round(z * 100.0))));
  });
  connect(canvas_, &PipelineCanvasWidget::blockDropped, this, &PipelineRecipeDialog::onBlockDropped);
  connect(canvas_, &PipelineCanvasWidget::nodeSelected, this, &PipelineRecipeDialog::onCanvasNodeSelected);
  connect(canvas_, &PipelineCanvasWidget::nodeMoved, this, &PipelineRecipeDialog::onCanvasNodeMoved);
  connect(canvas_, &PipelineCanvasWidget::portConnected, this, &PipelineRecipeDialog::onCanvasPortConnected);
  connect(canvas_, &PipelineCanvasWidget::portDisconnected, this, &PipelineRecipeDialog::onCanvasPortDisconnected);
  connect(canvas_, &PipelineCanvasWidget::deleteSelectedRequested, this, &PipelineRecipeDialog::onDeleteSelected);
  connect(canvas_, &PipelineCanvasWidget::toggleEnableRequested, this, &PipelineRecipeDialog::onToggleNodeEnabled);
  connect(canvas_, &PipelineCanvasWidget::autoWireNodeRequested, this, &PipelineRecipeDialog::onAutoWireSingleNode);
  connect(canvas_, &PipelineCanvasWidget::autoLayoutRequested, this, &PipelineRecipeDialog::onAutoLayout);
  connect(canvas_, &PipelineCanvasWidget::hoverStatusChanged, this,
          [this](const QString& txt, bool is_err) {
            lbl_canvas_hint_->setText(txt);
            lbl_canvas_hint_->setStyleSheet(
                is_err ? "color: #d63636; font-weight: 600;" : "");
          });
  center_lay->addWidget(canvas_, 1);

  // ----- RIGHT: Selected Block Ports & Parameter Inspector -----
  auto* right_box = new QGroupBox("Block Ports & Parameters", split);
  right_box->setMinimumWidth(240);
  auto* right_lay = new QVBoxLayout(right_box);
  right_lay->setContentsMargins(8, 8, 8, 8);
  right_lay->setSpacing(6);

  auto* hdr_row = new QHBoxLayout();
  lbl_step_hdr_ = new QLabel("Select a block on the canvas", right_box);
  lbl_step_hdr_->setProperty("role", "toolheader");
  lbl_step_hdr_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  chk_step_enabled_ = new QCheckBox("Enabled", right_box);
  chk_step_enabled_->setEnabled(false);
  connect(chk_step_enabled_, &QCheckBox::toggled, this, &PipelineRecipeDialog::onStepEnabledToggled);
  btn_del_block_ = new QPushButton("Remove", right_box);
  btn_del_block_->setEnabled(false);
  connect(btn_del_block_, &QPushButton::clicked, this, [this]() {
    if (selected_node_id_ > 0) onDeleteSelected(selected_node_id_, -1, QString());
  });
  hdr_row->addWidget(lbl_step_hdr_, 1);
  hdr_row->addWidget(chk_step_enabled_);
  hdr_row->addWidget(btn_del_block_);
  right_lay->addLayout(hdr_row);

  // Typed Input Wiring + Outputs Summary
  auto* grp_ports = new QGroupBox("Typed Input Connections", right_box);
  auto* pl = new QVBoxLayout(grp_ports);
  pl->setContentsMargins(6, 8, 6, 6);
  pl->setSpacing(4);
  port_box_ = new QWidget(grp_ports);
  port_form_ = new QFormLayout(port_box_);
  port_form_->setContentsMargins(0, 0, 0, 0);
  port_form_->setSpacing(4);
  pl->addWidget(port_box_);
  lbl_outputs_info_ = new QLabel("", grp_ports);
  lbl_outputs_info_->setProperty("role", "toolhint");
  lbl_outputs_info_->setWordWrap(true);
  pl->addWidget(lbl_outputs_info_);
  right_lay->addWidget(grp_ports);

  // Preset + Stacked Parameters
  auto* pr_row = new QHBoxLayout();
  pr_row->setSpacing(6);
  pr_row->addWidget(new QLabel("Fill from Preset:", right_box));
  cmb_step_preset_ = new QComboBox(right_box);
  cmb_step_preset_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
  cmb_step_preset_->setMinimumContentsLength(10);
  connect(cmb_step_preset_, QOverload<int>::of(&QComboBox::activated),
          this, &PipelineRecipeDialog::onApplyPresetToStep);
  pr_row->addWidget(cmb_step_preset_, 1);
  right_lay->addLayout(pr_row);

  auto* scroll = new QScrollArea(right_box);
  scroll->setWidgetResizable(true);
  scroll->setFrameShape(QFrame::NoFrame);
  scroll->setMinimumWidth(220);
  stack_params_ = new QStackedWidget(scroll);

  auto wireDbl = [&](QDoubleSpinBox* s) {
    connect(s, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { onStepParamsEdited(); });
  };
  auto wireInt = [&](QSpinBox* s) {
    connect(s, QOverload<int>::of(&QSpinBox::valueChanged),
            this, [this](int) { onStepParamsEdited(); });
  };
  auto wireCmb = [&](QComboBox* c) {
    c->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    c->setMinimumContentsLength(10);
    connect(c, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { onStepParamsEdited(); });
  };
  auto wireChk = [&](QCheckBox* c) {
    connect(c, &QCheckBox::toggled, this, [this](bool) { onStepParamsEdited(); });
  };

  // Page 0: Empty / Scene Input
  {
    auto* p = new QWidget();
    auto* l = new QVBoxLayout(p);
    auto* lbl = new QLabel(
        QString::fromUtf8(
            "Tuvalden bir bloğa tıklayarak port bağlantılarını ve parametrelerini düzenleyin.\n\n"
            "Scene Input (#0) bloğu açık .tkoc Octree haritasını (octree) ve aktif nokta bulutu katmanını (active_cloud) sağlar."),
        p);
    lbl->setWordWrap(true);
    l->addWidget(lbl);
    l->addStretch(1);
    stack_params_->addWidget(p);
  }

  // Page 1: Extract 3D ROI
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    cmb_roi_mode_ = new QComboBox(p);
    cmb_roi_mode_->addItems({
        "Auto-Center around Map Center (W×W m)",
        "Full Map Bounds",
        "Keep Current ROI Box"});
    spn_roi_span_ = mkDbl(20.0, 600.0, 120.0, 10.0, 0);
    spn_roi_span_->setSuffix(" m");
    spn_roi_max_pts_ = mkInt(50000, 10000000, 2000000, 100000);
    wireCmb(cmb_roi_mode_);
    wireDbl(spn_roi_span_);
    wireInt(spn_roi_max_pts_);
    f->addRow("ROI Strategy:", cmb_roi_mode_);
    f->addRow("Auto-Center Span:", spn_roi_span_);
    f->addRow("Max Points:", spn_roi_max_pts_);
    stack_params_->addWidget(p);
  }

  // Page 2: Voxel Downsample
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    spn_vox_size_ = mkDbl(0.02, 5.0, 0.15, 0.05, 2);
    spn_vox_size_->setSuffix(" m");
    cmb_vox_mode_ = new QComboBox(p);
    cmb_vox_mode_->addItems({"Centroid (Mean)", "Lowest Z (Ground Preserving)"});
    wireDbl(spn_vox_size_);
    wireCmb(cmb_vox_mode_);
    f->addRow("Voxel Size:", spn_vox_size_);
    f->addRow("Aggregation:", cmb_vox_mode_);
    stack_params_->addWidget(p);
  }

  // Page 3: Rising Rigid Support Planes
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    spn_rp_scales_ = mkInt(1, 4, 3);
    spn_rp_tile_ = mkDbl(2.0, 25.0, 4.0, 1.0, 1);
    spn_rp_overlap_ = mkInt(0, 75, 50, 10);
    spn_rp_overlap_->setSuffix(" %");
    spn_rp_subcell_ = mkDbl(0.15, 2.0, 0.50, 0.05, 2);
    spn_rp_lift_ = mkDbl(0.05, 0.45, 0.25, 0.02, 2);
    spn_rp_max_slope_ = mkDbl(5.0, 55.0, 30.0, 2.0, 1);
    spn_rp_gband_ = mkDbl(0.04, 0.80, 0.22, 0.02, 2);
    spn_rp_canopy_ = mkDbl(0.80, 6.0, 2.00, 0.20, 2);
    chk_rp_raw_polish_ = new QCheckBox("Area-Balanced Raw-Point Polish", p);
    chk_rp_recenter_ = new QCheckBox("Recenter Ground Mode (+ σ_z)", p);
    chk_rp_bridge_ = new QCheckBox("Bridge Canopy / Roof Tiles", p);
    chk_rp_tile_mesh_ = new QCheckBox("Emit Rigid Tile Planes Mesh", p);
    chk_rp_ground_mesh_ = new QCheckBox("Emit Blended Ground Mesh", p);
    chk_rp_height_color_ = new QCheckBox("Color by Height Above Ground", p);
    wireInt(spn_rp_scales_); wireDbl(spn_rp_tile_); wireInt(spn_rp_overlap_);
    wireDbl(spn_rp_subcell_); wireDbl(spn_rp_lift_); wireDbl(spn_rp_max_slope_);
    wireDbl(spn_rp_gband_); wireDbl(spn_rp_canopy_);
    wireChk(chk_rp_raw_polish_); wireChk(chk_rp_recenter_); wireChk(chk_rp_bridge_);
    wireChk(chk_rp_tile_mesh_); wireChk(chk_rp_ground_mesh_); wireChk(chk_rp_height_color_);
    f->addRow("Pyramid Scales:", spn_rp_scales_);
    f->addRow("Finest Tile L₀ (m):", spn_rp_tile_);
    f->addRow("Tile Overlap:", spn_rp_overlap_);
    f->addRow("Finest Voxel h₀ (m):", spn_rp_subcell_);
    f->addRow("Upward Lift p_up:", spn_rp_lift_);
    f->addRow("Max Tilt (°):", spn_rp_max_slope_);
    f->addRow("Ground Band (m):", spn_rp_gband_);
    f->addRow("Canopy Split (m):", spn_rp_canopy_);
    f->addRow(chk_rp_raw_polish_);
    f->addRow(chk_rp_recenter_);
    f->addRow(chk_rp_bridge_);
    f->addRow(chk_rp_tile_mesh_);
    f->addRow(chk_rp_ground_mesh_);
    f->addRow(chk_rp_height_color_);
    stack_params_->addWidget(p);
  }

  // Page 4: Extract Height Band
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    spn_hb_min_cm_ = mkDbl(-500.0, 5000.0, 25.0, 5.0, 1);
    spn_hb_min_cm_->setSuffix(" cm");
    spn_hb_max_cm_ = mkDbl(-500.0, 5000.0, 220.0, 5.0, 1);
    spn_hb_max_cm_->setSuffix(" cm");
    chk_hb_invert_ = new QCheckBox("Invert Band (Keep Outside)", p);
    chk_hb_normal_ = new QCheckBox("Use Surface-Normal Clearance h⊥", p);
    wireDbl(spn_hb_min_cm_); wireDbl(spn_hb_max_cm_);
    wireChk(chk_hb_invert_); wireChk(chk_hb_normal_);
    f->addRow("Min Height:", spn_hb_min_cm_);
    f->addRow("Max Height:", spn_hb_max_cm_);
    f->addRow(chk_hb_invert_);
    f->addRow(chk_hb_normal_);
    stack_params_->addWidget(p);
  }

  // Page 5: No-Go Zones
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    spn_ng_cell_ = mkDbl(0.10, 1.50, 0.25, 0.05, 2);
    spn_ng_cell_->setSuffix(" m");
    spn_ng_min_cm_ = mkDbl(5.0, 300.0, 30.0, 5.0, 0);
    spn_ng_min_cm_->setSuffix(" cm");
    spn_ng_max_cm_ = mkDbl(50.0, 600.0, 230.0, 10.0, 0);
    spn_ng_max_cm_->setSuffix(" cm");
    spn_ng_vspan_cm_ = mkDbl(0.0, 150.0, 20.0, 5.0, 0);
    spn_ng_vspan_cm_->setSuffix(" cm");
    spn_ng_min_pts_ = mkInt(1, 50, 3);
    spn_ng_min_cluster_ = mkInt(1, 100, 3);
    spn_ng_max_slope_ = mkDbl(5.0, 55.0, 24.0, 2.0, 1);
    spn_ng_max_slope_->setSuffix(" °");
    spn_ng_inflate_ = mkDbl(0.0, 3.0, 0.60, 0.10, 2);
    spn_ng_inflate_->setSuffix(" m");
    chk_ng_adaptive_ = new QCheckBox("Adaptive Ground-Noise Floor", p);
    chk_ng_occluded_ = new QCheckBox("Mark Bridged Interiors No-Go", p);
    chk_ng_show_trav_ = new QCheckBox("Show Green Traversable Mesh", p);
    chk_ng_add_cloud_ = new QCheckBox("Emit Verified Obstacle Cloud", p);
    wireDbl(spn_ng_cell_); wireDbl(spn_ng_min_cm_); wireDbl(spn_ng_max_cm_);
    wireDbl(spn_ng_vspan_cm_); wireInt(spn_ng_min_pts_); wireInt(spn_ng_min_cluster_);
    wireDbl(spn_ng_max_slope_); wireDbl(spn_ng_inflate_);
    wireChk(chk_ng_adaptive_); wireChk(chk_ng_occluded_);
    wireChk(chk_ng_show_trav_); wireChk(chk_ng_add_cloud_);
    f->addRow("Grid Cell:", spn_ng_cell_);
    f->addRow("Corridor Min:", spn_ng_min_cm_);
    f->addRow("Corridor Max:", spn_ng_max_cm_);
    f->addRow("Min Vertical Span:", spn_ng_vspan_cm_);
    f->addRow("Min Pts / Cell:", spn_ng_min_pts_);
    f->addRow("Min Cluster Cells:", spn_ng_min_cluster_);
    f->addRow("Max Slope:", spn_ng_max_slope_);
    f->addRow("Safety Inflation:", spn_ng_inflate_);
    f->addRow(chk_ng_adaptive_);
    f->addRow(chk_ng_occluded_);
    f->addRow(chk_ng_show_trav_);
    f->addRow(chk_ng_add_cloud_);
    stack_params_->addWidget(p);
  }

  // Page 6: TerraKin Route Planning
  {
    auto* p = new QWidget();
    auto* f = new QFormLayout(p);
    cmb_pl_mode_ = new QComboBox(p);
    cmb_pl_mode_->addItems({
        "Selected Vehicle (B1 + B2 + TerraKin)",
        "Compare All 5 Core Vehicles (TerraKin SE2)"});
    cmb_pl_vehicle_ = new QComboBox(p);
    for (const auto& vn : vehicle_names_) {
      cmb_pl_vehicle_->addItem(QString::fromStdString(vn));
    }
    if (cmb_pl_vehicle_->count() == 0) {
      cmb_pl_vehicle_->addItems({"Motorcycle", "AGV", "Passenger Car", "Jeep", "Truck"});
    }
    cmb_pl_path_style_ = new QComboBox(p);
    cmb_pl_path_style_->addItems({
        "Tesla Ribbon + Chevrons (>)",
        "Wheel Tracks + Arrows",
        "Luminous Neon Core",
        "Dashed Line + Footprint"});
    spn_pl_res_ = mkDbl(0.25, 1.50, 0.50, 0.10, 2);
    spn_pl_res_->setSuffix(" m");
    chk_pl_canopy_ = new QCheckBox("Separate Canopy & Vertical Obstacles", p);
    chk_pl_roofs_ = new QCheckBox("Filter Disconnected Roofs", p);
    wireCmb(cmb_pl_mode_); wireCmb(cmb_pl_vehicle_); wireCmb(cmb_pl_path_style_);
    wireDbl(spn_pl_res_); wireChk(chk_pl_canopy_); wireChk(chk_pl_roofs_);
    f->addRow("Plan Mode:", cmb_pl_mode_);
    f->addRow("Vehicle:", cmb_pl_vehicle_);
    f->addRow("Path Style:", cmb_pl_path_style_);
    f->addRow("Terrain Res:", spn_pl_res_);
    f->addRow(chk_pl_canopy_);
    f->addRow(chk_pl_roofs_);
    stack_params_->addWidget(p);
  }

  scroll->setWidget(stack_params_);
  right_lay->addWidget(scroll, 1);

  split->setSizes({200, 590, 280});
  root->addWidget(split, 1);

  // ===== FOOTER: LIVE DAG CONSTRAINT VALIDATION + RUN =====
  auto* foot = new QHBoxLayout();
  lbl_validation_ = new QLabel("", this);
  lbl_validation_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  lbl_validation_->setWordWrap(true);
  foot->addWidget(lbl_validation_, 1);

  auto* btn_close = new QPushButton("Close", this);
  connect(btn_close, &QPushButton::clicked, this, &QDialog::accept);
  foot->addWidget(btn_close);

  btn_run_ = new QPushButton(QString::fromUtf8("▶ Run Recipe on Active Terrain"), this);
  btn_run_->setProperty("role", "primary");
  connect(btn_run_, &QPushButton::clicked, this, &PipelineRecipeDialog::onRunSelectedRecipe);
  foot->addWidget(btn_run_);
  root->addLayout(foot);
}

void PipelineRecipeDialog::rebuildRecipeCombo(int select_row) {
  if (!store_ || !cmb_recipes_) return;
  syncing_ = true;
  const int prev = (select_row >= 0) ? select_row : cmb_recipes_->currentIndex();
  cmb_recipes_->clear();
  for (const auto& r : store_->recipes()) {
    cmb_recipes_->addItem(QString::fromStdString(r.name));
  }
  const int target = (cmb_recipes_->count() > 0)
                         ? std::clamp(prev < 0 ? 0 : prev, 0, cmb_recipes_->count() - 1)
                         : -1;
  cmb_recipes_->setCurrentIndex(target);
  syncing_ = false;
  onRecipeSelectionChanged(target);
}

void PipelineRecipeDialog::onRecipeSelectionChanged(int /*idx*/) {
  if (syncing_) return;
  auto* r = currentRecipe();
  syncing_ = true;
  if (r) {
    edt_recipe_desc_->setEnabled(true);
    edt_recipe_desc_->setText(QString::fromStdString(r->description));
    selected_node_id_ = r->steps.empty() ? -1 : r->steps.front().id;
  } else {
    edt_recipe_desc_->setEnabled(false);
    edt_recipe_desc_->clear();
    selected_node_id_ = -1;
  }
  syncing_ = false;
  if (canvas_) canvas_->resetView();
  refreshAllViews();
}

void PipelineRecipeDialog::onRecipeDescEdited() {
  if (syncing_) return;
  if (auto* r = currentRecipe()) {
    r->description = edt_recipe_desc_->text().trimmed().toStdString();
    saveAndNotify();
  }
}

void PipelineRecipeDialog::onNewRecipe() {
  if (!store_) return;
  std::string name = "Custom Diagram";
  for (int k = 1; k < 200; ++k) {
    bool exists = false;
    for (const auto& r : store_->recipes()) {
      if (r.name == name) { exists = true; break; }
    }
    if (!exists) break;
    name = "Custom Diagram #" + std::to_string(k);
  }
  PipelineRecipe r;
  r.name = name;
  r.description = "Drag blocks from the left library and connect typed ports.";
  std::size_t idx = 0;
  if (store_->addRecipe(r, &idx)) {
    saveAndNotify();
    rebuildRecipeCombo(static_cast<int>(idx));
  }
}

void PipelineRecipeDialog::onDuplicateRecipe() {
  auto* src = currentRecipe();
  if (!store_ || !src) return;
  PipelineRecipe copy = *src;
  std::string name = src->name + " (Copy)";
  for (int k = 2; k < 200; ++k) {
    bool exists = false;
    for (const auto& r : store_->recipes()) {
      if (r.name == name) { exists = true; break; }
    }
    if (!exists) break;
    name = src->name + " (Copy " + std::to_string(k) + ")";
  }
  copy.name = name;
  std::size_t idx = 0;
  if (store_->addRecipe(copy, &idx)) {
    saveAndNotify();
    rebuildRecipeCombo(static_cast<int>(idx));
  }
}

void PipelineRecipeDialog::onRenameRecipe() {
  auto* r = currentRecipe();
  const int row = cmb_recipes_->currentIndex();
  if (!store_ || !r || row < 0) return;
  bool ok = false;
  const QString next = QInputDialog::getText(
      this, "Rename Recipe", "Recipe name:", QLineEdit::Normal,
      QString::fromStdString(r->name), &ok);
  if (!ok) return;
  const std::string clean = next.trimmed().toStdString();
  if (clean.empty() || clean == r->name) return;
  if (!store_->renameRecipe(static_cast<std::size_t>(row), clean)) {
    QMessageBox::warning(this, "Duplicate Name", "Another recipe already uses that name.");
    return;
  }
  saveAndNotify();
  rebuildRecipeCombo(row);
}

void PipelineRecipeDialog::onDeleteRecipe() {
  const int row = cmb_recipes_->currentIndex();
  if (!store_ || store_->size() <= 1u || row < 0) return;
  if (store_->deleteRecipe(static_cast<std::size_t>(row))) {
    saveAndNotify();
    rebuildRecipeCombo(std::max(0, row - 1));
  }
}

void PipelineRecipeDialog::onResetRecipes() {
  if (!store_) return;
  if (QMessageBox::question(
          this, "Reset Recipes",
          "Restore built-in starter diagrams? Custom recipes will be replaced.") != QMessageBox::Yes) {
    return;
  }
  store_->resetToDefaults();
  saveAndNotify();
  rebuildRecipeCombo(0);
}

void PipelineRecipeDialog::onBlockDropped(const QString& op_key, const QPointF& world_pos) {
  auto* r = currentRecipe();
  if (!r) return;
  const std::string op = op_key.toStdString();
  if (!RecipeStore::findOperationSpec(op)) return;

  PipelineStep st = RecipeStore::makeDefaultStep(op);
  st.id = RecipeStore::allocateNextNodeId(*r);
  st.pos_x = static_cast<float>(std::max(10.0, snapGrid(world_pos.x())));
  st.pos_y = static_cast<float>(std::max(10.0, snapGrid(world_pos.y())));
  r->steps.push_back(std::move(st));
  auto& added = r->steps.back();
  RecipeStore::autoWireNode(*r, added.id, added, /*overwrite_existing=*/true);

  selected_node_id_ = added.id;
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onBlockLibraryDoubleClicked(QListWidgetItem* item) {
  if (!item) return;
  auto* r = currentRecipe();
  if (!r) return;
  const QString op = item->data(Qt::UserRole).toString();
  // Place cleanly to the right of the rightmost block
  double max_x = 24.0;
  for (const auto& st : r->steps) {
    max_x = std::max(max_x, static_cast<double>(st.pos_x));
  }
  onBlockDropped(op, QPointF(max_x + 220.0, 36.0));
}

void PipelineRecipeDialog::onCanvasNodeSelected(int node_id) {
  selected_node_id_ = node_id;
  loadSelectedBlockIntoInspector();
}

void PipelineRecipeDialog::onCanvasNodeMoved(int /*node_id*/, const QPointF& /*new_pos*/) {
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onCanvasPortConnected(
    int src_id, const QString& src_port, int dst_id, const QString& dst_port) {
  auto* r = currentRecipe();
  if (!r) return;
  std::string reason;
  if (!RecipeStore::canConnectPorts(*r, src_id, src_port.toStdString(),
                                    dst_id, dst_port.toStdString(), &reason)) {
    lbl_canvas_hint_->setText(QString::fromStdString("✖ " + reason));
    lbl_canvas_hint_->setStyleSheet("color: #d63636; font-weight: 600;");
    return;
  }
  for (auto& st : r->steps) {
    if (st.id == dst_id) {
      st.inputs[dst_port.toStdString()] = PortRef{src_id, src_port.toStdString()};
      selected_node_id_ = dst_id;
      break;
    }
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onCanvasPortDisconnected(int dst_id, const QString& dst_port) {
  auto* r = currentRecipe();
  if (!r) return;
  for (auto& st : r->steps) {
    if (st.id == dst_id) {
      st.inputs[dst_port.toStdString()] = PortRef{};
      break;
    }
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onDeleteSelected(
    int node_id, int wire_dst_node, const QString& wire_dst_port) {
  auto* r = currentRecipe();
  if (!r) return;
  if (wire_dst_node > 0 && !wire_dst_port.isEmpty()) {
    onCanvasPortDisconnected(wire_dst_node, wire_dst_port);
    return;
  }
  if (node_id <= 0) return;

  r->steps.erase(
      std::remove_if(r->steps.begin(), r->steps.end(),
                     [node_id](const PipelineStep& st) { return st.id == node_id; }),
      r->steps.end());
  // Disconnect any downstream input ports that pointed to the deleted block.
  for (auto& st : r->steps) {
    for (auto& [in_name, ref] : st.inputs) {
      (void)in_name;
      if (ref.node_id == node_id) {
        ref = PortRef{};
      }
    }
  }
  if (selected_node_id_ == node_id) {
    selected_node_id_ = r->steps.empty() ? -1 : r->steps.back().id;
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onToggleNodeEnabled(int node_id) {
  auto* r = currentRecipe();
  if (!r) return;
  for (auto& st : r->steps) {
    if (st.id == node_id) {
      st.enabled = !st.enabled;
      selected_node_id_ = node_id;
      break;
    }
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onAutoLayout() {
  auto* r = currentRecipe();
  if (!r) return;
  RecipeStore::autoLayoutRecipe(*r);
  if (canvas_) canvas_->resetView();
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onAutoWireAll() {
  auto* r = currentRecipe();
  if (!r) return;
  for (auto& st : r->steps) {
    RecipeStore::autoWireNode(*r, st.id, st, /*overwrite_existing=*/false);
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onAutoWireSingleNode(int node_id) {
  auto* r = currentRecipe();
  if (!r) return;
  for (auto& st : r->steps) {
    if (st.id == node_id) {
      RecipeStore::autoWireNode(*r, st.id, st, /*overwrite_existing=*/true);
      break;
    }
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::refreshAllViews() {
  auto* r = currentRecipe();
  if (r) {
    last_validation_ = RecipeStore::validateRecipe(*r);
  } else {
    last_validation_ = PipelineValidationResult{};
    last_validation_.valid = false;
  }

  if (canvas_) {
    canvas_->setRecipe(r, last_validation_);
    canvas_->setSelectedNodeId(selected_node_id_);
  }

  // Update footer live constraint validation banner & Run button gate.
  if (last_validation_.valid) {
    lbl_validation_->setText(
        QString::fromUtf8(("✓ " + last_validation_.summary()).c_str()));
    lbl_validation_->setStyleSheet("color: #1f8a4c; font-weight: 600;");
  } else {
    lbl_validation_->setText(
        QString::fromUtf8(("✖ " + last_validation_.summary()).c_str()));
    lbl_validation_->setStyleSheet("color: #d63636; font-weight: 600;");
  }
  btn_run_->setEnabled(last_validation_.valid);

  loadSelectedBlockIntoInspector();
}

void PipelineRecipeDialog::rebuildPortConnectionsUi() {
  while (port_form_->rowCount() > 0) {
    port_form_->removeRow(0);
  }
  auto* r = currentRecipe();
  auto* st = findSelectedStep();
  if (!r || !st) {
    lbl_outputs_info_->setText(
        selected_node_id_ == 0
            ? "Outputs: [OCT] octree, [PTS] active_cloud"
            : "No block selected.");
    return;
  }

  const auto* spec = RecipeStore::findOperationSpec(st->op_key);
  if (!spec) return;

  for (const auto& in_p : spec->inputs) {
    auto* cmb = new QComboBox(port_box_);
    cmb->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    cmb->setMinimumContentsLength(10);
    cmb->addItem(in_p.required ? "(Unconnected — required!)" : "(None — optional)",
                 QStringLiteral("-1:"));

    const auto prods = RecipeStore::compatibleProducersForNode(*r, st->id, in_p.name, false);
    const PortRef cur_ref = st->inputs.count(in_p.name) ? st->inputs.at(in_p.name) : PortRef{};
    int cur_sel = 0;

    for (const auto& pr : prods) {
      const QString key = QString::number(pr.node_id) + ":" + QString::fromStdString(pr.port_name);
      const QString lbl = QString::fromStdString(pr.node_title + " → " + pr.port_name);
      cmb->addItem(makeColorDotIcon(colorForPortType(pr.type), 10), lbl, key);
      if (cur_ref.isConnected() && cur_ref.node_id == pr.node_id && cur_ref.port == pr.port_name) {
        cur_sel = cmb->count() - 1;
      }
    }

    // If currently wired to an invalid/disabled/inactive port, show it explicitly so user sees why.
    if (cur_ref.isConnected() && cur_sel == 0) {
      const QString bad_key =
          QString::number(cur_ref.node_id) + ":" + QString::fromStdString(cur_ref.port);
      const QString bad_lbl = QString::fromStdString(
          "⚠ #" + std::to_string(cur_ref.node_id) + "." + cur_ref.port + " (invalid / inactive)");
      cmb->addItem(bad_lbl, bad_key);
      cur_sel = cmb->count() - 1;
    }

    cmb->setCurrentIndex(cur_sel);
    const std::string port_name = in_p.name;
    const int dst_id = st->id;
    connect(cmb, QOverload<int>::of(&QComboBox::activated), this,
            [this, cmb, dst_id, port_name](int idx) {
              if (syncing_) return;
              const QString data = cmb->itemData(idx).toString();
              const int sep = data.indexOf(':');
              if (sep < 0) return;
              const int src_id = data.left(sep).toInt();
              const QString src_port = data.mid(sep + 1);
              if (src_id < 0 || src_port.isEmpty()) {
                onCanvasPortDisconnected(dst_id, QString::fromStdString(port_name));
              } else {
                onCanvasPortConnected(src_id, src_port, dst_id, QString::fromStdString(port_name));
              }
            });

    const QString row_lbl = QString::fromStdString(
        in_p.name + " [" + portTypeShortTag(in_p.type) + "]" + (in_p.required ? "*:" : ":"));
    port_form_->addRow(row_lbl, cmb);
  }

  // Outputs summary with active/off state
  std::string out_txt = "Outputs: ";
  for (std::size_t i = 0; i < spec->outputs.size(); ++i) {
    if (i > 0u) out_txt += ", ";
    const auto& op = spec->outputs[i];
    const bool act = RecipeStore::isOutputActive(*st, op.name);
    out_txt += "[" + portTypeShortTag(op.type) + "] " + op.name + (act ? "" : " (off)");
  }
  lbl_outputs_info_->setText(QString::fromUtf8(out_txt.c_str()));
}

void PipelineRecipeDialog::loadSelectedBlockIntoInspector() {
  syncing_ = true;
  auto* st = findSelectedStep();
  rebuildPortConnectionsUi();

  cmb_step_preset_->clear();
  if (!st) {
    lbl_step_hdr_->setText(
        selected_node_id_ == 0 ? "Scene Input (#0 — Source)" : "Select a block on the canvas");
    chk_step_enabled_->setEnabled(false);
    chk_step_enabled_->setChecked(true);
    btn_del_block_->setEnabled(false);
    cmb_step_preset_->setEnabled(false);
    stack_params_->setCurrentIndex(0);
    syncing_ = false;
    return;
  }

  lbl_step_hdr_->setText(QString::fromStdString(
      "#" + std::to_string(st->id) + " " + RecipeStore::stepShortTitle(st->op_key)));
  chk_step_enabled_->setEnabled(true);
  chk_step_enabled_->setChecked(st->enabled);
  btn_del_block_->setEnabled(true);

  cmb_step_preset_->addItem("(Choose a saved preset to apply...)");
  if (preset_store_) {
    const auto& plist = preset_store_->presetsFor(st->op_key);
    for (const auto& pr : plist) {
      cmb_step_preset_->addItem(QString::fromStdString(pr.name));
    }
    cmb_step_preset_->setEnabled(!plist.empty());
  } else {
    cmb_step_preset_->setEnabled(false);
  }

  const auto& p = st->params;
  const int pg = pageIndexForOp(st->op_key);
  stack_params_->setCurrentIndex(pg);

  if (pg == 1) {
    const std::string rm = p.getString("roi_mode", "auto_center");
    cmb_roi_mode_->setCurrentIndex(rm == "full_map" ? 1 : (rm == "current_roi" ? 2 : 0));
    spn_roi_span_->setValue(p.getNumber("span_xy", 120.0));
    spn_roi_span_->setEnabled(cmb_roi_mode_->currentIndex() == 0);
    spn_roi_max_pts_->setValue(p.getInt("max_pts", 2000000));
  } else if (pg == 2) {
    spn_vox_size_->setValue(p.getNumber("voxel_size", 0.15));
    cmb_vox_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 0), 0, 1));
  } else if (pg == 3) {
    spn_rp_scales_->setValue(p.getInt("scales", 3));
    spn_rp_tile_->setValue(p.getNumber("tile_m", 4.0));
    spn_rp_overlap_->setValue(p.getInt("overlap_pct", 50));
    spn_rp_subcell_->setValue(p.getNumber("subcell_m", 0.50));
    spn_rp_lift_->setValue(p.getNumber("lift", 0.25));
    spn_rp_max_slope_->setValue(p.getNumber("max_slope", 30.0));
    spn_rp_gband_->setValue(p.getNumber("gband", 0.22));
    spn_rp_canopy_->setValue(p.getNumber("canopy", 2.00));
    chk_rp_raw_polish_->setChecked(p.getFlag("raw_polish", true));
    chk_rp_recenter_->setChecked(p.getFlag("recenter", true));
    chk_rp_bridge_->setChecked(p.getFlag("bridge", true));
    chk_rp_tile_mesh_->setChecked(p.getFlag("tile_mesh", true));
    chk_rp_ground_mesh_->setChecked(p.getFlag("ground_mesh", false));
    chk_rp_height_color_->setChecked(p.getFlag("height_color", false));
  } else if (pg == 4) {
    spn_hb_min_cm_->setValue(p.getNumber("min_cm", 25.0));
    spn_hb_max_cm_->setValue(p.getNumber("max_cm", 220.0));
    chk_hb_invert_->setChecked(p.getFlag("invert", false));
    chk_hb_normal_->setChecked(p.getFlag("normal", false));
  } else if (pg == 5) {
    spn_ng_cell_->setValue(p.getNumber("cell_m", 0.25));
    spn_ng_min_cm_->setValue(p.getNumber("min_cm", 30.0));
    spn_ng_max_cm_->setValue(p.getNumber("max_cm", 230.0));
    spn_ng_vspan_cm_->setValue(p.getNumber("vspan_cm", 20.0));
    spn_ng_min_pts_->setValue(p.getInt("min_pts", 3));
    spn_ng_min_cluster_->setValue(p.getInt("min_cluster", 3));
    spn_ng_max_slope_->setValue(p.getNumber("max_slope", 24.0));
    spn_ng_inflate_->setValue(p.getNumber("inflate_m", 0.60));
    chk_ng_adaptive_->setChecked(p.getFlag("adaptive", true));
    chk_ng_occluded_->setChecked(p.getFlag("occluded", false));
    chk_ng_show_trav_->setChecked(p.getFlag("show_trav", false));
    chk_ng_add_cloud_->setChecked(p.getFlag("add_cloud", true));
  } else if (pg == 6) {
    cmb_pl_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 1), 0, 1));
    const std::string vn = p.getString("vehicle", "Jeep");
    const int vi = cmb_pl_vehicle_->findText(QString::fromStdString(vn));
    if (vi >= 0) cmb_pl_vehicle_->setCurrentIndex(vi);
    cmb_pl_vehicle_->setEnabled(cmb_pl_mode_->currentIndex() == 0);
    cmb_pl_path_style_->setCurrentIndex(std::clamp(p.getInt("path_style", 0), 0, 3));
    spn_pl_res_->setValue(p.getNumber("res_m", 0.50));
    chk_pl_canopy_->setChecked(p.getFlag("canopy", true));
    chk_pl_roofs_->setChecked(p.getFlag("roofs", true));
  }
  syncing_ = false;
}

void PipelineRecipeDialog::onStepEnabledToggled(bool checked) {
  if (syncing_) return;
  auto* st = findSelectedStep();
  if (!st) return;
  st->enabled = checked;
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onApplyPresetToStep(int combo_idx) {
  if (syncing_ || combo_idx <= 0 || !preset_store_) return;
  auto* st = findSelectedStep();
  if (!st) return;
  const auto& plist = preset_store_->presetsFor(st->op_key);
  const std::size_t pidx = static_cast<std::size_t>(combo_idx - 1);
  if (pidx >= plist.size()) return;
  const ToolPreset& src = plist[pidx];
  st->label = src.name;
  for (const auto& [k, v] : src.numbers) st->params.numbers[k] = v;
  for (const auto& [k, v] : src.ints) st->params.ints[k] = v;
  for (const auto& [k, v] : src.flags) st->params.flags[k] = v;
  for (const auto& [k, v] : src.strings) st->params.strings[k] = v;
  if (st->op_key == "roi") {
    const std::string pm = src.getString("mode", "center");
    if (pm == "fit_all") st->params.strings["roi_mode"] = "full_map";
    else if (pm == "center") st->params.strings["roi_mode"] = "auto_center";
    else st->params.strings["roi_mode"] = "current_roi";
  }
  saveAndNotify();
  refreshAllViews();
}

void PipelineRecipeDialog::onStepParamsEdited() {
  if (syncing_) return;
  auto* st = findSelectedStep();
  if (!st) return;
  auto& p = st->params;
  const int pg = pageIndexForOp(st->op_key);

  if (pg == 1) {
    const int mi = cmb_roi_mode_->currentIndex();
    p.strings["roi_mode"] = (mi == 1) ? "full_map" : ((mi == 2) ? "current_roi" : "auto_center");
    spn_roi_span_->setEnabled(mi == 0);
    p.numbers["span_xy"] = spn_roi_span_->value();
    p.ints["max_pts"] = spn_roi_max_pts_->value();
  } else if (pg == 2) {
    p.numbers["voxel_size"] = spn_vox_size_->value();
    p.ints["mode"] = cmb_vox_mode_->currentIndex();
  } else if (pg == 3) {
    p.ints["scales"] = spn_rp_scales_->value();
    p.numbers["tile_m"] = spn_rp_tile_->value();
    p.ints["overlap_pct"] = spn_rp_overlap_->value();
    p.numbers["subcell_m"] = spn_rp_subcell_->value();
    p.numbers["lift"] = spn_rp_lift_->value();
    p.numbers["max_slope"] = spn_rp_max_slope_->value();
    p.numbers["gband"] = spn_rp_gband_->value();
    p.numbers["canopy"] = spn_rp_canopy_->value();
    p.flags["raw_polish"] = chk_rp_raw_polish_->isChecked();
    p.flags["recenter"] = chk_rp_recenter_->isChecked();
    p.flags["bridge"] = chk_rp_bridge_->isChecked();
    p.flags["tile_mesh"] = chk_rp_tile_mesh_->isChecked();
    p.flags["ground_mesh"] = chk_rp_ground_mesh_->isChecked();
    p.flags["height_color"] = chk_rp_height_color_->isChecked();
  } else if (pg == 4) {
    p.numbers["min_cm"] = spn_hb_min_cm_->value();
    p.numbers["max_cm"] = spn_hb_max_cm_->value();
    p.flags["invert"] = chk_hb_invert_->isChecked();
    p.flags["normal"] = chk_hb_normal_->isChecked();
  } else if (pg == 5) {
    p.numbers["cell_m"] = spn_ng_cell_->value();
    p.numbers["min_cm"] = spn_ng_min_cm_->value();
    p.numbers["max_cm"] = spn_ng_max_cm_->value();
    p.numbers["vspan_cm"] = spn_ng_vspan_cm_->value();
    p.ints["min_pts"] = spn_ng_min_pts_->value();
    p.ints["min_cluster"] = spn_ng_min_cluster_->value();
    p.numbers["max_slope"] = spn_ng_max_slope_->value();
    p.numbers["inflate_m"] = spn_ng_inflate_->value();
    p.flags["adaptive"] = chk_ng_adaptive_->isChecked();
    p.flags["occluded"] = chk_ng_occluded_->isChecked();
    p.flags["show_trav"] = chk_ng_show_trav_->isChecked();
    p.flags["add_cloud"] = chk_ng_add_cloud_->isChecked();
  } else if (pg == 6) {
    p.ints["mode"] = cmb_pl_mode_->currentIndex();
    cmb_pl_vehicle_->setEnabled(cmb_pl_mode_->currentIndex() == 0);
    p.strings["vehicle"] = cmb_pl_vehicle_->currentText().toStdString();
    p.ints["path_style"] = cmb_pl_path_style_->currentIndex();
    p.numbers["res_m"] = spn_pl_res_->value();
    p.flags["canopy"] = chk_pl_canopy_->isChecked();
    p.flags["roofs"] = chk_pl_roofs_->isChecked();
  }

  saveAndNotify();
  // Re-validate and repaint canvas (e.g. toggling add_cloud=false affects downstream obstacle_cloud wires!)
  if (auto* r = currentRecipe()) {
    last_validation_ = RecipeStore::validateRecipe(*r);
    if (canvas_) canvas_->setRecipe(r, last_validation_);
    if (last_validation_.valid) {
      lbl_validation_->setText(QString::fromUtf8(("✓ " + last_validation_.summary()).c_str()));
      lbl_validation_->setStyleSheet("color: #1f8a4c; font-weight: 600;");
    } else {
      lbl_validation_->setText(QString::fromUtf8(("✖ " + last_validation_.summary()).c_str()));
      lbl_validation_->setStyleSheet("color: #d63636; font-weight: 600;");
    }
    btn_run_->setEnabled(last_validation_.valid);
    syncing_ = true;
    rebuildPortConnectionsUi();
    syncing_ = false;
  }
}

void PipelineRecipeDialog::saveAndNotify() {
  if (store_ && !recipe_file_path_.empty()) {
    store_->saveToYaml(recipe_file_path_);
  }
  emit recipesChanged();
}

void PipelineRecipeDialog::onRunSelectedRecipe() {
  auto* r = currentRecipe();
  if (!r) return;
  const auto val = RecipeStore::validateRecipe(*r);
  if (!val.valid) {
    QMessageBox::warning(this, "Invalid Pipeline Constraints",
                         QString::fromUtf8(val.summary().c_str()));
    return;
  }
  saveAndNotify();
  const PipelineRecipe copy = *r;
  emit runRecipeRequested(copy);
  accept();
}

}  // namespace tkp::studio
