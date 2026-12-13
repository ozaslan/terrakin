#include "tkp/studio/main_window.hpp"

#include "tkp/planning/hybrid_astar.hpp"
#include "tkp/traversability/traversability_evaluator.hpp"

#include <QAbstractSpinBox>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QColorDialog>
#include <QEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QKeyEvent>
#include <QLineEdit>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QMetaObject>
#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <QProcess>
#include <QResizeEvent>
#include <QScreen>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSplitter>
#include <QStatusBar>
#include <QStyle>
#include <QTabWidget>
#include <QTextEdit>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWindow>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>

namespace tkp::studio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kRoleKind = Qt::UserRole + 1;
constexpr int kRoleId = Qt::UserRole + 2;

struct ViewportBgPreset {
  const char* name;
  const char* hint;
  std::array<float, 3> rgb;
};

constexpr std::array<ViewportBgPreset, 5> kViewportBgPresets = {{
    {"Light Studio Gray (Default)",
     "Gündüz kullanımı ve akademik görseller için göz yormayan, hem koyu nokta bulutu hem parlak rota şeritleriyle dengeli açık gri arka plan (#D9DEE6).",
     {0.85f, 0.87f, 0.90f}},
    {"Paper White (For Figures)",
     "Makale ve sunum ekran görüntüleri için temiz beyaz arka plan (#F7FAFC).",
     {0.97f, 0.98f, 0.99f}},
    {"Smoky Charcoal (Füme)",
     "Gölgeleri boğmadan hem koyu zemin hem parlak şeritleri dengeli gösteren stüdyo füme arka plan (#3D424D).",
     {0.24f, 0.26f, 0.30f}},
    {"Deep Navy Slate",
     "EDL derinlik gölgeleri ve neon rota şeritlerinde yüksek kontrast sunan koyu arduvaz arka plan (#171C26).",
     {0.09f, 0.11f, 0.15f}},
    {"Pitch Black",
     "Ham LiDAR yoğunluğu ve karanlık oda/projeksiyon gösterimleri için tam siyah arka plan (#050508).",
     {0.02f, 0.02f, 0.03f}},
}};

QIcon makeBgSwatchIcon(const std::array<float, 3>& rgb) {
  QPixmap pm(14, 14);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);
  const QColor fill(static_cast<int>(std::round(rgb[0] * 255.0f)),
                    static_cast<int>(std::round(rgb[1] * 255.0f)),
                    static_cast<int>(std::round(rgb[2] * 255.0f)));
  p.setBrush(fill);
  p.setPen(QPen(QColor(110, 120, 136), 1.0));
  p.drawRoundedRect(QRectF(1.0, 1.0, 12.0, 12.0), 2.5, 2.5);
  return QIcon(pm);
}

int findNearestBgPresetIndex(const std::array<float, 3>& rgb) {
  int best = -1;
  float best_d2 = 0.015f;  // tolerance ~0.12 RGB distance
  for (std::size_t i = 0; i < kViewportBgPresets.size(); ++i) {
    const auto& c = kViewportBgPresets[i].rgb;
    const float d2 = (rgb[0] - c[0]) * (rgb[0] - c[0]) +
                     (rgb[1] - c[1]) * (rgb[1] - c[1]) +
                     (rgb[2] - c[2]) * (rgb[2] - c[2]);
    if (d2 < best_d2) {
      best_d2 = d2;
      best = static_cast<int>(i);
    }
  }
  return best;
}

double wrapAnglePi(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

std::string shortLimitingTag(LimitingFactor f) {
  switch (f) {
    case LimitingFactor::None: return "OK";
    case LimitingFactor::InvalidTerrain: return "OOB";
    case LimitingFactor::ObstacleSurface: return "Obs";
    case LimitingFactor::SlopeExceeded: return "Slope";
    case LimitingFactor::StepExceeded: return "Step";
    case LimitingFactor::RoughnessExceeded: return "Rough";
    case LimitingFactor::SurfaceForbidden: return "Surf";
    case LimitingFactor::VerticalObstacle: return "Obs";
    case LimitingFactor::OverheadClearanceExceeded: return "Clear";
    case LimitingFactor::PitchExceeded: return "Pitch";
    case LimitingFactor::RollExceeded: return "Roll";
    case LimitingFactor::BellyClearanceExceeded: return "Belly";
  }
  return "Fail";
}

PlanTrajectoryReplay buildReplayFromTrajectory(
    const std::string& label,
    const VehicleModel& veh,
    const Eigen::Vector3f& color,
    const std::vector<StateSE2>& raw_traj,
    const TerrainMap& tmap,
    const TraversabilityEvaluator& eval,
    const RisingPlaneResult* surf_ptr = nullptr) {
  PlanTrajectoryReplay rep;
  rep.label = label;
  rep.vehicle = veh;
  rep.color = color;
  if (raw_traj.empty()) return rep;

  // Densify trajectory along arc length and yaw transitions so driving and AGV in-place
  // turns animate smoothly in 3D.
  constexpr double kStepDist = 0.35;
  constexpr double kStepYaw = 6.0 * kPi / 180.0;
  constexpr std::size_t kMaxSamples = 4000u;

  std::vector<StateSE2> dense;
  dense.reserve(std::min<std::size_t>(kMaxSamples, raw_traj.size() * 6u + 1u));
  dense.push_back(raw_traj.front());
  for (std::size_t i = 1; i < raw_traj.size() && dense.size() < kMaxSamples; ++i) {
    const auto& a = raw_traj[i - 1u];
    const auto& b = raw_traj[i];
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double ds = std::hypot(dx, dy);
    const double dyaw = wrapAnglePi(b.yaw - a.yaw);
    const int n_dist = static_cast<int>(std::ceil(ds / kStepDist));
    const int n_yaw = static_cast<int>(std::ceil(std::abs(dyaw) / kStepYaw));
    const int n = std::clamp(std::max({1, n_dist, n_yaw}), 1, 64);
    for (int k = 1; k <= n && dense.size() < kMaxSamples; ++k) {
      const double t = static_cast<double>(k) / static_cast<double>(n);
      StateSE2 st;
      st.x = a.x + t * dx;
      st.y = a.y + t * dy;
      st.yaw = wrapAnglePi(a.yaw + t * dyaw);
      st.speed = a.speed + t * (b.speed - a.speed);
      dense.push_back(st);
    }
  }

  const std::size_t n = dense.size();
  rep.states = std::move(dense);
  rep.ground_points.resize(n);
  rep.ground_normals.resize(n, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
  rep.steer_rad.resize(n, 0.0f);
  rep.pitch_deg.resize(n, 0.0f);
  rep.roll_deg.resize(n, 0.0f);
  rep.belly_m.resize(n, 0.0f);
  rep.overhead_m.resize(n, std::numeric_limits<float>::infinity());
  rep.feasible.resize(n, 1u);
  rep.limit_reason.resize(n, "OK");

  const double max_steer_rad = veh.effectiveMaxSteeringAngleDeg() * kPi / 180.0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& st = rep.states[i];
    double gz = 0.0;
    Eigen::Vector3f gn(0.0f, 0.0f, 1.0f);
    bool got_ground = false;
    if (surf_ptr != nullptr && surf_ptr->valid_tiles > 0u) {
      Eigen::Vector3d ng_d(0.0, 0.0, 1.0);
      if (surf_ptr->evaluateGround(st.x, st.y, gz, ng_d) && std::isfinite(gz)) {
        gn = ng_d.cast<float>();
        const float nl = gn.norm();
        gn = (nl > 1e-5f) ? (gn / nl) : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
        got_ground = true;
      }
    }
    if (!got_ground) {
      int ix = 0, iy = 0;
      if (tmap.worldToGrid(st.x, st.y, ix, iy) && tmap.at(ix, iy).valid) {
        const auto& c = tmap.at(ix, iy);
        gz = c.elevation;
        if (c.normal.z() > 0.15) {
          const double cx = tmap.originX() + (static_cast<double>(ix) + 0.5) * tmap.resolution();
          const double cy = tmap.originY() + (static_cast<double>(iy) + 0.5) * tmap.resolution();
          const double dz = -(c.normal.x() * (st.x - cx) + c.normal.y() * (st.y - cy)) / c.normal.z();
          gz += std::clamp(dz, -0.5 * tmap.resolution(), 0.5 * tmap.resolution());
        }
        gn = c.normal.cast<float>();
        const float nl = gn.norm();
        gn = (nl > 1e-5f) ? (gn / nl) : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
      }
    }
    rep.ground_points[i] = Eigen::Vector3f(
        static_cast<float>(st.x), static_cast<float>(st.y), static_cast<float>(gz));
    rep.ground_normals[i] = gn;

    // Estimate front-wheel steering angle from discrete path curvature (0 for skid-steer AGV).
    if (veh.locomotion != LocomotionType::TrackedSkidSteer && n >= 2u && max_steer_rad > 1e-4) {
      const std::size_t i0 = (i > 0u) ? (i - 1u) : 0u;
      const std::size_t i1 = (i + 1u < n) ? (i + 1u) : (n - 1u);
      const double dx = rep.states[i1].x - rep.states[i0].x;
      const double dy = rep.states[i1].y - rep.states[i0].y;
      const double ds = std::hypot(dx, dy);
      if (ds > 1e-2) {
        const double dyaw = wrapAnglePi(rep.states[i1].yaw - rep.states[i0].yaw);
        const double fwd_dot = dx * std::cos(st.yaw) + dy * std::sin(st.yaw);
        const double signed_ds = (fwd_dot < 0.0) ? -ds : ds;
        const double delta = std::atan(veh.wheelbase * (dyaw / signed_ds));
        rep.steer_rad[i] = static_cast<float>(std::clamp(delta, -max_steer_rad, max_steer_rad));
      }
    }

    const PoseTraversability pt = eval.evaluatePose(tmap, veh, st.x, st.y, st.yaw);
    rep.pitch_deg[i] = static_cast<float>(pt.pitch_rad * 180.0 / kPi);
    rep.roll_deg[i] = static_cast<float>(pt.roll_rad * 180.0 / kPi);
    rep.belly_m[i] = static_cast<float>(pt.min_belly_clearance);
    rep.overhead_m[i] = static_cast<float>(pt.min_overhead_clearance);
    rep.feasible[i] = pt.feasible ? 1u : 0u;
    rep.limit_reason[i] = shortLimitingTag(pt.limiting_factor);
  }
  return rep;
}

std::string defaultProjectRoot() {
#ifdef TKP_PROJECT_ROOT
  return std::string(TKP_PROJECT_ROOT);
#else
  return ".";
#endif
}

std::string fmtD(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

QString trU8(const char* s) {
  return QString::fromUtf8(s);
}

void setHint(QAction* act, const char* tip) {
  const QString s = trU8(tip);
  act->setToolTip(s);
  act->setStatusTip(s);
}

void setHint(QWidget* w, const char* tip) {
  const QString s = trU8(tip);
  w->setToolTip(s);
  w->setStatusTip(s);
}

QDoubleSpinBox* makeDoubleSpin(double mn, double mx, double val, double step, int dec = 2) {
  auto* s = new QDoubleSpinBox();
  s->setRange(mn, mx);
  s->setSingleStep(step);
  s->setDecimals(dec);
  s->setValue(val);
  return s;
}

QIcon makeColorSwatchIcon(const Eigen::Vector3f& c) {
  QPixmap pm(14, 14);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);
  p.setBrush(QColor::fromRgbF(
      std::clamp(c.x(), 0.0f, 1.0f),
      std::clamp(c.y(), 0.0f, 1.0f),
      std::clamp(c.z(), 0.0f, 1.0f)));
  p.setPen(QColor(80, 90, 105));
  p.drawRoundedRect(1, 1, 12, 12, 3, 3);
  return QIcon(pm);
}

// High-DPI (2x) crisp custom vector icons for the main toolbar, adapting to Light & Dark themes.
QIcon makeToolbarIcon(const std::string& kind, bool dark) {
  constexpr int kLogical = 20;
  constexpr int kScale = 2;
  QPixmap pm(kLogical * kScale, kLogical * kScale);
  pm.setDevicePixelRatio(static_cast<qreal>(kScale));
  pm.fill(Qt::transparent);

  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);

  const QColor ink = dark ? QColor(226, 234, 246) : QColor(36, 52, 74);
  const QColor subtle = dark ? QColor(148, 163, 184) : QColor(100, 116, 139);
  const QColor blue = dark ? QColor(96, 165, 250) : QColor(37, 99, 235);
  const QColor cyan = dark ? QColor(34, 211, 238) : QColor(8, 145, 178);
  const QColor teal = dark ? QColor(45, 212, 191) : QColor(13, 148, 136);
  const QColor amber = dark ? QColor(251, 191, 36) : QColor(217, 119, 6);
  const QColor orange = dark ? QColor(251, 146, 60) : QColor(234, 88, 12);
  const QColor purple = dark ? QColor(192, 132, 252) : QColor(124, 58, 237);
  const QColor green = dark ? QColor(74, 222, 128) : QColor(22, 163, 74);

  auto setStroke = [&](const QColor& c, double w = 1.6) {
    p.setPen(QPen(c, w, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.setBrush(Qt::NoBrush);
  };

  if (kind == "open") {
    // Open folder with warm golden fill
    QPainterPath back;
    back.moveTo(2.5, 6.0);
    back.lineTo(2.5, 15.5);
    back.lineTo(16.5, 15.5);
    back.lineTo(16.5, 6.8);
    back.lineTo(9.8, 6.8);
    back.lineTo(8.1, 4.5);
    back.lineTo(3.5, 4.5);
    back.closeSubpath();
    p.setBrush(QColor(amber.red(), amber.green(), amber.blue(), dark ? 80 : 58));
    p.setPen(QPen(amber, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(back);
    QPolygonF flap;
    flap << QPointF(2.5, 15.5) << QPointF(4.8, 9.2) << QPointF(18.0, 9.2) << QPointF(16.2, 15.5);
    p.setBrush(QColor(amber.red(), amber.green(), amber.blue(), dark ? 155 : 135));
    p.drawPolygon(flap);
  } else if (kind == "save_cloud") {
    // Floppy disk + point-cloud dots on label
    QPainterPath body;
    body.moveTo(3.5, 3.0);
    body.lineTo(14.0, 3.0);
    body.lineTo(16.8, 5.8);
    body.lineTo(16.8, 16.8);
    body.lineTo(3.5, 16.8);
    body.closeSubpath();
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 60 : 38));
    p.setPen(QPen(blue, 1.55, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(body);
    p.setBrush(dark ? QColor(42, 48, 60) : Qt::white);
    p.drawRect(QRectF(6.2, 3.2, 6.2, 4.2));
    p.drawRect(QRectF(5.5, 10.6, 9.2, 6.0));
    p.setPen(Qt::NoPen);
    p.setBrush(cyan);
    p.drawEllipse(QPointF(7.8, 13.8), 1.1, 1.1);
    p.setBrush(green);
    p.drawEllipse(QPointF(10.1, 12.6), 1.1, 1.1);
    p.setBrush(amber);
    p.drawEllipse(QPointF(12.4, 14.0), 1.1, 1.1);
  } else if (kind == "export_obj") {
    // 3D triangulated mesh + outward export arrow
    QPolygonF tri;
    tri << QPointF(8.5, 3.2) << QPointF(2.8, 14.5) << QPointF(13.8, 14.5);
    p.setBrush(QColor(purple.red(), purple.green(), purple.blue(), dark ? 65 : 42));
    p.setPen(QPen(purple, 1.45, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPolygon(tri);
    p.drawLine(QPointF(8.5, 3.2), QPointF(8.3, 10.2));
    p.drawLine(QPointF(2.8, 14.5), QPointF(8.3, 10.2));
    p.drawLine(QPointF(13.8, 14.5), QPointF(8.3, 10.2));
    setStroke(green, 1.8);
    p.drawLine(QPointF(12.2, 9.2), QPointF(17.6, 4.0));
    p.drawLine(QPointF(14.0, 4.0), QPointF(17.6, 4.0));
    p.drawLine(QPointF(17.6, 4.0), QPointF(17.6, 7.6));
  } else if (kind == "screenshot") {
    // Crisp camera icon
    p.setBrush(QColor(ink.red(), ink.green(), ink.blue(), dark ? 42 : 24));
    p.setPen(QPen(ink, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawRoundedRect(QRectF(2.5, 6.0, 15.0, 10.5), 2.2, 2.2);
    QPolygonF top;
    top << QPointF(6.2, 6.0) << QPointF(7.6, 3.6) << QPointF(12.4, 3.6) << QPointF(13.8, 6.0);
    p.drawPolygon(top);
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 95 : 65));
    p.setPen(QPen(blue, 1.5));
    p.drawEllipse(QPointF(10.0, 11.2), 3.1, 3.1);
  } else if (kind == "fit") {
    // 4 framing corner brackets + center focus dot
    setStroke(ink, 1.75);
    p.drawPolyline(QPolygonF() << QPointF(3.0, 7.2) << QPointF(3.0, 3.0) << QPointF(7.2, 3.0));
    p.drawPolyline(QPolygonF() << QPointF(12.8, 3.0) << QPointF(17.0, 3.0) << QPointF(17.0, 7.2));
    p.drawPolyline(QPolygonF() << QPointF(3.0, 12.8) << QPointF(3.0, 17.0) << QPointF(7.2, 17.0));
    p.drawPolyline(QPolygonF() << QPointF(12.8, 17.0) << QPointF(17.0, 17.0) << QPointF(17.0, 12.8));
    p.setPen(Qt::NoPen);
    p.setBrush(blue);
    p.drawEllipse(QPointF(10.0, 10.0), 2.3, 2.3);
  } else if (kind == "focus_roi") {
    // Dashed cyan ROI bounding box + center reticle
    p.setPen(QPen(cyan, 1.6, Qt::DashLine, Qt::RoundCap, Qt::RoundJoin));
    p.setBrush(QColor(cyan.red(), cyan.green(), cyan.blue(), dark ? 38 : 26));
    p.drawRoundedRect(QRectF(3.2, 3.2, 13.6, 13.6), 1.8, 1.8);
    setStroke(cyan, 1.5);
    p.drawLine(QPointF(10.0, 6.5), QPointF(10.0, 13.5));
    p.drawLine(QPointF(6.5, 10.0), QPointF(13.5, 10.0));
  } else if (kind == "iso") {
    // 3D isometric wireframe cube with subtly shaded top face
    QPolygonF top;
    top << QPointF(10.0, 2.6) << QPointF(16.6, 6.2) << QPointF(10.0, 9.8) << QPointF(3.4, 6.2);
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 85 : 55));
    p.setPen(QPen(ink, 1.45, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPolygon(top);
    setStroke(ink, 1.45);
    p.drawPolyline(QPolygonF() << QPointF(3.4, 6.2) << QPointF(3.4, 13.6) << QPointF(10.0, 17.2)
                               << QPointF(16.6, 13.6) << QPointF(16.6, 6.2));
    p.drawLine(QPointF(10.0, 9.8), QPointF(10.0, 17.2));
  } else if (kind == "top") {
    // Top-down orthographic plan grid
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 42 : 26));
    p.setPen(QPen(ink, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawRoundedRect(QRectF(3.2, 3.2, 13.6, 13.6), 1.6, 1.6);
    setStroke(subtle, 1.15);
    p.drawLine(QPointF(10.0, 3.4), QPointF(10.0, 16.6));
    p.drawLine(QPointF(3.4, 10.0), QPointF(16.6, 10.0));
    setStroke(blue, 1.7);
    p.drawPolyline(QPolygonF() << QPointF(7.6, 8.2) << QPointF(10.0, 5.4) << QPointF(12.4, 8.2));
  } else if (kind == "side") {
    // Side elevation slope profile
    QPainterPath hill;
    hill.moveTo(2.8, 15.8);
    hill.lineTo(6.2, 13.2);
    hill.lineTo(11.4, 8.6);
    hill.lineTo(17.2, 7.6);
    hill.lineTo(17.2, 15.8);
    hill.closeSubpath();
    p.setBrush(QColor(green.red(), green.green(), green.blue(), dark ? 68 : 48));
    p.setPen(QPen(green, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(hill);
    setStroke(ink, 1.5);
    p.drawLine(QPointF(2.8, 15.8), QPointF(17.5, 15.8));
    p.drawLine(QPointF(2.8, 15.8), QPointF(2.8, 4.0));
  } else if (kind == "start_cone" || kind == "goal_cone") {
    // Traffic cone with crisp white reflective stripe
    const QColor c = (kind == "start_cone") ? teal : orange;
    QPolygonF cone;
    cone << QPointF(10.0, 2.8) << QPointF(15.2, 15.2) << QPointF(4.8, 15.2);
    p.setBrush(c);
    p.setPen(QPen(c.darker(135), 1.35, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPolygon(cone);
    // White reflective band
    QPolygonF band;
    band << QPointF(7.9, 8.4) << QPointF(12.1, 8.4) << QPointF(13.1, 11.1) << QPointF(6.9, 11.1);
    p.setBrush(Qt::white);
    p.setPen(Qt::NoPen);
    p.drawPolygon(band);
    // Cone base plate
    p.setBrush(c.darker(120));
    p.drawRoundedRect(QRectF(3.0, 14.8, 14.0, 2.4), 1.0, 1.0);
  } else if (kind == "vehicles") {
    // Sleek side-profile vehicle blueprint
    QPainterPath car;
    car.moveTo(2.4, 13.0);
    car.lineTo(2.8, 9.6);
    car.lineTo(5.8, 9.2);
    car.lineTo(8.0, 5.8);
    car.lineTo(13.6, 5.8);
    car.lineTo(15.8, 9.2);
    car.lineTo(17.6, 9.8);
    car.lineTo(17.6, 13.0);
    car.closeSubpath();
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 85 : 58));
    p.setPen(QPen(ink, 1.45, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(car);
    p.setBrush(dark ? QColor(34, 40, 52) : Qt::white);
    p.setPen(QPen(ink, 1.55));
    p.drawEllipse(QPointF(6.2, 13.4), 2.1, 2.1);
    p.drawEllipse(QPointF(14.0, 13.4), 2.1, 2.1);
  } else if (kind == "recipes") {
    // Simulink-style typed 3-block flow graph
    setStroke(cyan, 1.55);
    p.drawLine(QPointF(7.2, 6.2), QPointF(12.4, 6.2));
    setStroke(green, 1.55);
    QPainterPath wire;
    wire.moveTo(7.2, 6.8);
    wire.cubicTo(9.8, 6.8, 9.8, 14.0, 12.4, 14.0);
    p.strokePath(wire, QPen(green, 1.55, Qt::SolidLine, Qt::RoundCap));

    p.setPen(QPen(blue, 1.35));
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 95 : 65));
    p.drawRoundedRect(QRectF(2.2, 3.8, 5.2, 4.8), 1.4, 1.4);

    p.setPen(QPen(teal, 1.35));
    p.setBrush(QColor(teal.red(), teal.green(), teal.blue(), dark ? 95 : 65));
    p.drawRoundedRect(QRectF(12.4, 3.8, 5.4, 4.8), 1.4, 1.4);

    p.setPen(QPen(orange, 1.35));
    p.setBrush(QColor(orange.red(), orange.green(), orange.blue(), dark ? 95 : 65));
    p.drawRoundedRect(QRectF(12.4, 11.4, 5.4, 4.8), 1.4, 1.4);
  } else if (kind == "redock") {
    // Window frame with side docks
    p.setPen(QPen(ink, 1.45, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.setBrush(Qt::NoBrush);
    p.drawRoundedRect(QRectF(2.5, 3.2, 15.0, 13.6), 2.0, 2.0);
    p.setBrush(QColor(blue.red(), blue.green(), blue.blue(), dark ? 95 : 62));
    p.drawRect(QRectF(2.8, 3.5, 3.8, 13.0));
    p.drawRect(QRectF(13.4, 3.5, 3.8, 13.0));
  } else if (kind == "theme_light") {
    // Warm sun icon
    p.setBrush(amber);
    p.setPen(QPen(amber, 1.3));
    p.drawEllipse(QPointF(10.0, 10.0), 3.6, 3.6);
    setStroke(amber, 1.6);
    for (int i = 0; i < 8; ++i) {
      const double a = static_cast<double>(i) * kPi * 0.25;
      p.drawLine(QPointF(10.0 + 5.6 * std::cos(a), 10.0 + 5.6 * std::sin(a)),
                 QPointF(10.0 + 7.5 * std::cos(a), 10.0 + 7.5 * std::sin(a)));
    }
  } else if (kind == "theme_dark") {
    // Crescent moon + small star
    QPainterPath outer, inner;
    outer.addEllipse(QPointF(9.4, 10.2), 6.0, 6.0);
    inner.addEllipse(QPointF(12.6, 8.2), 5.0, 5.0);
    p.setBrush(QColor(147, 197, 253));
    p.setPen(QPen(blue, 1.25));
    p.drawPath(outer.subtracted(inner));
    p.setPen(Qt::NoPen);
    p.setBrush(amber);
    p.drawEllipse(QPointF(15.2, 5.0), 1.3, 1.3);
  }
  return QIcon(pm);
}

QWidget* makePairRow(QWidget* a, QWidget* b) {
  auto* row = new QWidget();
  auto* hl = new QHBoxLayout(row);
  hl->setContentsMargins(0, 0, 0, 0);
  hl->setSpacing(4);
  hl->addWidget(a);
  hl->addWidget(b);
  return row;
}

// Custom dock title bar with explicit 1-click "Pop Out" / "Dock Back" button & double-click redock.
class DockTitleBar : public QFrame {
 public:
  DockTitleBar(QMainWindow* mw, QDockWidget* dock, const QString& title,
               Qt::DockWidgetArea default_area)
      : QFrame(dock), mw_(mw), dock_(dock), default_area_(default_area) {
    setProperty("role", "docktitle");
    setMinimumHeight(30);
    auto* hl = new QHBoxLayout(this);
    hl->setContentsMargins(8, 3, 6, 3);
    hl->setSpacing(6);

    auto* lbl = new QLabel(title, this);
    lbl->setProperty("role", "docklabel");
    hl->addWidget(lbl, 1);

    btn_float_ = new QPushButton("Pop Out", this);
    btn_float_->setProperty("role", "dockbtn");
    btn_float_->setCursor(Qt::PointingHandCursor);
    hl->addWidget(btn_float_);

    auto* btn_close = new QPushButton("×", this);
    btn_close->setProperty("role", "dockbtn");
    btn_close->setMaximumWidth(24);
    btn_close->setCursor(Qt::PointingHandCursor);
    setHint(btn_close, "Paneli gizler (View menüsünden veya Ctrl+Shift+R ile tekrar açabilirsiniz).");
    hl->addWidget(btn_close);

    connect(btn_float_, &QPushButton::clicked, this, [this]() { toggleDocking(); });
    connect(btn_close, &QPushButton::clicked, dock_, &QDockWidget::hide);
    connect(dock_, &QDockWidget::topLevelChanged, this, [this](bool floating) {
      updateFloatButton(floating);
    });
    updateFloatButton(dock_->isFloating());
  }

  void toggleDocking() {
    if (dock_->isFloating()) {
      dock_->setFloating(false);
      mw_->addDockWidget(default_area_, dock_);
      dock_->show();
    } else {
      dock_->setFloating(true);
      dock_->resize(400, 740);
      dock_->show();
    }
    updateFloatButton(dock_->isFloating());
  }

 protected:
  void mouseDoubleClickEvent(QMouseEvent* event) override {
    Q_UNUSED(event);
    toggleDocking();
  }

 private:
  void updateFloatButton(bool floating) {
    if (floating) {
      btn_float_->setText(trU8("⤓ Dock Back"));
      btn_float_->setProperty("role", "dockback");
      setHint(btn_float_,
              "Bu ayrılmış pencereyi tek tıkla ana penceredeki yerine geri yerleştirir (başlığa çift tıklayarak da geri koyabilirsiniz).");
    } else {
      btn_float_->setText(trU8("⧉ Pop Out"));
      btn_float_->setProperty("role", "dockbtn");
      setHint(btn_float_,
              "Bu paneli ayrı bir pencere olarak ayırır; ayrıldığında 'Dock Back' düğmesiyle veya başlığa çift tıklayarak yerine geri koyabilirsiniz.");
    }
    btn_float_->style()->unpolish(btn_float_);
    btn_float_->style()->polish(btn_float_);
  }

  QMainWindow* mw_ = nullptr;
  QDockWidget* dock_ = nullptr;
  Qt::DockWidgetArea default_area_ = Qt::RightDockWidgetArea;
  QPushButton* btn_float_ = nullptr;
};

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
  setWindowTitle("TerraKin Point Cloud Studio — C++17 / OpenGL 3.3 Core");
  setDockOptions(QMainWindow::AnimatedDocks | QMainWindow::AllowTabbedDocks |
                 QMainWindow::AllowNestedDocks);
  resize(1540, 930);
  preset_store_ = PresetStore::makeDefaults();
  preset_file_path_ = PresetStore::defaultUserConfigPath();
  preset_store_.loadFromYaml(preset_file_path_);

  session_file_path_ = SessionState::defaultUserConfigPath();
  session_state_.loadFromYaml(session_file_path_);

  recipe_store_ = RecipeStore::makeDefaults();
  recipe_file_path_ = RecipeStore::defaultUserConfigPath();
  recipe_store_.loadFromYaml(recipe_file_path_);

  buildUi();
  loadVehiclesConfig();

  RoiBoxRecord roi;
  roi.id = allocateLayerId();
  roi.name = "ROI Box #1";
  roi.visual.id = roi.id;
  roi.visual.visible = true;
  roi.visual.active = true;
  roi.visual.bmin = Eigen::Vector3f(0.0f, 0.0f, -2.0f);
  roi.visual.bmax = Eigen::Vector3f(80.0f, 80.0f, 40.0f);
  roi.visual.color = Eigen::Vector3f(0.12f, 0.90f, 0.98f);
  roi_order_.push_back(roi.id);
  roi_boxes_[roi.id] = roi;
  active_roi_id_ = roi.id;
  syncRoiSpinboxesFromActiveRoi();
  syncAllRoiBoxesToViewport();
  rebuildSceneTree();
  loadAndApplySessionState();

  geometry_save_timer_.setSingleShot(true);
  geometry_save_timer_.setInterval(350);
  connect(&geometry_save_timer_, &QTimer::timeout, this, [this]() {
    if (session_loaded_ && isVisible()) {
      saveSessionState();
    }
  });

  if (qApp != nullptr) {
    qApp->installEventFilter(this);
  }
  appendLog("TerraKin Studio ready. Select a tool in the right Toolbox or open Tools -> Pipeline Recipe Builder (Ctrl+P).");
}

MainWindow::~MainWindow() {
  geometry_save_timer_.stop();
  if (session_loaded_) {
    saveSessionState();
  }
  stopReplayPlayback();
  if (qApp != nullptr) {
    qApp->removeEventFilter(this);
  }
  joinWorker();
}

void MainWindow::closeEvent(QCloseEvent* event) {
  geometry_save_timer_.stop();
  if (session_loaded_) {
    saveSessionState();
  }
  QMainWindow::closeEvent(event);
}

void MainWindow::resizeEvent(QResizeEvent* event) {
  QMainWindow::resizeEvent(event);
  if (session_loaded_ && isVisible()) {
    session_state_.window_maximized = isMaximized();
    if (!isMaximized() && !isMinimized() && width() >= 800 && height() >= 600) {
      session_state_.window_width = width();
      session_state_.window_height = height();
    }
    geometry_save_timer_.start();
  }
}

void MainWindow::changeEvent(QEvent* event) {
  QMainWindow::changeEvent(event);
  if (event && event->type() == QEvent::WindowStateChange && session_loaded_ && isVisible()) {
    session_state_.window_maximized = isMaximized();
    if (!isMaximized() && !isMinimized() && width() >= 800 && height() >= 600) {
      session_state_.window_width = width();
      session_state_.window_height = height();
    }
    geometry_save_timer_.start();
  }
}

bool MainWindow::eventFilter(QObject* obj, QEvent* event) {
  if (event->type() != QEvent::KeyPress || !isVisible()) {
    return QMainWindow::eventFilter(obj, event);
  }
  if (QApplication::activeModalWidget() != nullptr) {
    return false;
  }
  if (bev_dialog_ != nullptr && bev_dialog_->isVisible() && bev_dialog_->isActiveWindow()) {
    return false;
  }

  // Only intercept events targeting MainWindow, its docks, or the 3D QOpenGLWidget viewport.
  bool ours = (obj == viewport_ || obj == this || obj == windowHandle());
  if (!ours) {
    if (auto* w = qobject_cast<QWidget*>(obj)) {
      QWidget* top = w->window();
      ours = (top == this || top == left_dock_ || top == right_dock_);
    } else if (auto* win = qobject_cast<QWindow*>(obj)) {
      ours = (win == windowHandle() ||
              (left_dock_ && win == left_dock_->windowHandle()) ||
              (right_dock_ && win == right_dock_->windowHandle()));
    }
  }
  if (!ours) return false;

  auto* ke = static_cast<QKeyEvent*>(event);
  if (ke->isAutoRepeat()) return false;

  QWidget* fw = QApplication::focusWidget();
  const bool in_spin = (fw != nullptr) &&
                       (qobject_cast<QAbstractSpinBox*>(fw) != nullptr ||
                        qobject_cast<QAbstractSpinBox*>(fw->parentWidget()) != nullptr);
  const bool in_free_text = !in_spin && (fw != nullptr) &&
                            (qobject_cast<QLineEdit*>(fw) != nullptr ||
                             qobject_cast<QTextEdit*>(fw) != nullptr ||
                             qobject_cast<QPlainTextEdit*>(fw) != nullptr);
  if (in_free_text) return false;

  // Mask only real modifier keys (immune to NumLock / CapsLock / Turkish keyboard group flags).
  const Qt::KeyboardModifiers mods =
      ke->modifiers() & (Qt::ControlModifier | Qt::AltModifier | Qt::MetaModifier | Qt::ShiftModifier);

  if (ke->key() == Qt::Key_F && mods == Qt::NoModifier) {
    if (viewport_ != nullptr) {
      viewport_->focusPivotUnderCursor();
    }
    ke->accept();
    return true;
  }
  if (ke->key() == Qt::Key_F && mods == Qt::ShiftModifier) {
    if (auto* r = activeRoiRecord(); r != nullptr && viewport_ != nullptr) {
      viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
    }
    ke->accept();
    return true;
  }
  if (ke->key() == Qt::Key_R && mods == Qt::NoModifier) {
    if (viewport_ != nullptr) viewport_->resetCameraToBounds();
    ke->accept();
    return true;
  }
  if (!in_spin && mods == Qt::NoModifier && viewport_ != nullptr) {
    if (ke->key() == Qt::Key_1) {
      viewport_->setCameraIsometric();
      ke->accept();
      return true;
    }
    if (ke->key() == Qt::Key_2) {
      viewport_->setCameraTopDown();
      ke->accept();
      return true;
    }
    if (ke->key() == Qt::Key_3) {
      viewport_->setCameraSide();
      ke->accept();
      return true;
    }
  }
  return QMainWindow::eventFilter(obj, event);
}

void MainWindow::joinWorker() {
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
}

void MainWindow::launchWorker(const std::string& label, std::function<void()> task) {
  if (busy_.load()) {
    appendLog("Another background task is currently running. Please wait.");
    return;
  }
  joinWorker();
  setBusy(true, label);
  recipe_step_launched_ = true;
  worker_thread_ = std::thread([this, task = std::move(task)]() {
    std::string err_msg;
    try {
      task();
    } catch (const std::exception& ex) {
      err_msg = ex.what();
    } catch (...) {
      err_msg = "Unknown non-standard exception in background worker.";
    }
    QMetaObject::invokeMethod(
        this,
        [this, err_msg = std::move(err_msg)]() {
          if (!err_msg.empty()) {
            appendLog("Worker error: " + err_msg);
          }
          setBusy(false, "Ready");
          if (session_loaded_) {
            saveSessionState();
          }
          if (recipe_running_) {
            if (!err_msg.empty()) {
              abortRecipeExecution("Worker error: " + err_msg);
            } else {
              QTimer::singleShot(25, this, &MainWindow::advanceRecipeExecution);
            }
          }
        },
        Qt::QueuedConnection);
  });
}

void MainWindow::setBusy(bool busy, const std::string& status_msg) {
  busy_.store(busy);
  lbl_status_->setText(QString::fromStdString(status_msg));
  progress_bar_->setVisible(busy);
  if (busy) {
    progress_bar_->setRange(0, 0);
  } else {
    progress_bar_->setRange(0, 100);
    progress_bar_->setValue(100);
  }
  for (auto* btn : action_buttons_) {
    btn->setEnabled(!busy);
  }
}

void MainWindow::appendLog(const std::string& msg) {
  txt_log_->appendPlainText(QString::fromStdString(msg));
}

Eigen::Vector3f MainWindow::nextDistinctColor() {
  static constexpr std::array<std::array<float, 3>, 8> kPalette = {{
      {0.22f, 0.62f, 0.96f},
      {0.96f, 0.50f, 0.18f},
      {0.18f, 0.80f, 0.52f},
      {0.76f, 0.44f, 0.96f},
      {0.96f, 0.80f, 0.20f},
      {0.16f, 0.84f, 0.88f},
      {0.95f, 0.34f, 0.52f},
      {0.62f, 0.84f, 0.24f},
  }};
  const auto& c = kPalette[static_cast<std::size_t>(palette_cursor_++) % kPalette.size()];
  return Eigen::Vector3f(c[0], c[1], c[2]);
}

void MainWindow::refreshToolbarIcons() {
  const bool dark = (theme_mode_ == ThemeMode::GraphiteDark);
  for (const auto& [act, kind] : toolbar_icon_actions_) {
    if (act != nullptr) {
      act->setIcon(makeToolbarIcon(kind, dark));
    }
  }
  if (act_theme_toggle_) {
    act_theme_toggle_->setIcon(makeToolbarIcon(dark ? "theme_dark" : "theme_light", dark));
    act_theme_toggle_->setText(dark ? "Dark" : "Light");
    act_theme_toggle_->setIconText(dark ? "Dark" : "Light");
  }
}

void MainWindow::applyTheme(ThemeMode mode) {
  theme_mode_ = mode;
  if (auto* app = qobject_cast<QApplication*>(QApplication::instance())) {
    applyApplicationTheme(*app, mode);
  }
  if (act_theme_light_) act_theme_light_->setChecked(mode == ThemeMode::LightEngineering);
  if (act_theme_dark_) act_theme_dark_->setChecked(mode == ThemeMode::GraphiteDark);
  refreshToolbarIcons();
  if (session_loaded_) {
    saveSessionState();
  }
}

void MainWindow::applyViewportBackground(const std::array<float, 3>& rgb, bool save_session) {
  viewport_bg_ = {std::clamp(rgb[0], 0.0f, 1.0f),
                  std::clamp(rgb[1], 0.0f, 1.0f),
                  std::clamp(rgb[2], 0.0f, 1.0f)};
  if (viewport_) {
    viewport_->setBackgroundColor(viewport_bg_[0], viewport_bg_[1], viewport_bg_[2]);
  }
  const int matched = findNearestBgPresetIndex(viewport_bg_);
  if (matched >= 0 && static_cast<std::size_t>(matched) < bg_preset_actions_.size()) {
    bg_preset_actions_[static_cast<std::size_t>(matched)]->setChecked(true);
  }
  if (cmb_viewport_bg_ && matched >= 0 && matched < cmb_viewport_bg_->count()) {
    const QSignalBlocker blk(cmb_viewport_bg_);
    cmb_viewport_bg_->setCurrentIndex(matched);
  }
  if (save_session && session_loaded_) {
    saveSessionState();
  }
}

void MainWindow::installDockTitleBar(
    QDockWidget* dock, const QString& title, Qt::DockWidgetArea default_area) {
  dock->setTitleBarWidget(new DockTitleBar(this, dock, title, default_area));
}

void MainWindow::onRedockAllPanels() {
  if (left_dock_) {
    left_dock_->setFloating(false);
    addDockWidget(Qt::LeftDockWidgetArea, left_dock_);
    left_dock_->show();
  }
  if (right_dock_) {
    right_dock_->setFloating(false);
    addDockWidget(Qt::RightDockWidgetArea, right_dock_);
    right_dock_->show();
  }
  appendLog("All panels re-docked to default studio layout.");
}

void MainWindow::buildUi() {
  // Native QOpenGLWidget lives directly inside QMainWindow's single Wayland/X11 surface
  // so HiDPI fractional scaling, maximization, and 3D picking stay 1:1 with zero subsurface drift.
  viewport_ = new PointCloudViewport(this);
  viewport_->setMinimumSize(460, 340);
  viewport_->setFocusPolicy(Qt::StrongFocus);
  setCentralWidget(viewport_);

  connect(viewport_, &PointCloudViewport::statsUpdated, this, &MainWindow::onStatsUpdated);
  connect(viewport_, &PointCloudViewport::pointPicked, this, &MainWindow::onViewportPointPicked);
  connect(viewport_, &PointCloudViewport::pivotChanged, this, [this](float x, float y, float z) {
    const std::string msg =
        "Camera pivot set to (" + fmtD(x, 2) + ", " + fmtD(y, 2) + ", z=" + fmtD(z, 2) + "m)";
    if (lbl_status_) lbl_status_->setText(QString::fromStdString(msg));
    appendLog(msg);
  });
  connect(viewport_, &PointCloudViewport::glInfoReady, this, [this](const QString& info) {
    appendLog(info.toStdString());
    if (lbl_stats_) {
      lbl_stats_->setToolTip(info);
    }
    if (info.contains("llvmpipe", Qt::CaseInsensitive)) {
      appendLog("WARNING: Software OpenGL (llvmpipe) detected — hardware GPU acceleration is inactive.");
    }
  });

  buildSceneAndDisplayDock();
  buildGimpToolboxDock();
  buildMenusAndToolbar();

  lbl_status_ = new QLabel("Ready", this);
  lbl_stats_ = new QLabel("Points: 0 | Tris: 0 | VRAM: 0.0 MB | FPS: 0.0", this);
  progress_bar_ = new QProgressBar(this);
  progress_bar_->setMaximumWidth(170);
  progress_bar_->setVisible(false);
  statusBar()->addWidget(lbl_status_, 1);
  statusBar()->addPermanentWidget(progress_bar_);
  statusBar()->addPermanentWidget(lbl_stats_);
}

void MainWindow::buildMenusAndToolbar() {
  // ===== 1. FILE MENU =====
  auto* file_menu = menuBar()->addMenu("&File");
  file_menu->setToolTipsVisible(true);

  auto* act_open = file_menu->addAction("Open Point Cloud (.tkoc / .ply / .tkpc / .laz / .las)...");
  act_open->setShortcut(QKeySequence::Open);
  setHint(act_open,
          "Diskten büyük nokta bulutu açar (.tkoc anında çekirdek dışı akışla, "
          ".ply/.tkpc/.laz/.las dosyaları otomatik .tkoc Octree indeksine dönüştürülerek yüklenir).");
  connect(act_open, &QAction::triggered, this, &MainWindow::onOpenFileDialog);

  menu_recent_files_ = file_menu->addMenu("Recent Terrain Files");
  menu_recent_files_->setToolTipsVisible(true);
  rebuildRecentFilesMenu();
  file_menu->addSeparator();

  auto* act_save_tkoc = file_menu->addAction("Save Selected Cloud Layer (.tkoc)...");
  setHint(act_save_tkoc,
          "Sahne ağacında seçili (veya aktif) nokta bulutu katmanını çok seviyeli LOD .tkoc dosyası olarak diske kaydeder.");
  connect(act_save_tkoc, &QAction::triggered, this, &MainWindow::onSaveSelectedCloudTkoc);

  auto* act_export_obj = file_menu->addAction("Export Selected Mesh Layer (.obj)...");
  setHint(act_export_obj,
          "Seçili 2.5B arazi ağını veya 3B Screened Poisson yüzey ağını standart Wavefront .obj biçiminde dışa aktarır.");
  connect(act_export_obj, &QAction::triggered, this, &MainWindow::onExportSelectedMeshObj);

  auto* act_shot = file_menu->addAction("Save Viewport Screenshot (.png)...");
  setHint(act_shot,
          "3B OpenGL görüntüleme alanının yüksek çözünürlüklü PNG ekran görüntüsünü makale/rapor şekli için kaydeder.");
  connect(act_shot, &QAction::triggered, this, &MainWindow::onSaveScreenshot);

  file_menu->addSeparator();
  auto* act_quit = file_menu->addAction("Quit");
  act_quit->setShortcut(QKeySequence::Quit);
  setHint(act_quit, "Arka plan işlerini güvenli biçimde sonlandırır ve uygulamadan çıkar.");
  connect(act_quit, &QAction::triggered, this, &QWidget::close);

  // ===== 2. VIEW MENU =====
  auto* view_menu = menuBar()->addMenu("&View");
  view_menu->setToolTipsVisible(true);

  auto* act_fit = view_menu->addAction("Fit Entire Cloud (R)");
  setHint(act_fit, "Kamerayı yüklü ana nokta bulutunun tamamını kapsayacak şekilde sıfırlar (Kısayol: R).");
  connect(act_fit, &QAction::triggered, viewport_, &PointCloudViewport::resetCameraToBounds);

  auto* act_pivot = view_menu->addAction("Focus Pivot Under Cursor (F)");
  setHint(act_pivot,
          "RViz tarzı odaklama: fare imlecinin altındaki 3B noktayı kamera dönüş ve yakınlaştırma ekseni (pivot origin) yapar (Kısayol: F).");
  connect(act_pivot, &QAction::triggered, this, [this]() {
    viewport_->focusPivotUnderCursor();
  });

  auto* act_focus_roi = view_menu->addAction("Focus Active ROI Box (Shift+F)");
  setHint(act_focus_roi, "Kamerayı seçili aktif 3B ROI kutusunun merkezine ve boyutuna odaklar (Kısayol: Shift+F).");
  connect(act_focus_roi, &QAction::triggered, this, [this]() {
    if (auto* r = activeRoiRecord()) {
      viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
    }
  });

  auto* act_iso = view_menu->addAction("Isometric Camera (1)");
  setHint(act_iso, "Kamerayı standart 3B izometrik açıya getirir (Kısayol: 1).");
  connect(act_iso, &QAction::triggered, viewport_, &PointCloudViewport::setCameraIsometric);

  auto* act_top = view_menu->addAction("Top-Down Plan View (2)");
  setHint(act_top, "Kamerayı kuşbakışı (harita) açısına getirerek koridor ve yörüngeleri üstten incelemeyi sağlar (Kısayol: 2).");
  connect(act_top, &QAction::triggered, viewport_, &PointCloudViewport::setCameraTopDown);

  auto* act_side = view_menu->addAction("Side Elevation View (3)");
  setHint(act_side, "Kamerayı yatay yan bakış açısına getirerek yamaç eğimini ve dikey yüksekliği gösterir (Kısayol: 3).");
  connect(act_side, &QAction::triggered, viewport_, &PointCloudViewport::setCameraSide);

  view_menu->addSeparator();
  auto* theme_menu = view_menu->addMenu("UI Theme");
  theme_menu->setToolTipsVisible(true);
  auto* theme_grp = new QActionGroup(this);
  act_theme_light_ = theme_menu->addAction("Light Engineering (High Contrast)");
  act_theme_light_->setCheckable(true);
  act_theme_light_->setChecked(true);
  setHint(act_theme_light_,
          "Açık gri/beyaz yüksek kontrastlı mühendislik arayüzü; menü ve parametrelerin kolay okunması için önerilir.");
  theme_grp->addAction(act_theme_light_);
  connect(act_theme_light_, &QAction::triggered, this, [this]() {
    applyTheme(ThemeMode::LightEngineering);
  });

  act_theme_dark_ = theme_menu->addAction("Graphite Studio Dark");
  act_theme_dark_->setCheckable(true);
  setHint(act_theme_dark_,
          "Siyah yerine yüksek kontrastlı grafit-arduvaz tonlarında koyu stüdyo teması.");
  theme_grp->addAction(act_theme_dark_);
  connect(act_theme_dark_, &QAction::triggered, this, [this]() {
    applyTheme(ThemeMode::GraphiteDark);
  });

  auto* bg_menu = view_menu->addMenu("3D Viewport Background");
  bg_menu->setToolTipsVisible(true);
  auto* bg_grp = new QActionGroup(this);
  bg_grp->setExclusive(true);
  bg_preset_actions_.clear();
  for (std::size_t i = 0; i < kViewportBgPresets.size(); ++i) {
    const auto& preset = kViewportBgPresets[i];
    auto* act = bg_menu->addAction(makeBgSwatchIcon(preset.rgb), QString::fromUtf8(preset.name));
    act->setCheckable(true);
    setHint(act, preset.hint);
    bg_grp->addAction(act);
    bg_preset_actions_.push_back(act);
    connect(act, &QAction::triggered, this, [this, rgb = preset.rgb]() {
      applyViewportBackground(rgb, true);
    });
  }

  view_menu->addSeparator();
  auto* act_redock = view_menu->addAction("Re-dock All Panels (Reset Layout)");
  act_redock->setShortcut(QKeySequence("Ctrl+Shift+R"));
  setHint(act_redock,
          "Ayrılmış (floating) veya gizlenmiş tüm yan panelleri tek tıkla ana penceredeki yerlerine geri yerleştirir (Kısayol: Ctrl+Shift+R).");
  connect(act_redock, &QAction::triggered, this, &MainWindow::onRedockAllPanels);

  auto* act_left_dock = left_dock_->toggleViewAction();
  act_left_dock->setText("Show Scene & Display Panel");
  setHint(act_left_dock, "Sol taraftaki Sahne Katmanları, Katman Denetçisi ve GPU/EDL panelini gösterir veya gizler.");
  view_menu->addAction(act_left_dock);

  auto* act_right_dock = right_dock_->toggleViewAction();
  act_right_dock->setText("Show Toolbox & Tool Options Panel");
  setHint(act_right_dock, "Sağ taraftaki GIMP tarzı Araç Paleti ve bağlamsal Araç Seçenekleri panelini gösterir veya gizler.");
  view_menu->addAction(act_right_dock);

  // ===== 3. SCENE MENU =====
  auto* scene_menu = menuBar()->addMenu("&Scene");
  scene_menu->setToolTipsVisible(true);

  auto* act_add_roi = scene_menu->addAction("Add New 3D ROI Box");
  setHint(act_add_roi, "Mevcut ROI kutusunu koruyarak sahneye yeni bir 3B kırpma kutusu ekler.");
  connect(act_add_roi, &QAction::triggered, this, &MainWindow::onAddRoiBox);

  auto* act_dup = scene_menu->addAction("Duplicate Selected Layer");
  act_dup->setShortcut(QKeySequence("Ctrl+D"));
  setHint(act_dup, "Seçili bulut, ağ veya ROI katmanının bağımsız bir kopyasını oluşturur.");
  connect(act_dup, &QAction::triggered, this, &MainWindow::onDuplicateSelectedLayer);

  auto* act_ren = scene_menu->addAction("Rename Selected Layer...");
  act_ren->setShortcut(QKeySequence(Qt::Key_F2));
  setHint(act_ren, "Sahne ağacında seçili katmana özel açıklayıcı bir ad verir (Kısayol: F2).");
  connect(act_ren, &QAction::triggered, this, &MainWindow::onRenameSelectedLayer);

  auto* act_vis = scene_menu->addAction("Toggle Selected Visibility");
  setHint(act_vis, "Seçili katmanı 3B sahnede anında açar veya kapatır.");
  connect(act_vis, &QAction::triggered, this, &MainWindow::onToggleSelectedVisibility);

  auto* act_del = scene_menu->addAction("Delete Selected Layer");
  act_del->setShortcut(QKeySequence("Ctrl+Backspace"));
  setHint(act_del, "Seçili türetilmiş katmanı sahneden kaldırır ve GPU/RAM belleğini anında serbest bırakır.");
  connect(act_del, &QAction::triggered, this, &MainWindow::onDeleteSelectedLayer);

  scene_menu->addSeparator();
  auto* act_show_meshes = scene_menu->addAction("Show All Surface Meshes");
  setHint(act_show_meshes, "Üretilmiş tüm 2.5B ve 3B Poisson yüzey ağlarını aynı anda görünür yapar.");
  connect(act_show_meshes, &QAction::triggered, this, [this]() { onSetAllMeshesVisible(true); });

  auto* act_hide_meshes = scene_menu->addAction("Hide All Surface Meshes");
  setHint(act_hide_meshes, "Üretilmiş tüm yüzey ağlarını tek tıkla gizleyerek yalnızca nokta bulutlarını gösterir.");
  connect(act_hide_meshes, &QAction::triggered, this, [this]() { onSetAllMeshesVisible(false); });

  auto* act_clear_all = scene_menu->addAction("Clear All Derived Layers");
  setHint(act_clear_all, "Ana .tkoc dosyası açık kalmak üzere tüm türetilmiş bulut, ağ ve planlama katmanlarını temizler.");
  connect(act_clear_all, &QAction::triggered, this, &MainWindow::onClearDerivedLayers);

  // ===== 4. TOOLS / PROCESSING MENU (switches right GIMP Tool Options panel!) =====
  auto* tools_menu = menuBar()->addMenu("&Tools");
  tools_menu->setToolTipsVisible(true);

  auto addToolActionTo = [&](QMenu* menu, const char* label, ToolId tid, const char* tip) {
    auto* a = menu->addAction(trU8(label));
    setHint(a, tip);
    connect(a, &QAction::triggered, this, [this, tid]() { selectTool(tid); });
    return a;
  };

  addToolActionTo(tools_menu, "3D ROI Extraction", ToolId::RoiExtract,
                  "3B ROI kırpma aracını seçer; sağdaki Tool Options alanında yalnızca ROI sınırları ve çıkarma kontrolleri açılır.");
  addToolActionTo(tools_menu, "Voxel Downsampling", ToolId::Voxel,
                  "Voksel seyrekleştirme aracını seçer; voksel boyutu ve Centroid/LowestZ seçeneklerini açar.");
  addToolActionTo(tools_menu, "Rising Rigid Support Planes (Scale-Space)", ToolId::RisingPlane,
                  "Çakışmalı XY karolarında −z yönünden yükselen çok ölçekli (kaba-ince) rijit destek düzlemi + ham nokta parlatması, yükseklik bandı filtresi ve No-Go bölge çıkarımı yapar.");
  addToolActionTo(tools_menu, "TerraKin SE(2) Live Planning", ToolId::TerraKinPlan,
                  "Canlı B1/B2/TerraKin SE(2) araç yörünge planlama aracını ve fiziksel denetim tablosunu açar.");

  auto* act_vehicles = tools_menu->addAction(trU8("Vehicle Types & Geometry Studio..."));
  setHint(act_vehicles,
          "5 kemik araç tipini (Motosiklet, AGV, Binek Otomobil, Jeep, Truck) inceler; ebat, eğim ve dönüş açısıyla yeni varyasyon ve özel araç tipleri oluşturur.");
  connect(act_vehicles, &QAction::triggered, this, &MainWindow::onOpenVehicleStudio);

  auto* act_recipes = tools_menu->addAction(trU8("Pipeline Recipe Builder..."));
  act_recipes->setShortcut(QKeySequence("Ctrl+P"));
  setHint(act_recipes,
          "Araziden bağımsız sıralı işlem hattı tarifleri (ROI → Voksel → Rising Planes → Yükseklik Bandı → No-Go → Rota Planlama) oluşturur, kaydeder ve tek tıkla çalıştırır.");
  connect(act_recipes, &QAction::triggered, this, &MainWindow::onOpenPipelineRecipeDialog);

  menu_run_recipes_ = tools_menu->addMenu("Run Saved Recipe");
  menu_run_recipes_->setToolTipsVisible(true);
  rebuildQuickRecipesMenu();

  tools_menu->addSeparator();
  auto* legacy_tools_menu = tools_menu->addMenu("Legacy / Experimental Tools");
  legacy_tools_menu->setToolTipsVisible(true);
  addToolActionTo(legacy_tools_menu, "Generate Synthetic 3D City & Roads", ToolId::CityGen,
                  "Rastgele engebeli 3B şehir, bulvar/sokak/dar geçit, kaldırım, bina, ağaç, yaya köprüsü ve park etmiş araçlarla sanal LiDAR bulutu üreten aracı açar.");
  addToolActionTo(legacy_tools_menu, "Seeded Ground Grow (Cone + Surfels)", ToolId::GroundGrow,
                  "Tıklanan sanal trafik konisi tohumundan teğet düzlem sürekliliğiyle sürülebilir zemini (bina çatılarına tırmanmadan) büyüten aracı açar.");
  addToolActionTo(legacy_tools_menu, "Orthographic BEV Multi-Channel Image Lab", ToolId::OrthoBev,
                  "3B nokta bulutunu 12 kanallı float32 ortografik BEV görüntüsüne (Z_ground, Normal, Kenar, EDT, Flood-Fill) dönüştürüp 2B görüntü işleme laboratuvarını açar.");
  legacy_tools_menu->addSeparator();
  addToolActionTo(legacy_tools_menu, "3D Surface Normals (PCA / LMedS)", ToolId::Normals,
                  "OpenMP paralel 3B yüzey normali aracını seçer; komşuluk yarıçapı ve LMedS ayarlarını açar.");
  addToolActionTo(legacy_tools_menu, "Ground / Canopy / Obstacles", ToolId::GroundSeg,
                  "TerrainMap zemin/kanopi/engel ayrım aracını seçer; ızgara çözünürlüğü ve çatı filtresi ayarlarını açar.");
  addToolActionTo(legacy_tools_menu, "RANSAC Multi-Plane Segmentation", ToolId::Ransac,
                  "Çoklu düzlem RANSAC aracını seçer; mesafe eşiği ve en fazla düzlem sayısı seçeneklerini açar.");
  addToolActionTo(legacy_tools_menu, "Euclidean Clustering", ToolId::Clusters,
                  "Öklid engel kümeleme aracını seçer; kümeleme mesafesi ve en az nokta sayısı ayarlarını açar.");
  legacy_tools_menu->addSeparator();
  addToolActionTo(legacy_tools_menu, "2.5D Terrain Mesh (Multi-Mesh)", ToolId::Mesh25D,
                  "2.5B arazi üçgen ağı aracını seçer; farklı parametrelerle birden fazla mesh katmanı üretilebilir.");
  addToolActionTo(legacy_tools_menu, "3D Screened Poisson Mesh (Multi-Mesh)", ToolId::Poisson3D,
                  "Eigen Sparse CG 3B Screened Poisson yüzey aracını seçer; farklı grid/α değerleriyle çoklu mesh üretilebilir.");
  tools_menu->addSeparator();

  auto* act_run_cur = tools_menu->addAction("Run Active Tool (Ctrl+Return)");
  act_run_cur->setShortcut(QKeySequence("Ctrl+Return"));
  setHint(act_run_cur, "Sağ panelde şu an seçili olan aracı mevcut parametreleriyle hemen çalıştırır.");
  connect(act_run_cur, &QAction::triggered, this, &MainWindow::onRunActiveTool);

  // ===== 5. HELP MENU =====
  auto* help_menu = menuBar()->addMenu("&Help");
  help_menu->setToolTipsVisible(true);

  auto* act_guide = help_menu->addAction("Controls & Multi-Layer Workflow Guide");
  setHint(act_guide, "Kamera kısayolları, GIMP tarzı araç paleti, panel yerleştirme ve çoklu mesh karşılaştırma kılavuzunu gösterir.");
  connect(act_guide, &QAction::triggered, this, &MainWindow::onShowQuickGuide);

  auto* act_about = help_menu->addAction("About TerraKin Studio");
  setHint(act_about, "Uygulama sürümü ve C++17 / Qt5 / OpenGL 3.3 Core mimari özetini gösterir.");
  connect(act_about, &QAction::triggered, this, &MainWindow::onShowAbout);

  // ===== COMPACT ICON + SHORT-LABEL TOOLBAR (full explanations in hover tooltips) =====
  auto* tb = addToolBar("Main");
  tb->setMovable(false);
  tb->setIconSize(QSize(18, 18));
  tb->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
  toolbar_icon_actions_.clear();

  auto bindToolbarAction = [&](QAction* act, const char* short_label, const char* icon_kind) {
    act->setIconText(QString::fromUtf8(short_label));
    toolbar_icon_actions_.emplace_back(act, icon_kind);
    tb->addAction(act);
  };

  bindToolbarAction(act_open, "Open", "open");
  bindToolbarAction(act_save_tkoc, "Save Cloud", "save_cloud");
  bindToolbarAction(act_export_obj, "Export OBJ", "export_obj");
  bindToolbarAction(act_shot, "Shot", "screenshot");
  tb->addSeparator();
  bindToolbarAction(act_fit, "Fit", "fit");
  bindToolbarAction(act_focus_roi, "Focus ROI", "focus_roi");
  bindToolbarAction(act_iso, "Iso", "iso");
  bindToolbarAction(act_top, "Top", "top");
  bindToolbarAction(act_side, "Side", "side");
  tb->addSeparator();

  act_drop_start_ = new QAction("Drop Start Cone", this);
  act_drop_start_->setCheckable(true);
  setHint(act_drop_start_,
          "Başlangıç Konisi Bırak: etkinleştirip haritada bir yola sol tıklayın; koni yerel zemin düzlemine oturur (hızlı kısayol: Shift+Sol Tık).");
  connect(act_drop_start_, &QAction::triggered, this, &MainWindow::onStartPickStartCone);
  bindToolbarAction(act_drop_start_, "Start Cone", "start_cone");

  act_drop_goal_ = new QAction("Drop Goal Cone", this);
  act_drop_goal_->setCheckable(true);
  setHint(act_drop_goal_,
          "Hedef Konisi Bırak: etkinleştirip haritada hedef noktaya sol tıklayın; koni yerel zemin düzlemine oturur (hızlı kısayol: Ctrl+Sol Tık).");
  connect(act_drop_goal_, &QAction::triggered, this, &MainWindow::onStartPickGoalCone);
  bindToolbarAction(act_drop_goal_, "Goal Cone", "goal_cone");

  tb->addSeparator();
  bindToolbarAction(act_vehicles, "Vehicles", "vehicles");
  bindToolbarAction(act_recipes, "Recipes", "recipes");

  tb->addSeparator();
  auto* act_tb_redock = new QAction("Re-dock Panels", this);
  setHint(act_tb_redock,
          "Panelleri Geri Yerleştir: ayrılmış veya gizlenmiş yan panelleri tek tıkla ana pencereye geri yerleştirir (Kısayol: Ctrl+Shift+R).");
  connect(act_tb_redock, &QAction::triggered, this, &MainWindow::onRedockAllPanels);
  bindToolbarAction(act_tb_redock, "Re-dock", "redock");

  act_theme_toggle_ = new QAction("Light", this);
  setHint(act_theme_toggle_,
          "Arayüz Temasını Değiştir: Light Engineering (Açık) ve Graphite Studio Dark (Koyu) temaları arasında anında geçiş yapar.");
  connect(act_theme_toggle_, &QAction::triggered, this, &MainWindow::onToggleTheme);
  tb->addAction(act_theme_toggle_);

  refreshToolbarIcons();
}

void MainWindow::buildSceneAndDisplayDock() {
  left_dock_ = new QDockWidget("Scene Layers & Display", this);
  left_dock_->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
  installDockTitleBar(left_dock_, "Scene Layers & Display", Qt::LeftDockWidgetArea);

  auto* splitter = new QSplitter(Qt::Vertical, left_dock_);

  // ---- Top: Scene Layers Tree ----
  auto* tree_box = new QWidget(splitter);
  auto* tree_lay = new QVBoxLayout(tree_box);
  tree_lay->setContentsMargins(6, 6, 6, 4);
  tree_lay->setSpacing(4);

  auto* tree_hdr = new QHBoxLayout();
  tree_hdr->setContentsMargins(0, 2, 0, 2);
  tree_hdr->setSpacing(4);
  auto* lbl_tree = new QLabel("Scene Layers", tree_box);
  lbl_tree->setStyleSheet("font-weight: 700;");
  tree_hdr->addWidget(lbl_tree, 1);

  auto* btn_dup = new QPushButton("Dup", tree_box);
  btn_dup->setProperty("role", "mini");
  setHint(btn_dup, "Seçili bulut, ağ veya ROI katmanını çoğaltır.");
  connect(btn_dup, &QPushButton::clicked, this, &MainWindow::onDuplicateSelectedLayer);

  auto* btn_ren = new QPushButton("Ren", tree_box);
  btn_ren->setProperty("role", "mini");
  setHint(btn_ren, "Seçili katmanı yeniden adlandırır.");
  connect(btn_ren, &QPushButton::clicked, this, &MainWindow::onRenameSelectedLayer);

  auto* btn_del = new QPushButton("Del", tree_box);
  btn_del->setProperty("role", "danger");
  setHint(btn_del, "Seçili katmanı siler ve belleğini serbest bırakır.");
  connect(btn_del, &QPushButton::clicked, this, &MainWindow::onDeleteSelectedLayer);

  tree_hdr->addWidget(btn_dup);
  tree_hdr->addWidget(btn_ren);
  tree_hdr->addWidget(btn_del);
  tree_lay->addLayout(tree_hdr);

  // ---- Compact Per-Run Batch Visibility Bar ----
  auto* run_bar = new QFrame(tree_box);
  run_bar->setFrameShape(QFrame::StyledPanel);
  auto* run_vb = new QVBoxLayout(run_bar);
  run_vb->setContentsMargins(5, 4, 5, 4);
  run_vb->setSpacing(4);

  auto* run_row1 = new QHBoxLayout();
  run_row1->setContentsMargins(0, 0, 0, 0);
  run_row1->setSpacing(4);
  auto* lbl_run_vis = new QLabel("Run:", run_bar);
  lbl_run_vis->setStyleSheet("font-weight: 600; font-size: 11px;");
  cmb_run_group_ = new QComboBox(run_bar);
  cmb_run_group_->setObjectName("cmb_run_group");
  cmb_run_group_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
  cmb_run_group_->setMinimumContentsLength(10);
  cmb_run_group_->addItem("All Derived Layers", 0u);
  setHint(cmb_run_group_,
          "Görsellerini topluca açıp kapatmak istediğiniz koşumu (Plan, Recipe, Rising Planes, No-Go vb.) seçin.");
  run_row1->addWidget(lbl_run_vis);
  run_row1->addWidget(cmb_run_group_, 1);
  run_vb->addLayout(run_row1);

  auto* run_row2 = new QHBoxLayout();
  run_row2->setContentsMargins(0, 0, 0, 0);
  run_row2->setSpacing(3);
  auto mkRunBtn = [&](const QString& txt, const char* tip) {
    auto* b = new QToolButton(run_bar);
    b->setText(txt);
    b->setAutoRaise(false);
    b->setStyleSheet("QToolButton { padding: 2px 7px; font-size: 11px; min-height: 20px; }");
    setHint(b, tip);
    return b;
  };
  btn_run_show_ = mkRunBtn("Show", "Seçili koşuma ait tüm görselleri (rotalar, hacimler, kesişim noktaları, ağlar ve bulutlar) topluca görünür yapar.");
  btn_run_hide_ = mkRunBtn("Hide", "Seçili koşuma ait tüm görselleri topluca gizler.");
  btn_run_solo_ = mkRunBtn("Solo", "Yalnızca seçili koşumun görsellerini açık bırakır, diğer tüm türetilmiş katmanları gizler.");
  btn_run_filter_ = mkRunBtn(trU8("Parts ▾"), "Seçili koşum içinde yalnızca rota, işgal hacmi, kesişim noktaları, bulut veya ağ türlerini ayrı ayrı açıp kapatır.");
  btn_run_filter_->setPopupMode(QToolButton::InstantPopup);
  btn_run_show_->setObjectName("btn_run_show");
  btn_run_hide_->setObjectName("btn_run_hide");
  btn_run_solo_->setObjectName("btn_run_solo");
  btn_run_filter_->setObjectName("btn_run_filter");

  connect(btn_run_show_, &QToolButton::clicked, this, &MainWindow::onRunGroupShowClicked);
  connect(btn_run_hide_, &QToolButton::clicked, this, &MainWindow::onRunGroupHideClicked);
  connect(btn_run_solo_, &QToolButton::clicked, this, &MainWindow::onRunGroupSoloClicked);

  auto* rfilt_menu = new QMenu(btn_run_filter_);
  connect(rfilt_menu->addAction("Paths Only (Hide Volumes & Intrusion)"), &QAction::triggered, this, [this]() {
    const std::uint32_t rid = currentSelectedRunGroupId();
    setRunGroupVisibility(rid, true, 1);   // Paths ON
    setRunGroupVisibility(rid, false, 2);  // OccupiedVol OFF
    setRunGroupVisibility(rid, false, 3);  // Intersections OFF
  });
  connect(rfilt_menu->addAction("Paths + Intrusion Points (Hide Volume Meshes)"), &QAction::triggered, this, [this]() {
    const std::uint32_t rid = currentSelectedRunGroupId();
    setRunGroupVisibility(rid, true, 1);   // Paths ON
    setRunGroupVisibility(rid, false, 2);  // OccupiedVol OFF
    setRunGroupVisibility(rid, true, 3);   // Intersections ON
  });
  rfilt_menu->addSeparator();
  connect(rfilt_menu->addAction("Show Trajectories (Paths)"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), true, 1);
  });
  connect(rfilt_menu->addAction("Hide Trajectories (Paths)"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), false, 1);
  });
  rfilt_menu->addSeparator();
  connect(rfilt_menu->addAction("Show Occupied Volumes (OccupiedVol)"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), true, 2);
  });
  connect(rfilt_menu->addAction("Hide Occupied Volumes (OccupiedVol)"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), false, 2);
  });
  rfilt_menu->addSeparator();
  connect(rfilt_menu->addAction("Show Intrusion Points & IntersectVol"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), true, 3);
  });
  connect(rfilt_menu->addAction("Hide Intrusion Points & IntersectVol"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), false, 3);
  });
  rfilt_menu->addSeparator();
  connect(rfilt_menu->addAction("Show All Clouds in Run"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), true, 4);
  });
  connect(rfilt_menu->addAction("Hide All Clouds in Run"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), false, 4);
  });
  connect(rfilt_menu->addAction("Show All Meshes in Run"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), true, 5);
  });
  connect(rfilt_menu->addAction("Hide All Meshes in Run"), &QAction::triggered, this, [this]() {
    setRunGroupVisibility(currentSelectedRunGroupId(), false, 5);
  });
  btn_run_filter_->setMenu(rfilt_menu);

  run_row2->addWidget(btn_run_show_, 1);
  run_row2->addWidget(btn_run_hide_, 1);
  run_row2->addWidget(btn_run_solo_, 1);
  run_row2->addWidget(btn_run_filter_, 1);
  run_vb->addLayout(run_row2);
  tree_lay->addWidget(run_bar);

  tree_scene_ = new SceneLayerTreeWidget(tree_box);
  tree_scene_->setObjectName("tree_scene_layers");
  tree_scene_->setHeaderLabels({"Layer", "Info"});
  tree_scene_->setAlternatingRowColors(true);
  tree_scene_->setContextMenuPolicy(Qt::CustomContextMenu);
  tree_scene_->header()->setStretchLastSection(false);
  tree_scene_->header()->setSectionResizeMode(0, QHeaderView::Stretch);
  tree_scene_->header()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
  setHint(tree_scene_,
          "Tüm ana bulutlar, koşum grupları, nokta bulutları, yüzey ağları, TerraKin planları ve ROI kutuları burada listelenir. "
          "Bir kutucuğa sol tuşla basıp aşağı/yukarı sürükleyerek (Photoshop tarzı) üzerinden geçtiğiniz tüm katmanları tek harekette açıp kapatabilirsiniz.");

  connect(tree_scene_, &QTreeWidget::itemSelectionChanged,
          this, &MainWindow::onTreeSelectionChanged);
  connect(tree_scene_, &QTreeWidget::itemChanged,
          this, &MainWindow::onTreeItemChanged);
  connect(tree_scene_, &QTreeWidget::customContextMenuRequested,
          this, &MainWindow::onTreeContextMenu);
  connect(tree_scene_, &QTreeWidget::itemDoubleClicked,
          this, [this](QTreeWidgetItem* item, int) {
            if (!item) return;
            const auto kind = static_cast<LayerKind>(item->data(0, kRoleKind).toInt());
            if (kind == LayerKind::Cloud) {
              onSetSelectedAsActiveCloud();
            } else if (kind == LayerKind::RoiBox) {
              if (auto* r = activeRoiRecord()) {
                viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
              }
            } else if (kind == LayerKind::BevStack) {
              onOpenBevLabDialog();
            }
          });
  tree_lay->addWidget(tree_scene_, 1);

  // ---- Bottom: [Layer Inspector] | [Display / GPU] ----
  auto* left_tabs = new QTabWidget(splitter);
  left_tabs->setUsesScrollButtons(false);
  left_tabs->setElideMode(Qt::ElideNone);

  auto* insp_scroll = new QScrollArea(left_tabs);
  insp_scroll->setWidgetResizable(true);
  stack_inspector_ = new QStackedWidget(insp_scroll);

  auto* p_none = new QWidget();
  auto* l_none = new QVBoxLayout(p_none);
  lbl_insp_none_ = new QLabel(
      "Select any layer in the Scene Tree to customize its color, opacity, wireframe, or active role.",
      p_none);
  lbl_insp_none_->setWordWrap(true);
  l_none->addWidget(lbl_insp_none_);
  l_none->addStretch(1);
  stack_inspector_->addWidget(p_none);

  auto* p_oct = new QWidget();
  auto* l_oct = new QVBoxLayout(p_oct);
  lbl_insp_octree_ = new QLabel("No out-of-core .tkoc loaded.", p_oct);
  lbl_insp_octree_->setWordWrap(true);
  l_oct->addWidget(lbl_insp_octree_);
  l_oct->addStretch(1);
  stack_inspector_->addWidget(p_oct);

  auto* p_cloud = new QWidget();
  auto* f_cloud = new QFormLayout(p_cloud);
  lbl_insp_cloud_info_ = new QLabel("", p_cloud);
  lbl_insp_cloud_info_->setWordWrap(true);
  f_cloud->addRow(lbl_insp_cloud_info_);

  cmb_cloud_color_mode_ = new QComboBox(p_cloud);
  cmb_cloud_color_mode_->addItems({
      "Follow Global Mode", "True RGB", "Elevation (Terrain)", "Surface Normals",
      "LiDAR Intensity", "Scalar (Slope / ID)", "Class / Segment ID", "Solid Layer Tint"});
  setHint(cmb_cloud_color_mode_,
          "Bu bulut katmanına özel renklendirme kipi seçer; 'Solid Layer Tint' ile birden fazla bulutu farklı renklerde üst üste karşılaştırabilirsiniz.");
  connect(cmb_cloud_color_mode_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &MainWindow::onCloudInspectorChanged);
  f_cloud->addRow("Color Override:", cmb_cloud_color_mode_);

  spn_cloud_size_scale_ = makeDoubleSpin(0.4, 3.0, 1.0, 0.2, 1);
  spn_cloud_size_scale_->setSuffix(" ×");
  setHint(spn_cloud_size_scale_, "Bu katmanın nokta boyutunu genel boyuta göre ölçeklendirir.");
  connect(spn_cloud_size_scale_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, &MainWindow::onCloudInspectorChanged);
  f_cloud->addRow("Point Scale:", spn_cloud_size_scale_);

  btn_cloud_tint_ = new QPushButton("Pick Layer Tint Color...", p_cloud);
  setHint(btn_cloud_tint_, "Katmanın 'Solid Layer Tint' kipindeki sabit rengini seçer.");
  connect(btn_cloud_tint_, &QPushButton::clicked, this, &MainWindow::onPickCloudTintColor);
  f_cloud->addRow(btn_cloud_tint_);

  btn_cloud_set_active_ = new QPushButton("Set as Active Processing Input", p_cloud);
  btn_cloud_set_active_->setProperty("role", "primary");
  setHint(btn_cloud_set_active_, "Sonraki işleme, mesh ve planlama adımlarının girdi kaynağı olarak bu bulut katmanını atar.");
  connect(btn_cloud_set_active_, &QPushButton::clicked, this, &MainWindow::onSetSelectedAsActiveCloud);
  f_cloud->addRow(btn_cloud_set_active_);
  stack_inspector_->addWidget(p_cloud);

  auto* p_mesh = new QWidget();
  auto* f_mesh = new QFormLayout(p_mesh);
  lbl_insp_mesh_info_ = new QLabel("", p_mesh);
  lbl_insp_mesh_info_->setWordWrap(true);
  f_mesh->addRow(lbl_insp_mesh_info_);

  chk_mesh_wire_ = new QCheckBox("Wireframe Rendering", p_mesh);
  setHint(chk_mesh_wire_, "Bu yüzeyi tel kafes olarak çizer; bir ağı katı, diğerini tel kafes yaparak parametre farklarını karşılaştırabilirsiniz.");
  connect(chk_mesh_wire_, &QCheckBox::toggled, this, &MainWindow::onMeshInspectorChanged);
  f_mesh->addRow(chk_mesh_wire_);

  chk_mesh_solid_ = new QCheckBox("Use Distinct Layer Color (vs Elevation)", p_mesh);
  setHint(chk_mesh_solid_, "İşaretliyken ağı katmana özel sabit renkle boyar; kapatıldığında yükseklik renk haritasını kullanır.");
  connect(chk_mesh_solid_, &QCheckBox::toggled, this, &MainWindow::onMeshInspectorChanged);
  f_mesh->addRow(chk_mesh_solid_);

  btn_mesh_color_ = new QPushButton("Pick Mesh Color...", p_mesh);
  setHint(btn_mesh_color_, "Bu ağ katmanının sabit rengini değiştirir.");
  connect(btn_mesh_color_, &QPushButton::clicked, this, &MainWindow::onPickMeshColor);
  f_mesh->addRow(btn_mesh_color_);

  auto* op_row = new QWidget(p_mesh);
  auto* op_hl = new QHBoxLayout(op_row);
  op_hl->setContentsMargins(0, 0, 0, 0);
  sld_mesh_opacity_ = new QSlider(Qt::Horizontal, op_row);
  sld_mesh_opacity_->setRange(15, 100);
  sld_mesh_opacity_->setValue(88);
  setHint(sld_mesh_opacity_, "Ağ saydamlığını (%15–%100) ayarlar; üst üste binen çoklu ağları aynı anda incelemeyi kolaylaştırır.");
  lbl_mesh_opacity_val_ = new QLabel("88%", op_row);
  lbl_mesh_opacity_val_->setMinimumWidth(36);
  connect(sld_mesh_opacity_, &QSlider::valueChanged, this, [this](int val) {
    lbl_mesh_opacity_val_->setText(QString::number(val) + "%");
    onMeshInspectorChanged();
  });
  op_hl->addWidget(sld_mesh_opacity_, 1);
  op_hl->addWidget(lbl_mesh_opacity_val_);
  f_mesh->addRow("Opacity:", op_row);

  auto* btn_exp_mesh = new QPushButton("Export This Mesh (.obj)...", p_mesh);
  setHint(btn_exp_mesh, "Seçili bu ağ katmanını Wavefront .obj dosyası olarak dışa aktarır.");
  connect(btn_exp_mesh, &QPushButton::clicked, this, &MainWindow::onExportSelectedMeshObj);
  f_mesh->addRow(btn_exp_mesh);
  stack_inspector_->addWidget(p_mesh);

  auto* p_plan = new QWidget();
  auto* l_plan = new QVBoxLayout(p_plan);
  lbl_insp_plan_info_ = new QLabel("", p_plan);
  lbl_insp_plan_info_->setWordWrap(true);
  l_plan->addWidget(lbl_insp_plan_info_);
  auto* btn_open_plan_tool = new QPushButton("Show TerraKin Audit Table", p_plan);
  setHint(btn_open_plan_tool, "Sağ panelde TerraKin Plan aracını açarak seçili koşumun fiziksel denetim tablosunu gösterir.");
  connect(btn_open_plan_tool, &QPushButton::clicked, this, [this]() {
    selectTool(ToolId::TerraKinPlan);
  });
  l_plan->addWidget(btn_open_plan_tool);
  auto* p_plan_vis_row = new QHBoxLayout();
  p_plan_vis_row->setSpacing(4);
  auto* btn_pv_show = new QPushButton("Show Run Visuals", p_plan);
  auto* btn_pv_hide = new QPushButton("Hide Run Visuals", p_plan);
  auto* btn_pv_solo = new QPushButton("Solo", p_plan);
  connect(btn_pv_show, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
      const std::uint32_t gid = plan_runs_.at(selected_id_).run_group_id;
      if (gid != 0u) setRunGroupVisibility(gid, true, 0);
    }
  });
  connect(btn_pv_hide, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
      const std::uint32_t gid = plan_runs_.at(selected_id_).run_group_id;
      if (gid != 0u) setRunGroupVisibility(gid, false, 0);
    }
  });
  connect(btn_pv_solo, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
      const std::uint32_t gid = plan_runs_.at(selected_id_).run_group_id;
      if (gid != 0u) soloRunGroup(gid);
    }
  });
  p_plan_vis_row->addWidget(btn_pv_show);
  p_plan_vis_row->addWidget(btn_pv_hide);
  p_plan_vis_row->addWidget(btn_pv_solo);
  l_plan->addLayout(p_plan_vis_row);
  l_plan->addStretch(1);
  stack_inspector_->addWidget(p_plan);

  auto* p_roi = new QWidget();
  auto* l_roi = new QVBoxLayout(p_roi);
  lbl_insp_roi_info_ = new QLabel("", p_roi);
  lbl_insp_roi_info_->setWordWrap(true);
  l_roi->addWidget(lbl_insp_roi_info_);
  auto* btn_roi_focus = new QPushButton("Focus Camera on This ROI", p_roi);
  setHint(btn_roi_focus, "Kamerayı seçili 3B ROI kutusuna yaklaştırır.");
  connect(btn_roi_focus, &QPushButton::clicked, this, [this]() {
    if (auto* r = activeRoiRecord()) viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
  });
  l_roi->addWidget(btn_roi_focus);
  l_roi->addStretch(1);
  stack_inspector_->addWidget(p_roi);

  auto* p_bev = new QWidget();
  auto* l_bev = new QVBoxLayout(p_bev);
  lbl_insp_bev_info_ = new QLabel("", p_bev);
  lbl_insp_bev_info_->setWordWrap(true);
  l_bev->addWidget(lbl_insp_bev_info_);
  auto* btn_open_bev = new QPushButton("Open in 2D Multi-Channel BEV Lab", p_bev);
  btn_open_bev->setProperty("role", "primary");
  setHint(btn_open_bev, "Seçili ortografik BEV yığınını 12 kanallı 2B görüntü işleme penceresinde açar.");
  connect(btn_open_bev, &QPushButton::clicked, this, &MainWindow::onOpenBevLabDialog);
  l_bev->addWidget(btn_open_bev);
  auto* btn_proj_bev = new QPushButton("Project 2D Road Mask -> 3D Scene", p_bev);
  setHint(btn_proj_bev, "Seçili BEV yığınının 2B sürülebilir yol maskesini 3B bulut ve yüzey ağına aktarır.");
  connect(btn_proj_bev, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::BevStack) {
      onProjectBevTo3D(selected_id_, true, true);
    }
  });
  l_bev->addWidget(btn_proj_bev);
  l_bev->addStretch(1);
  stack_inspector_->addWidget(p_bev);

  // Page 7: Run Group batch visibility inspector
  auto* p_run = new QWidget();
  auto* l_run = new QVBoxLayout(p_run);
  lbl_insp_run_info_ = new QLabel("", p_run);
  lbl_insp_run_info_->setWordWrap(true);
  l_run->addWidget(lbl_insp_run_info_);
  auto* r_btn_row = new QHBoxLayout();
  r_btn_row->setSpacing(4);
  auto* btn_rg_show = new QPushButton("Show All", p_run);
  auto* btn_rg_hide = new QPushButton("Hide All", p_run);
  auto* btn_rg_solo = new QPushButton("Solo Run", p_run);
  connect(btn_rg_show, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::RunGroup) setRunGroupVisibility(selected_id_, true, 0);
  });
  connect(btn_rg_hide, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::RunGroup) setRunGroupVisibility(selected_id_, false, 0);
  });
  connect(btn_rg_solo, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::RunGroup) soloRunGroup(selected_id_);
  });
  r_btn_row->addWidget(btn_rg_show);
  r_btn_row->addWidget(btn_rg_hide);
  r_btn_row->addWidget(btn_rg_solo);
  l_run->addLayout(r_btn_row);
  auto* btn_rg_del = new QPushButton("Delete Run & All Its Visuals", p_run);
  btn_rg_del->setProperty("role", "danger");
  connect(btn_rg_del, &QPushButton::clicked, this, [this]() {
    if (selected_kind_ == LayerKind::RunGroup) deleteRunGroupAndVisuals(selected_id_);
  });
  l_run->addWidget(btn_rg_del);
  l_run->addStretch(1);
  stack_inspector_->addWidget(p_run);

  insp_scroll->setWidget(stack_inspector_);
  left_tabs->addTab(insp_scroll, "Layer Inspector");
  left_tabs->setTabToolTip(0, trU8("Sahne ağacında seçili katmanın renk, saydamlık, tel kafes ve aktif kaynak ayarları."));

  auto* disp_scroll = new QScrollArea(left_tabs);
  disp_scroll->setWidgetResizable(true);
  auto* disp_w = new QWidget(disp_scroll);
  auto* disp_lay = new QVBoxLayout(disp_w);

  auto* grp_sh = new QGroupBox("Global Shader & EDL", disp_w);
  auto* form_s = new QFormLayout(grp_sh);

  cmb_color_mode_ = new QComboBox(grp_sh);
  cmb_color_mode_->addItems({
      "True RGB", "Elevation (Terrain)", "Surface Normals",
      "LiDAR Intensity", "Scalar (Slope / ID)", "Class / Segment ID"});
  cmb_color_mode_->setCurrentIndex(1);
  setHint(cmb_color_mode_, "Ana Octree bulutu ve özel kipi olmayan katmanlar için anlık GPU renklendirme kipini seçer.");
  connect(cmb_color_mode_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          viewport_, &PointCloudViewport::setColorMode);
  form_s->addRow("Color Mode:", cmb_color_mode_);

  spn_point_size_ = makeDoubleSpin(1.0, 12.0, 2.5, 0.5, 1);
  setHint(spn_point_size_, "Noktaların piksel cinsinden temel çizim çapı.");
  connect(spn_point_size_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, [this](double v) { viewport_->setPointSize(static_cast<float>(v)); });
  form_s->addRow("Point Size (px):", spn_point_size_);

  chk_round_splats_ = new QCheckBox("Circular Point Splats", grp_sh);
  chk_round_splats_->setChecked(true);
  setHint(chk_round_splats_, "Kare pikseller yerine yuvarlak nokta splatları çizerek yüzey sürekliliğini artırır.");
  connect(chk_round_splats_, &QCheckBox::toggled, viewport_, &PointCloudViewport::setRoundSplats);
  form_s->addRow(chk_round_splats_);

  chk_attenuate_size_ = new QCheckBox("Distance-Scaled Splats", grp_sh);
  chk_attenuate_size_->setChecked(false);
  setHint(chk_attenuate_size_, "Kameraya yakın noktaları daha büyük, uzak noktaları daha küçük ölçeklendirir.");
  connect(chk_attenuate_size_, &QCheckBox::toggled,
          viewport_, &PointCloudViewport::setAttenuatePointSize);
  form_s->addRow(chk_attenuate_size_);

  chk_edl_ = new QCheckBox("Eye-Dome Lighting (EDL)", grp_sh);
  chk_edl_->setChecked(true);
  setHint(chk_edl_, "Ekran uzayı derinlik türeviyle 3B derinlik gölgelendirmesi ekler.");
  connect(chk_edl_, &QCheckBox::toggled, viewport_, &PointCloudViewport::setEdlEnabled);
  form_s->addRow(chk_edl_);

  spn_edl_strength_ = makeDoubleSpin(0.0, 4.0, 1.2, 0.2, 2);
  setHint(spn_edl_strength_, "EDL derinlik gölgelendirme kontrast şiddeti.");
  connect(spn_edl_strength_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, [this](double v) { viewport_->setEdlStrength(static_cast<float>(v)); });
  form_s->addRow("EDL Strength:", spn_edl_strength_);

  spn_edl_radius_ = makeDoubleSpin(0.5, 4.0, 1.5, 0.25, 2);
  setHint(spn_edl_radius_, "EDL komşuluk örnekleme yarıçapı (piksel).");
  connect(spn_edl_radius_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, [this](double v) { viewport_->setEdlRadius(static_cast<float>(v)); });
  form_s->addRow("EDL Radius:", spn_edl_radius_);

  chk_show_grid_ = new QCheckBox("Reference Grid & XYZ Axes", grp_sh);
  chk_show_grid_->setChecked(true);
  setHint(chk_show_grid_, "Zemin referans ızgarasını ve kırmızı/yeşil/mavi XYZ eksenlerini gösterir.");
  connect(chk_show_grid_, &QCheckBox::toggled, viewport_, &PointCloudViewport::setShowGridAxes);
  form_s->addRow(chk_show_grid_);

  cmb_viewport_bg_ = new QComboBox(grp_sh);
  for (const auto& preset : kViewportBgPresets) {
    cmb_viewport_bg_->addItem(makeBgSwatchIcon(preset.rgb), QString::fromUtf8(preset.name));
  }
  setHint(cmb_viewport_bg_, "3B sahne arka plan tonunu değiştirir ve oturum dosyasına kaydederek sonraki açılışta otomatik hatırlar.");
  connect(cmb_viewport_bg_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, [this](int idx) {
            if (idx >= 0 && static_cast<std::size_t>(idx) < kViewportBgPresets.size()) {
              applyViewportBackground(kViewportBgPresets[static_cast<std::size_t>(idx)].rgb, true);
            }
          });
  form_s->addRow("Viewport BG:", cmb_viewport_bg_);
  disp_lay->addWidget(grp_sh);

  auto* grp_gpu = new QGroupBox("Out-of-Core Streaming (Intel iGPU)", disp_w);
  auto* form_g = new QFormLayout(grp_gpu);

  spn_interactive_k_ = new QSpinBox(grp_gpu);
  spn_interactive_k_->setRange(50, 4000);
  spn_interactive_k_->setSingleStep(100);
  spn_interactive_k_->setValue(400);
  spn_interactive_k_->setSuffix(" k pts");
  setHint(spn_interactive_k_, "Kamera hareket hâlindeyken kare başına çizilecek en fazla nokta bütçesi.");

  spn_idle_k_ = new QSpinBox(grp_gpu);
  spn_idle_k_->setRange(100, 12000);
  spn_idle_k_->setSingleStep(250);
  spn_idle_k_->setValue(2000);
  spn_idle_k_->setSuffix(" k pts");
  setHint(spn_idle_k_, "Kamera durduktan 160 ms sonra otomatik rafine edilen nokta bütçesi.");

  auto updateBudgets = [this]() {
    viewport_->setPointBudgets(
        static_cast<std::uint64_t>(spn_interactive_k_->value()) * 1000ull,
        static_cast<std::uint64_t>(spn_idle_k_->value()) * 1000ull);
  };
  connect(spn_interactive_k_, QOverload<int>::of(&QSpinBox::valueChanged), this, updateBudgets);
  connect(spn_idle_k_, QOverload<int>::of(&QSpinBox::valueChanged), this, updateBudgets);

  spn_vram_mb_ = new QSpinBox(grp_gpu);
  spn_vram_mb_->setRange(64, 2048);
  spn_vram_mb_->setSingleStep(64);
  spn_vram_mb_->setValue(256);
  spn_vram_mb_->setSuffix(" MB");
  setHint(spn_vram_mb_, "GPU VBO LRU önbelleğinin üst bellek sınırı.");
  connect(spn_vram_mb_, QOverload<int>::of(&QSpinBox::valueChanged),
          this, [this](int mb) { viewport_->setVramBudgetMb(static_cast<std::size_t>(mb)); });

  form_g->addRow("Orbit Budget:", spn_interactive_k_);
  form_g->addRow("Idle Detail:", spn_idle_k_);
  form_g->addRow("VRAM LRU Cap:", spn_vram_mb_);
  disp_lay->addWidget(grp_gpu);
  disp_lay->addStretch(1);

  disp_scroll->setWidget(disp_w);
  left_tabs->addTab(disp_scroll, "Display / GPU");
  left_tabs->setTabToolTip(1, trU8("Genel GLSL renklendirme, EDL gölgelendirme ve dahili GPU akış/VRAM bütçesi ayarları."));

  splitter->addWidget(tree_box);
  splitter->addWidget(left_tabs);
  splitter->setStretchFactor(0, 5);
  splitter->setStretchFactor(1, 5);

  left_dock_->setWidget(splitter);
  left_dock_->setMinimumWidth(340);
  addDockWidget(Qt::LeftDockWidgetArea, left_dock_);
}

QWidget* MainWindow::makePresetBar(
    QWidget* parent,
    const std::string& op_key,
    std::function<void(const ToolPreset&)> apply_fn,
    std::function<ToolPreset()> capture_fn) {
  auto* row = new QWidget(parent);
  auto* hl = new QHBoxLayout(row);
  hl->setContentsMargins(0, 0, 0, 0);
  hl->setSpacing(4);

  auto* cmb = new QComboBox(row);
  cmb->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
  setHint(cmb, "Hazır parametre setini seçip tek tıkla uygular (aynı öğeyi yeniden seçerek sıfırlayabilirsiniz).");

  auto* btn_menu = new QToolButton(row);
  btn_menu->setText(trU8("⋯"));
  btn_menu->setPopupMode(QToolButton::InstantPopup);
  btn_menu->setFixedWidth(28);
  btn_menu->setCursor(Qt::PointingHandCursor);
  btn_menu->setStyleSheet("QToolButton::menu-indicator { image: none; }");
  setHint(btn_menu, "Preset menüsü: geçerli ayarları mevcut presete kaydet, yeni preset ekle, yeniden adlandır, sil veya varsayılanlara dön.");

  auto populate = [this, cmb, op_key](int select_idx) {
    cmb->blockSignals(true);
    cmb->clear();
    const auto& list = preset_store_.presetsFor(op_key);
    for (const auto& p : list) {
      cmb->addItem(QString::fromStdString(p.name));
    }
    if (!list.empty()) {
      cmb->setCurrentIndex(std::clamp(select_idx, 0, static_cast<int>(list.size()) - 1));
    }
    cmb->blockSignals(false);
  };
  populate(0);

  auto persist = [this]() {
    if (!preset_store_.saveToYaml(preset_file_path_)) {
      appendLog("Warning: Failed to save presets to " + preset_file_path_);
    }
  };

  connect(cmb, QOverload<int>::of(&QComboBox::activated), this,
          [this, op_key, apply_fn](int idx) {
            const auto& list = preset_store_.presetsFor(op_key);
            if (idx < 0 || static_cast<std::size_t>(idx) >= list.size()) return;
            const auto& p = list[static_cast<std::size_t>(idx)];
            apply_fn(p);
            appendLog("Preset applied [" + op_key + "]: " + p.name);
          });

  auto* menu = new QMenu(btn_menu);
  auto* act_save = menu->addAction(trU8("Save Changes to Current"));
  auto* act_save_as = menu->addAction(trU8("Save As New Preset..."));
  auto* act_rename = menu->addAction(trU8("Rename Current Preset..."));
  auto* act_delete = menu->addAction(trU8("Delete Current Preset"));
  menu->addSeparator();
  auto* act_reset = menu->addAction(trU8("Reset to Built-In Defaults"));

  connect(menu, &QMenu::aboutToShow, this,
          [this, cmb, op_key, act_save, act_delete]() {
            const auto& list = preset_store_.presetsFor(op_key);
            const int idx = cmb->currentIndex();
            const bool valid = (idx >= 0 && static_cast<std::size_t>(idx) < list.size());
            act_save->setEnabled(valid);
            if (valid) {
              act_save->setText(QString::fromStdString(
                  "Save Changes to \"" + list[static_cast<std::size_t>(idx)].name + "\""));
            }
            act_delete->setEnabled(valid && list.size() > 1u);
          });

  connect(act_save, &QAction::triggered, this,
          [this, cmb, op_key, capture_fn, persist]() {
            const int idx = cmb->currentIndex();
            const auto& list = preset_store_.presetsFor(op_key);
            if (idx < 0 || static_cast<std::size_t>(idx) >= list.size()) return;
            ToolPreset updated = capture_fn();
            updated.name = list[static_cast<std::size_t>(idx)].name;
            if (preset_store_.updatePreset(op_key, static_cast<std::size_t>(idx), updated)) {
              persist();
              appendLog("Preset updated [" + op_key + "]: " + updated.name);
            }
          });

  connect(act_save_as, &QAction::triggered, this,
          [this, cmb, op_key, capture_fn, populate, persist]() {
            bool ok = false;
            const QString name = QInputDialog::getText(
                this, "Save New Preset", "Preset name:", QLineEdit::Normal,
                cmb->currentText() + " (Custom)", &ok);
            if (!ok) return;
            ToolPreset created = capture_fn();
            created.name = name.trimmed().toStdString();
            if (created.name.empty()) return;
            if (preset_store_.addPreset(op_key, created)) {
              const int new_idx = static_cast<int>(preset_store_.presetsFor(op_key).size()) - 1;
              populate(new_idx);
              persist();
              appendLog("Preset created [" + op_key + "]: " + created.name);
            }
          });

  connect(act_rename, &QAction::triggered, this,
          [this, cmb, op_key, populate, persist]() {
            const int idx = cmb->currentIndex();
            if (idx < 0) return;
            bool ok = false;
            const QString name = QInputDialog::getText(
                this, "Rename Preset", "New preset name:", QLineEdit::Normal,
                cmb->currentText(), &ok);
            if (!ok) return;
            const std::string trimmed = name.trimmed().toStdString();
            if (preset_store_.renamePreset(op_key, static_cast<std::size_t>(idx), trimmed)) {
              populate(idx);
              persist();
              appendLog("Preset renamed [" + op_key + "]: " + trimmed);
            }
          });

  connect(act_delete, &QAction::triggered, this,
          [this, cmb, op_key, apply_fn, populate, persist]() {
            const int idx = cmb->currentIndex();
            const auto& list = preset_store_.presetsFor(op_key);
            if (idx < 0 || static_cast<std::size_t>(idx) >= list.size() || list.size() <= 1u) return;
            const std::string removed_name = list[static_cast<std::size_t>(idx)].name;
            if (preset_store_.deletePreset(op_key, static_cast<std::size_t>(idx))) {
              const int next_idx = std::min(idx, static_cast<int>(preset_store_.presetsFor(op_key).size()) - 1);
              populate(next_idx);
              persist();
              if (next_idx >= 0) {
                apply_fn(preset_store_.presetsFor(op_key)[static_cast<std::size_t>(next_idx)]);
              }
              appendLog("Preset deleted [" + op_key + "]: " + removed_name);
            }
          });

  connect(act_reset, &QAction::triggered, this,
          [this, op_key, apply_fn, populate, persist]() {
            preset_store_.resetOperationToDefaults(op_key);
            populate(0);
            persist();
            const auto& list = preset_store_.presetsFor(op_key);
            if (!list.empty()) apply_fn(list[0]);
            appendLog("Presets reset to built-in defaults [" + op_key + "].");
          });

  btn_menu->setMenu(menu);
  hl->addWidget(cmb, 1);
  hl->addWidget(btn_menu);
  return row;
}

void MainWindow::buildGimpToolboxDock() {
  right_dock_ = new QDockWidget("Toolbox & Tool Options", this);
  right_dock_->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
  installDockTitleBar(right_dock_, "Toolbox & Tool Options", Qt::RightDockWidgetArea);

  auto* container = new QWidget(right_dock_);
  auto* root_lay = new QVBoxLayout(container);
  root_lay->setContentsMargins(6, 6, 6, 6);
  root_lay->setSpacing(6);

  // Active processing input banner + non-destructive toggle
  lbl_active_cloud_banner_ = new QLabel("Active Input: (none — extract a 3D ROI)", container);
  lbl_active_cloud_banner_->setProperty("role", "banner");
  lbl_active_cloud_banner_->setWordWrap(true);
  setHint(lbl_active_cloud_banner_,
          "Seçili aracın girdi olarak kullanacağı aktif nokta bulutu katmanı. Değiştirmek için sol ağaçta bir buluta çift tıklayın.");
  root_lay->addWidget(lbl_active_cloud_banner_);

  chk_keep_previous_ = new QCheckBox("Keep previous layers (create new layer on run)", container);
  chk_keep_previous_->setChecked(true);
  setHint(chk_keep_previous_,
          "İşaretliyken her işlem önceki katmanları koruyarak yeni bir katman üretir; farklı parametre setlerini aynı anda karşılaştırabilirsiniz.");
  root_lay->addWidget(chk_keep_previous_);

  // ===== 1. SIMPLIFIED 2×2 CORE TOOL PALETTE =====
  // Legacy/experimental tool implementations, pages, and slots (CityGen, GroundGrow, OrthoBev,
  // Normals, GroundSeg, Ransac, Clusters, Mesh25D, Poisson3D) are preserved intact in code and
  // remain accessible from Tools -> Legacy / Experimental Tools.
  auto* grp_tools = new QGroupBox("Toolbox (Select Tool)", container);
  auto* grid = new QGridLayout(grp_tools);
  grid->setContentsMargins(6, 8, 6, 6);
  grid->setSpacing(5);

  tool_group_ = new QButtonGroup(this);
  tool_group_->setExclusive(true);

  auto addToolTile = [&](int row, int col, ToolId tid, const char* label, const char* tip) {
    auto* btn = new QToolButton(grp_tools);
    btn->setText(trU8(label));
    btn->setCheckable(true);
    btn->setProperty("role", "tooltile");
    btn->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    btn->setMinimumHeight(34);
    btn->setCursor(Qt::PointingHandCursor);
    setHint(btn, tip);
    tool_group_->addButton(btn, static_cast<int>(tid));
    grid->addWidget(btn, row, col);
    return btn;
  };

  addToolTile(0, 0, ToolId::RoiExtract, "⬚ 3D ROI",
              "3B kırpma kutusu oluşturma ve çekirdek dışı Octree'den çalışma bulutu çıkarma aracı.");
  addToolTile(0, 1, ToolId::Voxel, "▤ Voxel",
              "Uzamsal hash tabanlı 3B voksel seyrekleştirme aracı (Centroid veya Lowest-Z).");
  addToolTile(1, 0, ToolId::RisingPlane, "⌆ Rising Planes",
              "Çakışmalı XY karolarında −z yönünden yükselen çok ölçekli rijit destek düzlemi piramidi, yükseklik bandı filtresi ve No-Go bölge haritası aracı.");
  addToolTile(1, 1, ToolId::TerraKinPlan, "⤞ TerraKin Plan",
              "Canlı B1/B2/TerraKin SE(2) araç yörünge planlayıcısı ve fiziksel denetim karşılaştırma aracı.");

  connect(tool_group_, QOverload<int>::of(&QButtonGroup::idClicked), this, [this](int id) {
    selectTool(static_cast<ToolId>(id));
  });
  root_lay->addWidget(grp_tools);

  // ===== 2. CONTEXT-SENSITIVE TOOL OPTIONS + LOG SPLITTER =====
  auto* vsplit = new QSplitter(Qt::Vertical, container);

  auto* opt_scroll = new QScrollArea(vsplit);
  opt_scroll->setWidgetResizable(true);
  opt_scroll->setFrameShape(QFrame::NoFrame);
  stack_tool_options_ = new QStackedWidget(opt_scroll);

  auto makeToolPage = [&](const char* title, const char* desc, QFormLayout*& out_form,
                          QVBoxLayout*& out_vbox) {
    auto* page = new QFrame();
    page->setProperty("role", "toolcard");
    auto* vb = new QVBoxLayout(page);
    vb->setContentsMargins(10, 10, 10, 10);
    vb->setSpacing(8);

    auto* lbl_t = new QLabel(trU8(title), page);
    lbl_t->setProperty("role", "toolheader");
    vb->addWidget(lbl_t);

    auto* lbl_d = new QLabel(trU8(desc), page);
    lbl_d->setProperty("role", "toolhint");
    lbl_d->setWordWrap(true);
    vb->addWidget(lbl_d);

    auto* form = new QFormLayout();
    form->setSpacing(6);
    vb->addLayout(form);
    out_form = form;
    out_vbox = vb;
    return page;
  };

  QFormLayout* form = nullptr;
  QVBoxLayout* vb = nullptr;

  // --- Page 0: 3D ROI Extraction ---
  {
    auto* page = makeToolPage(
        "Tool Options — 3D ROI Extraction",
        "Diskteki büyük .tkoc haritasından ilgilendiğiniz 3B kutuyu çıkarıp yeni bir bulut katmanı oluşturur.",
        form, vb);

    spn_roi_min_x_ = makeDoubleSpin(-10000.0, 10000.0, 0.0, 5.0, 1);
    spn_roi_max_x_ = makeDoubleSpin(-10000.0, 10000.0, 80.0, 5.0, 1);
    spn_roi_min_y_ = makeDoubleSpin(-10000.0, 10000.0, 0.0, 5.0, 1);
    spn_roi_max_y_ = makeDoubleSpin(-10000.0, 10000.0, 80.0, 5.0, 1);
    spn_roi_min_z_ = makeDoubleSpin(-1000.0, 5000.0, -2.0, 1.0, 1);
    spn_roi_max_z_ = makeDoubleSpin(-1000.0, 5000.0, 40.0, 1.0, 1);
    for (auto* s : {spn_roi_min_x_, spn_roi_max_x_, spn_roi_min_y_,
                    spn_roi_max_y_, spn_roi_min_z_, spn_roi_max_z_}) {
      setHint(s, "Aktif 3B ROI kutusunun yerel metre cinsinden sınır koordinatı.");
      connect(s, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
              this, &MainWindow::onRoiSpinChanged);
    }

    spn_roi_max_pts_ = new QSpinBox(page);
    spn_roi_max_pts_->setRange(10000, 10000000);
    spn_roi_max_pts_->setSingleStep(100000);
    spn_roi_max_pts_->setValue(1200000);
    setHint(spn_roi_max_pts_, "ROI çıkarımında alınacak üst nokta sınırı (Octree BFS ile homojen kapsama korunur).");

    auto* roi_preset = makePresetBar(
        page, "roi",
        [this](const ToolPreset& p) {
          spn_roi_max_pts_->setValue(p.getInt("max_pts", 1200000));
          const std::string mode = p.getString("mode", "exact");
          if (mode == "fit_all") {
            onFitRoiToCloud();
          } else if (mode == "center") {
            centerRoiBox(p.getNumber("span_xy", 80.0));
          } else if (auto* r = activeRoiRecord()) {
            r->visual.bmin = Eigen::Vector3f(
                static_cast<float>(p.getNumber("min_x", spn_roi_min_x_->value())),
                static_cast<float>(p.getNumber("min_y", spn_roi_min_y_->value())),
                static_cast<float>(p.getNumber("min_z", spn_roi_min_z_->value())));
            r->visual.bmax = Eigen::Vector3f(
                static_cast<float>(p.getNumber("max_x", spn_roi_max_x_->value())),
                static_cast<float>(p.getNumber("max_y", spn_roi_max_y_->value())),
                static_cast<float>(p.getNumber("max_z", spn_roi_max_z_->value())));
            syncRoiSpinboxesFromActiveRoi();
            syncAllRoiBoxesToViewport();
            viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
            rebuildSceneTree();
          }
        },
        [this]() {
          ToolPreset p;
          p.strings["mode"] = "exact";
          p.numbers["min_x"] = spn_roi_min_x_->value();
          p.numbers["max_x"] = spn_roi_max_x_->value();
          p.numbers["min_y"] = spn_roi_min_y_->value();
          p.numbers["max_y"] = spn_roi_max_y_->value();
          p.numbers["min_z"] = spn_roi_min_z_->value();
          p.numbers["max_z"] = spn_roi_max_z_->value();
          p.ints["max_pts"] = spn_roi_max_pts_->value();
          return p;
        });

    form->addRow("Preset:", roi_preset);
    form->addRow("X [min, max]:", makePairRow(spn_roi_min_x_, spn_roi_max_x_));
    form->addRow("Y [min, max]:", makePairRow(spn_roi_min_y_, spn_roi_max_y_));
    form->addRow("Z [min, max]:", makePairRow(spn_roi_min_z_, spn_roi_max_z_));
    form->addRow("Max Points:", spn_roi_max_pts_);

    auto* b_new = new QPushButton("+ New ROI Box", page);
    setHint(b_new, "Çoklu çalışma bölgesi için yeni bir 3B ROI kutusu ekler.");
    connect(b_new, &QPushButton::clicked, this, &MainWindow::onAddRoiBox);
    vb->addWidget(b_new);

    auto* btn_run = new QPushButton("Extract Active ROI -> New Cloud Layer", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Seçili 3B ROI içindeki noktaları diskteki .tkoc dosyasından çekip yeni bir bulut katmanı oluşturur.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onExtractRoi);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 1: Procedural 3D Synthetic City & LiDAR Generator ---
  {
    auto* page = makeToolPage(
        "Tool Options — Synthetic 3D City & LiDAR Generator",
        "Engebeli 3B arazi, bulvar/sokak/dar geçit, dönel kavşak, kaldırım, kasis, bina, ağaç, yaya köprüsü ve park etmiş araçlardan gerçekçi gürültülü LiDAR nokta bulutu üretir.",
        form, vb);

    spn_city_seed_ = new QSpinBox(page);
    spn_city_seed_->setRange(1, 999999);
    spn_city_seed_->setValue(42);
    setHint(spn_city_seed_, "Rastgele şehir geometrisini belirleyen deterministik tohum sayısı.");
    auto* btn_rand_seed = new QPushButton("Random", page);
    btn_rand_seed->setProperty("role", "mini");
    setHint(btn_rand_seed, "Yeni bir rastgele şehir tohumu seçer.");
    connect(btn_rand_seed, &QPushButton::clicked, this, [this]() {
      const std::uint32_t next =
          static_cast<std::uint32_t>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFF);
      spn_city_seed_->setValue(static_cast<int>((next % 999998u) + 1u));
    });
    form->addRow("Random Seed:", makePairRow(spn_city_seed_, btn_rand_seed));

    spn_city_size_ = makeDoubleSpin(80.0, 320.0, 160.0, 20.0, 0);
    setHint(spn_city_size_, "Sentetik şehrin X ve Y kenar uzunluğu (metre).");
    spn_city_blocks_ = new QSpinBox(page);
    spn_city_blocks_->setRange(2, 6);
    spn_city_blocks_->setValue(3);
    setHint(spn_city_blocks_, "Her eksendeki yapı adası sayısı (ör. 3 = 3×3 ada, 4×4 cadde/sokak).");
    spn_city_slope_ = makeDoubleSpin(0.0, 18.0, 10.0, 2.0, 1);
    setHint(spn_city_slope_, "Sürekli 3B engebeli arazinin tepe eğimi (derece; 0° = düz şehir).");
    spn_city_alley_ = makeDoubleSpin(2.0, 5.5, 2.8, 0.2, 1);
    setHint(spn_city_alley_, "Dar ara sokak genişliği (metre); küçük/büyük araç koridor ayrışmasını sınar.");
    spn_city_curb_ = makeDoubleSpin(0.05, 0.35, 0.16, 0.02, 2);
    setHint(spn_city_curb_, "Yol ile kaldırım arasındaki dikey basamak yüksekliği (metre).");
    spn_city_bump_ = makeDoubleSpin(0.0, 0.30, 0.16, 0.02, 2);
    setHint(spn_city_bump_, "Seçili sokaklardaki kasis/tümsek yüksekliği (metre; şasi altı yüksekliği sınar).");
    spn_city_bridge_ = makeDoubleSpin(1.6, 4.5, 2.4, 0.2, 2);
    setHint(spn_city_bridge_, "Yaya üst geçidi tavan açıklığı (metre; araç yüksekliği sınar).");
    spn_city_bldg_dens_ = makeDoubleSpin(0.0, 1.0, 0.78, 0.1, 2);
    setHint(spn_city_bldg_dens_, "Yapı adalarındaki bina doluluk oranı (0.0 – 1.0).");
    spn_city_trees_ = new QSpinBox(page);
    spn_city_trees_->setRange(0, 150);
    spn_city_trees_->setValue(45);
    setHint(spn_city_trees_, "Kaldırım kenarına yerleştirilecek ağaç sayısı (yaprak taçları yola sarkar).");
    spn_city_cars_ = new QSpinBox(page);
    spn_city_cars_->setRange(0, 80);
    spn_city_cars_->setValue(24);
    setHint(spn_city_cars_, "Yol kenarına park edilecek araç sayısı.");
    spn_city_pts_m2_ = makeDoubleSpin(10.0, 140.0, 45.0, 10.0, 0);
    setHint(spn_city_pts_m2_, "Yüzey LiDAR örnekleme yoğunluğu (nokta/m²).");
    spn_city_noise_cm_ = makeDoubleSpin(0.0, 5.0, 1.5, 0.5, 1);
    setHint(spn_city_noise_cm_, "Sanal LiDAR Gauss yükseklik gürültüsü standart sapması (cm).");

    form->addRow("City Size (m):", spn_city_size_);
    form->addRow("Blocks (N×N):", spn_city_blocks_);
    form->addRow("Max Hill Slope (°):", spn_city_slope_);
    form->addRow("Narrow Alley (m):", spn_city_alley_);
    form->addRow("Curb Height (m):", spn_city_curb_);
    form->addRow("Speed Bump (m):", spn_city_bump_);
    form->addRow("Bridge Clear (m):", spn_city_bridge_);
    form->addRow("Building Density:", spn_city_bldg_dens_);
    form->addRow("Street Trees:", spn_city_trees_);
    form->addRow("Parked Cars:", spn_city_cars_);
    form->addRow("LiDAR pts/m²:", spn_city_pts_m2_);
    form->addRow("Noise σ (cm):", spn_city_noise_cm_);

    chk_city_roundabout_ = new QCheckBox("Include Central Roundabout Plaza", page);
    chk_city_roundabout_->setChecked(true);
    setHint(chk_city_roundabout_, "Merkez kavşağa ortası adalı dairesel dönel kavşak ekler.");
    form->addRow(chk_city_roundabout_);

    chk_city_auto_cones_ = new QCheckBox("Auto-place Start & Goal Cones on Boulevards", page);
    chk_city_auto_cones_->setChecked(true);
    setHint(chk_city_auto_cones_, "Şehir üretilince Başlangıç ve Hedef konilerini ana bulvarın karşıt uçlarına otomatik yerleştirir.");
    form->addRow(chk_city_auto_cones_);

    auto* btn_run = new QPushButton("Generate Synthetic City -> New Cloud Layer", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Yeni bir 3B sentetik şehir nokta bulutu üretir, aktif girdi yapar ve kamerayı şehre odaklar.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunSyntheticCityGen);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 2: Construction Cone Drop & Seeded Surfel Ground Grow ---
  {
    auto* page = makeToolPage(
        "Tool Options — Cone Drop & Seeded Ground Grow",
        "Haritaya sanal trafik konisi bırakarak (GPU derinlik + dikey sütun düzlem oturması) Başlangıç/Hedef seçin ve yalnızca ulaşılabilir sürülebilir zemini büyütün.",
        form, vb);

    btn_grow_drop_start_ = new QPushButton("Drop Start Cone (Click)", page);
    btn_grow_drop_start_->setCheckable(true);
    setHint(btn_grow_drop_start_, "Tıklayıp sahnede başlangıç yoluna sol tıklayın (veya her zaman Shift+Sol Tık).");
    connect(btn_grow_drop_start_, &QPushButton::clicked, this, &MainWindow::onStartPickStartCone);

    btn_grow_drop_goal_ = new QPushButton("Drop Goal Cone (Click)", page);
    btn_grow_drop_goal_->setCheckable(true);
    setHint(btn_grow_drop_goal_, "Tıklayıp sahnede hedef yoluna sol tıklayın (veya her zaman Ctrl+Sol Tık).");
    connect(btn_grow_drop_goal_, &QPushButton::clicked, this, &MainWindow::onStartPickGoalCone);
    vb->addWidget(makePairRow(btn_grow_drop_start_, btn_grow_drop_goal_));

    lbl_start_cone_info_ = new QLabel("Start Cone: not placed (Shift+Click or Drop button)", page);
    lbl_start_cone_info_->setWordWrap(true);
    lbl_goal_cone_info_ = new QLabel("Goal Cone: not placed (Ctrl+Click or Drop button)", page);
    lbl_goal_cone_info_->setWordWrap(true);
    vb->addWidget(lbl_start_cone_info_);
    vb->addWidget(lbl_goal_cone_info_);

    chk_cone_drop_lowest_ = new QCheckBox("Drop through tree canopy to lowest ground", page);
    chk_cone_drop_lowest_->setChecked(true);
    setHint(chk_cone_drop_lowest_,
            "İşaretliyken ağaç tacı üzerine tıklasanız bile koni yerçekimiyle alttaki yol zeminine iner; köprü/üst geçit seçmek için işareti kaldırabilirsiniz.");
    form->addRow(chk_cone_drop_lowest_);

    spn_cone_radius_ = makeDoubleSpin(0.25, 2.0, 0.65, 0.10, 2);
    setHint(spn_cone_radius_, "Sanal trafik konisinin yerel destek düzlemi kestirim yarıçapı (metre).");
    form->addRow("Cone Radius (m):", spn_cone_radius_);

    spn_grow_cell_ = makeDoubleSpin(0.25, 1.5, 0.50, 0.05, 2);
    setHint(spn_grow_cell_, "Çok katmanlı 3B sörfel hücre boyutu (metre). Küçük hücre kaldırımları keskin yakalar, büyük hücre gürültüye dayanıklıdır.");
    spn_grow_step_ = makeDoubleSpin(0.04, 0.60, 0.15, 0.02, 2);
    setHint(spn_grow_step_, "Teğet düzlem sapma sınırı Δh_max (|n_p·(c_q−c_p)|). Pürüzsüz yokuşlarda 0'a yakın kalır; kaldırım ve duvarlarda dalgayı durdurur.");
    spn_grow_angle_ = makeDoubleSpin(5.0, 45.0, 18.0, 2.0, 1);
    setHint(spn_grow_angle_, "Komşu iki sörfel normali arasındaki en büyük açı farkı (derece).");
    spn_grow_slope_ = makeDoubleSpin(5.0, 50.0, 25.0, 2.0, 1);
    setHint(spn_grow_slope_, "Kabul edilecek en yüksek mutlak yüzey eğimi (derece).");
    spn_grow_rough_ = makeDoubleSpin(0.02, 0.25, 0.08, 0.01, 2);
    setHint(spn_grow_rough_, "En yüksek yerel düzlem RMS pürüzlülüğü (çalı ve gür bitki örtüsünü eler).");
    spn_grow_bridge_ = new QSpinBox(page);
    spn_grow_bridge_->setRange(1, 2);
    spn_grow_bridge_->setValue(2);
    setHint(spn_grow_bridge_, "1 = sıkı 8 komşu; 2 = tek hücrelik LiDAR gölge/boşluklarını düzlem uyumuyla köprüler.");
    spn_grow_margin_ = makeDoubleSpin(15.0, 150.0, 40.0, 5.0, 0);
    setHint(spn_grow_margin_, "Aktif bulut yoksa .tkoc dosyasından Başlangıç–Hedef etrafında otomatik çekilecek koridor kenar payı (metre).");

    form->addRow("Surfel Cell (m):", spn_grow_cell_);
    form->addRow("Max Step Δh (m):", spn_grow_step_);
    form->addRow("Max Normal Diff (°):", spn_grow_angle_);
    form->addRow("Max Slope (°):", spn_grow_slope_);
    form->addRow("Max Roughness (m):", spn_grow_rough_);
    form->addRow("Gap Bridge Ring:", spn_grow_bridge_);
    form->addRow("Auto ROI Margin (m):", spn_grow_margin_);

    chk_grow_mesh_ = new QCheckBox("Also add 3D Drivable Manifold Mesh layer", page);
    chk_grow_mesh_->setChecked(true);
    setHint(chk_grow_mesh_, "Büyütülen ulaşılabilir zemin sörfellerinden doğrudan 3B üçgen yüzey ağı katmanı oluşturur.");
    form->addRow(chk_grow_mesh_);

    chk_grow_wave_color_ = new QCheckBox("Color by Geodesic Wave Distance (vs Class)", page);
    chk_grow_wave_color_->setChecked(false);
    setHint(chk_grow_wave_color_, "İşaretliyken başlangıç konisinden jeodezik yayılım mesafesini (Turbo), kapalıyken zemin/kanopi/engel sınıf renklerini gösterir.");
    form->addRow(chk_grow_wave_color_);

    auto* btn_run = new QPushButton("Grow Drivable Ground from Start Cone", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Başlangıç konisi tohumundan çok katmanlı sörfel bölge büyütmeyi çalıştırır, hedef erişilebilirliğini denetler ve yeni bulut/mesh katmanı ekler.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunSeededGroundGrow);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 2: Orthographic BEV Multi-Channel Image Lab (Option B) ---
  {
    auto* page = makeToolPage(
        "Tool Options — Orthographic BEV Image Lab (float32)",
        "3B bulutu 12 kanallı kayan noktalı (Z_ground, Z_top, H_clear, Normal, Derinlik/Normal Kenarı, EDT, Flood-Fill) ortografik görüntüye çevirip 2B işler ve 3B sahneye geri yansıtır.",
        form, vb);

    spn_bev_gsd_ = makeDoubleSpin(0.10, 1.0, 0.25, 0.05, 2);
    setHint(spn_bev_gsd_, "Piksel başına metrik yer çözünürlüğü (GSD, m/px). 0.20–0.25 m kaldırım ve ağaç altı yollar için idealdir.");
    spn_bev_hole_iters_ = new QSpinBox(page);
    spn_bev_hole_iters_->setRange(0, 5);
    spn_bev_hole_iters_->setValue(2);
    setHint(spn_bev_hole_iters_, "Yalnızca geçersiz boş tarama deliklerinde çalışan maskeli 3×3 boşluk doldurma yineleme sayısı (duvarları yola taşırmaz).");
    chk_bev_bilateral_ = new QCheckBox("Edge-Preserving Bilateral Smoothing", page);
    chk_bev_bilateral_->setChecked(true);
    setHint(chk_bev_bilateral_, "Z_ground üzerindeki 1–2 cm LiDAR gürültüsünü temizlerken ≥ 10 cm kaldırım ve duvar kenarlarını keskin korur.");
    spn_bev_depth_edge_ = makeDoubleSpin(0.04, 0.50, 0.12, 0.02, 2);
    setHint(spn_bev_depth_edge_, "Teğet düzlem sapma kenar eşiği (metre). Pürüzsüz yokuşlarda sıfıra yakın kalır; dik kaldırım ve duvarları kenar olarak yakalar.");
    spn_bev_norm_edge_ = makeDoubleSpin(5.0, 45.0, 18.0, 2.0, 1);
    setHint(spn_bev_norm_edge_, "Komşu yüzey normalleri arasındaki açısal kırılma kenarı eşiği (derece); rampa girişleri ve hendek kıvrımlarını yakalar.");
    spn_bev_max_slope_ = makeDoubleSpin(5.0, 50.0, 25.0, 2.0, 1);
    setHint(spn_bev_max_slope_, "Engel maskesine dâhil edilecek mutlak eğim sınırı (derece).");
    spn_bev_max_rough_ = makeDoubleSpin(0.02, 0.25, 0.08, 0.01, 2);
    setHint(spn_bev_max_rough_, "Engel sayılacak en büyük yerel pürüzlülük (metre).");
    spn_bev_morph_close_ = new QSpinBox(page);
    spn_bev_morph_close_->setRange(0, 3);
    spn_bev_morph_close_->setValue(1);
    setHint(spn_bev_morph_close_, "Engel maskesinde (flood-fill öncesi) morfolojik kapatma yarıçapı (piksel); duvar/bordür üzerindeki 1 piksellik iğne deliklerini mühürler.");
    spn_bev_morph_open_ = new QSpinBox(page);
    spn_bev_morph_open_->setRange(0, 2);
    spn_bev_morph_open_->setValue(0);
    setHint(spn_bev_morph_open_, "Engel maskesinde morfolojik açma yarıçapı (piksel); yol ortasındaki tekil engel gürültü piksellerini temizler.");
    spn_bev_road_close_ = new QSpinBox(page);
    spn_bev_road_close_->setRange(0, 5);
    spn_bev_road_close_->setValue(2);
    setHint(spn_bev_road_close_, "Ulaşılabilir yol maskesinde (flood-fill sonrası) geometri korumalı morfolojik kapatma yarıçapı (piksel). Yol içi delikleri kapatırken katı dikey engelleri (direk/gövde/araç) ve yüksek kaldırım/refüj adalarını korur.");
    spn_bev_max_hole_area_ = makeDoubleSpin(0.0, 25.0, 4.0, 0.5, 1);
    setHint(spn_bev_max_hole_area_, "Etrafı tamamen yol ile çevrili en büyük iç boşluk doldurma alanı (m², 0 = kapalı). Yalnızca dikey engel içermeyen ve çevre yol düzlemiyle yükseklik uyumlu gölge/gürültü deliklerini kapatır.");

    form->addRow("Pixel GSD (m/px):", spn_bev_gsd_);
    form->addRow("Masked Hole Fill:", spn_bev_hole_iters_);
    form->addRow(chk_bev_bilateral_);
    form->addRow("Depth Edge Δh (m):", spn_bev_depth_edge_);
    form->addRow("Normal Edge (°):", spn_bev_norm_edge_);
    form->addRow("Max Slope (°):", spn_bev_max_slope_);
    form->addRow("Max Roughness (m):", spn_bev_max_rough_);
    form->addRow("Barrier Close (px):", spn_bev_morph_close_);
    form->addRow("Barrier Open (px):", spn_bev_morph_open_);
    form->addRow("Road Close (px):", spn_bev_road_close_);
    form->addRow("Fill Holes ≤ (m²):", spn_bev_max_hole_area_);

    chk_bev_auto_project_ = new QCheckBox("Auto-project 2D Road Mask to 3D Cloud", page);
    chk_bev_auto_project_->setChecked(true);
    setHint(chk_bev_auto_project_, "BEV üretildiğinde 2B sürülebilir yol maskesini ve EDT koridor açıklığını otomatik olarak yeni bir 3B bulut katmanına yansıtır.");
    form->addRow(chk_bev_auto_project_);

    chk_bev_auto_mesh_ = new QCheckBox("Auto-add 3D Drivable Road Mesh", page);
    chk_bev_auto_mesh_->setChecked(false);
    setHint(chk_bev_auto_mesh_, "2B ulaşılabilir yol maskesinden otomatik olarak 3B üçgen yüzey ağı katmanı da üretir.");
    form->addRow(chk_bev_auto_mesh_);

    auto* btn_run = new QPushButton("Build Multi-Channel BEV & Open 2D Lab", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "12 kanallı float32 ortografik BEV yığınını üretir, yeni bir BEV katmanı ekler ve etkileşimli 2B Görüntü Laboratuvarını açar.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunOrthoBev);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);

    auto* btn_open_lab = new QPushButton("Open / Focus 2D BEV Lab Window", page);
    setHint(btn_open_lab, "Mevcut seçili BEV yığını için 2B çok kanallı görüntü inceleme penceresini öne getirir.");
    connect(btn_open_lab, &QPushButton::clicked, this, &MainWindow::onOpenBevLabDialog);
    vb->addWidget(btn_open_lab);

    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 3: Voxel Downsampling ---
  {
    auto* page = makeToolPage(
        "Tool Options — Voxel Downsampling",
        "Aktif nokta bulutunu 3B uzamsal hash vokselleriyle seyrekleştirir. Farklı voksel boyutlarıyla çoklu katman üretebilirsiniz.",
        form, vb);

    spn_voxel_size_ = makeDoubleSpin(0.02, 5.0, 0.20, 0.05, 2);
    setHint(spn_voxel_size_, "3B voksel kenar uzunluğu (metre).");
    cmb_voxel_mode_ = new QComboBox(page);
    cmb_voxel_mode_->addItems({"Centroid (Mean)", "Lowest Z (Ground Preserving)"});
    setHint(cmb_voxel_mode_, "Centroid ortalamayı alır; Lowest Z en alçak noktayı koruyarak bitki örtüsü altındaki zemini öne çıkarır.");

    auto* voxel_preset = makePresetBar(
        page, "voxel",
        [this](const ToolPreset& p) {
          spn_voxel_size_->setValue(p.getNumber("voxel_size", 0.20));
          cmb_voxel_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 0), 0, 1));
        },
        [this]() {
          ToolPreset p;
          p.numbers["voxel_size"] = spn_voxel_size_->value();
          p.ints["mode"] = cmb_voxel_mode_->currentIndex();
          return p;
        });

    form->addRow("Preset:", voxel_preset);
    form->addRow("Voxel Size (m):", spn_voxel_size_);
    form->addRow("Aggregation:", cmb_voxel_mode_);

    auto* btn_run = new QPushButton("Run Voxel Downsampling", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Aktif buluta voksel seyrekleştirme uygular.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunVoxelization);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 2: 3D Surface Normals ---
  {
    auto* page = makeToolPage(
        "Tool Options — 3D Surface Normals",
        "OpenMP paralel PCA veya gürbüz LMedS ile 3B yüzey normallerini ve yerel eğimi hesaplar.",
        form, vb);

    spn_normal_radius_ = makeDoubleSpin(0.10, 5.0, 0.65, 0.10, 2);
    setHint(spn_normal_radius_, "Komşuluk arama yarıçapı (metre); küçük yarıçap keskin detay, büyük yarıçap pürüzsüz eğim verir.");
    chk_normal_lmeds_ = new QCheckBox("Robust LMedS Outlier Rejection", page);
    chk_normal_lmeds_->setChecked(true);
    setHint(chk_normal_lmeds_, "En Küçük Medyan Kareler (LMedS) ile aykırı noktaları eleyerek kenar ve gürültü dayanımını artırır.");
    form->addRow("Search Radius (m):", spn_normal_radius_);
    form->addRow(chk_normal_lmeds_);

    auto* btn_run = new QPushButton("Estimate 3D Normals", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Aktif bulutun 3B normallerini hesaplar ve Normal görünümünde yeni katman oluşturur.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunNormalEstimation);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 3: Ground / Canopy / Obstacle Segmentation ---
  {
    auto* page = makeToolPage(
        "Tool Options — Ground / Canopy / Obstacles",
        "TerrainMap geometri motoruyla zemin (yeşil), ağaç tacı (camgöbeği) ve dikey engel/çatıları (kırmızı) ayırır.",
        form, vb);

    spn_ground_res_ = makeDoubleSpin(0.15, 2.0, 0.50, 0.10, 2);
    setHint(spn_ground_res_, "TerrainMap zemin hücresi çözünürlüğü (metre).");
    chk_ground_roofs_ = new QCheckBox("Filter Disconnected Roofs (BFS)", page);
    chk_ground_roofs_->setChecked(true);
    setHint(chk_ground_roofs_, "Basamak sürekliliği BFS ile yerden kopuk yüksek bina çatılarını otomatik engel sınıfına alır.");
    form->addRow("Grid Resolution (m):", spn_ground_res_);
    form->addRow(chk_ground_roofs_);

    auto* btn_run = new QPushButton("Run Ground / Canopy Segmentation", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Zemin, ağaç tacı ve dikey engelleri sınıflandırarak yeni katman oluşturur.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunGroundSegmentation);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 4: RANSAC Multi-Plane ---
  {
    auto* page = makeToolPage(
        "Tool Options — RANSAC Multi-Plane",
        "Yinelemeli RANSAC ile buluttaki baskın düzlemleri (yol, yamaç, duvar, çatı) bağımsız sınıf kimlikleriyle çıkarır.",
        form, vb);

    spn_ransac_dist_ = makeDoubleSpin(0.02, 1.0, 0.12, 0.02, 2);
    setHint(spn_ransac_dist_, "Bir noktanın düzleme ait sayılması için en büyük dik mesafe eşiği (metre).");
    spn_ransac_planes_ = new QSpinBox(page);
    spn_ransac_planes_->setRange(1, 20);
    spn_ransac_planes_->setValue(6);
    setHint(spn_ransac_planes_, "Ardışık olarak aranacak en fazla düzlem sayısı.");
    form->addRow("Inlier Distance (m):", spn_ransac_dist_);
    form->addRow("Max Planes:", spn_ransac_planes_);

    auto* btn_run = new QPushButton("Run RANSAC Plane Segmentation", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Çoklu düzlem RANSAC algoritmasını çalıştırır.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunRansacPlanes);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 5: Euclidean Clustering ---
  {
    auto* page = makeToolPage(
        "Tool Options — Euclidean Clustering",
        "Uzamsal hash BFS ile birbirinden ayrık engelleri ve nesneleri bağımsız kümelere ayırır.",
        form, vb);

    spn_cluster_tol_ = makeDoubleSpin(0.10, 5.0, 0.60, 0.10, 2);
    setHint(spn_cluster_tol_, "Aynı kümeye bağlanacak iki nokta arasındaki en büyük Öklid mesafesi (metre).");
    spn_cluster_min_ = new QSpinBox(page);
    spn_cluster_min_->setRange(5, 5000);
    spn_cluster_min_->setValue(60);
    setHint(spn_cluster_min_, "Geçerli bir küme sayılmak için gereken en az nokta sayısı.");
    chk_cluster_obs_only_ = new QCheckBox("Obstacles Only (Keep Ground)", page);
    chk_cluster_obs_only_->setChecked(true);
    setHint(chk_cluster_obs_only_, "Zemin noktalarına dokunmadan yalnızca zemin üstü engelleri kümeler.");
    form->addRow("Tolerance (m):", spn_cluster_tol_);
    form->addRow("Min Cluster Pts:", spn_cluster_min_);
    form->addRow(chk_cluster_obs_only_);

    auto* btn_run = new QPushButton("Run Euclidean Clustering", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Öklid kümeleme algoritmasını çalıştırır.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunEuclideanClustering);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 6: 2.5D Terrain Mesh ---
  {
    auto* page = makeToolPage(
        "Tool Options — 2.5D Terrain Mesh (Multi-Mesh)",
        "Zemin yüzeyinden üçgen ağ üretir. Farklı çözünürlüklerle art arda çalıştırarak birden fazla ağı üst üste kıyaslayabilirsiniz.",
        form, vb);

    spn_mesh25d_res_ = makeDoubleSpin(0.20, 2.5, 0.50, 0.10, 2);
    setHint(spn_mesh25d_res_, "2.5B zemin ızgara çözünürlüğü (metre).");
    spn_mesh25d_jump_ = makeDoubleSpin(0.10, 5.0, 0.80, 0.10, 2);
    setHint(spn_mesh25d_jump_, "Komşu hücreler arası bu değerden büyük yükseklik sıçramalarında üçgen bağlantısı kesilir.");
    form->addRow("Grid Resolution (m):", spn_mesh25d_res_);
    form->addRow("Max Edge Jump (m):", spn_mesh25d_jump_);

    auto* btn_run = new QPushButton("Build 2.5D Mesh -> New Mesh Layer", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Yeni renkli bir 2.5B arazi ağı katmanı üretir (önceki ağlar korunur).");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunTerrainMesh25D);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 7: 3D Screened Poisson Mesh ---
  {
    auto* page = makeToolPage(
        "Tool Options — 3D Screened Poisson (Multi-Mesh)",
        "Eigen Sparse CG çözücüsüyle 3B Screened Poisson yüzeyi üretir. Farklı Grid ve α setleriyle çoklu ağ oluşturup Layer Inspector'dan karşılaştırın.",
        form, vb);

    spn_poisson_dim_ = new QSpinBox(page);
    spn_poisson_dim_->setRange(16, 112);
    spn_poisson_dim_->setSingleStep(8);
    spn_poisson_dim_->setValue(48);
    setHint(spn_poisson_dim_, "3B çözücü ızgara çözünürlüğü (32 hızlı/kaba, 64 yüksek detay).");

    spn_poisson_alpha_ = makeDoubleSpin(0.0, 20.0, 2.0, 0.5, 1);
    setHint(spn_poisson_alpha_, "Kazhdan & Hoppe tarama (screening) ağırlığı α; büyük değer noktalara daha sıkı yapışır.");

    spn_poisson_band_ = new QSpinBox(page);
    spn_poisson_band_->setRange(2, 8);
    spn_poisson_band_->setSingleStep(1);
    spn_poisson_band_->setValue(4);
    setHint(spn_poisson_band_, "Çözücü aktif dar bant kalınlığı (voksel).");

    form->addRow("Poisson Grid Dim:", spn_poisson_dim_);
    form->addRow("Screening α:", spn_poisson_alpha_);
    form->addRow("Narrow Band (vox):", spn_poisson_band_);

    auto* btn_run = new QPushButton("Build 3D Poisson Mesh -> New Mesh Layer", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "3B Screened Poisson ağı üretir ve önceki ağları koruyarak yeni bir Mesh katmanı olarak ekler.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunPoissonMesh3D);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);
    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 8: TerraKin Live SE(2) Planning ---
  {
    auto* page = makeToolPage(
        "Tool Options — TerraKin SE(2) Planning (Multi-Run)",
        "Shift+Tık ile Başlangıç, Ctrl+Tık ile Hedef seçin. Her araç çalıştırması ayrı bir Plan katmanı olarak sahneye eklenir.",
        form, vb);

    auto* veh_row = new QWidget(page);
    auto* vhl = new QHBoxLayout(veh_row);
    vhl->setContentsMargins(0, 0, 0, 0);
    vhl->setSpacing(4);
    cmb_vehicle_ = new QComboBox(veh_row);
    cmb_vehicle_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    setHint(cmb_vehicle_, "Kemik araç tiplerinden veya özel varyasyonlardan rota planlamada kullanılacak aracı seçer.");
    auto* btn_edit_veh = new QToolButton(veh_row);
    btn_edit_veh->setText(trU8("⚙"));
    btn_edit_veh->setFixedWidth(28);
    btn_edit_veh->setCursor(Qt::PointingHandCursor);
    setHint(btn_edit_veh, "Araç Tipleri ve Geometri Stüdyosunu açar (ebat, boylamasına/yanlamasına eğim, dönüş açısı, yeni varyasyon).");
    connect(btn_edit_veh, &QToolButton::clicked, this, &MainWindow::onOpenVehicleStudio);
    vhl->addWidget(cmb_vehicle_, 1);
    vhl->addWidget(btn_edit_veh);
    form->addRow("Vehicle:", veh_row);

    btn_plan_drop_start_ = new QPushButton("Drop Start Cone", page);
    btn_plan_drop_start_->setCheckable(true);
    setHint(btn_plan_drop_start_, "Tıklayıp sahnede Başlangıç konisini yerel zemine bırakır (veya Shift+Sol Tık).");
    connect(btn_plan_drop_start_, &QPushButton::clicked, this, &MainWindow::onStartPickStartCone);

    btn_plan_drop_goal_ = new QPushButton("Drop Goal Cone", page);
    btn_plan_drop_goal_->setCheckable(true);
    setHint(btn_plan_drop_goal_, "Tıklayıp sahnede Hedef konisini yerel zemine bırakır (veya Ctrl+Sol Tık).");
    connect(btn_plan_drop_goal_, &QPushButton::clicked, this, &MainWindow::onStartPickGoalCone);
    vb->addWidget(makePairRow(btn_plan_drop_start_, btn_plan_drop_goal_));

    spn_start_x_ = makeDoubleSpin(-10000.0, 10000.0, 15.0, 1.0, 2);
    spn_start_y_ = makeDoubleSpin(-10000.0, 10000.0, 15.0, 1.0, 2);
    spn_start_yaw_ = makeDoubleSpin(-180.0, 180.0, 0.0, 15.0, 1);
    spn_goal_x_ = makeDoubleSpin(-10000.0, 10000.0, 60.0, 1.0, 2);
    spn_goal_y_ = makeDoubleSpin(-10000.0, 10000.0, 60.0, 1.0, 2);
    spn_goal_yaw_ = makeDoubleSpin(-180.0, 180.0, 0.0, 15.0, 1);
    for (auto* s : {spn_start_x_, spn_start_y_, spn_start_yaw_,
                    spn_goal_x_, spn_goal_y_, spn_goal_yaw_}) {
      setHint(s, "Başlangıç veya hedef SE(2) pozu.");
      connect(s, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
              this, &MainWindow::updateStartGoalPreview);
    }
    form->addRow("Start (X, Y):", makePairRow(spn_start_x_, spn_start_y_));
    form->addRow("Start Yaw (°):", spn_start_yaw_);
    form->addRow("Goal (X, Y):", makePairRow(spn_goal_x_, spn_goal_y_));
    form->addRow("Goal Yaw (°):", spn_goal_yaw_);

    spn_plan_res_ = makeDoubleSpin(0.25, 1.5, 0.50, 0.10, 2);
    setHint(spn_plan_res_, "Planlama için TerrainMap ızgara çözünürlüğü (metre).");
    chk_plan_canopy_ = new QCheckBox("Separate Canopy & Vertical Obstacles", page);
    chk_plan_canopy_->setChecked(true);
    setHint(chk_plan_canopy_, "Ağaç tacı altı geçiş yüksekliği ve dikey engelleri ayırır.");
    chk_plan_roofs_ = new QCheckBox("Filter Disconnected Roofs", page);
    chk_plan_roofs_->setChecked(true);
    setHint(chk_plan_roofs_, "Yerden kopuk yüksek çatı adalarını engel olarak işaretler.");

    cmb_plan_mode_ = new QComboBox(page);
    cmb_plan_mode_->addItem("Selected Vehicle (B1 + B2 + TerraKin)");
    cmb_plan_mode_->addItem("Compare All 5 Core Vehicles (TerraKin SE2)");
    setHint(cmb_plan_mode_, "Tek araç için B1/B2/TerraKin kıyaslaması veya 5 kemik araç (Motorcycle, AGV, Passenger Car, Jeep, Truck) eşzamanlı rota karşılaştırması seçer.");

    cmb_path_style_ = new QComboBox(page);
    cmb_path_style_->addItem("Tesla Ribbon + Chevrons (>)");
    cmb_path_style_->addItem("Wheel Tracks + Arrows");
    cmb_path_style_->addItem("Luminous Neon Core");
    cmb_path_style_->addItem("Dashed Line + Footprint");
    setHint(cmb_path_style_, "Zemine yapışık 3B rota görselleştirme stilini anlık olarak değiştirir (yeniden planlama gerekmez).");
    connect(cmb_path_style_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int idx) {
              if (viewport_) {
                viewport_->setPathRenderStyle(static_cast<PathRenderStyle>(std::clamp(idx, 0, 3)));
              }
              if (session_loaded_) {
                saveSessionState();
              }
            });

    auto* plan_preset = makePresetBar(
        page, "planning",
        [this](const ToolPreset& p) {
          const std::string vname = p.getString("vehicle", "");
          if (!vname.empty() && cmb_vehicle_) {
            for (std::size_t i = 0; i < vehicles_.size(); ++i) {
              if (vehicles_[i].name == vname) {
                cmb_vehicle_->setCurrentIndex(static_cast<int>(i));
                break;
              }
            }
          }
          if (cmb_plan_mode_) {
            cmb_plan_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 0), 0, 1));
          }
          if (cmb_path_style_) {
            cmb_path_style_->setCurrentIndex(std::clamp(p.getInt("path_style", 0), 0, 3));
          }
          spn_plan_res_->setValue(p.getNumber("res_m", 0.50));
          chk_plan_canopy_->setChecked(p.getFlag("canopy", true));
          chk_plan_roofs_->setChecked(p.getFlag("roofs", true));
        },
        [this]() {
          ToolPreset p;
          if (cmb_vehicle_) {
            const int vi = cmb_vehicle_->currentIndex();
            if (vi >= 0 && static_cast<std::size_t>(vi) < vehicles_.size()) {
              p.strings["vehicle"] = vehicles_[static_cast<std::size_t>(vi)].name;
            }
          }
          if (cmb_plan_mode_) {
            p.ints["mode"] = cmb_plan_mode_->currentIndex();
          }
          if (cmb_path_style_) {
            p.ints["path_style"] = cmb_path_style_->currentIndex();
          }
          p.numbers["res_m"] = spn_plan_res_->value();
          p.flags["canopy"] = chk_plan_canopy_->isChecked();
          p.flags["roofs"] = chk_plan_roofs_->isChecked();
          return p;
        });

    form->addRow("Preset:", plan_preset);
    form->addRow("Plan Mode:", cmb_plan_mode_);
    form->addRow("Path Style:", cmb_path_style_);
    form->addRow("Terrain Res (m):", spn_plan_res_);
    form->addRow(chk_plan_canopy_);
    form->addRow(chk_plan_roofs_);

    auto* btn_plan = new QPushButton("Run TerraKin Route Planning -> New Layer", page);
    btn_plan->setProperty("role", "primary");
    setHint(btn_plan, "Rising Planes yüzeyi + NoGo haritası üzerinden seçili modda kinodinamik rota planlar.");
    connect(btn_plan, &QPushButton::clicked, this, &MainWindow::onRunTerraKinPlanning);
    action_buttons_.push_back(btn_plan);
    vb->addWidget(btn_plan);

    tbl_plan_results_ = new QTableWidget(3, 10, page);
    tbl_plan_results_->setHorizontalHeaderLabels(
        {"Method / Vehicle", "Status", "Len", "Feas%", "Roll°", "Belly", "Vol(m³)", "HitPts", "HitVol", "ms"});
    tbl_plan_results_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    tbl_plan_results_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    tbl_plan_results_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_plan_results_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_plan_results_->setSelectionMode(QAbstractItemView::SingleSelection);
    tbl_plan_results_->setAlternatingRowColors(true);
    tbl_plan_results_->setMinimumHeight(130);
    tbl_plan_results_->setMaximumHeight(190);
    setHint(tbl_plan_results_, "Plan katmanının fiziksel ve 3B kaplanan hacim (Vol, HitPts, HitVol) denetim tablosu. Bir satıra tıklayarak o aracın 3B yörünge önizlemesini seçebilirsiniz.");
    connect(tbl_plan_results_, &QTableWidget::cellClicked, this, [this](int row, int) {
      if (!tbl_plan_results_ || !cmb_replay_traj_) return;
      auto* item = tbl_plan_results_->item(row, 0);
      if (!item) return;
      const int idx = cmb_replay_traj_->findText(item->text());
      if (idx >= 0) {
        cmb_replay_traj_->setCurrentIndex(idx);
      }
    });
    vb->addWidget(tbl_plan_results_);

    // Compact 3D Vehicle Pose Preview & Route Scrubber
    auto* replay_row = new QWidget(page);
    auto* rhl = new QHBoxLayout(replay_row);
    rhl->setContentsMargins(0, 2, 0, 0);
    rhl->setSpacing(4);
    cmb_replay_traj_ = new QComboBox(replay_row);
    setHint(cmb_replay_traj_, "3B sahnede gerçek ölçekli şasi kafesiyle oynatılacak yörüngeyi seçer.");
    connect(cmb_replay_traj_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { updateReplayVehicleVisual(); });
    btn_replay_play_ = new QPushButton(trU8("▶"), replay_row);
    btn_replay_play_->setCheckable(true);
    btn_replay_play_->setFixedWidth(34);
    btn_replay_play_->setEnabled(false);
    setHint(btn_replay_play_, "Seçili aracın 3B rota boyunca hareketini oynatır / duraklatır.");
    rhl->addWidget(cmb_replay_traj_, 1);
    rhl->addWidget(btn_replay_play_);
    vb->addWidget(replay_row);

    sld_replay_ = new QSlider(Qt::Horizontal, page);
    sld_replay_->setRange(0, 1000);
    sld_replay_->setValue(0);
    sld_replay_->setEnabled(false);
    setHint(sld_replay_, "Araç şasisini yörünge boyunca (%0–%100) gezdirerek yerel eğim, karın ve üst açıklığı inceleyin.");
    connect(sld_replay_, &QSlider::valueChanged, this, [this](int) {
      updateReplayVehicleVisual();
    });
    vb->addWidget(sld_replay_);

    lbl_replay_telemetry_ = new QLabel(
        trU8("Run planning to preview real-scale 3D tilted vehicle pose along the route."), page);
    lbl_replay_telemetry_->setProperty("role", "toolhint");
    lbl_replay_telemetry_->setWordWrap(true);
    vb->addWidget(lbl_replay_telemetry_);

    replay_timer_ = new QTimer(this);
    replay_timer_->setInterval(33);
    connect(btn_replay_play_, &QPushButton::toggled, this, [this](bool playing) {
      if (!btn_replay_play_ || !sld_replay_ || !replay_timer_) return;
      if (playing) {
        if (sld_replay_->value() >= sld_replay_->maximum()) {
          sld_replay_->setValue(0);
        }
        btn_replay_play_->setText(trU8("❚❚"));
        replay_timer_->start();
      } else {
        btn_replay_play_->setText(trU8("▶"));
        replay_timer_->stop();
      }
    });
    connect(replay_timer_, &QTimer::timeout, this, [this]() {
      if (!sld_replay_ || !btn_replay_play_) return;
      const int next = sld_replay_->value() + 6;
      if (next >= sld_replay_->maximum()) {
        sld_replay_->setValue(sld_replay_->maximum());
        btn_replay_play_->setChecked(false);
      } else {
        sld_replay_->setValue(next);
      }
    });

    // --- 3D Swept Occupied Volume & Point-Cloud Intrusion Analysis ---
    auto* sep_sw = new QFrame(page);
    sep_sw->setFrameShape(QFrame::HLine);
    sep_sw->setFrameShadow(QFrame::Sunken);
    vb->addWidget(sep_sw);

    auto* lbl_sw_hdr = new QLabel(trU8("Swept 3D Volume & Point-Cloud Intrusion"), page);
    lbl_sw_hdr->setProperty("role", "toolheader");
    vb->addWidget(lbl_sw_hdr);

    auto* sw_form = new QFormLayout();
    sw_form->setSpacing(5);

    cmb_swept_scope_ = new QComboBox(page);
    cmb_swept_scope_->addItem("Accepted Routes (OK)");
    cmb_swept_scope_->addItem("Selected Replay Route");
    cmb_swept_scope_->addItem("All Planned Routes (OK + WARN)");
    setHint(cmb_swept_scope_, "Hangi rotaların araç gövdesi boyunca 3B işgal hacminin hesaplanacağını ve nokta bulutu kesişimine tabi tutulacağını seçer.");

    spn_swept_voxel_ = makeDoubleSpin(0.05, 0.50, 0.15, 0.05, 2);
    spn_swept_voxel_->setSuffix(" m");
    setHint(spn_swept_voxel_, "3B işgal vokseli kenar uzunluğu (m). Küçük değer daha hassas hacim (m³) ve kesişim hacmi ölçer.");

    chk_swept_clearance_ = new QCheckBox("Chassis Above Ground Clearance (z ≥ gc)", page);
    chk_swept_clearance_->setChecked(true);
    setHint(chk_swept_clearance_, "İşaretliyken araç gövdesi yerden yükseklik (ground_clearance) ile tavan (height) arasında incelenir; kapatıldığında tekerlek-zemin teması dâhil [0, height] zarfı taranır.");

    chk_swept_auto_ = new QCheckBox("Auto-Audit Swept Volume after Planning", page);
    chk_swept_auto_->setChecked(true);
    setHint(chk_swept_auto_, "Rota planlama tamamlandığında kabul edilmiş rotaların 3B işgal hacmini ve nokta bulutu kesişimini otomatik hesaplayıp 3B sahnede çizer.");

    sw_form->addRow("Audit Scope:", cmb_swept_scope_);
    sw_form->addRow("Voxel Size:", spn_swept_voxel_);
    sw_form->addRow(chk_swept_clearance_);
    sw_form->addRow(chk_swept_auto_);
    vb->addLayout(sw_form);

    btn_swept_audit_ = new QPushButton("Analyze Swept Volumes & Plot Intrusion -> 3D", page);
    btn_swept_audit_->setProperty("role", "primary");
    setHint(btn_swept_audit_, "Seçili Plan katmanındaki araçları yörünge boyunca 3B yerleştirip işgal hacmini (m³), kesişen hacmi (m³) ve hacim içinde kalan noktaları belirgin katmanlar halinde sahneye çizer.");
    connect(btn_swept_audit_, &QPushButton::clicked, this, &MainWindow::onRunSweptVolumeAudit);
    action_buttons_.push_back(btn_swept_audit_);
    vb->addWidget(btn_swept_audit_);

    lbl_swept_summary_ = new QLabel(
        trU8("Plan a route or select a Plan layer to measure occupied 3D volume (m³) and highlight intruding cloud points."),
        page);
    lbl_swept_summary_->setProperty("role", "toolhint");
    lbl_swept_summary_->setWordWrap(true);
    vb->addWidget(lbl_swept_summary_);

    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  // --- Page 12: Scale-Space Rising Rigid Support Planes ---
  {
    auto* page = makeToolPage(
        "Tool Options — Rising Rigid Support Planes",
        "Çakışmalı XY karolarında −z yönünden yukarı çıkan rijit düzlemleri kaba-ince ölçek uzayı piramidi (2^s) ve alan-dengeli ham nokta parlatması ile çözer.",
        form, vb);

    spn_rp_scales_ = new QSpinBox(page);
    spn_rp_scales_->setRange(1, 4);
    spn_rp_scales_->setValue(3);
    setHint(spn_rp_scales_, "Ölçek uzayı piramidi seviye sayısı (1 = tek ölçek, 3 = 2.0m/16m → 1.0m/8m → 0.5m/4m).");

    spn_rp_tile_ = makeDoubleSpin(2.0, 25.0, 4.0, 1.0, 1);
    setHint(spn_rp_tile_, "En ince seviyedeki rijit karo kenar uzunluğu L₀ (metre). Kaba seviyeler 2^s kat büyür.");

    spn_rp_overlap_ = new QSpinBox(page);
    spn_rp_overlap_->setRange(0, 75);
    spn_rp_overlap_->setSingleStep(10);
    spn_rp_overlap_->setValue(50);
    spn_rp_overlap_->setSuffix(" %");
    setHint(spn_rp_overlap_, "Komşu XY karoları arasındaki örtüşme yüzdesi (%50 = her nokta 4 karo tarafından yumuşak harmanlanır).");

    spn_rp_subcell_ = makeDoubleSpin(0.15, 2.0, 0.50, 0.05, 2);
    setHint(spn_rp_subcell_, "En ince seviyedeki katmanlı destek vokseli kenar uzunluğu h₀ (metre).");

    spn_rp_lift_ = makeDoubleSpin(0.05, 0.45, 0.25, 0.02, 2);
    setHint(spn_rp_lift_, "Yukarı itme basınç oranı p_up. Düşük değer çalılara tırmanmayı engeller; yer altı tekil aykırı noktalarını delip geçer.");

    spn_rp_max_slope_ = makeDoubleSpin(5.0, 55.0, 30.0, 2.0, 1);
    setHint(spn_rp_max_slope_, "Rijit düzlemin izin verilen en büyük devrilme/eğim açısı (derece).");

    spn_rp_gband_ = makeDoubleSpin(0.04, 0.80, 0.22, 0.02, 2);
    setHint(spn_rp_gband_, "Zemin düzlemi üzerinde zemin (cls=1) kabul edilecek en büyük yükseklik kalınlığı (metre).");

    spn_rp_canopy_ = makeDoubleSpin(0.80, 6.0, 2.00, 0.20, 2);
    setHint(spn_rp_canopy_, "Düşük engel/gövde (kırmızı) ile baş üstü ağaç tacı/kanopi (camgöbeği) arasındaki yükseklik sınırı (metre).");

    auto* rp_preset = makePresetBar(
        page, "rising_planes",
        [this](const ToolPreset& p) {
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
        },
        [this]() {
          ToolPreset p;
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
          return p;
        });

    form->addRow("Preset:", rp_preset);
    form->addRow("Pyramid Scales:", spn_rp_scales_);
    form->addRow("Finest Tile L₀ (m):", spn_rp_tile_);
    form->addRow("Tile Overlap:", spn_rp_overlap_);
    form->addRow("Finest Voxel h₀ (m):", spn_rp_subcell_);
    form->addRow("Upward Lift p_up:", spn_rp_lift_);
    form->addRow("Max Tilt (°):", spn_rp_max_slope_);
    form->addRow("Ground Band (m):", spn_rp_gband_);
    form->addRow("Canopy Split (m):", spn_rp_canopy_);

    chk_rp_raw_polish_ = new QCheckBox("Final Area-Balanced Raw-Point Polish", page);
    chk_rp_raw_polish_->setChecked(true);
    setHint(chk_rp_raw_polish_, "En ince ölçekten sonra voksel kuantalama hatasını sıfırlamak için tüm ham iç noktalarla alan-dengeli son düzlem parlatması yapar.");
    form->addRow(chk_rp_raw_polish_);

    chk_rp_recenter_ = new QCheckBox("Recenter Ground Mode / Mean (+ Estimate σ_z)", page);
    chk_rp_recenter_->setChecked(true);
    setHint(chk_rp_recenter_, "Gürültülü veya kalın yol tabakalarında min-z alt kaymasını gidermek için vadi-korumalı mod/Huber merkezleme yapar ve her karoda yerel gürültü kalınlığını σ_z ölçer.");
    form->addRow(chk_rp_recenter_);

    chk_rp_bridge_ = new QCheckBox("Bridge Elevated Canopy / Roof Tiles", page);
    chk_rp_bridge_->setChecked(true);
    setHint(chk_rp_bridge_, "Eğimden bağımsız komşu tutarlılığıyla tamamen yoğun çalı/çatı üzerinde kalan karoları alttaki komşularla köprüler.");
    form->addRow(chk_rp_bridge_);

    chk_rp_tile_mesh_ = new QCheckBox("Add 3D Tilted Rigid Planes Mesh", page);
    chk_rp_tile_mesh_->setChecked(true);
    setHint(chk_rp_tile_mesh_, "Her karonun oturduğu eğimli sanal rijit düzlemi yerel eğim rengiyle 3B ağ katmanı olarak ekler.");
    form->addRow(chk_rp_tile_mesh_);

    chk_rp_ground_mesh_ = new QCheckBox("Add Continuous Blended Ground Mesh", page);
    chk_rp_ground_mesh_->setChecked(false);
    setHint(chk_rp_ground_mesh_, "Örtüşen karoların C¹ harmanlanmasıyla oluşan sürekli zemin yüzeyini 3B üçgen ağı olarak ekler.");
    form->addRow(chk_rp_ground_mesh_);

    chk_rp_height_color_ = new QCheckBox("Color Cloud by Height Above Ground", page);
    chk_rp_height_color_->setChecked(false);
    setHint(chk_rp_height_color_, "İşaretliyken bulutu zeminden yüksekliğe göre (Turbo), kapalıyken zemin/engel/kanopi sınıf renkleriyle boyar.");
    form->addRow(chk_rp_height_color_);

    auto* btn_run = new QPushButton("Run Rising Rigid Support Planes", page);
    btn_run->setProperty("role", "primary");
    setHint(btn_run, "Aktif bulutta (yoksa açık .tkoc haritasının aktif ROI bölgesinde) çok ölçekli Yükselen Rijit Destek Düzlemi zemin ayrımını çalıştırır.");
    connect(btn_run, &QPushButton::clicked, this, &MainWindow::onRunRisingRigidPlanes);
    action_buttons_.push_back(btn_run);
    vb->addWidget(btn_run);

    // --- Integrated Surface Height-Band Point Filter (cm above ground surface) ---
    auto* sep_filt = new QFrame(page);
    sep_filt->setFrameShape(QFrame::HLine);
    sep_filt->setFrameShadow(QFrame::Sunken);
    vb->addWidget(sep_filt);

    auto* lbl_fhdr = new QLabel(trU8("Surface Height-Band Point Filter (cm)"), page);
    lbl_fhdr->setProperty("role", "toolheader");
    vb->addWidget(lbl_fhdr);

    lbl_rp_surface_status_ = new QLabel(
        trU8("No surface fitted yet — run Rising Rigid Planes above first."), page);
    lbl_rp_surface_status_->setProperty("role", "toolhint");
    lbl_rp_surface_status_->setWordWrap(true);
    vb->addWidget(lbl_rp_surface_status_);

    auto* fform = new QFormLayout();
    fform->setSpacing(6);
    spn_rp_filt_min_cm_ = makeDoubleSpin(-500.0, 5000.0, 30.0, 5.0, 1);
    spn_rp_filt_min_cm_->setSuffix(" cm");
    setHint(spn_rp_filt_min_cm_, "Zemin yüzeyine göre alt yükseklik sınırı (santimetre; negatif değerler yer altını kapsar).");
    spn_rp_filt_max_cm_ = makeDoubleSpin(-500.0, 5000.0, 230.0, 5.0, 1);
    spn_rp_filt_max_cm_->setSuffix(" cm");
    setHint(spn_rp_filt_max_cm_, "Zemin yüzeyine göre üst yükseklik sınırı (santimetre).");
    connect(spn_rp_filt_min_cm_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, &MainWindow::onRisingHeightFilterPreviewChanged);
    connect(spn_rp_filt_max_cm_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, &MainWindow::onRisingHeightFilterPreviewChanged);

    chk_rp_filt_live_ = new QCheckBox("Live 60 FPS GPU Preview (on Surface Cloud)", page);
    chk_rp_filt_live_->setChecked(false);
    setHint(chk_rp_filt_live_, "İşaretliyken [min, max] cm aralığını GPU gölgelendiricisiyle anında 60 FPS önizler; kaldırınca tüm noktalar geri gelir.");
    connect(chk_rp_filt_live_, &QCheckBox::toggled,
            this, &MainWindow::onRisingHeightFilterPreviewChanged);

    chk_rp_filt_invert_ = new QCheckBox("Invert Band (Remove [min, max], Keep Outside)", page);
    chk_rp_filt_invert_->setChecked(false);
    setHint(chk_rp_filt_invert_, "İşaretliyken belirtilen yükseklik aralığındaki noktaları çıkarır, dışındakileri korur.");
    connect(chk_rp_filt_invert_, &QCheckBox::toggled,
            this, &MainWindow::onRisingHeightFilterPreviewChanged);

    chk_rp_filt_normal_ = new QCheckBox("Normal Clearance h⊥ (vs Vertical Δz)", page);
    chk_rp_filt_normal_->setChecked(false);
    setHint(chk_rp_filt_normal_, "İşaretliyken katman çıkarımında dikey Δz yerine yerel yüzey normaline dik mesafe h⊥ = Δz·n_z kullanılır (dik rampalarda araç tavan açıklığı için).");

    auto* band_preset = makePresetBar(
        page, "height_band",
        [this](const ToolPreset& p) {
          spn_rp_filt_min_cm_->blockSignals(true);
          spn_rp_filt_max_cm_->blockSignals(true);
          chk_rp_filt_invert_->blockSignals(true);
          spn_rp_filt_min_cm_->setValue(p.getNumber("min_cm", 30.0));
          spn_rp_filt_max_cm_->setValue(p.getNumber("max_cm", 230.0));
          chk_rp_filt_invert_->setChecked(p.getFlag("invert", false));
          chk_rp_filt_normal_->setChecked(p.getFlag("normal", false));
          spn_rp_filt_min_cm_->blockSignals(false);
          spn_rp_filt_max_cm_->blockSignals(false);
          chk_rp_filt_invert_->blockSignals(false);
          if (last_rising_cloud_id_ != 0u && cloud_layers_.count(last_rising_cloud_id_)) {
            chk_rp_filt_live_->blockSignals(true);
            chk_rp_filt_live_->setChecked(true);
            chk_rp_filt_live_->blockSignals(false);
          }
          onRisingHeightFilterPreviewChanged();
        },
        [this]() {
          ToolPreset p;
          p.numbers["min_cm"] = spn_rp_filt_min_cm_->value();
          p.numbers["max_cm"] = spn_rp_filt_max_cm_->value();
          p.flags["invert"] = chk_rp_filt_invert_->isChecked();
          p.flags["normal"] = chk_rp_filt_normal_->isChecked();
          return p;
        });

    fform->addRow("Preset:", band_preset);
    fform->addRow("Height [min, max]:", makePairRow(spn_rp_filt_min_cm_, spn_rp_filt_max_cm_));
    fform->addRow(chk_rp_filt_live_);
    fform->addRow(chk_rp_filt_invert_);
    fform->addRow(chk_rp_filt_normal_);
    vb->addLayout(fform);

    btn_rp_filt_extract_ = new QPushButton("Extract Height Band -> New Cloud Layer", page);
    btn_rp_filt_extract_->setProperty("role", "primary");
    setHint(btn_rp_filt_extract_, "Seçili [min, max] cm bandındaki noktaları OpenMP ile süzüp bağımsız yeni bir bulut katmanı oluşturur (kümeleme, voksel veya .tkoc kaydı için doğrudan kullanılabilir).");
    connect(btn_rp_filt_extract_, &QPushButton::clicked,
            this, &MainWindow::onExtractRisingHeightBand);
    action_buttons_.push_back(btn_rp_filt_extract_);
    vb->addWidget(btn_rp_filt_extract_);

    // --- Adaptive Thickness-Aware No-Go Zone & Obstacle Generator ---
    auto* sep_nogo = new QFrame(page);
    sep_nogo->setFrameShape(QFrame::HLine);
    sep_nogo->setFrameShadow(QFrame::Sunken);
    vb->addWidget(sep_nogo);

    auto* lbl_nghdr = new QLabel(trU8("No-Go Zones & Verified Obstacles"), page);
    lbl_nghdr->setProperty("role", "toolheader");
    vb->addWidget(lbl_nghdr);

    auto* ngform = new QFormLayout();
    ngform->setSpacing(6);

    spn_nogo_cell_ = makeDoubleSpin(0.10, 1.50, 0.25, 0.05, 2);
    spn_nogo_cell_->setSuffix(" m");
    setHint(spn_nogo_cell_, "2B No-Go / Engel haritası hücre boyutu (metre).");

    spn_nogo_vspan_cm_ = makeDoubleSpin(0.0, 150.0, 20.0, 5.0, 0);
    spn_nogo_vspan_cm_->setSuffix(" cm");
    setHint(spn_nogo_vspan_cm_, "Bir hücrenin gerçek engel sayılması için gereken en küçük dikey yayılım / yükselme (cm). Yoldaki düz gürültü kuyruklarını eler.");

    spn_nogo_min_pts_ = new QSpinBox(page);
    spn_nogo_min_pts_->setRange(1, 50);
    spn_nogo_min_pts_->setValue(3);
    setHint(spn_nogo_min_pts_, "Hücre başına en az koridor noktası sayısı.");

    spn_nogo_min_cluster_ = new QSpinBox(page);
    spn_nogo_min_cluster_->setRange(1, 100);
    spn_nogo_min_cluster_->setValue(3);
    setHint(spn_nogo_min_cluster_, "Bu hücre sayısından küçük izole tekil gürültü beneklerini budar.");

    spn_nogo_max_slope_ = makeDoubleSpin(5.0, 55.0, 24.0, 2.0, 1);
    spn_nogo_max_slope_->setSuffix(" °");
    setHint(spn_nogo_max_slope_, "Bu açıyı aşan eğimli yüzeyleri turuncu Steep-Slope No-Go olarak işaretler.");

    spn_nogo_inflate_ = makeDoubleSpin(0.0, 3.0, 0.60, 0.10, 2);
    spn_nogo_inflate_->setSuffix(" m");
    setHint(spn_nogo_inflate_, "Engellerin çevresinde araç yarıçapı güvenlik tamponu (EDT şişirme mesafesi, 0 = kapalı).");

    ngform->addRow("Grid Cell:", spn_nogo_cell_);
    ngform->addRow("Min Vertical Span:", spn_nogo_vspan_cm_);
    ngform->addRow("Min Pts | Cluster:", makePairRow(spn_nogo_min_pts_, spn_nogo_min_cluster_));
    ngform->addRow("Max Slope | Inflate:", makePairRow(spn_nogo_max_slope_, spn_nogo_inflate_));

    chk_nogo_adaptive_ = new QCheckBox("Adaptive Ground-Noise Floor (uses local σ_z)", page);
    chk_nogo_adaptive_->setChecked(true);
    setHint(chk_nogo_adaptive_, "Gürültülü veya kalın yollarda engel alt eşiğini yerel zemin p90 kalınlığının üzerine çıkararak boş yolda sahte engel oluşmasını engeller.");
    ngform->addRow(chk_nogo_adaptive_);

    chk_nogo_occluded_ = new QCheckBox("Mark Unobserved Bridged Interiors as No-Go", page);
    chk_nogo_occluded_->setChecked(false);
    setHint(chk_nogo_occluded_, "Altından zemin ölçümü alınamamış köprülenmiş bina/çalı içlerini mor Occluded No-Go olarak işaretler.");
    ngform->addRow(chk_nogo_occluded_);

    chk_nogo_show_trav_ = new QCheckBox("Show Green Traversable Cells on No-Go Mesh", page);
    chk_nogo_show_trav_->setChecked(false);
    setHint(chk_nogo_show_trav_, "İşaretliyken geçilebilir yol hücrelerini de yeşil olarak 3B No-Go ağına ekler; kapalıyken yalnız kırmızı/turuncu/sarı No-Go bölgeleri zemin üstünde görünür.");
    ngform->addRow(chk_nogo_show_trav_);

    chk_nogo_add_cloud_ = new QCheckBox("Also Add Verified Obstacle Point Cloud", page);
    chk_nogo_add_cloud_->setChecked(true);
    setHint(chk_nogo_add_cloud_, "Yalnızca doğrulanmış No-Go engel hücrelerindeki noktaları bağımsız yeni bir bulut katmanı olarak ekler.");

    auto* nogo_preset = makePresetBar(
        page, "nogo",
        [this](const ToolPreset& p) {
          spn_nogo_cell_->setValue(p.getNumber("cell_m", 0.25));
          spn_nogo_vspan_cm_->setValue(p.getNumber("vspan_cm", 20.0));
          spn_nogo_min_pts_->setValue(p.getInt("min_pts", 3));
          spn_nogo_min_cluster_->setValue(p.getInt("min_cluster", 3));
          spn_nogo_max_slope_->setValue(p.getNumber("max_slope", 24.0));
          spn_nogo_inflate_->setValue(p.getNumber("inflate_m", 0.60));
          chk_nogo_adaptive_->setChecked(p.getFlag("adaptive", true));
          chk_nogo_occluded_->setChecked(p.getFlag("occluded", false));
          chk_nogo_show_trav_->setChecked(p.getFlag("show_trav", false));
          chk_nogo_add_cloud_->setChecked(p.getFlag("add_cloud", true));
        },
        [this]() {
          ToolPreset p;
          p.numbers["cell_m"] = spn_nogo_cell_->value();
          p.numbers["vspan_cm"] = spn_nogo_vspan_cm_->value();
          p.ints["min_pts"] = spn_nogo_min_pts_->value();
          p.ints["min_cluster"] = spn_nogo_min_cluster_->value();
          p.numbers["max_slope"] = spn_nogo_max_slope_->value();
          p.numbers["inflate_m"] = spn_nogo_inflate_->value();
          p.flags["adaptive"] = chk_nogo_adaptive_->isChecked();
          p.flags["occluded"] = chk_nogo_occluded_->isChecked();
          p.flags["show_trav"] = chk_nogo_show_trav_->isChecked();
          p.flags["add_cloud"] = chk_nogo_add_cloud_->isChecked();
          return p;
        });

    ngform->insertRow(0, "Preset:", nogo_preset);
    ngform->addRow(chk_nogo_add_cloud_);
    vb->addLayout(ngform);

    btn_nogo_build_ = new QPushButton("Generate No-Go Zones & Obstacles", page);
    btn_nogo_build_->setProperty("role", "primary");
    setHint(btn_nogo_build_, "Yukarıdaki [min, max] cm bandını, yerel zemin kalınlığını σ_z, dikey kolon sürekliliğini ve EDT güvenlik şişirmesini kullanarak 3B No-Go ağı + temiz engel bulutu üretir.");
    connect(btn_nogo_build_, &QPushButton::clicked, this, &MainWindow::onBuildNoGoZones);
    action_buttons_.push_back(btn_nogo_build_);
    vb->addWidget(btn_nogo_build_);

    vb->addStretch(1);
    stack_tool_options_->addWidget(page);
  }

  opt_scroll->setWidget(stack_tool_options_);
  vsplit->addWidget(opt_scroll);

  // Compact resizable Activity Log at bottom
  txt_log_ = new QPlainTextEdit(vsplit);
  txt_log_->setReadOnly(true);
  txt_log_->setMaximumBlockCount(400);
  txt_log_->setMinimumHeight(75);
  setHint(txt_log_, "İşlem süreleri, nokta/üçgen sayıları ve sistem günlükleri.");
  vsplit->addWidget(txt_log_);
  vsplit->setStretchFactor(0, 4);
  vsplit->setStretchFactor(1, 1);

  root_lay->addWidget(vsplit, 1);

  right_dock_->setWidget(container);
  right_dock_->setMinimumWidth(365);
  addDockWidget(Qt::RightDockWidgetArea, right_dock_);
}

void MainWindow::selectTool(ToolId tool) {
  active_tool_ = tool;
  const int idx = static_cast<int>(tool);
  if (tool_group_) {
    if (auto* btn = tool_group_->button(idx)) {
      btn->setChecked(true);
    } else if (auto* cur = tool_group_->checkedButton()) {
      tool_group_->setExclusive(false);
      cur->setChecked(false);
      tool_group_->setExclusive(true);
    }
  }
  if (stack_tool_options_ && idx >= 0 && idx < stack_tool_options_->count()) {
    stack_tool_options_->setCurrentIndex(idx);
  }
  if (right_dock_ && !right_dock_->isVisible()) {
    right_dock_->show();
  }
  if (session_loaded_) {
    saveSessionState();
  }
}

void MainWindow::onRunActiveTool() {
  switch (active_tool_) {
    case ToolId::RoiExtract: onExtractRoi(); break;
    case ToolId::CityGen: onRunSyntheticCityGen(); break;
    case ToolId::GroundGrow: onRunSeededGroundGrow(); break;
    case ToolId::OrthoBev: onRunOrthoBev(); break;
    case ToolId::Voxel: onRunVoxelization(); break;
    case ToolId::Normals: onRunNormalEstimation(); break;
    case ToolId::GroundSeg: onRunGroundSegmentation(); break;
    case ToolId::Ransac: onRunRansacPlanes(); break;
    case ToolId::Clusters: onRunEuclideanClustering(); break;
    case ToolId::Mesh25D: onRunTerrainMesh25D(); break;
    case ToolId::Poisson3D: onRunPoissonMesh3D(); break;
    case ToolId::TerraKinPlan: onRunTerraKinPlanning(); break;
    case ToolId::RisingPlane: onRunRisingRigidPlanes(); break;
  }
}

void MainWindow::setPickButtonsChecked(ViewportPickMode mode) {
  const bool st = (mode == ViewportPickMode::PickStartCone);
  const bool gl = (mode == ViewportPickMode::PickGoalCone);
  if (act_drop_start_) act_drop_start_->setChecked(st);
  if (act_drop_goal_) act_drop_goal_->setChecked(gl);
  if (btn_grow_drop_start_) btn_grow_drop_start_->setChecked(st);
  if (btn_grow_drop_goal_) btn_grow_drop_goal_->setChecked(gl);
  if (btn_plan_drop_start_) btn_plan_drop_start_->setChecked(st);
  if (btn_plan_drop_goal_) btn_plan_drop_goal_->setChecked(gl);
  viewport_->setPickMode(mode);
}

void MainWindow::onStartPickStartCone() {
  const ViewportPickMode next =
      (viewport_->pickMode() == ViewportPickMode::PickStartCone)
          ? ViewportPickMode::None
          : ViewportPickMode::PickStartCone;
  setPickButtonsChecked(next);
  if (next == ViewportPickMode::PickStartCone) {
    lbl_status_->setText("Click on any road/surface in the 3D view to drop the START construction cone...");
  } else {
    lbl_status_->setText("Ready");
  }
}

void MainWindow::onStartPickGoalCone() {
  const ViewportPickMode next =
      (viewport_->pickMode() == ViewportPickMode::PickGoalCone)
          ? ViewportPickMode::None
          : ViewportPickMode::PickGoalCone;
  setPickButtonsChecked(next);
  if (next == ViewportPickMode::PickGoalCone) {
    lbl_status_->setText("Click on any road/surface in the 3D view to drop the GOAL construction cone...");
  } else {
    lbl_status_->setText("Ready");
  }
}

void MainWindow::updateConeTelemetryLabels() {
  auto formatCone = [](const char* tag, const ConeLandingResult& c) -> QString {
    if (!c.landed) {
      return QString("%1 Cone: not placed yet").arg(tag);
    }
    const std::string clr = std::isfinite(c.overhead_clearance_m)
                                ? (fmtD(c.overhead_clearance_m, 2) + "m")
                                : "open";
    return QString::fromStdString(
        std::string(tag) + " Cone: (" + fmtD(c.position.x(), 1) + ", " +
        fmtD(c.position.y(), 1) + ", z=" + fmtD(c.position.z(), 2) + "m) | slope=" +
        fmtD(c.slope_deg, 1) + "°, rough=" + fmtD(c.roughness_m * 100.0, 1) +
        "cm, clear=" + clr + " (" + std::to_string(c.support_points) + " pts)");
  };
  if (lbl_start_cone_info_) lbl_start_cone_info_->setText(formatCone("Start", start_cone_));
  if (lbl_goal_cone_info_) lbl_goal_cone_info_->setText(formatCone("Goal", goal_cone_));
}

void MainWindow::refreshVehicleCombo(int select_index) {
  vehicles_ = vehicle_library_.vehicles();
  if (!cmb_vehicle_) return;
  const int prev = (select_index >= 0) ? select_index : cmb_vehicle_->currentIndex();
  cmb_vehicle_->blockSignals(true);
  cmb_vehicle_->clear();
  for (const auto& v : vehicles_) {
    const std::string badge = v.is_builtin ? "🔒 " : "✦ ";
    const std::string turn_tag =
        (v.locomotion == LocomotionType::TrackedSkidSteer)
            ? "0-turn"
            : ("R=" + fmtD(v.min_turning_radius, 1) + "m");
    cmb_vehicle_->addItem(QString::fromUtf8(
        (badge + v.name + " (" + fmtD(v.length, 1) + "×" + fmtD(v.width, 1) +
         "m, " + turn_tag + ")").c_str()));
  }
  if (!vehicles_.empty()) {
    cmb_vehicle_->setCurrentIndex(
        std::clamp(prev < 0 ? 0 : prev, 0, static_cast<int>(vehicles_.size()) - 1));
  }
  cmb_vehicle_->blockSignals(false);
}

void MainWindow::loadVehiclesConfig() {
  vehicle_library_ = VehicleLibrary::makeWithCoreArchetypes();
  vehicle_file_path_ = VehicleLibrary::defaultUserConfigPath();
  vehicle_library_.loadUserVariationsFromYaml(vehicle_file_path_);
  refreshVehicleCombo(0);
  const std::size_t n_core = vehicle_library_.coreCount();
  const std::size_t n_custom = vehicle_library_.size() - n_core;
  appendLog("Loaded " + std::to_string(n_core) + " locked core vehicle archetypes + " +
            std::to_string(n_custom) + " custom variations.");
}

void MainWindow::onOpenVehicleStudio() {
  const int cur_idx = cmb_vehicle_ ? std::max(0, cmb_vehicle_->currentIndex()) : 0;
  VehicleStudioDialog dlg(&vehicle_library_, vehicle_file_path_, cur_idx, this);
  connect(&dlg, &VehicleStudioDialog::libraryChanged, this, [this](int active_idx) {
    refreshVehicleCombo(active_idx);
  });
  if (dlg.exec() == QDialog::Accepted) {
    refreshVehicleCombo(dlg.selectedVehicleIndex());
  } else {
    refreshVehicleCombo(cur_idx);
  }
  if (session_loaded_) {
    saveSessionState();
  }
}

void MainWindow::saveSessionState() {
  if (session_file_path_.empty()) return;

  session_state_.theme_mode = static_cast<int>(theme_mode_);
  session_state_.active_tool = static_cast<int>(active_tool_);
  session_state_.viewport_bg = viewport_bg_;
  if (isVisible()) {
    session_state_.window_maximized = isMaximized();
    if (!isMaximized() && !isMinimized() && width() >= 800 && height() >= 600) {
      session_state_.window_width = width();
      session_state_.window_height = height();
    }
  }

  ToolPreset disp;
  if (cmb_color_mode_) disp.ints["color_mode"] = cmb_color_mode_->currentIndex();
  if (spn_point_size_) disp.numbers["point_size"] = spn_point_size_->value();
  if (chk_round_splats_) disp.flags["round_splats"] = chk_round_splats_->isChecked();
  if (chk_attenuate_size_) disp.flags["attenuate_size"] = chk_attenuate_size_->isChecked();
  if (chk_edl_) disp.flags["edl_enabled"] = chk_edl_->isChecked();
  if (spn_edl_strength_) disp.numbers["edl_strength"] = spn_edl_strength_->value();
  if (spn_edl_radius_) disp.numbers["edl_radius"] = spn_edl_radius_->value();
  if (chk_show_grid_) disp.flags["show_grid"] = chk_show_grid_->isChecked();
  if (spn_interactive_k_) disp.ints["interactive_k"] = spn_interactive_k_->value();
  if (spn_idle_k_) disp.ints["idle_k"] = spn_idle_k_->value();
  if (spn_vram_mb_) disp.ints["vram_mb"] = spn_vram_mb_->value();
  if (chk_keep_previous_) disp.flags["keep_previous"] = chk_keep_previous_->isChecked();
  session_state_.display = std::move(disp);

  auto& tp = session_state_.tool_params;
  if (spn_roi_max_pts_) {
    ToolPreset p;
    p.ints["max_pts"] = spn_roi_max_pts_->value();
    tp["roi"] = std::move(p);
  }
  if (spn_voxel_size_ && cmb_voxel_mode_) {
    ToolPreset p;
    p.numbers["voxel_size"] = spn_voxel_size_->value();
    p.ints["mode"] = cmb_voxel_mode_->currentIndex();
    tp["voxel"] = std::move(p);
  }
  if (spn_rp_scales_ && spn_rp_tile_) {
    ToolPreset p;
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
    tp["rising_planes"] = std::move(p);
  }
  if (spn_rp_filt_min_cm_ && spn_rp_filt_max_cm_) {
    ToolPreset p;
    p.numbers["min_cm"] = spn_rp_filt_min_cm_->value();
    p.numbers["max_cm"] = spn_rp_filt_max_cm_->value();
    p.flags["invert"] = chk_rp_filt_invert_ ? chk_rp_filt_invert_->isChecked() : false;
    p.flags["normal"] = chk_rp_filt_normal_ ? chk_rp_filt_normal_->isChecked() : false;
    tp["height_band"] = std::move(p);
  }
  if (spn_nogo_cell_ && spn_nogo_vspan_cm_) {
    ToolPreset p;
    p.numbers["cell_m"] = spn_nogo_cell_->value();
    p.numbers["vspan_cm"] = spn_nogo_vspan_cm_->value();
    p.ints["min_pts"] = spn_nogo_min_pts_->value();
    p.ints["min_cluster"] = spn_nogo_min_cluster_->value();
    p.numbers["max_slope"] = spn_nogo_max_slope_->value();
    p.numbers["inflate_m"] = spn_nogo_inflate_->value();
    p.flags["adaptive"] = chk_nogo_adaptive_->isChecked();
    p.flags["occluded"] = chk_nogo_occluded_->isChecked();
    p.flags["show_trav"] = chk_nogo_show_trav_->isChecked();
    p.flags["add_cloud"] = chk_nogo_add_cloud_->isChecked();
    tp["nogo"] = std::move(p);
  }
  if (cmb_vehicle_ && spn_plan_res_) {
    ToolPreset p;
    const int vi = cmb_vehicle_->currentIndex();
    if (vi >= 0 && static_cast<std::size_t>(vi) < vehicles_.size()) {
      p.strings["vehicle"] = vehicles_[static_cast<std::size_t>(vi)].name;
    }
    if (cmb_plan_mode_) p.ints["mode"] = cmb_plan_mode_->currentIndex();
    if (cmb_path_style_) p.ints["path_style"] = cmb_path_style_->currentIndex();
    p.numbers["res_m"] = spn_plan_res_->value();
    p.flags["canopy"] = chk_plan_canopy_->isChecked();
    p.flags["roofs"] = chk_plan_roofs_->isChecked();
    if (cmb_swept_scope_) p.ints["swept_scope"] = cmb_swept_scope_->currentIndex();
    if (spn_swept_voxel_) p.numbers["swept_voxel"] = spn_swept_voxel_->value();
    if (chk_swept_clearance_) p.flags["swept_clearance"] = chk_swept_clearance_->isChecked();
    if (chk_swept_auto_) p.flags["swept_auto"] = chk_swept_auto_->isChecked();
    tp["planning"] = std::move(p);
  }
  if (spn_cone_radius_ && chk_cone_drop_lowest_) {
    ToolPreset p;
    p.numbers["radius_m"] = spn_cone_radius_->value();
    p.flags["drop_lowest"] = chk_cone_drop_lowest_->isChecked();
    tp["cone"] = std::move(p);
  }

  session_state_.saveToYaml(session_file_path_);
}

void MainWindow::loadAndApplySessionState() {
  session_loaded_ = false;
  const bool had_saved = !session_state_.display.ints.empty() ||
                         !session_state_.display.numbers.empty() ||
                         !session_state_.tool_params.empty() ||
                         !session_state_.recent_files.empty();

  if (session_state_.window_width >= 800 && session_state_.window_height >= 600) {
    int rw = session_state_.window_width;
    int rh = session_state_.window_height;
    if (const QScreen* scr = QGuiApplication::primaryScreen()) {
      const QRect avail = scr->availableGeometry();
      if (avail.width() > 800 && avail.height() > 600) {
        rw = std::min(rw, avail.width());
        rh = std::min(rh, avail.height());
      }
    }
    resize(rw, rh);
  }

  applyTheme(session_state_.theme_mode == 1 ? ThemeMode::GraphiteDark : ThemeMode::LightEngineering);
  applyViewportBackground(session_state_.viewport_bg, false);

  const auto& d = session_state_.display;
  if (!d.ints.empty() || !d.numbers.empty() || !d.flags.empty()) {
    if (cmb_color_mode_) cmb_color_mode_->setCurrentIndex(std::clamp(d.getInt("color_mode", 1), 0, 5));
    if (spn_point_size_) spn_point_size_->setValue(d.getNumber("point_size", 2.5));
    if (chk_round_splats_) chk_round_splats_->setChecked(d.getFlag("round_splats", true));
    if (chk_attenuate_size_) chk_attenuate_size_->setChecked(d.getFlag("attenuate_size", false));
    if (chk_edl_) chk_edl_->setChecked(d.getFlag("edl_enabled", true));
    if (spn_edl_strength_) spn_edl_strength_->setValue(d.getNumber("edl_strength", 1.2));
    if (spn_edl_radius_) spn_edl_radius_->setValue(d.getNumber("edl_radius", 1.5));
    if (chk_show_grid_) chk_show_grid_->setChecked(d.getFlag("show_grid", true));
    if (spn_interactive_k_) spn_interactive_k_->setValue(d.getInt("interactive_k", 400));
    if (spn_idle_k_) spn_idle_k_->setValue(d.getInt("idle_k", 2000));
    if (spn_vram_mb_) spn_vram_mb_->setValue(d.getInt("vram_mb", 256));
    if (chk_keep_previous_) chk_keep_previous_->setChecked(d.getFlag("keep_previous", true));
  }

  const auto& tp = session_state_.tool_params;
  if (auto it = tp.find("roi"); it != tp.end() && spn_roi_max_pts_) {
    spn_roi_max_pts_->setValue(it->second.getInt("max_pts", spn_roi_max_pts_->value()));
  }
  if (auto it = tp.find("voxel"); it != tp.end() && spn_voxel_size_ && cmb_voxel_mode_) {
    spn_voxel_size_->setValue(it->second.getNumber("voxel_size", spn_voxel_size_->value()));
    cmb_voxel_mode_->setCurrentIndex(std::clamp(it->second.getInt("mode", 0), 0, 1));
  }
  if (auto it = tp.find("rising_planes"); it != tp.end() && spn_rp_scales_) {
    const auto& p = it->second;
    spn_rp_scales_->setValue(p.getInt("scales", spn_rp_scales_->value()));
    spn_rp_tile_->setValue(p.getNumber("tile_m", spn_rp_tile_->value()));
    spn_rp_overlap_->setValue(p.getInt("overlap_pct", spn_rp_overlap_->value()));
    spn_rp_subcell_->setValue(p.getNumber("subcell_m", spn_rp_subcell_->value()));
    spn_rp_lift_->setValue(p.getNumber("lift", spn_rp_lift_->value()));
    spn_rp_max_slope_->setValue(p.getNumber("max_slope", spn_rp_max_slope_->value()));
    spn_rp_gband_->setValue(p.getNumber("gband", spn_rp_gband_->value()));
    spn_rp_canopy_->setValue(p.getNumber("canopy", spn_rp_canopy_->value()));
    chk_rp_raw_polish_->setChecked(p.getFlag("raw_polish", true));
    chk_rp_recenter_->setChecked(p.getFlag("recenter", true));
    chk_rp_bridge_->setChecked(p.getFlag("bridge", true));
    chk_rp_tile_mesh_->setChecked(p.getFlag("tile_mesh", true));
    chk_rp_ground_mesh_->setChecked(p.getFlag("ground_mesh", false));
    chk_rp_height_color_->setChecked(p.getFlag("height_color", false));
  }
  if (auto it = tp.find("height_band"); it != tp.end() && spn_rp_filt_min_cm_ && spn_rp_filt_max_cm_) {
    const auto& p = it->second;
    spn_rp_filt_min_cm_->blockSignals(true);
    spn_rp_filt_max_cm_->blockSignals(true);
    if (chk_rp_filt_invert_) chk_rp_filt_invert_->blockSignals(true);
    spn_rp_filt_min_cm_->setValue(p.getNumber("min_cm", spn_rp_filt_min_cm_->value()));
    spn_rp_filt_max_cm_->setValue(p.getNumber("max_cm", spn_rp_filt_max_cm_->value()));
    if (chk_rp_filt_invert_) chk_rp_filt_invert_->setChecked(p.getFlag("invert", false));
    if (chk_rp_filt_normal_) chk_rp_filt_normal_->setChecked(p.getFlag("normal", false));
    spn_rp_filt_min_cm_->blockSignals(false);
    spn_rp_filt_max_cm_->blockSignals(false);
    if (chk_rp_filt_invert_) chk_rp_filt_invert_->blockSignals(false);
  }
  if (auto it = tp.find("nogo"); it != tp.end() && spn_nogo_cell_) {
    const auto& p = it->second;
    spn_nogo_cell_->setValue(p.getNumber("cell_m", spn_nogo_cell_->value()));
    spn_nogo_vspan_cm_->setValue(p.getNumber("vspan_cm", spn_nogo_vspan_cm_->value()));
    spn_nogo_min_pts_->setValue(p.getInt("min_pts", spn_nogo_min_pts_->value()));
    spn_nogo_min_cluster_->setValue(p.getInt("min_cluster", spn_nogo_min_cluster_->value()));
    spn_nogo_max_slope_->setValue(p.getNumber("max_slope", spn_nogo_max_slope_->value()));
    spn_nogo_inflate_->setValue(p.getNumber("inflate_m", spn_nogo_inflate_->value()));
    chk_nogo_adaptive_->setChecked(p.getFlag("adaptive", true));
    chk_nogo_occluded_->setChecked(p.getFlag("occluded", false));
    chk_nogo_show_trav_->setChecked(p.getFlag("show_trav", false));
    chk_nogo_add_cloud_->setChecked(p.getFlag("add_cloud", true));
  }
  if (auto it = tp.find("planning"); it != tp.end() && spn_plan_res_) {
    const auto& p = it->second;
    const std::string vname = p.getString("vehicle", "");
    if (!vname.empty() && cmb_vehicle_) {
      for (std::size_t i = 0; i < vehicles_.size(); ++i) {
        if (vehicles_[i].name == vname) {
          cmb_vehicle_->setCurrentIndex(static_cast<int>(i));
          break;
        }
      }
    }
    if (cmb_plan_mode_) cmb_plan_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 0), 0, 1));
    if (cmb_path_style_) {
      const int ps = std::clamp(p.getInt("path_style", 0), 0, 3);
      cmb_path_style_->setCurrentIndex(ps);
      if (viewport_) viewport_->setPathRenderStyle(static_cast<PathRenderStyle>(ps));
    }
    spn_plan_res_->setValue(p.getNumber("res_m", spn_plan_res_->value()));
    chk_plan_canopy_->setChecked(p.getFlag("canopy", true));
    chk_plan_roofs_->setChecked(p.getFlag("roofs", true));
    if (cmb_swept_scope_) cmb_swept_scope_->setCurrentIndex(std::clamp(p.getInt("swept_scope", 0), 0, 2));
    if (spn_swept_voxel_) spn_swept_voxel_->setValue(p.getNumber("swept_voxel", 0.15));
    if (chk_swept_clearance_) chk_swept_clearance_->setChecked(p.getFlag("swept_clearance", true));
    if (chk_swept_auto_) chk_swept_auto_->setChecked(p.getFlag("swept_auto", true));
  }
  if (auto it = tp.find("cone"); it != tp.end() && spn_cone_radius_ && chk_cone_drop_lowest_) {
    spn_cone_radius_->setValue(it->second.getNumber("radius_m", spn_cone_radius_->value()));
    chk_cone_drop_lowest_->setChecked(it->second.getFlag("drop_lowest", true));
  }

  rebuildRecentFilesMenu();
  rebuildQuickRecipesMenu();

  const int tid = std::clamp(session_state_.active_tool, 0, static_cast<int>(ToolId::RisingPlane));
  selectTool(static_cast<ToolId>(tid));
  session_loaded_ = true;

  if (had_saved) {
    appendLog("Restored previous session settings (" +
              std::to_string(session_state_.recent_files.size()) + " recent files, " +
              std::to_string(recipe_store_.size()) + " pipeline recipes).");
  }
}

void MainWindow::recordRecentFile(const std::string& path) {
  session_state_.addRecentFile(path);
  rebuildRecentFilesMenu();
  if (session_loaded_) {
    saveSessionState();
  }
}

void MainWindow::rebuildRecentFilesMenu() {
  if (!menu_recent_files_) return;
  menu_recent_files_->clear();
  if (session_state_.recent_files.empty()) {
    auto* empty_act = menu_recent_files_->addAction("(No recent terrain files)");
    empty_act->setEnabled(false);
    return;
  }

  for (std::size_t i = 0; i < session_state_.recent_files.size(); ++i) {
    const std::string full_path = session_state_.recent_files[i];
    const std::filesystem::path fp(full_path);
    const std::string fname = fp.filename().string();
    const std::string parent = fp.parent_path().filename().string();
    const std::string label =
        std::to_string(i + 1u) + ". " + (fname.empty() ? full_path : fname) +
        (parent.empty() ? "" : ("  —  " + parent));

    auto* act = menu_recent_files_->addAction(QString::fromUtf8(label.c_str()));
    act->setToolTip(QString::fromUtf8(full_path.c_str()));
    act->setStatusTip(QString::fromUtf8(full_path.c_str()));
    connect(act, &QAction::triggered, this, [this, full_path]() {
      if (!std::filesystem::exists(full_path)) {
        appendLog("Recent terrain file no longer exists on disk (removed from list): " + full_path);
        session_state_.removeRecentFile(full_path);
        rebuildRecentFilesMenu();
        if (session_loaded_) saveSessionState();
        return;
      }
      openFile(full_path);
    });
  }

  menu_recent_files_->addSeparator();
  auto* act_clear = menu_recent_files_->addAction("Clear Recent Files");
  connect(act_clear, &QAction::triggered, this, [this]() {
    session_state_.clearRecentFiles();
    rebuildRecentFilesMenu();
    if (session_loaded_) saveSessionState();
    appendLog("Cleared recent terrain files list.");
  });
}

void MainWindow::rebuildQuickRecipesMenu() {
  if (!menu_run_recipes_) return;
  menu_run_recipes_->clear();
  for (std::size_t i = 0; i < recipe_store_.size(); ++i) {
    const PipelineRecipe r = recipe_store_.recipes()[i];
    const auto val = RecipeStore::validateRecipe(r);
    const std::string lbl =
        r.name + " (" + std::to_string(val.enabled_steps) + " blocks" +
        (val.valid ? "" : " — invalid") + ")";
    auto* act = menu_run_recipes_->addAction(QString::fromUtf8(lbl.c_str()));
    const std::string tip = val.valid
                                ? (r.description.empty() ? val.summary() : (r.description + "\n" + val.summary()))
                                : val.summary();
    act->setToolTip(QString::fromUtf8(tip.c_str()));
    act->setStatusTip(QString::fromUtf8(tip.c_str()));
    act->setEnabled(val.valid);
    connect(act, &QAction::triggered, this, [this, r]() {
      startRecipeExecution(r);
    });
  }
  menu_run_recipes_->addSeparator();
  auto* act_manage = menu_run_recipes_->addAction("Build / Edit Recipes...");
  connect(act_manage, &QAction::triggered, this, &MainWindow::onOpenPipelineRecipeDialog);
}

void MainWindow::onOpenPipelineRecipeDialog() {
  std::vector<std::string> veh_names;
  veh_names.reserve(vehicles_.size());
  for (const auto& v : vehicles_) {
    veh_names.push_back(v.name);
  }
  PipelineRecipeDialog dlg(&recipe_store_, recipe_file_path_, &preset_store_, veh_names, this);
  dlg.applyInitialGeometry(
      session_state_.recipe_dialog_width,
      session_state_.recipe_dialog_height,
      session_state_.recipe_dialog_maximized);
  bool should_run = false;
  PipelineRecipe to_run;
  connect(&dlg, &PipelineRecipeDialog::recipesChanged, this, [this]() {
    rebuildQuickRecipesMenu();
  });
  connect(&dlg, &PipelineRecipeDialog::runRecipeRequested, this,
          [&](const PipelineRecipe& recipe) {
            should_run = true;
            to_run = recipe;
          });
  dlg.exec();
  const QSize ns = dlg.lastNormalSize();
  if (ns.width() >= 760 && ns.height() >= 500) {
    session_state_.recipe_dialog_width = ns.width();
    session_state_.recipe_dialog_height = ns.height();
  }
  session_state_.recipe_dialog_maximized = dlg.wasMaximized();
  if (session_loaded_) {
    saveSessionState();
  }
  rebuildQuickRecipesMenu();
  if (should_run) {
    startRecipeExecution(to_run);
  }
}

void MainWindow::applyStepParamsToUi(const PipelineStep& step) {
  const auto& p = step.params;
  if (step.op_key == "roi") {
    if (spn_roi_max_pts_) spn_roi_max_pts_->setValue(p.getInt("max_pts", 2000000));
    const std::string mode = p.getString("roi_mode", "auto_center");
    if (store_ && store_->isOpen()) {
      if (mode == "full_map") {
        onFitRoiToCloud();
      } else if (mode == "auto_center") {
        centerRoiBox(p.getNumber("span_xy", 120.0));
      }
    }
  } else if (step.op_key == "voxel") {
    if (spn_voxel_size_) spn_voxel_size_->setValue(p.getNumber("voxel_size", 0.15));
    if (cmb_voxel_mode_) cmb_voxel_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 0), 0, 1));
  } else if (step.op_key == "rising_planes") {
    if (spn_rp_scales_) spn_rp_scales_->setValue(p.getInt("scales", 3));
    if (spn_rp_tile_) spn_rp_tile_->setValue(p.getNumber("tile_m", 4.0));
    if (spn_rp_overlap_) spn_rp_overlap_->setValue(p.getInt("overlap_pct", 50));
    if (spn_rp_subcell_) spn_rp_subcell_->setValue(p.getNumber("subcell_m", 0.50));
    if (spn_rp_lift_) spn_rp_lift_->setValue(p.getNumber("lift", 0.25));
    if (spn_rp_max_slope_) spn_rp_max_slope_->setValue(p.getNumber("max_slope", 30.0));
    if (spn_rp_gband_) spn_rp_gband_->setValue(p.getNumber("gband", 0.22));
    if (spn_rp_canopy_) spn_rp_canopy_->setValue(p.getNumber("canopy", 2.00));
    if (chk_rp_raw_polish_) chk_rp_raw_polish_->setChecked(p.getFlag("raw_polish", true));
    if (chk_rp_recenter_) chk_rp_recenter_->setChecked(p.getFlag("recenter", true));
    if (chk_rp_bridge_) chk_rp_bridge_->setChecked(p.getFlag("bridge", true));
    if (chk_rp_tile_mesh_) chk_rp_tile_mesh_->setChecked(p.getFlag("tile_mesh", true));
    if (chk_rp_ground_mesh_) chk_rp_ground_mesh_->setChecked(p.getFlag("ground_mesh", false));
    if (chk_rp_height_color_) chk_rp_height_color_->setChecked(p.getFlag("height_color", false));
  } else if (step.op_key == "height_band") {
    if (spn_rp_filt_min_cm_ && spn_rp_filt_max_cm_) {
      spn_rp_filt_min_cm_->blockSignals(true);
      spn_rp_filt_max_cm_->blockSignals(true);
      if (chk_rp_filt_invert_) chk_rp_filt_invert_->blockSignals(true);
      spn_rp_filt_min_cm_->setValue(p.getNumber("min_cm", 25.0));
      spn_rp_filt_max_cm_->setValue(p.getNumber("max_cm", 220.0));
      if (chk_rp_filt_invert_) chk_rp_filt_invert_->setChecked(p.getFlag("invert", false));
      if (chk_rp_filt_normal_) chk_rp_filt_normal_->setChecked(p.getFlag("normal", false));
      spn_rp_filt_min_cm_->blockSignals(false);
      spn_rp_filt_max_cm_->blockSignals(false);
      if (chk_rp_filt_invert_) chk_rp_filt_invert_->blockSignals(false);
    }
  } else if (step.op_key == "nogo") {
    if (spn_rp_filt_min_cm_ && spn_rp_filt_max_cm_) {
      spn_rp_filt_min_cm_->blockSignals(true);
      spn_rp_filt_max_cm_->blockSignals(true);
      spn_rp_filt_min_cm_->setValue(p.getNumber("min_cm", spn_rp_filt_min_cm_->value()));
      spn_rp_filt_max_cm_->setValue(p.getNumber("max_cm", spn_rp_filt_max_cm_->value()));
      spn_rp_filt_min_cm_->blockSignals(false);
      spn_rp_filt_max_cm_->blockSignals(false);
    }
    if (spn_nogo_cell_) spn_nogo_cell_->setValue(p.getNumber("cell_m", 0.25));
    if (spn_nogo_vspan_cm_) spn_nogo_vspan_cm_->setValue(p.getNumber("vspan_cm", 20.0));
    if (spn_nogo_min_pts_) spn_nogo_min_pts_->setValue(p.getInt("min_pts", 3));
    if (spn_nogo_min_cluster_) spn_nogo_min_cluster_->setValue(p.getInt("min_cluster", 3));
    if (spn_nogo_max_slope_) spn_nogo_max_slope_->setValue(p.getNumber("max_slope", 24.0));
    if (spn_nogo_inflate_) spn_nogo_inflate_->setValue(p.getNumber("inflate_m", 0.60));
    if (chk_nogo_adaptive_) chk_nogo_adaptive_->setChecked(p.getFlag("adaptive", true));
    if (chk_nogo_occluded_) chk_nogo_occluded_->setChecked(p.getFlag("occluded", false));
    if (chk_nogo_show_trav_) chk_nogo_show_trav_->setChecked(p.getFlag("show_trav", false));
    if (chk_nogo_add_cloud_) chk_nogo_add_cloud_->setChecked(p.getFlag("add_cloud", true));
  } else if (step.op_key == "planning") {
    if (cmb_plan_mode_) cmb_plan_mode_->setCurrentIndex(std::clamp(p.getInt("mode", 1), 0, 1));
    const std::string vname = p.getString("vehicle", "");
    if (!vname.empty() && cmb_vehicle_) {
      for (std::size_t i = 0; i < vehicles_.size(); ++i) {
        if (vehicles_[i].name == vname) {
          cmb_vehicle_->setCurrentIndex(static_cast<int>(i));
          break;
        }
      }
    }
    if (cmb_path_style_) {
      const int ps = std::clamp(p.getInt("path_style", 0), 0, 3);
      cmb_path_style_->setCurrentIndex(ps);
      if (viewport_) viewport_->setPathRenderStyle(static_cast<PathRenderStyle>(ps));
    }
    if (spn_plan_res_) spn_plan_res_->setValue(p.getNumber("res_m", 0.50));
    if (chk_plan_canopy_) chk_plan_canopy_->setChecked(p.getFlag("canopy", true));
    if (chk_plan_roofs_) chk_plan_roofs_->setChecked(p.getFlag("roofs", true));
  }
}

void MainWindow::startRecipeExecution(const PipelineRecipe& recipe) {
  if (busy_.load() || recipe_running_) {
    appendLog("Wait for the current task to finish before running a pipeline recipe.");
    return;
  }

  const auto val = RecipeStore::validateRecipe(recipe);
  if (!val.valid) {
    appendLog("Cannot run recipe '" + recipe.name + "' — constraint check failed:");
    for (const auto& d : val.diagnostics) {
      if (d.severity == PipelineDiagnostic::Severity::Error) {
        appendLog("  [Constraint] " + d.message);
      }
    }
    return;
  }

  std::vector<std::size_t> topo_indices;
  if (!RecipeStore::computeTopologicalOrder(recipe, topo_indices, /*enabled_only=*/true) ||
      topo_indices.empty()) {
    appendLog("Cannot run recipe '" + recipe.name + "': failed to compute acyclic topological order.");
    return;
  }

  // Verify Scene Input (#0) outputs required by this DAG exist in the current studio session.
  bool needs_octree = false;
  bool needs_active_cloud = false;
  for (const std::size_t idx : topo_indices) {
    const auto& st = recipe.steps[idx];
    for (const auto& [in_name, ref] : st.inputs) {
      (void)in_name;
      if (ref.node_id == 0 && ref.port == "octree") needs_octree = true;
      if (ref.node_id == 0 && ref.port == "active_cloud") needs_active_cloud = true;
    }
  }
  if (needs_octree && (!store_ || !store_->isOpen())) {
    appendLog("Recipe '" + recipe.name +
              "' requires Scene Input 'octree' (.tkoc) — open a .tkoc terrain file first.");
    return;
  }
  if (needs_active_cloud && (activeCloudLayer() == nullptr || activeCloudLayer()->vertices.empty())) {
    appendLog("Recipe '" + recipe.name +
              "' requires Scene Input 'active_cloud' — extract an ROI or select an active cloud layer first.");
    return;
  }

  recipe_bus_.clear();
  if (active_cloud_id_ != 0u && cloud_layers_.count(active_cloud_id_)) {
    recipe_bus_.clouds[{0, "active_cloud"}] = active_cloud_id_;
  }

  pending_recipe_steps_.clear();
  pending_recipe_steps_.reserve(topo_indices.size());
  for (const std::size_t idx : topo_indices) {
    pending_recipe_steps_.push_back(recipe.steps[idx]);
  }

  recipe_running_ = true;
  recipe_step_launched_ = false;
  active_recipe_node_id_ = 0;
  recipe_step_override_ = StepInputOverride{};
  active_recipe_name_ = recipe.name;
  pending_recipe_cursor_ = 0u;
  active_recipe_run_group_id_ = createRunGroup(
      "Recipe #" + std::to_string(run_group_order_.size() + 1u) + ": " + recipe.name, "Recipe");
  appendLog("=== Running Typed DAG Recipe: " + active_recipe_name_ + " (" + val.summary() + ") ===");
  advanceRecipeExecution();
}

void MainWindow::abortRecipeExecution(const std::string& reason) {
  if (!recipe_running_) return;
  appendLog("=== Recipe '" + active_recipe_name_ + "' stopped: " + reason + " ===");
  recipe_running_ = false;
  recipe_step_launched_ = false;
  active_recipe_node_id_ = 0;
  active_recipe_run_group_id_ = 0;
  recipe_step_override_ = StepInputOverride{};
  recipe_bus_.clear();
  pending_recipe_steps_.clear();
  pending_recipe_cursor_ = 0u;
  active_recipe_name_.clear();
}

void MainWindow::advanceRecipeExecution() {
  if (!recipe_running_) return;
  if (pending_recipe_cursor_ >= pending_recipe_steps_.size()) {
    appendLog("=== Pipeline Recipe '" + active_recipe_name_ + "' completed (" +
              std::to_string(pending_recipe_steps_.size()) + " blocks). ===");
    const std::uint32_t finished_rg = active_recipe_run_group_id_;
    recipe_running_ = false;
    recipe_step_launched_ = false;
    active_recipe_node_id_ = 0;
    active_recipe_run_group_id_ = 0;
    recipe_step_override_ = StepInputOverride{};
    recipe_bus_.clear();
    pending_recipe_steps_.clear();
    pending_recipe_cursor_ = 0u;
    active_recipe_name_.clear();
    refreshRunGroupCombo(finished_rg);
    if (session_loaded_) saveSessionState();
    return;
  }

  const std::size_t idx = pending_recipe_cursor_++;
  const PipelineStep step = pending_recipe_steps_[idx];
  const std::string tag =
      "[DAG " + std::to_string(idx + 1u) + "/" + std::to_string(pending_recipe_steps_.size()) +
      " #" + std::to_string(step.id) + " " + RecipeStore::stepShortTitle(step.op_key) + "]";

  // Resolve exact wired upstream artifacts from the typed Artifact Bus.
  StepInputOverride ov;
  ov.active = true;
  ov.node_id = step.id;

  auto findRef = [&](const std::string& in_port) -> PortRef {
    auto it = step.inputs.find(in_port);
    return (it != step.inputs.end()) ? it->second : PortRef{};
  };

  if (const PortRef cref = findRef("cloud"); cref.isConnected()) {
    auto bit = recipe_bus_.clouds.find({cref.node_id, cref.port});
    if (bit == recipe_bus_.clouds.end() || !cloud_layers_.count(bit->second)) {
      abortRecipeExecution(tag + " upstream PointCloud #" + std::to_string(cref.node_id) +
                           "." + cref.port + " was not produced (check earlier block output).");
      return;
    }
    ov.cloud_id = bit->second;
  }
  if (const PortRef sref = findRef("surface"); sref.isConnected()) {
    auto bit = recipe_bus_.surfaces.find({sref.node_id, sref.port});
    if (bit == recipe_bus_.surfaces.end() || !bit->second || bit->second->valid_tiles == 0u) {
      abortRecipeExecution(tag + " upstream GroundSurface #" + std::to_string(sref.node_id) +
                           "." + sref.port + " was not produced.");
      return;
    }
    ov.surface = bit->second;
  }
  if (const PortRef nref = findRef("nogo_map"); nref.isConnected()) {
    auto bit = recipe_bus_.nogos.find({nref.node_id, nref.port});
    if (bit == recipe_bus_.nogos.end() || !bit->second || bit->second->width <= 0) {
      abortRecipeExecution(tag + " upstream NoGoMap #" + std::to_string(nref.node_id) +
                           "." + nref.port + " was not produced.");
      return;
    }
    ov.nogo = bit->second;
  }

  appendLog(tag + " " + RecipeStore::summarizeStep(step));
  applyStepParamsToUi(step);
  recipe_step_override_ = ov;
  active_recipe_node_id_ = step.id;
  recipe_step_launched_ = false;

  if (step.op_key == "roi") {
    selectTool(ToolId::RoiExtract);
    onExtractRoi();
  } else if (step.op_key == "voxel") {
    selectTool(ToolId::Voxel);
    onRunVoxelization();
  } else if (step.op_key == "rising_planes") {
    selectTool(ToolId::RisingPlane);
    onRunRisingRigidPlanes();
  } else if (step.op_key == "height_band") {
    selectTool(ToolId::RisingPlane);
    onExtractRisingHeightBand();
  } else if (step.op_key == "nogo") {
    selectTool(ToolId::RisingPlane);
    onBuildNoGoZones();
  } else if (step.op_key == "planning") {
    selectTool(ToolId::TerraKinPlan);
    if (!start_cone_.landed || !goal_cone_.landed) {
      bool inside_bounds = false;
      const double sx = spn_start_x_->value();
      const double sy = spn_start_y_->value();
      const double gx = spn_goal_x_->value();
      const double gy = spn_goal_y_->value();
      if (ov.surface && ov.surface->valid_tiles > 0u) {
        double zs = 0.0, zg = 0.0;
        Eigen::Vector3d ns, ng;
        inside_bounds = ov.surface->evaluateGround(sx, sy, zs, ns) &&
                        ov.surface->evaluateGround(gx, gy, zg, ng);
      } else if (ov.cloud_id != 0u && cloud_layers_.count(ov.cloud_id)) {
        const auto& verts = cloud_layers_.at(ov.cloud_id).vertices;
        if (!verts.empty()) {
          float x0 = verts[0].x, x1 = x0, y0 = verts[0].y, y1 = y0;
          for (const auto& v : verts) {
            x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
            y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
          }
          inside_bounds = (sx >= x0 && sx <= x1 && sy >= y0 && sy <= y1 &&
                           gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1);
        }
      }
      if (!inside_bounds) {
        recipe_step_override_ = StepInputOverride{};
        appendLog(tag + " Start/Goal cones are not placed inside this terrain yet — "
                        "drop Start (Shift+Click) & Goal (Ctrl+Click) cones, then click Run TerraKin Route Planning.");
        QTimer::singleShot(0, this, &MainWindow::advanceRecipeExecution);
        return;
      }
    }
    onRunTerraKinPlanning();
  } else {
    recipe_step_override_ = StepInputOverride{};
    abortRecipeExecution("Unknown pipeline step key: " + step.op_key);
    return;
  }

  recipe_step_override_ = StepInputOverride{};
  if (recipe_running_ && !recipe_step_launched_) {
    abortRecipeExecution(tag + " could not start (check preconditions in log above).");
  }
}

CloudLayerRecord* MainWindow::activeCloudLayer() {
  auto it = cloud_layers_.find(active_cloud_id_);
  return (it != cloud_layers_.end()) ? &it->second : nullptr;
}

const CloudLayerRecord* MainWindow::activeCloudLayer() const {
  auto it = cloud_layers_.find(active_cloud_id_);
  return (it != cloud_layers_.end()) ? &it->second : nullptr;
}

RoiBoxRecord* MainWindow::activeRoiRecord() {
  auto it = roi_boxes_.find(active_roi_id_);
  return (it != roi_boxes_.end()) ? &it->second : nullptr;
}

void MainWindow::refreshActiveCloudBanner() {
  if (const auto* cl = activeCloudLayer()) {
    lbl_active_cloud_banner_->setText(QString::fromStdString(
        "Active Input: " + cl->name + " (" + std::to_string(cl->vertices.size()) + " pts)"));
  } else {
    lbl_active_cloud_banner_->setText(
        "Active Input: (none — use 3D ROI tool to extract a working cloud)");
  }
}

std::uint32_t MainWindow::createRunGroup(const std::string& name, const std::string& kind) {
  RunGroupRecord rg;
  rg.id = allocateLayerId();
  rg.name = name;
  rg.kind = kind;
  run_group_order_.push_back(rg.id);
  run_groups_[rg.id] = std::move(rg);
  return run_group_order_.back();
}

void MainWindow::registerLayerInRunGroup(
    std::uint32_t run_id, LayerKind kind, std::uint32_t layer_id) {
  if (run_id == 0u || layer_id == 0u) return;
  auto it = run_groups_.find(run_id);
  if (it == run_groups_.end()) return;
  auto addUnique = [](std::vector<std::uint32_t>& vec, std::uint32_t id) {
    if (std::find(vec.begin(), vec.end(), id) == vec.end()) {
      vec.push_back(id);
    }
  };
  if (kind == LayerKind::Cloud) addUnique(it->second.cloud_ids, layer_id);
  else if (kind == LayerKind::Mesh) addUnique(it->second.mesh_ids, layer_id);
  else if (kind == LayerKind::PlanRun) addUnique(it->second.plan_ids, layer_id);
}

void MainWindow::pruneLayerFromRunGroups(LayerKind kind, std::uint32_t layer_id) {
  std::vector<std::uint32_t> empty_runs;
  for (const std::uint32_t rid : run_group_order_) {
    auto it = run_groups_.find(rid);
    if (it == run_groups_.end()) continue;
    auto& rg = it->second;
    if (kind == LayerKind::Cloud) {
      rg.cloud_ids.erase(std::remove(rg.cloud_ids.begin(), rg.cloud_ids.end(), layer_id), rg.cloud_ids.end());
    } else if (kind == LayerKind::Mesh) {
      rg.mesh_ids.erase(std::remove(rg.mesh_ids.begin(), rg.mesh_ids.end(), layer_id), rg.mesh_ids.end());
    } else if (kind == LayerKind::PlanRun) {
      rg.plan_ids.erase(std::remove(rg.plan_ids.begin(), rg.plan_ids.end(), layer_id), rg.plan_ids.end());
    }
    if (countRunGroupVisuals(rg) == 0u && rid != active_recipe_run_group_id_) {
      empty_runs.push_back(rid);
    }
  }
  for (const std::uint32_t rid : empty_runs) {
    run_groups_.erase(rid);
    run_group_order_.erase(
        std::remove(run_group_order_.begin(), run_group_order_.end(), rid), run_group_order_.end());
  }
}

std::size_t MainWindow::countRunGroupVisuals(const RunGroupRecord& rg) const {
  std::size_t n = 0u;
  for (const std::uint32_t id : rg.cloud_ids) if (cloud_layers_.count(id)) ++n;
  for (const std::uint32_t id : rg.mesh_ids) if (mesh_layers_.count(id)) ++n;
  for (const std::uint32_t id : rg.plan_ids) if (plan_runs_.count(id)) ++n;
  return n;
}

Qt::CheckState MainWindow::computeRunGroupCheckState(const RunGroupRecord& rg) const {
  std::size_t total = 0u;
  std::size_t vis_n = 0u;
  for (const std::uint32_t id : rg.cloud_ids) {
    if (auto it = cloud_layers_.find(id); it != cloud_layers_.end()) {
      ++total;
      if (it->second.visible) ++vis_n;
    }
  }
  for (const std::uint32_t id : rg.mesh_ids) {
    if (auto it = mesh_layers_.find(id); it != mesh_layers_.end()) {
      ++total;
      if (it->second.visible) ++vis_n;
    }
  }
  for (const std::uint32_t id : rg.plan_ids) {
    if (auto it = plan_runs_.find(id); it != plan_runs_.end()) {
      ++total;
      if (it->second.visual.visible) ++vis_n;
    }
  }
  if (total == 0u || vis_n == 0u) return Qt::Unchecked;
  if (vis_n == total) return Qt::Checked;
  return Qt::PartiallyChecked;
}

std::uint32_t MainWindow::currentSelectedRunGroupId() const {
  if (!cmb_run_group_ || cmb_run_group_->currentIndex() < 0) return 0u;
  return cmb_run_group_->currentData().toUInt();
}

void MainWindow::refreshRunGroupCombo(std::uint32_t select_run_id) {
  if (!cmb_run_group_) return;
  const std::uint32_t prev_id = (select_run_id != 0u) ? select_run_id : currentSelectedRunGroupId();
  cmb_run_group_->blockSignals(true);
  cmb_run_group_->clear();
  const std::size_t total_derived = cloud_order_.size() + mesh_order_.size() + plan_order_.size();
  cmb_run_group_->addItem(
      QString("All Derived Layers (%1)").arg(static_cast<qulonglong>(total_derived)), 0u);

  int sel_idx = 0;
  // Show newest runs right below "All Derived Layers" so the latest run is immediately accessible.
  for (auto it = run_group_order_.rbegin(); it != run_group_order_.rend(); ++it) {
    const std::uint32_t rid = *it;
    auto git = run_groups_.find(rid);
    if (git == run_groups_.end()) continue;
    const std::size_t cnt = countRunGroupVisuals(git->second);
    if (cnt == 0u) continue;
    const int idx = cmb_run_group_->count();
    cmb_run_group_->addItem(
        QString::fromStdString(git->second.name + " (" + std::to_string(cnt) + ")"), rid);
    if (rid == prev_id) sel_idx = idx;
  }
  if (select_run_id == 0u && sel_idx == 0 && cmb_run_group_->count() > 1 && prev_id != 0u) {
    sel_idx = 1;
  }
  cmb_run_group_->setCurrentIndex(sel_idx);
  cmb_run_group_->blockSignals(false);
}

void MainWindow::syncTreeCheckStatesFromModel() {
  if (!tree_scene_) return;
  const bool prev = updating_tree_;
  updating_tree_ = true;
  for (QTreeWidgetItemIterator it(tree_scene_); *it; ++it) {
    QTreeWidgetItem* item = *it;
    if (!(item->flags() & Qt::ItemIsUserCheckable)) continue;
    const auto kind = static_cast<LayerKind>(item->data(0, kRoleKind).toInt());
    const std::uint32_t id = item->data(0, kRoleId).toUInt();
    Qt::CheckState target = item->checkState(0);
    if (kind == LayerKind::OctreeBase) {
      target = octree_visible_ ? Qt::Checked : Qt::Unchecked;
    } else if (kind == LayerKind::Cloud && cloud_layers_.count(id)) {
      target = cloud_layers_.at(id).visible ? Qt::Checked : Qt::Unchecked;
    } else if (kind == LayerKind::Mesh && mesh_layers_.count(id)) {
      target = mesh_layers_.at(id).visible ? Qt::Checked : Qt::Unchecked;
    } else if (kind == LayerKind::PlanRun && plan_runs_.count(id)) {
      target = plan_runs_.at(id).visual.visible ? Qt::Checked : Qt::Unchecked;
    } else if (kind == LayerKind::RoiBox && roi_boxes_.count(id)) {
      target = roi_boxes_.at(id).visual.visible ? Qt::Checked : Qt::Unchecked;
    } else if (kind == LayerKind::RunGroup && run_groups_.count(id)) {
      target = computeRunGroupCheckState(run_groups_.at(id));
    }
    if (item->checkState(0) != target) {
      item->setCheckState(0, target);
    }
  }
  updating_tree_ = prev;
}

void MainWindow::setRunGroupVisibility(std::uint32_t run_id, bool visible, int category_filter) {
  auto startsWith = [](const std::string& s, const char* pfx) {
    const std::size_t n = std::strlen(pfx);
    return s.size() >= n && s.compare(0, n, pfx) == 0;
  };

  auto applyCloud = [&](std::uint32_t cid) {
    auto it = cloud_layers_.find(cid);
    if (it == cloud_layers_.end()) return;
    if (category_filter == 1 || category_filter == 2 || category_filter == 5) return;
    if (category_filter == 3 && !startsWith(it->second.name, "IntrusionPts:")) return;
    it->second.visible = visible;
    viewport_->updateCloudLayerStyle(
        cid, visible, it->second.color_mode_override, it->second.tint, it->second.point_size_scale);
  };
  auto applyMesh = [&](std::uint32_t mid) {
    auto it = mesh_layers_.find(mid);
    if (it == mesh_layers_.end()) return;
    if (category_filter == 1 || category_filter == 4) return;
    if (category_filter == 2 && !startsWith(it->second.name, "OccupiedVol:")) return;
    if (category_filter == 3 && !startsWith(it->second.name, "IntersectVol:")) return;
    it->second.visible = visible;
    viewport_->updateMeshLayerStyle(
        mid, visible, it->second.wireframe, it->second.use_solid_color,
        it->second.solid_color, it->second.opacity);
  };
  auto applyPlan = [&](std::uint32_t pid) {
    auto it = plan_runs_.find(pid);
    if (it == plan_runs_.end()) return;
    if (category_filter != 0 && category_filter != 1) return;
    it->second.visual.visible = visible;
    viewport_->setPathLayerVisible(pid, visible);
  };

  if (run_id == 0u) {
    for (const std::uint32_t cid : cloud_order_) applyCloud(cid);
    for (const std::uint32_t mid : mesh_order_) applyMesh(mid);
    for (const std::uint32_t pid : plan_order_) applyPlan(pid);
  } else {
    auto git = run_groups_.find(run_id);
    if (git == run_groups_.end()) return;
    for (const std::uint32_t cid : git->second.cloud_ids) applyCloud(cid);
    for (const std::uint32_t mid : git->second.mesh_ids) applyMesh(mid);
    for (const std::uint32_t pid : git->second.plan_ids) applyPlan(pid);
  }
  syncTreeCheckStatesFromModel();
}

void MainWindow::soloRunGroup(std::uint32_t run_id) {
  if (run_id == 0u) {
    setRunGroupVisibility(0u, true, 0);
    return;
  }
  auto git = run_groups_.find(run_id);
  if (git == run_groups_.end()) return;
  const auto& rg = git->second;
  auto hasId = [](const std::vector<std::uint32_t>& v, std::uint32_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
  };

  for (const std::uint32_t cid : cloud_order_) {
    auto it = cloud_layers_.find(cid);
    if (it == cloud_layers_.end()) continue;
    const bool vis = hasId(rg.cloud_ids, cid);
    it->second.visible = vis;
    viewport_->updateCloudLayerStyle(
        cid, vis, it->second.color_mode_override, it->second.tint, it->second.point_size_scale);
  }
  for (const std::uint32_t mid : mesh_order_) {
    auto it = mesh_layers_.find(mid);
    if (it == mesh_layers_.end()) continue;
    const bool vis = hasId(rg.mesh_ids, mid);
    it->second.visible = vis;
    viewport_->updateMeshLayerStyle(
        mid, vis, it->second.wireframe, it->second.use_solid_color,
        it->second.solid_color, it->second.opacity);
  }
  for (const std::uint32_t pid : plan_order_) {
    auto it = plan_runs_.find(pid);
    if (it == plan_runs_.end()) continue;
    const bool vis = hasId(rg.plan_ids, pid);
    it->second.visual.visible = vis;
    viewport_->setPathLayerVisible(pid, vis);
  }
  syncTreeCheckStatesFromModel();
  appendLog("Solo visibility active for '" + rg.name + "'.");
}

void MainWindow::deleteRunGroupAndVisuals(std::uint32_t run_id) {
  auto git = run_groups_.find(run_id);
  if (git == run_groups_.end()) return;
  const RunGroupRecord copy = git->second;

  for (const std::uint32_t cid : copy.cloud_ids) {
    if (!cloud_layers_.count(cid)) continue;
    viewport_->removeCloudLayer(cid);
    cloud_layers_.erase(cid);
    cloud_order_.erase(std::remove(cloud_order_.begin(), cloud_order_.end(), cid), cloud_order_.end());
    if (active_cloud_id_ == cid) active_cloud_id_ = cloud_order_.empty() ? 0u : cloud_order_.back();
    if (last_rising_cloud_id_ == cid) last_rising_cloud_id_ = 0u;
    pruneLayerFromRunGroups(LayerKind::Cloud, cid);
  }
  for (const std::uint32_t mid : copy.mesh_ids) {
    if (!mesh_layers_.count(mid)) continue;
    viewport_->removeMeshLayer(mid);
    mesh_layers_.erase(mid);
    mesh_order_.erase(std::remove(mesh_order_.begin(), mesh_order_.end(), mid), mesh_order_.end());
    pruneLayerFromRunGroups(LayerKind::Mesh, mid);
  }
  for (const std::uint32_t pid : copy.plan_ids) {
    if (!plan_runs_.count(pid)) continue;
    viewport_->removePathLayer(pid);
    plan_runs_.erase(pid);
    plan_order_.erase(std::remove(plan_order_.begin(), plan_order_.end(), pid), plan_order_.end());
    if (active_replay_plan_id_ == pid) {
      bindReplayPlanRun(plan_order_.empty() ? 0u : plan_order_.back());
    }
    pruneLayerFromRunGroups(LayerKind::PlanRun, pid);
  }
  run_groups_.erase(run_id);
  run_group_order_.erase(
      std::remove(run_group_order_.begin(), run_group_order_.end(), run_id), run_group_order_.end());
  selected_kind_ = LayerKind::None;
  selected_id_ = 0u;
  rebuildSceneTree();
  appendLog("Deleted run '" + copy.name + "' and all its associated visual layers.");
}

void MainWindow::onRunGroupShowClicked() {
  setRunGroupVisibility(currentSelectedRunGroupId(), true, 0);
}

void MainWindow::onRunGroupHideClicked() {
  setRunGroupVisibility(currentSelectedRunGroupId(), false, 0);
}

void MainWindow::onRunGroupSoloClicked() {
  soloRunGroup(currentSelectedRunGroupId());
}

void MainWindow::rebuildSceneTree(LayerKind select_kind, std::uint32_t select_id) {
  if (select_kind == LayerKind::None) {
    select_kind = selected_kind_;
    select_id = selected_id_;
  }
  updating_tree_ = true;
  tree_scene_->clear();

  auto makeGroup = [&](const QString& title, const char* tip) {
    auto* g = new QTreeWidgetItem(tree_scene_);
    g->setText(0, title);
    g->setFlags(Qt::ItemIsEnabled);
    QFont f = g->font(0);
    f.setBold(true);
    g->setFont(0, f);
    g->setToolTip(0, trU8(tip));
    g->setExpanded(true);
    return g;
  };

  std::size_t active_run_groups = 0u;
  for (const std::uint32_t rid : run_group_order_) {
    if (auto git = run_groups_.find(rid); git != run_groups_.end() && countRunGroupVisuals(git->second) > 0u) {
      ++active_run_groups;
    }
  }

  root_octree_ = makeGroup("Base Out-of-Core (.tkoc)", "Diskten akışla çizilen ana çok seviyeli LOD Octree dosyası.");
  root_runs_ = makeGroup(
      QString("Run Groups (%1)").arg(active_run_groups),
      "Her plan, tarif veya çok katmanlı araç koşumuna ait tüm görselleri tek kutucukla topluca açıp kapatır (sol tuş basılı sürükleyerek birden fazla koşumu tek harekette açıp kapatabilirsiniz).");
  root_clouds_ = makeGroup(
      QString("Point Cloud Layers (%1)").arg(cloud_order_.size()),
      "ROI çıkarımı, vokselizasyon, normal, kesişim noktaları ve segmentasyon sonucu üretilen nokta bulutu katmanları.");
  root_meshes_ = makeGroup(
      QString("Surface Meshes (%1)").arg(mesh_order_.size()),
      "Farklı parametrelerle üretilmiş tüm arazi, No-Go, 3B işgal hacmi ve kesişim yüzey ağları.");
  root_plans_ = makeGroup(
      QString("TerraKin Plan Runs (%1)").arg(plan_order_.size()),
      "Farklı araç ve sorgular için kaydedilen B1/B2/TerraKin yörünge karşılaştırma katmanları.");
  root_rois_ = makeGroup(
      QString("3D ROI Boxes (%1)").arg(roi_order_.size()),
      "Birden fazla çalışma bölgesini saklayan 3B kırpma kutuları.");
  root_bevs_ = makeGroup(
      QString("BEV Image Stacks (%1)").arg(bev_order_.size()),
      "Farklı GSD ve kenar eşikleriyle üretilmiş 12 kanallı float32 ortografik BEV görüntü yığınları (çift tıklayarak 2B Laboratuvarda açın).");

  QTreeWidgetItem* item_to_select = nullptr;

  if (store_ && store_->isOpen()) {
    auto* it = new QTreeWidgetItem(root_octree_);
    it->setText(0, QString::fromStdString(octree_name_));
    it->setText(1, QString::number(store_->header().total_points / 1000000.0, 'f', 2) + "M");
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, octree_visible_ ? Qt::Checked : Qt::Unchecked);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::OctreeBase));
    it->setData(0, kRoleId, 0u);
    it->setToolTip(0, QString::fromStdString(
        "Out-of-core Octree: " + store_->path() + "\n" +
        std::to_string(store_->header().total_points) + " pts, " +
        std::to_string(store_->header().node_count) + " LOD nodes."));
    if (select_kind == LayerKind::OctreeBase) item_to_select = it;
  }

  for (auto rit = run_group_order_.rbegin(); rit != run_group_order_.rend(); ++rit) {
    const std::uint32_t rid = *rit;
    const auto it_rg = run_groups_.find(rid);
    if (it_rg == run_groups_.end()) continue;
    const auto& rg = it_rg->second;
    const std::size_t cnt = countRunGroupVisuals(rg);
    if (cnt == 0u) continue;
    auto* it = new QTreeWidgetItem(root_runs_);
    it->setText(0, QString::fromStdString(rg.name));
    it->setText(1, QString::number(static_cast<qulonglong>(cnt)) + " vis");
    const Eigen::Vector3f badge_col =
        (rg.kind == "Plan") ? Eigen::Vector3f(0.18f, 0.86f, 0.50f)
        : (rg.kind == "Recipe") ? Eigen::Vector3f(0.32f, 0.62f, 1.00f)
        : (rg.kind == "NoGo") ? Eigen::Vector3f(0.92f, 0.24f, 0.24f)
                              : Eigen::Vector3f(0.24f, 0.78f, 0.88f);
    it->setIcon(0, makeColorSwatchIcon(badge_col));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, computeRunGroupCheckState(rg));
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::RunGroup));
    it->setData(0, kRoleId, rid);
    it->setToolTip(0, QString::fromStdString(
        rg.name + " [" + rg.kind + "]\n" +
        "Visual layers: " + std::to_string(cnt) +
        " (Plans: " + std::to_string(rg.plan_ids.size()) +
        ", Meshes: " + std::to_string(rg.mesh_ids.size()) +
        ", Clouds: " + std::to_string(rg.cloud_ids.size()) +
        ")\nClick or drag-swipe checkbox to toggle all visuals in this run."));
    if (select_kind == LayerKind::RunGroup && select_id == rid) item_to_select = it;
  }

  for (const std::uint32_t id : cloud_order_) {
    const auto it_rec = cloud_layers_.find(id);
    if (it_rec == cloud_layers_.end()) continue;
    const auto& r = it_rec->second;
    auto* it = new QTreeWidgetItem(root_clouds_);
    const bool is_active = (id == active_cloud_id_);
    it->setText(0, QString::fromStdString(is_active ? ("★ " + r.name) : r.name));
    it->setText(1, QString::number(r.vertices.size() / 1000.0, 'f', 1) + "k");
    it->setIcon(0, makeColorSwatchIcon(r.tint));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, r.visible ? Qt::Checked : Qt::Unchecked);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::Cloud));
    it->setData(0, kRoleId, id);
    if (is_active) {
      QFont f = it->font(0);
      f.setBold(true);
      it->setFont(0, f);
    }
    it->setToolTip(0, QString::fromStdString(
        r.name + "\n" + r.params_summary + "\nPoints: " +
        std::to_string(r.vertices.size()) +
        (is_active ? "\n[ACTIVE INPUT CLOUD]" : "\nDouble-click to set as active input.")));
    if (select_kind == LayerKind::Cloud && select_id == id) item_to_select = it;
  }

  for (const std::uint32_t id : mesh_order_) {
    const auto it_rec = mesh_layers_.find(id);
    if (it_rec == mesh_layers_.end()) continue;
    const auto& r = it_rec->second;
    auto* it = new QTreeWidgetItem(root_meshes_);
    it->setText(0, QString::fromStdString(r.name));
    it->setText(1, QString::number((r.mesh.indices.size() / 3u) / 1000.0, 'f', 1) + "k Δ");
    it->setIcon(0, makeColorSwatchIcon(r.solid_color));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, r.visible ? Qt::Checked : Qt::Unchecked);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::Mesh));
    it->setData(0, kRoleId, id);
    it->setToolTip(0, QString::fromStdString(
        r.name + "\n" + r.params_summary + "\nVertices: " +
        std::to_string(r.mesh.vertices.size()) + ", Triangles: " +
        std::to_string(r.mesh.indices.size() / 3u)));
    if (select_kind == LayerKind::Mesh && select_id == id) item_to_select = it;
  }

  for (const std::uint32_t id : plan_order_) {
    const auto it_rec = plan_runs_.find(id);
    if (it_rec == plan_runs_.end()) continue;
    const auto& r = it_rec->second;
    auto* it = new QTreeWidgetItem(root_plans_);
    it->setText(0, QString::fromStdString(r.name));
    it->setText(1, QString::number(r.visual.trajectories.size()) + " paths");
    it->setIcon(0, makeColorSwatchIcon(Eigen::Vector3f(0.18f, 0.90f, 0.42f)));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, r.visual.visible ? Qt::Checked : Qt::Unchecked);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::PlanRun));
    it->setData(0, kRoleId, id);
    it->setToolTip(0, QString::fromStdString(r.name + "\n" + r.params_summary));
    if (select_kind == LayerKind::PlanRun && select_id == id) item_to_select = it;
  }

  for (const std::uint32_t id : roi_order_) {
    const auto it_rec = roi_boxes_.find(id);
    if (it_rec == roi_boxes_.end()) continue;
    const auto& r = it_rec->second;
    auto* it = new QTreeWidgetItem(root_rois_);
    const bool is_active = (id == active_roi_id_);
    it->setText(0, QString::fromStdString(is_active ? ("★ " + r.name) : r.name));
    const Eigen::Vector3f span = r.visual.bmax - r.visual.bmin;
    it->setText(1, QString::fromStdString(fmtD(span.x(), 0) + "×" + fmtD(span.y(), 0) + "m"));
    it->setIcon(0, makeColorSwatchIcon(r.visual.color));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    it->setCheckState(0, r.visual.visible ? Qt::Checked : Qt::Unchecked);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::RoiBox));
    it->setData(0, kRoleId, id);
    if (is_active) {
      QFont f = it->font(0);
      f.setBold(true);
      it->setFont(0, f);
    }
    it->setToolTip(0, QString::fromStdString(
        r.name + "\nX:[" + fmtD(r.visual.bmin.x(), 1) + ", " + fmtD(r.visual.bmax.x(), 1) +
        "] Y:[" + fmtD(r.visual.bmin.y(), 1) + ", " + fmtD(r.visual.bmax.y(), 1) +
        "] Z:[" + fmtD(r.visual.bmin.z(), 1) + ", " + fmtD(r.visual.bmax.z(), 1) + "]"));
    if (select_kind == LayerKind::RoiBox && select_id == id) item_to_select = it;
  }

  for (const std::uint32_t id : bev_order_) {
    const auto it_rec = bev_layers_.find(id);
    if (it_rec == bev_layers_.end() || !it_rec->second.bev) continue;
    const auto& r = it_rec->second;
    auto* it = new QTreeWidgetItem(root_bevs_);
    it->setText(0, QString::fromStdString(r.name));
    it->setText(1, QString("%1×%2").arg(r.bev->width).arg(r.bev->height));
    it->setIcon(0, makeColorSwatchIcon(Eigen::Vector3f(0.22f, 0.78f, 0.92f)));
    it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    it->setData(0, kRoleKind, static_cast<int>(LayerKind::BevStack));
    it->setData(0, kRoleId, id);
    it->setToolTip(0, QString::fromStdString(
        r.name + "\n" + r.params_summary + "\nDouble-click to open 12-channel 2D BEV Image Lab."));
    if (select_kind == LayerKind::BevStack && select_id == id) item_to_select = it;
  }

  if (item_to_select) {
    tree_scene_->setCurrentItem(item_to_select);
    selected_kind_ = select_kind;
    selected_id_ = select_id;
  }
  updating_tree_ = false;
  refreshRunGroupCombo();
  refreshActiveCloudBanner();
  refreshLayerInspector();
}

void MainWindow::refreshLayerInspector() {
  if (selected_kind_ == LayerKind::OctreeBase && store_ && store_->isOpen()) {
    stack_inspector_->setCurrentIndex(1);
    const auto& hdr = store_->header();
    std::ostringstream oss;
    oss << octree_name_ << "\n"
        << "Total Points: " << hdr.total_points << "\n"
        << "Octree Nodes: " << hdr.node_count << " (Max Depth " << hdr.max_depth << ")\n"
        << "Extent: " << fmtD(hdr.bbox_max[0] - hdr.bbox_min[0], 1) << " × "
        << fmtD(hdr.bbox_max[1] - hdr.bbox_min[1], 1) << " × "
        << fmtD(hdr.bbox_max[2] - hdr.bbox_min[2], 1) << " m";
    lbl_insp_octree_->setText(QString::fromStdString(oss.str()));
    return;
  }

  if (selected_kind_ == LayerKind::Cloud && cloud_layers_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(2);
    const auto& r = cloud_layers_.at(selected_id_);
    lbl_insp_cloud_info_->setText(QString::fromStdString(
        r.name + "  (" + std::to_string(r.vertices.size()) + " pts)\n" + r.params_summary));
    cmb_cloud_color_mode_->blockSignals(true);
    cmb_cloud_color_mode_->setCurrentIndex(r.color_mode_override + 1);
    cmb_cloud_color_mode_->blockSignals(false);
    spn_cloud_size_scale_->blockSignals(true);
    spn_cloud_size_scale_->setValue(r.point_size_scale);
    spn_cloud_size_scale_->blockSignals(false);
    btn_cloud_tint_->setIcon(makeColorSwatchIcon(r.tint));
    btn_cloud_set_active_->setEnabled(selected_id_ != active_cloud_id_);
    return;
  }

  if (selected_kind_ == LayerKind::Mesh && mesh_layers_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(3);
    const auto& r = mesh_layers_.at(selected_id_);
    lbl_insp_mesh_info_->setText(QString::fromStdString(
        r.name + "\n" + r.params_summary + "\n" +
        std::to_string(r.mesh.vertices.size()) + " verts, " +
        std::to_string(r.mesh.indices.size() / 3u) + " triangles"));
    chk_mesh_wire_->blockSignals(true);
    chk_mesh_wire_->setChecked(r.wireframe);
    chk_mesh_wire_->blockSignals(false);
    chk_mesh_solid_->blockSignals(true);
    chk_mesh_solid_->setChecked(r.use_solid_color);
    chk_mesh_solid_->blockSignals(false);
    btn_mesh_color_->setIcon(makeColorSwatchIcon(r.solid_color));
    const int op_pct = static_cast<int>(std::round(r.opacity * 100.0f));
    sld_mesh_opacity_->blockSignals(true);
    sld_mesh_opacity_->setValue(op_pct);
    sld_mesh_opacity_->blockSignals(false);
    lbl_mesh_opacity_val_->setText(QString::number(op_pct) + "%");
    return;
  }

  if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(4);
    const auto& r = plan_runs_.at(selected_id_);
    std::string info = r.name + "\n" + r.params_summary;
    if (!r.swept_summary.empty()) {
      info += "\n\n" + r.swept_summary;
    }
    lbl_insp_plan_info_->setText(QString::fromStdString(info));
    populatePlanTable(r.rows);
    bindReplayPlanRun(selected_id_);
    if (r.run_group_id != 0u) {
      refreshRunGroupCombo(r.run_group_id);
    }
    if (lbl_swept_summary_) {
      lbl_swept_summary_->setText(
          r.swept_summary.empty()
              ? trU8("Click 'Analyze Swept Volumes & Plot Intrusion -> 3D' to inspect occupied 3D volume and cloud intersections.")
              : QString::fromStdString(r.swept_summary));
    }
    return;
  }

  if (selected_kind_ == LayerKind::RoiBox && roi_boxes_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(5);
    const auto& b = roi_boxes_.at(selected_id_).visual;
    lbl_insp_roi_info_->setText(QString::fromStdString(
        roi_boxes_.at(selected_id_).name + "\nX: [" + fmtD(b.bmin.x(), 1) + ", " + fmtD(b.bmax.x(), 1) +
        "]\nY: [" + fmtD(b.bmin.y(), 1) + ", " + fmtD(b.bmax.y(), 1) +
        "]\nZ: [" + fmtD(b.bmin.z(), 1) + ", " + fmtD(b.bmax.z(), 1) + "] m"));
    return;
  }

  if (selected_kind_ == LayerKind::BevStack && bev_layers_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(6);
    const auto& r = bev_layers_.at(selected_id_);
    std::ostringstream oss;
    oss << r.name << "\n" << r.params_summary;
    if (r.bev && !r.bev->empty()) {
      oss << "\nGrid: " << r.bev->width << " × " << r.bev->height
          << " px @ " << fmtD(r.bev->gsd_m, 2) << " m/px"
          << "\nReachable: " << fmtD(r.bev->reachable_area_m2, 0) << " m², Max EDT: "
          << fmtD(r.bev->max_edt_m, 2) << " m";
      if (r.bev->has_goal) {
        oss << (r.bev->goal_reached ? "\nGoal: REACHABLE" : "\nGoal: BLOCKED");
      }
    }
    lbl_insp_bev_info_->setText(QString::fromStdString(oss.str()));
    return;
  }

  if (selected_kind_ == LayerKind::RunGroup && run_groups_.count(selected_id_)) {
    stack_inspector_->setCurrentIndex(7);
    const auto& rg = run_groups_.at(selected_id_);
    const std::size_t n_vis = countRunGroupVisuals(rg);
    std::ostringstream oss;
    oss << rg.name << " [" << rg.kind << "]\n"
        << "Linked visual layers: " << n_vis << "\n"
        << "  • Plan trajectories: " << rg.plan_ids.size() << "\n"
        << "  • Surface / Volume meshes: " << rg.mesh_ids.size() << "\n"
        << "  • Point / Intrusion clouds: " << rg.cloud_ids.size();
    if (lbl_insp_run_info_) {
      lbl_insp_run_info_->setText(QString::fromStdString(oss.str()));
    }
    refreshRunGroupCombo(selected_id_);
    return;
  }

  stack_inspector_->setCurrentIndex(0);
}

void MainWindow::onTreeSelectionChanged() {
  if (updating_tree_) return;
  auto* item = tree_scene_->currentItem();
  if (!item) {
    selected_kind_ = LayerKind::None;
    selected_id_ = 0;
    refreshLayerInspector();
    return;
  }
  selected_kind_ = static_cast<LayerKind>(item->data(0, kRoleKind).toInt());
  selected_id_ = item->data(0, kRoleId).toUInt();

  if (selected_kind_ == LayerKind::RoiBox && selected_id_ != active_roi_id_) {
    active_roi_id_ = selected_id_;
    syncRoiSpinboxesFromActiveRoi();
    syncAllRoiBoxesToViewport();
    rebuildSceneTree(LayerKind::RoiBox, active_roi_id_);
    return;
  }
  refreshLayerInspector();
}

void MainWindow::onTreeItemChanged(QTreeWidgetItem* item, int column) {
  if (updating_tree_ || !item || column != 0) return;
  const auto kind = static_cast<LayerKind>(item->data(0, kRoleKind).toInt());
  const std::uint32_t id = item->data(0, kRoleId).toUInt();
  const bool vis = (item->checkState(0) == Qt::Checked);

  if (kind == LayerKind::OctreeBase) {
    octree_visible_ = vis;
    viewport_->setShowOctree(vis);
  } else if (kind == LayerKind::RunGroup && run_groups_.count(id)) {
    setRunGroupVisibility(id, vis, 0);
  } else if (kind == LayerKind::Cloud && cloud_layers_.count(id)) {
    auto& r = cloud_layers_[id];
    r.visible = vis;
    viewport_->updateCloudLayerStyle(id, vis, r.color_mode_override, r.tint, r.point_size_scale);
    syncTreeCheckStatesFromModel();
  } else if (kind == LayerKind::Mesh && mesh_layers_.count(id)) {
    auto& r = mesh_layers_[id];
    r.visible = vis;
    viewport_->updateMeshLayerStyle(
        id, vis, r.wireframe, r.use_solid_color, r.solid_color, r.opacity);
    syncTreeCheckStatesFromModel();
  } else if (kind == LayerKind::PlanRun && plan_runs_.count(id)) {
    plan_runs_[id].visual.visible = vis;
    viewport_->setPathLayerVisible(id, vis);
    syncTreeCheckStatesFromModel();
  } else if (kind == LayerKind::RoiBox && roi_boxes_.count(id)) {
    roi_boxes_[id].visual.visible = vis;
    viewport_->upsertRoiBox(roi_boxes_[id].visual);
  }
}

void MainWindow::onTreeContextMenu(const QPoint& pos) {
  auto* item = tree_scene_->itemAt(pos);
  if (!item) return;
  tree_scene_->setCurrentItem(item);
  const auto kind = static_cast<LayerKind>(item->data(0, kRoleKind).toInt());
  if (kind == LayerKind::None) return;

  QMenu menu(this);
  menu.setToolTipsVisible(true);

  if (kind == LayerKind::Cloud) {
    auto* a_act = menu.addAction("Set as Active Processing Input");
    setHint(a_act, "Sonraki işleme/mesh/planlama adımlarının girdi kaynağı olarak bu bulut katmanını ayarlar.");
    connect(a_act, &QAction::triggered, this, &MainWindow::onSetSelectedAsActiveCloud);
    auto* a_save = menu.addAction("Save Cloud as .tkoc...");
    setHint(a_save, "Bu nokta bulutu katmanını .tkoc dosyası olarak kaydeder.");
    connect(a_save, &QAction::triggered, this, &MainWindow::onSaveSelectedCloudTkoc);
  }
  if (kind == LayerKind::Mesh) {
    auto* a_exp = menu.addAction("Export Mesh as .obj...");
    setHint(a_exp, "Seçili üçgen ağı Wavefront .obj dosyasına kaydeder.");
    connect(a_exp, &QAction::triggered, this, &MainWindow::onExportSelectedMeshObj);
  }
  if (kind == LayerKind::PlanRun) {
    auto* a_sw = menu.addAction("Analyze Swept Volumes & Plot Intrusion -> 3D");
    setHint(a_sw, "Bu plandaki kabul edilmiş rotaların 3B işgal hacmini ve nokta bulutu kesişim noktalarını hesaplayıp 3B sahneye çizer.");
    connect(a_sw, &QAction::triggered, this, [this]() {
      runSweptVolumeAuditForPlan(selected_id_);
    });
    if (plan_runs_.count(selected_id_) && plan_runs_.at(selected_id_).run_group_id != 0u) {
      const std::uint32_t gid = plan_runs_.at(selected_id_).run_group_id;
      menu.addSeparator();
      connect(menu.addAction("Show All Run Visuals"), &QAction::triggered, this, [this, gid]() {
        setRunGroupVisibility(gid, true, 0);
      });
      connect(menu.addAction("Hide All Run Visuals"), &QAction::triggered, this, [this, gid]() {
        setRunGroupVisibility(gid, false, 0);
      });
      connect(menu.addAction("Solo This Run"), &QAction::triggered, this, [this, gid]() {
        soloRunGroup(gid);
      });
    }
  }
  if (kind == LayerKind::RunGroup) {
    const std::uint32_t gid = selected_id_;
    connect(menu.addAction("Show All Visuals in Run"), &QAction::triggered, this, [this, gid]() {
      setRunGroupVisibility(gid, true, 0);
    });
    connect(menu.addAction("Hide All Visuals in Run"), &QAction::triggered, this, [this, gid]() {
      setRunGroupVisibility(gid, false, 0);
    });
    connect(menu.addAction("Solo This Run"), &QAction::triggered, this, [this, gid]() {
      soloRunGroup(gid);
    });
    menu.addSeparator();
    connect(menu.addAction("Delete Run & All Its Visuals"), &QAction::triggered, this, [this, gid]() {
      deleteRunGroupAndVisuals(gid);
    });
    menu.exec(tree_scene_->viewport()->mapToGlobal(pos));
    return;
  }
  if (kind == LayerKind::BevStack) {
    auto* a_open = menu.addAction("Open in 2D Multi-Channel BEV Lab");
    setHint(a_open, "Bu ortografik BEV yığınını 12 kanallı 2B görüntü işleme laboratuvarında açar.");
    connect(a_open, &QAction::triggered, this, &MainWindow::onOpenBevLabDialog);
    auto* a_proj = menu.addAction("Project 2D Mask -> 3D Scene");
    setHint(a_proj, "2B sürülebilir yol maskesini 3B nokta bulutu ve yüzey ağına yansıtır.");
    connect(a_proj, &QAction::triggered, this, [this]() {
      onProjectBevTo3D(selected_id_, true, true);
    });
  }
  if (kind != LayerKind::OctreeBase) {
    auto* a_dup = menu.addAction("Duplicate Layer");
    setHint(a_dup, "Katmanın bağımsız bir kopyasını oluşturur.");
    connect(a_dup, &QAction::triggered, this, &MainWindow::onDuplicateSelectedLayer);
    auto* a_ren = menu.addAction("Rename...");
    setHint(a_ren, "Katmanın adını değiştirir.");
    connect(a_ren, &QAction::triggered, this, &MainWindow::onRenameSelectedLayer);
    menu.addSeparator();
    auto* a_del = menu.addAction("Delete Layer");
    setHint(a_del, "Katmanı siler ve belleğini serbest bırakır.");
    connect(a_del, &QAction::triggered, this, &MainWindow::onDeleteSelectedLayer);
  }
  menu.exec(tree_scene_->viewport()->mapToGlobal(pos));
}

void MainWindow::onToggleTheme() {
  applyTheme(theme_mode_ == ThemeMode::LightEngineering
                 ? ThemeMode::GraphiteDark
                 : ThemeMode::LightEngineering);
}

void MainWindow::onShowQuickGuide() {
  QMessageBox::information(
      this,
      "Controls & Multi-Layer Workflow Guide",
      trU8(
          "<b>3B Kamera Kontrolleri</b><br>"
          "• Sol Sürükleme: Yörünge dönüşü (Orbit) | Sağ/Orta Sürükleme: Kaydırma (Pan)<br>"
          "• <b>F</b>: Fare imlecinin altındaki 3B noktayı kamera dönüş/yakınlaştırma merkezi (pivot) yapar (RViz tarzı)<br>"
          "• Tekerlek: Yakınlaştırma | R: Tüm harita | Shift+F: Aktif ROI | 1/2/3: İzometrik/Üst/Yan<br>"
          "• Shift + Sol Tık: Başlangıç konisi | Ctrl + Sol Tık: Hedef konisi<br><br>"
          "<b>GIMP Tarzı Araç Paleti ve Çoklu Katmanlar</b><br>"
          "• Sağdaki <b>Toolbox</b> ızgarasından bir araç seçtiğinizde alttaki <b>Tool Options</b> yalnızca o aracın parametrelerini gösterir.<br>"
          "• <b>Ctrl+Enter</b> ile seçili aracı anında çalıştırabilirsiniz.<br>"
          "• Her Mesh, Bulut, ROI ve Plan çalıştırması bağımsız bir katman olarak eklenir; sol panelden üst üste kıyaslayabilirsiniz.<br><br>"
          "<b>Panelleri Ayırma ve Geri Yerleştirme</b><br>"
          "• Panel başlığındaki <b>Pop Out</b> düğmesi paneli ayrı pencereye çıkarır; ayrılmış penceredeki mavi <b>⤓ Dock Back</b> düğmesine tıklayarak, başlığa çift tıklayarak veya <b>Ctrl+Shift+R</b> ile tek tıkla yerine geri koyabilirsiniz."));
}

void MainWindow::onShowAbout() {
  QMessageBox::about(
      this,
      "About TerraKin Point Cloud Studio",
      trU8(
          "<b>TerraKin Point Cloud Studio</b><br>"
          "Saf C++17 / Qt5 / OpenGL 3.3 Core (PCL bağımlılığı olmadan)<br><br>"
          "• QOpenGLWidget tek yüzeyli çizim mimarisi ile HiDPI ve tam ekranda piksel-doğru 3B etkileşim<br>"
          "• GIMP tarzı bağlamsal Araç Paleti + çoklu Mesh/Bulut/ROI/Plan sahne ağacı<br>"
          "• Çekirdek dışı .tkoc Octree + sınırlı LRU VRAM önbelleği + EDL"));
}

void MainWindow::onRenameSelectedLayer() {
  if (selected_kind_ == LayerKind::None || selected_kind_ == LayerKind::OctreeBase) return;
  QString cur;
  if (selected_kind_ == LayerKind::Cloud && cloud_layers_.count(selected_id_)) {
    cur = QString::fromStdString(cloud_layers_[selected_id_].name);
  } else if (selected_kind_ == LayerKind::Mesh && mesh_layers_.count(selected_id_)) {
    cur = QString::fromStdString(mesh_layers_[selected_id_].name);
  } else if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
    cur = QString::fromStdString(plan_runs_[selected_id_].name);
  } else if (selected_kind_ == LayerKind::RoiBox && roi_boxes_.count(selected_id_)) {
    cur = QString::fromStdString(roi_boxes_[selected_id_].name);
  } else if (selected_kind_ == LayerKind::BevStack && bev_layers_.count(selected_id_)) {
    cur = QString::fromStdString(bev_layers_[selected_id_].name);
  }
  bool ok = false;
  const QString next = QInputDialog::getText(
      this, "Rename Layer", "Layer name:", QLineEdit::Normal, cur, &ok);
  if (!ok || next.trimmed().isEmpty()) return;

  const std::string s = next.trimmed().toStdString();
  if (selected_kind_ == LayerKind::Cloud) cloud_layers_[selected_id_].name = s;
  else if (selected_kind_ == LayerKind::Mesh) mesh_layers_[selected_id_].name = s;
  else if (selected_kind_ == LayerKind::PlanRun) plan_runs_[selected_id_].name = s;
  else if (selected_kind_ == LayerKind::RoiBox) roi_boxes_[selected_id_].name = s;
  else if (selected_kind_ == LayerKind::BevStack) bev_layers_[selected_id_].name = s;
  rebuildSceneTree(selected_kind_, selected_id_);
}

void MainWindow::onDuplicateSelectedLayer() {
  if (selected_kind_ == LayerKind::Cloud && cloud_layers_.count(selected_id_)) {
    auto copy = cloud_layers_[selected_id_];
    copy.id = allocateLayerId();
    copy.name += " (copy)";
    copy.tint = nextDistinctColor();
    cloud_order_.push_back(copy.id);
    cloud_layers_[copy.id] = copy;
    viewport_->upsertCloudLayer(
        copy.id, copy.vertices, copy.visible, copy.color_mode_override,
        copy.tint, copy.point_size_scale);
    rebuildSceneTree(LayerKind::Cloud, copy.id);
  } else if (selected_kind_ == LayerKind::Mesh && mesh_layers_.count(selected_id_)) {
    auto copy = mesh_layers_[selected_id_];
    copy.id = allocateLayerId();
    copy.name += " (copy)";
    copy.solid_color = nextDistinctColor();
    mesh_order_.push_back(copy.id);
    mesh_layers_[copy.id] = copy;
    viewport_->upsertMeshLayer(
        copy.id, copy.mesh, copy.visible, copy.wireframe,
        copy.use_solid_color, copy.solid_color, copy.opacity);
    rebuildSceneTree(LayerKind::Mesh, copy.id);
  } else if (selected_kind_ == LayerKind::RoiBox && roi_boxes_.count(selected_id_)) {
    auto copy = roi_boxes_[selected_id_];
    copy.id = allocateLayerId();
    copy.name += " (copy)";
    copy.visual.id = copy.id;
    copy.visual.color = nextDistinctColor();
    roi_order_.push_back(copy.id);
    roi_boxes_[copy.id] = copy;
    active_roi_id_ = copy.id;
    syncAllRoiBoxesToViewport();
    rebuildSceneTree(LayerKind::RoiBox, copy.id);
  }
}

void MainWindow::onToggleSelectedVisibility() {
  auto* item = tree_scene_->currentItem();
  if (!item || !(item->flags() & Qt::ItemIsUserCheckable)) return;
  item->setCheckState(0, item->checkState(0) == Qt::Checked ? Qt::Unchecked : Qt::Checked);
}

void MainWindow::onDeleteSelectedLayer() {
  if (selected_kind_ == LayerKind::RunGroup) {
    deleteRunGroupAndVisuals(selected_id_);
    return;
  }
  if (selected_kind_ == LayerKind::Cloud) {
    viewport_->removeCloudLayer(selected_id_);
    cloud_layers_.erase(selected_id_);
    cloud_order_.erase(std::remove(cloud_order_.begin(), cloud_order_.end(), selected_id_), cloud_order_.end());
    pruneLayerFromRunGroups(LayerKind::Cloud, selected_id_);
    if (active_cloud_id_ == selected_id_) {
      active_cloud_id_ = cloud_order_.empty() ? 0u : cloud_order_.back();
    }
    if (last_rising_cloud_id_ == selected_id_) {
      last_rising_cloud_id_ = 0;
    }
    selected_kind_ = LayerKind::None;
    rebuildSceneTree();
  } else if (selected_kind_ == LayerKind::Mesh) {
    viewport_->removeMeshLayer(selected_id_);
    mesh_layers_.erase(selected_id_);
    mesh_order_.erase(std::remove(mesh_order_.begin(), mesh_order_.end(), selected_id_), mesh_order_.end());
    pruneLayerFromRunGroups(LayerKind::Mesh, selected_id_);
    selected_kind_ = LayerKind::None;
    rebuildSceneTree();
  } else if (selected_kind_ == LayerKind::PlanRun) {
    viewport_->removePathLayer(selected_id_);
    plan_runs_.erase(selected_id_);
    plan_order_.erase(std::remove(plan_order_.begin(), plan_order_.end(), selected_id_), plan_order_.end());
    pruneLayerFromRunGroups(LayerKind::PlanRun, selected_id_);
    if (active_replay_plan_id_ == selected_id_) {
      bindReplayPlanRun(plan_order_.empty() ? 0u : plan_order_.back());
    }
    selected_kind_ = LayerKind::None;
    rebuildSceneTree();
  } else if (selected_kind_ == LayerKind::RoiBox) {
    if (roi_order_.size() <= 1u) {
      appendLog("At least one 3D ROI Box must remain active.");
      return;
    }
    viewport_->removeRoiBox(selected_id_);
    roi_boxes_.erase(selected_id_);
    roi_order_.erase(std::remove(roi_order_.begin(), roi_order_.end(), selected_id_), roi_order_.end());
    if (active_roi_id_ == selected_id_) {
      active_roi_id_ = roi_order_.back();
      syncRoiSpinboxesFromActiveRoi();
      syncAllRoiBoxesToViewport();
    }
    selected_kind_ = LayerKind::None;
    rebuildSceneTree();
  } else if (selected_kind_ == LayerKind::BevStack) {
    bev_layers_.erase(selected_id_);
    bev_order_.erase(std::remove(bev_order_.begin(), bev_order_.end(), selected_id_), bev_order_.end());
    selected_kind_ = LayerKind::None;
    rebuildSceneTree();
  }
}

void MainWindow::onSetAllMeshesVisible(bool visible) {
  for (const std::uint32_t id : mesh_order_) {
    auto it = mesh_layers_.find(id);
    if (it == mesh_layers_.end()) continue;
    it->second.visible = visible;
    viewport_->updateMeshLayerStyle(
        id, visible, it->second.wireframe, it->second.use_solid_color,
        it->second.solid_color, it->second.opacity);
  }
  rebuildSceneTree();
}

void MainWindow::onClearDerivedLayers() {
  viewport_->clearCloudLayers();
  viewport_->clearMeshLayers();
  viewport_->clearPathLayers();
  cloud_layers_.clear();
  cloud_order_.clear();
  active_cloud_id_ = 0;
  last_rising_surface_.reset();
  last_nogo_map_.reset();
  last_rising_cloud_id_ = 0;
  if (viewport_) {
    viewport_->clearGroundSurfaceQuery();
  }
  if (lbl_rp_surface_status_) {
    lbl_rp_surface_status_->setText(
        trU8("No surface fitted yet — run Rising Rigid Planes above first."));
  }
  mesh_layers_.clear();
  mesh_order_.clear();
  plan_runs_.clear();
  plan_order_.clear();
  bindReplayPlanRun(0u);
  bev_layers_.clear();
  bev_order_.clear();
  run_groups_.clear();
  run_group_order_.clear();
  active_recipe_run_group_id_ = 0u;
  selected_kind_ = LayerKind::None;
  rebuildSceneTree();
  appendLog("Cleared all derived clouds, meshes, BEV stacks, run groups, and plan layers.");
}

void MainWindow::onCloudInspectorChanged() {
  if (selected_kind_ != LayerKind::Cloud || !cloud_layers_.count(selected_id_)) return;
  auto& r = cloud_layers_[selected_id_];
  r.color_mode_override = cmb_cloud_color_mode_->currentIndex() - 1;
  r.point_size_scale = static_cast<float>(spn_cloud_size_scale_->value());
  viewport_->updateCloudLayerStyle(
      r.id, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
}

void MainWindow::onPickCloudTintColor() {
  if (selected_kind_ != LayerKind::Cloud || !cloud_layers_.count(selected_id_)) return;
  auto& r = cloud_layers_[selected_id_];
  const QColor init = QColor::fromRgbF(r.tint.x(), r.tint.y(), r.tint.z());
  const QColor c = QColorDialog::getColor(init, this, "Pick Cloud Layer Tint Color");
  if (!c.isValid()) return;
  r.tint = Eigen::Vector3f(
      static_cast<float>(c.redF()), static_cast<float>(c.greenF()), static_cast<float>(c.blueF()));
  r.color_mode_override = 6;
  viewport_->updateCloudLayerStyle(
      r.id, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
  rebuildSceneTree(LayerKind::Cloud, r.id);
}

void MainWindow::onSetSelectedAsActiveCloud() {
  if (selected_kind_ != LayerKind::Cloud || !cloud_layers_.count(selected_id_)) return;
  active_cloud_id_ = selected_id_;
  rebuildSceneTree(LayerKind::Cloud, selected_id_);
  appendLog("Active processing input set to: " + cloud_layers_[selected_id_].name);
}

void MainWindow::onMeshInspectorChanged() {
  if (selected_kind_ != LayerKind::Mesh || !mesh_layers_.count(selected_id_)) return;
  auto& r = mesh_layers_[selected_id_];
  r.wireframe = chk_mesh_wire_->isChecked();
  r.use_solid_color = chk_mesh_solid_->isChecked();
  r.opacity = static_cast<float>(sld_mesh_opacity_->value()) / 100.0f;
  viewport_->updateMeshLayerStyle(
      r.id, r.visible, r.wireframe, r.use_solid_color, r.solid_color, r.opacity);
}

void MainWindow::onPickMeshColor() {
  if (selected_kind_ != LayerKind::Mesh || !mesh_layers_.count(selected_id_)) return;
  auto& r = mesh_layers_[selected_id_];
  const QColor init = QColor::fromRgbF(r.solid_color.x(), r.solid_color.y(), r.solid_color.z());
  const QColor c = QColorDialog::getColor(init, this, "Pick Surface Mesh Color");
  if (!c.isValid()) return;
  r.solid_color = Eigen::Vector3f(
      static_cast<float>(c.redF()), static_cast<float>(c.greenF()), static_cast<float>(c.blueF()));
  r.use_solid_color = true;
  viewport_->updateMeshLayerStyle(
      r.id, r.visible, r.wireframe, r.use_solid_color, r.solid_color, r.opacity);
  rebuildSceneTree(LayerKind::Mesh, r.id);
}

void MainWindow::syncRoiSpinboxesFromActiveRoi() {
  auto* r = activeRoiRecord();
  if (!r) return;
  const std::array<QDoubleSpinBox*, 6> spns = {
      spn_roi_min_x_, spn_roi_max_x_, spn_roi_min_y_,
      spn_roi_max_y_, spn_roi_min_z_, spn_roi_max_z_};
  for (auto* s : spns) s->blockSignals(true);
  spn_roi_min_x_->setValue(r->visual.bmin.x());
  spn_roi_max_x_->setValue(r->visual.bmax.x());
  spn_roi_min_y_->setValue(r->visual.bmin.y());
  spn_roi_max_y_->setValue(r->visual.bmax.y());
  spn_roi_min_z_->setValue(r->visual.bmin.z());
  spn_roi_max_z_->setValue(r->visual.bmax.z());
  for (auto* s : spns) s->blockSignals(false);
}

void MainWindow::syncAllRoiBoxesToViewport() {
  for (const std::uint32_t id : roi_order_) {
    auto it = roi_boxes_.find(id);
    if (it == roi_boxes_.end()) continue;
    it->second.visual.active = (id == active_roi_id_);
    viewport_->upsertRoiBox(it->second.visual);
  }
}

void MainWindow::onAddRoiBox() {
  RoiBoxRecord roi;
  roi.id = allocateLayerId();
  roi.name = "ROI Box #" + std::to_string(roi_order_.size() + 1u);
  roi.visual.id = roi.id;
  roi.visual.visible = true;
  roi.visual.active = true;
  roi.visual.color = nextDistinctColor();

  if (auto* cur = activeRoiRecord()) {
    const Eigen::Vector3f shift(15.0f, 15.0f, 0.0f);
    roi.visual.bmin = cur->visual.bmin + shift;
    roi.visual.bmax = cur->visual.bmax + shift;
  } else {
    roi.visual.bmin = Eigen::Vector3f(0.0f, 0.0f, -2.0f);
    roi.visual.bmax = Eigen::Vector3f(60.0f, 60.0f, 35.0f);
  }
  roi_order_.push_back(roi.id);
  roi_boxes_[roi.id] = roi;
  active_roi_id_ = roi.id;
  syncRoiSpinboxesFromActiveRoi();
  syncAllRoiBoxesToViewport();
  rebuildSceneTree(LayerKind::RoiBox, roi.id);
  appendLog("Added new 3D ROI box: " + roi.name);
}

void MainWindow::onRoiSpinChanged() {
  auto* r = activeRoiRecord();
  if (!r) return;
  const Eigen::Vector3f bmin(
      static_cast<float>(spn_roi_min_x_->value()),
      static_cast<float>(spn_roi_min_y_->value()),
      static_cast<float>(spn_roi_min_z_->value()));
  const Eigen::Vector3f bmax(
      static_cast<float>(spn_roi_max_x_->value()),
      static_cast<float>(spn_roi_max_y_->value()),
      static_cast<float>(spn_roi_max_z_->value()));
  r->visual.bmin = bmin.cwiseMin(bmax);
  r->visual.bmax = bmin.cwiseMax(bmax);
  viewport_->upsertRoiBox(r->visual);
}

void MainWindow::onFitRoiToCloud() {
  if (!store_ || !store_->isOpen()) return;
  auto* r = activeRoiRecord();
  if (!r) return;
  const auto& hdr = store_->header();
  r->visual.bmin = Eigen::Vector3f(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2]);
  r->visual.bmax = Eigen::Vector3f(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2]);
  syncRoiSpinboxesFromActiveRoi();
  syncAllRoiBoxesToViewport();
  rebuildSceneTree();
}

void MainWindow::centerRoiBox(double span_xy) {
  if (!store_ || !store_->isOpen()) return;
  auto* r = activeRoiRecord();
  if (!r) return;
  const auto& hdr = store_->header();
  const float half = static_cast<float>(std::max(5.0, 0.5 * span_xy));
  const float cx = 0.5f * (hdr.bbox_min[0] + hdr.bbox_max[0]);
  const float cy = 0.5f * (hdr.bbox_min[1] + hdr.bbox_max[1]);
  r->visual.bmin = Eigen::Vector3f(cx - half, cy - half, hdr.bbox_min[2]);
  r->visual.bmax = Eigen::Vector3f(cx + half, cy + half, hdr.bbox_max[2]);
  syncRoiSpinboxesFromActiveRoi();
  syncAllRoiBoxesToViewport();
  viewport_->focusCameraOnBox(r->visual.bmin, r->visual.bmax);
  rebuildSceneTree();
}

void MainWindow::onCenterRoi80m() {
  centerRoiBox(80.0);
}

bool MainWindow::openFile(const std::string& path) {
  if (!std::filesystem::exists(path)) {
    appendLog("File does not exist: " + path);
    return false;
  }
  const std::string ext = QFileInfo(QString::fromStdString(path)).suffix().toLower().toStdString();

  if (ext == "tkoc") {
    auto s = std::make_shared<OctreeStore>();
    if (!s->open(path)) {
      appendLog("Failed to open .tkoc file: " + path);
      return false;
    }
    store_ = s;
    octree_visible_ = true;
    octree_name_ = QFileInfo(QString::fromStdString(path)).fileName().toStdString();
    last_rising_surface_.reset();
    last_nogo_map_.reset();
    viewport_->clearGroundSurfaceQuery();
    viewport_->setOctreeStore(store_);
    viewport_->setShowOctree(true);

    if (auto* r = activeRoiRecord()) {
      const auto& hdr = store_->header();
      r->visual.bmin = Eigen::Vector3f(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2]);
      r->visual.bmax = Eigen::Vector3f(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2]);
      syncRoiSpinboxesFromActiveRoi();
      syncAllRoiBoxesToViewport();
    }
    rebuildSceneTree(LayerKind::OctreeBase, 0u);
    recordRecentFile(path);
    appendLog("Opened out-of-core Octree: " + path +
              " (" + std::to_string(store_->header().total_points) + " pts, " +
              std::to_string(store_->header().node_count) + " nodes).");
    return true;
  }

  if (ext == "ply") {
    const std::string out_tkoc = path + ".tkoc";
    launchWorker("Indexing .ply into .tkoc Octree (C++17)...", [this, path, out_tkoc]() {
      const bool ok = OctreeStore::buildFromPly(path, out_tkoc);
      QMetaObject::invokeMethod(this, [this, ok, out_tkoc]() {
        if (ok) openFile(out_tkoc);
        else appendLog("Failed indexing .ply file.");
      }, Qt::QueuedConnection);
    });
    return true;
  }

  if (ext == "tkpc") {
    const std::string out_tkoc = path + ".tkoc";
    launchWorker("Indexing .tkpc into .tkoc Octree...", [this, path, out_tkoc]() {
      const bool ok = OctreeStore::buildFromTkpc(path, out_tkoc);
      QMetaObject::invokeMethod(this, [this, ok, out_tkoc]() {
        if (ok) openFile(out_tkoc);
        else appendLog("Failed indexing .tkpc file.");
      }, Qt::QueuedConnection);
    });
    return true;
  }

  if (ext == "laz" || ext == "las") {
    const std::string out_tkoc = path + ".tkoc";
    const std::string root = defaultProjectRoot();
    const std::string py_venv = root + "/code/.venv/bin/python3";
    const std::string py_exe = std::filesystem::exists(py_venv) ? py_venv : "python3";
    const std::string script = root + "/code/scripts/laz_to_tkoc.py";
    if (!std::filesystem::exists(script)) {
      appendLog("Converter script not found: " + script);
      return false;
    }
    launchWorker("Converting LAZ/LAS to .tkoc Octree...", [this, py_exe, script, path, out_tkoc]() {
      QProcess proc;
      proc.start(
          QString::fromStdString(py_exe),
          {QString::fromStdString(script), QString::fromStdString(path),
           "--out", QString::fromStdString(out_tkoc),
           "--z-clip-low", "0.2", "--z-clip-high", "99.95"});
      proc.waitForFinished(-1);
      const bool ok = (proc.exitStatus() == QProcess::NormalExit && proc.exitCode() == 0);
      const std::string log_out = proc.readAllStandardOutput().toStdString() +
                                  proc.readAllStandardError().toStdString();
      QMetaObject::invokeMethod(this, [this, ok, out_tkoc, log_out]() {
        if (!log_out.empty()) appendLog(log_out);
        if (ok) openFile(out_tkoc);
        else appendLog("LAZ/LAS conversion failed.");
      }, Qt::QueuedConnection);
    });
    return true;
  }

  appendLog("Unsupported extension: ." + ext);
  return false;
}

void MainWindow::onOpenFileDialog() {
  std::string dir = defaultProjectRoot() + "/data";
  if (!session_state_.recent_files.empty()) {
    const std::filesystem::path rp(session_state_.recent_files.front());
    if (const auto parent = rp.parent_path(); !parent.empty() && std::filesystem::exists(parent)) {
      dir = parent.string();
    }
  }
  const QString start_dir = QString::fromStdString(dir);
  const QString f = QFileDialog::getOpenFileName(
      this, "Open Point Cloud", start_dir,
      "Point Clouds (*.tkoc *.ply *.tkpc *.laz *.las);;All Files (*)");
  if (!f.isEmpty()) openFile(f.toStdString());
}

void MainWindow::onSaveSelectedCloudTkoc() {
  const CloudLayerRecord* target = nullptr;
  if (selected_kind_ == LayerKind::Cloud && cloud_layers_.count(selected_id_)) {
    target = &cloud_layers_.at(selected_id_);
  } else {
    target = activeCloudLayer();
  }
  if (!target || target->vertices.empty()) {
    QMessageBox::information(this, "Save .tkoc", "Select or extract a point cloud layer first.");
    return;
  }
  const QString f = QFileDialog::getSaveFileName(
      this, "Save Cloud Layer as .tkoc", "cloud_layer.tkoc", "TerraKin Octree (*.tkoc)");
  if (f.isEmpty()) return;

  const auto copy = target->vertices;
  const double ox = (store_ && store_->isOpen()) ? store_->header().origin_x : 0.0;
  const double oy = (store_ && store_->isOpen()) ? store_->header().origin_y : 0.0;
  const double oz = (store_ && store_->isOpen()) ? store_->header().origin_z : 0.0;
  const std::string out_path = f.toStdString();

  launchWorker("Saving .tkoc...", [this, copy, ox, oy, oz, out_path]() {
    const bool ok = OctreeStore::buildFromVertices(copy, out_path, ox, oy, oz);
    QMetaObject::invokeMethod(this, [this, ok, out_path]() {
      appendLog(ok ? ("Saved .tkoc: " + out_path) : ("Failed saving: " + out_path));
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onExportSelectedMeshObj() {
  const MeshLayerRecord* target = nullptr;
  if (selected_kind_ == LayerKind::Mesh && mesh_layers_.count(selected_id_)) {
    target = &mesh_layers_.at(selected_id_);
  } else if (!mesh_order_.empty()) {
    target = &mesh_layers_.at(mesh_order_.back());
  }
  if (!target || target->mesh.indices.empty()) {
    QMessageBox::information(this, "Export OBJ", "No reconstructed surface mesh available yet.");
    return;
  }
  const QString f = QFileDialog::getSaveFileName(
      this, "Export Mesh Layer (.obj)", "surface_mesh.obj", "Wavefront OBJ (*.obj)");
  if (f.isEmpty()) return;
  const bool ok = saveMeshObj(target->mesh, f.toStdString());
  appendLog(ok ? ("Exported OBJ (" + target->name + "): " + f.toStdString())
               : "Failed to export OBJ.");
}

void MainWindow::onSaveScreenshot() {
  const QString f = QFileDialog::getSaveFileName(
      this, "Save Screenshot", "tkp_studio_view.png", "PNG Image (*.png)");
  if (f.isEmpty()) return;
  const bool ok = viewport_->grabFramebuffer().save(f);
  appendLog(ok ? ("Saved screenshot: " + f.toStdString()) : "Failed saving screenshot.");
}

void MainWindow::onExtractRoi() {
  if (!store_ || !store_->isOpen()) {
    appendLog("Open a .tkoc cloud before extracting a 3D ROI.");
    return;
  }
  auto* roi = activeRoiRecord();
  if (!roi) return;

  const Eigen::Vector3f rmin = roi->visual.bmin;
  const Eigen::Vector3f rmax = roi->visual.bmax;
  const std::string rname = roi->name;
  const std::size_t cap = static_cast<std::size_t>(spn_roi_max_pts_->value());
  auto s = store_;

  launchWorker("Extracting 3D ROI from out-of-core Octree...",
               [this, s, rmin, rmax, rname, cap]() {
    const auto t0 = std::chrono::steady_clock::now();
    auto pts = s->extractRoiVertices(rmin, rmax, cap);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this, [this, pts = std::move(pts), rmin, rmax, rname, ms]() mutable {
      if (pts.empty()) {
        appendLog("ROI extraction returned 0 points.");
        return;
      }
      CloudLayerRecord rec;
      rec.id = allocateLayerId();
      rec.name = "Cloud #" + std::to_string(cloud_order_.size() + 1u) + " (" + rname + ")";
      rec.params_summary = "Extracted from " + rname + " [" +
                           fmtD(rmin.x(), 1) + ".." + fmtD(rmax.x(), 1) + ", " +
                           fmtD(rmin.y(), 1) + ".." + fmtD(rmax.y(), 1) + "] in " +
                           fmtD(ms, 1) + " ms";
      rec.vertices = std::move(pts);
      rec.visible = true;
      rec.color_mode_override = -1;
      rec.tint = nextDistinctColor();
      rec.point_size_scale = 1.0f;

      cloud_order_.push_back(rec.id);
      cloud_layers_[rec.id] = std::move(rec);
      active_cloud_id_ = cloud_order_.back();
      if (recipe_running_ && active_recipe_node_id_ > 0) {
        recipe_bus_.clouds[{active_recipe_node_id_, "cloud"}] = active_cloud_id_;
        registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, active_cloud_id_);
      }

      const auto& added = cloud_layers_.at(active_cloud_id_);
      viewport_->upsertCloudLayer(
          added.id, added.vertices, added.visible, added.color_mode_override,
          added.tint, added.point_size_scale);
      if (cloud_order_.size() == 1u) {
        octree_visible_ = false;
        viewport_->setShowOctree(false);
      }
      rebuildSceneTree(LayerKind::Cloud, added.id);
      appendLog("Created " + added.name + " (" + std::to_string(added.vertices.size()) +
                " pts, " + fmtD(ms, 1) + " ms).");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunVoxelization() {
  const CloudLayerRecord* src = nullptr;
  if (recipe_step_override_.active && recipe_step_override_.cloud_id != 0u &&
      cloud_layers_.count(recipe_step_override_.cloud_id)) {
    src = &cloud_layers_.at(recipe_step_override_.cloud_id);
  } else {
    src = activeCloudLayer();
  }
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const float vsize = static_cast<float>(spn_voxel_size_->value());
  const VoxelMode mode =
      (cmb_voxel_mode_->currentIndex() == 1) ? VoxelMode::LowestZ : VoxelMode::Centroid;
  const std::string mode_str = (mode == VoxelMode::LowestZ) ? "LowestZ" : "Centroid";
  const bool keep_prev = chk_keep_previous_->isChecked() || recipe_step_override_.active;
  const auto input = src->vertices;
  const std::uint32_t src_id = src->id;
  const std::string src_name = src->name;

  launchWorker("Running C++17 Voxel Downsampling...",
               [this, input, vsize, mode, mode_str, keep_prev, src_id, src_name]() {
    const auto t0 = std::chrono::steady_clock::now();
    auto res = voxelDownsample(input, vsize, mode);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this,
        [this, res = std::move(res), orig = input.size(), vsize, mode_str, keep_prev,
         src_id, src_name, ms]() mutable {
      if (keep_prev || !cloud_layers_.count(src_id)) {
        CloudLayerRecord rec;
        rec.id = allocateLayerId();
        rec.name = "Voxel " + fmtD(vsize, 2) + "m (" + mode_str + ")";
        rec.params_summary = "Source: " + src_name + " | v=" + fmtD(vsize, 2) +
                             "m, " + mode_str + " (" + fmtD(ms, 1) + " ms)";
        rec.vertices = std::move(res);
        rec.visible = true;
        rec.color_mode_override = -1;
        rec.tint = nextDistinctColor();
        rec.point_size_scale = 1.2f;
        cloud_order_.push_back(rec.id);
        cloud_layers_[rec.id] = std::move(rec);
        const std::uint32_t nid = cloud_order_.back();
        active_cloud_id_ = nid;
        if (recipe_running_ && active_recipe_node_id_ > 0) {
          recipe_bus_.clouds[{active_recipe_node_id_, "cloud"}] = nid;
          registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, nid);
        }
        const auto& added = cloud_layers_.at(nid);
        viewport_->upsertCloudLayer(
            added.id, added.vertices, added.visible, added.color_mode_override,
            added.tint, added.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, nid);
        appendLog("Created '" + added.name + "': " + std::to_string(orig) + " -> " +
                  std::to_string(added.vertices.size()) + " pts (" + fmtD(ms, 1) + " ms).");
      } else {
        auto& r = cloud_layers_[src_id];
        r.vertices = std::move(res);
        if (recipe_running_ && active_recipe_node_id_ > 0) {
          recipe_bus_.clouds[{active_recipe_node_id_, "cloud"}] = src_id;
        }
        viewport_->upsertCloudLayer(
            r.id, r.vertices, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, src_id);
        appendLog("Updated '" + r.name + "' in-place: " + std::to_string(orig) + " -> " +
                  std::to_string(r.vertices.size()) + " pts (" + fmtD(ms, 1) + " ms).");
      }
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunNormalEstimation() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const float rad = static_cast<float>(spn_normal_radius_->value());
  const bool lmeds = chk_normal_lmeds_->isChecked();
  const bool keep_prev = chk_keep_previous_->isChecked();
  auto cloud = src->vertices;
  const std::uint32_t src_id = src->id;
  const std::string src_name = src->name;

  launchWorker("Estimating 3D Surface Normals (OpenMP)...",
               [this, cloud = std::move(cloud), rad, lmeds, keep_prev, src_id, src_name]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    estimateNormals3D(cloud, rad, lmeds);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this,
        [this, cloud = std::move(cloud), rad, lmeds, keep_prev, src_id, src_name, ms]() mutable {
      const std::string tag = "Normals r=" + fmtD(rad, 2) + "m" + (lmeds ? " LMedS" : " PCA");
      if (keep_prev || !cloud_layers_.count(src_id)) {
        CloudLayerRecord rec;
        rec.id = allocateLayerId();
        rec.name = tag;
        rec.params_summary = "Source: " + src_name + " | " + tag + " (" + fmtD(ms, 1) + " ms)";
        rec.vertices = std::move(cloud);
        rec.visible = true;
        rec.color_mode_override = 2;
        rec.tint = nextDistinctColor();
        cloud_order_.push_back(rec.id);
        cloud_layers_[rec.id] = std::move(rec);
        active_cloud_id_ = cloud_order_.back();
        const auto& added = cloud_layers_.at(active_cloud_id_);
        viewport_->upsertCloudLayer(
            added.id, added.vertices, added.visible, added.color_mode_override,
            added.tint, added.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, added.id);
      } else {
        auto& r = cloud_layers_[src_id];
        r.vertices = std::move(cloud);
        r.color_mode_override = 2;
        viewport_->upsertCloudLayer(
            r.id, r.vertices, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, src_id);
      }
      appendLog(tag + " completed in " + fmtD(ms, 1) + " ms.");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunGroundSegmentation() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const double res = spn_ground_res_->value();
  const bool roofs = chk_ground_roofs_->isChecked();
  const bool keep_prev = chk_keep_previous_->isChecked();
  auto cloud = src->vertices;
  const std::uint32_t src_id = src->id;
  const std::string src_name = src->name;

  launchWorker("Segmenting Ground / Canopy / Obstacles...",
               [this, cloud = std::move(cloud), res, roofs, keep_prev, src_id, src_name]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    segmentGroundAndObstacles(cloud, res, roofs);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this,
        [this, cloud = std::move(cloud), res, roofs, keep_prev, src_id, src_name, ms]() mutable {
      const std::string tag = "GroundSeg r=" + fmtD(res, 2) + "m" + (roofs ? " +Roofs" : "");
      if (keep_prev || !cloud_layers_.count(src_id)) {
        CloudLayerRecord rec;
        rec.id = allocateLayerId();
        rec.name = tag;
        rec.params_summary = "Source: " + src_name + " | " + tag + " (" + fmtD(ms, 1) + " ms)";
        rec.vertices = std::move(cloud);
        rec.visible = true;
        rec.color_mode_override = 5;
        rec.tint = nextDistinctColor();
        cloud_order_.push_back(rec.id);
        cloud_layers_[rec.id] = std::move(rec);
        const std::uint32_t nid = cloud_order_.back();
        const auto& added = cloud_layers_.at(nid);
        viewport_->upsertCloudLayer(
            added.id, added.vertices, added.visible, added.color_mode_override,
            added.tint, added.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, nid);
      } else {
        auto& r = cloud_layers_[src_id];
        r.vertices = std::move(cloud);
        r.color_mode_override = 5;
        viewport_->upsertCloudLayer(
            r.id, r.vertices, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, src_id);
      }
      appendLog(tag + " completed in " + fmtD(ms, 1) + " ms.");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunRansacPlanes() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const float dist = static_cast<float>(spn_ransac_dist_->value());
  const int max_p = spn_ransac_planes_->value();
  const bool keep_prev = chk_keep_previous_->isChecked();
  auto cloud = src->vertices;
  const std::uint32_t src_id = src->id;
  const std::string src_name = src->name;

  launchWorker("Running Multi-Plane RANSAC...",
               [this, cloud = std::move(cloud), dist, max_p, keep_prev, src_id, src_name]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_planes = segmentRansacPlanes(cloud, dist, max_p);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this,
        [this, cloud = std::move(cloud), dist, n_planes, keep_prev, src_id, src_name, ms]() mutable {
      const std::string tag =
          "RANSAC d=" + fmtD(dist, 2) + "m (" + std::to_string(n_planes) + " planes)";
      if (keep_prev || !cloud_layers_.count(src_id)) {
        CloudLayerRecord rec;
        rec.id = allocateLayerId();
        rec.name = tag;
        rec.params_summary = "Source: " + src_name + " | " + tag + " (" + fmtD(ms, 1) + " ms)";
        rec.vertices = std::move(cloud);
        rec.visible = true;
        rec.color_mode_override = 5;
        rec.tint = nextDistinctColor();
        cloud_order_.push_back(rec.id);
        cloud_layers_[rec.id] = std::move(rec);
        const std::uint32_t nid = cloud_order_.back();
        const auto& added = cloud_layers_.at(nid);
        viewport_->upsertCloudLayer(
            added.id, added.vertices, added.visible, added.color_mode_override,
            added.tint, added.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, nid);
      } else {
        auto& r = cloud_layers_[src_id];
        r.vertices = std::move(cloud);
        r.color_mode_override = 5;
        viewport_->upsertCloudLayer(
            r.id, r.vertices, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, src_id);
      }
      appendLog(tag + " completed in " + fmtD(ms, 1) + " ms.");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunEuclideanClustering() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const float tol = static_cast<float>(spn_cluster_tol_->value());
  const std::size_t min_sz = static_cast<std::size_t>(spn_cluster_min_->value());
  const bool obs_only = chk_cluster_obs_only_->isChecked();
  const bool keep_prev = chk_keep_previous_->isChecked();
  auto cloud = src->vertices;
  const std::uint32_t src_id = src->id;
  const std::string src_name = src->name;

  launchWorker("Running Spatial-Hash Euclidean Clustering...",
               [this, cloud = std::move(cloud), tol, min_sz, obs_only,
                keep_prev, src_id, src_name]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_clusters = segmentEuclideanClusters(cloud, tol, min_sz, obs_only);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this,
        [this, cloud = std::move(cloud), tol, n_clusters, keep_prev, src_id, src_name, ms]() mutable {
      const std::string tag =
          "Clusters tol=" + fmtD(tol, 2) + "m (" + std::to_string(n_clusters) + ")";
      if (keep_prev || !cloud_layers_.count(src_id)) {
        CloudLayerRecord rec;
        rec.id = allocateLayerId();
        rec.name = tag;
        rec.params_summary = "Source: " + src_name + " | " + tag + " (" + fmtD(ms, 1) + " ms)";
        rec.vertices = std::move(cloud);
        rec.visible = true;
        rec.color_mode_override = 5;
        rec.tint = nextDistinctColor();
        cloud_order_.push_back(rec.id);
        cloud_layers_[rec.id] = std::move(rec);
        const std::uint32_t nid = cloud_order_.back();
        const auto& added = cloud_layers_.at(nid);
        viewport_->upsertCloudLayer(
            added.id, added.vertices, added.visible, added.color_mode_override,
            added.tint, added.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, nid);
      } else {
        auto& r = cloud_layers_[src_id];
        r.vertices = std::move(cloud);
        r.color_mode_override = 5;
        viewport_->upsertCloudLayer(
            r.id, r.vertices, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
        rebuildSceneTree(LayerKind::Cloud, src_id);
      }
      appendLog(tag + " completed in " + fmtD(ms, 1) + " ms.");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunRisingRigidPlanes() {
  RisingPlaneOptions opts;
  opts.num_scales = spn_rp_scales_->value();
  opts.tile_size_m = static_cast<float>(spn_rp_tile_->value());
  opts.overlap_ratio = static_cast<float>(spn_rp_overlap_->value()) * 0.01f;
  opts.subcell_size_m = static_cast<float>(spn_rp_subcell_->value());
  opts.upward_lift_ratio = static_cast<float>(spn_rp_lift_->value());
  opts.max_slope_deg = static_cast<float>(spn_rp_max_slope_->value());
  opts.ground_band_m = static_cast<float>(spn_rp_gband_->value());
  opts.canopy_height_m = static_cast<float>(spn_rp_canopy_->value());
  opts.raw_point_polish = chk_rp_raw_polish_->isChecked();
  opts.recenter_ground_mode = chk_rp_recenter_ ? chk_rp_recenter_->isChecked() : true;
  opts.bridge_elevated_tiles = chk_rp_bridge_->isChecked();
  opts.scalar_is_height = true;

  const bool add_tile_mesh = chk_rp_tile_mesh_->isChecked();
  const bool add_ground_mesh = chk_rp_ground_mesh_->isChecked();
  const bool height_color = chk_rp_height_color_->isChecked();
  const bool keep_prev = chk_keep_previous_->isChecked() || recipe_step_override_.active;

  std::vector<OctreeVertex> src_pts;
  std::uint32_t src_id = 0;
  std::string src_name;
  bool need_extract = false;
  Eigen::Vector3f roi_min = Eigen::Vector3f::Zero();
  Eigen::Vector3f roi_max = Eigen::Vector3f::Zero();
  std::size_t roi_cap = spn_roi_max_pts_ ? static_cast<std::size_t>(spn_roi_max_pts_->value()) : 2500000u;
  roi_cap = std::max<std::size_t>(roi_cap, 2500000u);

  const CloudLayerRecord* forced_cloud =
      (recipe_step_override_.active && recipe_step_override_.cloud_id != 0u &&
       cloud_layers_.count(recipe_step_override_.cloud_id))
          ? &cloud_layers_.at(recipe_step_override_.cloud_id)
          : nullptr;
  if (forced_cloud != nullptr && !forced_cloud->vertices.empty()) {
    src_pts = forced_cloud->vertices;
    src_id = forced_cloud->id;
    src_name = forced_cloud->name;
  } else if (const auto* ac = activeCloudLayer(); ac != nullptr && !ac->vertices.empty()) {
    src_pts = ac->vertices;
    src_id = ac->id;
    src_name = ac->name;
  } else if (store_ && store_->isOpen()) {
    need_extract = true;
    if (auto* r = activeRoiRecord()) {
      roi_min = r->visual.bmin;
      roi_max = r->visual.bmax;
      src_name = r->name;
    } else {
      const auto& hdr = store_->header();
      roi_min = Eigen::Vector3f(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2]);
      roi_max = Eigen::Vector3f(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2]);
      src_name = octree_name_;
    }
  } else {
    appendLog("Open a .tkoc/.ply cloud or generate a synthetic city before running Rising Rigid Planes.");
    return;
  }

  auto s = store_;
  launchWorker(
      "Running Scale-Space Rising Rigid Support Planes (OpenMP)...",
      [this, src_pts = std::move(src_pts), src_id, src_name, need_extract, s,
       roi_min, roi_max, roi_cap, opts, add_tile_mesh, add_ground_mesh,
       height_color, keep_prev]() mutable {
        const auto t0 = std::chrono::steady_clock::now();
        if (need_extract && s && s->isOpen()) {
          src_pts = s->extractRoiVertices(roi_min, roi_max, roi_cap);
        }
        const RisingPlaneResult rres = segmentRisingRigidPlanes(src_pts, opts);
        TriangleMesh tile_mesh;
        TriangleMesh ground_mesh;
        if (add_tile_mesh) {
          tile_mesh = buildRisingTilePlanesMesh(rres, 0.06f);
        }
        if (add_ground_mesh) {
          ground_mesh = buildRisingBlendedGroundMesh(
              rres, std::max(0.50f, opts.subcell_size_m * 1.5f));
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();

        QMetaObject::invokeMethod(
            this,
            [this, src_pts = std::move(src_pts), tile_mesh = std::move(tile_mesh),
             ground_mesh = std::move(ground_mesh), rres = std::move(rres), opts, src_id, src_name,
             add_tile_mesh, add_ground_mesh, height_color, keep_prev, ms]() mutable {
              if (src_pts.empty() || rres.valid_tiles == 0u) {
                appendLog("Rising Rigid Support Planes produced 0 valid tiles.");
                return;
              }

              const std::string tag =
                  "RisingPlane S" + std::to_string(opts.num_scales) +
                  " L=" + fmtD(opts.tile_size_m, 1) + "m h=" + fmtD(opts.subcell_size_m, 2) + "m";
              const std::string summary =
                  "Source: " + src_name + " | S=" + std::to_string(opts.num_scales) +
                  ", L=" + fmtD(opts.tile_size_m, 1) + "m, ov=" +
                  fmtD(opts.overlap_ratio * 100.0, 0) + "%, tiles=" +
                  std::to_string(rres.valid_tiles) + " (bridged=" +
                  std::to_string(rres.bridged_tiles) + ", rawPol=" +
                  std::to_string(rres.raw_polished_tiles) + ") (" + fmtD(ms, 1) + " ms)";

              std::uint32_t out_cid = src_id;
              if (keep_prev || src_id == 0u || !cloud_layers_.count(src_id)) {
                CloudLayerRecord rec;
                rec.id = allocateLayerId();
                rec.name = tag;
                rec.params_summary = summary;
                rec.vertices = std::move(src_pts);
                rec.visible = true;
                rec.color_mode_override = height_color ? 4 : 5;
                rec.tint = nextDistinctColor();
                cloud_order_.push_back(rec.id);
                cloud_layers_[rec.id] = std::move(rec);
                out_cid = cloud_order_.back();
                active_cloud_id_ = out_cid;
                const auto& added = cloud_layers_.at(out_cid);
                viewport_->upsertCloudLayer(
                    added.id, added.vertices, added.visible, added.color_mode_override,
                    added.tint, added.point_size_scale);
              } else {
                auto& r = cloud_layers_[src_id];
                r.vertices = std::move(src_pts);
                r.params_summary = summary;
                r.color_mode_override = height_color ? 4 : 5;
                viewport_->upsertCloudLayer(
                    r.id, r.vertices, r.visible, r.color_mode_override,
                    r.tint, r.point_size_scale);
              }

              std::uint32_t rp_tile_mid = 0u;
              if (add_tile_mesh && !tile_mesh.indices.empty()) {
                MeshLayerRecord mrec;
                mrec.id = allocateLayerId();
                mrec.name = "RigidTiles " + fmtD(opts.tile_size_m, 1) + "m (S" +
                            std::to_string(opts.num_scales) + ")";
                mrec.params_summary = "Per-tile tilted rigid support planes | slope color (" +
                                      std::to_string(rres.valid_tiles) + " tiles)";
                mrec.mesh = std::move(tile_mesh);
                mrec.visible = true;
                mrec.wireframe = false;
                mrec.use_solid_color = false;  // Per-tile slope color ramp (emerald -> amber -> crimson, bridged cyan)
                mrec.solid_color = Eigen::Vector3f(0.18f, 0.78f, 0.46f);
                mrec.opacity = 0.58f;
                mesh_order_.push_back(mrec.id);
                mesh_layers_[mrec.id] = std::move(mrec);
                rp_tile_mid = mesh_order_.back();
                const auto& added_m = mesh_layers_.at(rp_tile_mid);
                viewport_->upsertMeshLayer(
                    added_m.id, added_m.mesh, added_m.visible, added_m.wireframe,
                    added_m.use_solid_color, added_m.solid_color, added_m.opacity);
              }

              std::uint32_t rp_ground_mid = 0u;
              if (add_ground_mesh && !ground_mesh.indices.empty()) {
                MeshLayerRecord mrec;
                mrec.id = allocateLayerId();
                mrec.name = "BlendedGround " + fmtD(opts.tile_size_m, 1) + "m (S" +
                            std::to_string(opts.num_scales) + ")";
                mrec.params_summary = "C1 blended continuous ground surface from overlapping rigid planes";
                mrec.mesh = std::move(ground_mesh);
                mrec.visible = true;
                mrec.wireframe = false;
                mrec.use_solid_color = false;
                mrec.solid_color = Eigen::Vector3f(0.24f, 0.76f, 0.54f);
                mrec.opacity = 0.76f;
                mesh_order_.push_back(mrec.id);
                mesh_layers_[mrec.id] = std::move(mrec);
                rp_ground_mid = mesh_order_.back();
                const auto& added_m = mesh_layers_.at(rp_ground_mid);
                viewport_->upsertMeshLayer(
                    added_m.id, added_m.mesh, added_m.visible, added_m.wireframe,
                    added_m.use_solid_color, added_m.solid_color, added_m.opacity);
              }

              const std::uint32_t rp_rg = createRunGroup(tag, "RisingPlanes");
              registerLayerInRunGroup(rp_rg, LayerKind::Cloud, out_cid);
              if (rp_tile_mid != 0u) registerLayerInRunGroup(rp_rg, LayerKind::Mesh, rp_tile_mid);
              if (rp_ground_mid != 0u) registerLayerInRunGroup(rp_rg, LayerKind::Mesh, rp_ground_mid);
              if (active_recipe_run_group_id_ != 0u) {
                registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, out_cid);
                if (rp_tile_mid != 0u) registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Mesh, rp_tile_mid);
                if (rp_ground_mid != 0u) registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Mesh, rp_ground_mid);
              }
              refreshRunGroupCombo(rp_rg);

              last_rising_surface_ = std::make_shared<RisingPlaneResult>(std::move(rres));
              last_nogo_map_.reset();
              const auto& surf = *last_rising_surface_;
              last_rising_cloud_id_ = out_cid;
              if (viewport_) {
                float sz_min = std::numeric_limits<float>::infinity();
                float sz_max = -std::numeric_limits<float>::infinity();
                for (const auto& t : surf.tiles) {
                  if (!t.valid) continue;
                  const float zc = static_cast<float>(t.c);
                  const float dz = static_cast<float>(
                      (std::abs(t.a) + std::abs(t.b)) * t.half_size);
                  sz_min = std::min(sz_min, zc - dz);
                  sz_max = std::max(sz_max, zc + dz);
                }
                if (std::isfinite(sz_min) && std::isfinite(sz_max)) {
                  const float x0 = static_cast<float>(surf.grid_x0);
                  const float y0 = static_cast<float>(surf.grid_y0);
                  const float x1 = static_cast<float>(
                      surf.grid_x0 + std::max(0, surf.tiles_x - 1) * surf.stride_m + surf.tile_size_m);
                  const float y1 = static_cast<float>(
                      surf.grid_y0 + std::max(0, surf.tiles_y - 1) * surf.stride_m + surf.tile_size_m);
                  viewport_->setGroundSurfaceQuery(
                      [s = last_rising_surface_](double wx, double wy, double& out_z) -> bool {
                        Eigen::Vector3d n;
                        return s && s->evaluateGround(wx, wy, out_z, n) && std::isfinite(out_z);
                      },
                      Eigen::Vector3f(x0, y0, sz_min),
                      Eigen::Vector3f(x1, y1, sz_max));
                }
              }
              if (recipe_running_ && active_recipe_node_id_ > 0) {
                recipe_bus_.clouds[{active_recipe_node_id_, "cloud"}] = out_cid;
                recipe_bus_.surfaces[{active_recipe_node_id_, "surface"}] = last_rising_surface_;
              }
              if (lbl_rp_surface_status_) {
                lbl_rp_surface_status_->setText(QString::fromStdString(
                    "Surface ready: " + tag + " (" + std::to_string(surf.valid_tiles) +
                    " tiles, mean σ_z=" + fmtD(surf.mean_ground_sigma_m * 100.0, 1) + " cm)"));
              }

              octree_visible_ = false;
              viewport_->setShowOctree(false);
              rebuildSceneTree(LayerKind::Cloud, out_cid);
              onRisingHeightFilterPreviewChanged();

              std::ostringstream oss;
              oss << tag << " done in " << fmtD(ms, 1) << " ms | tiles=" << surf.valid_tiles
                  << " (bridged=" << surf.bridged_tiles << ", rawPol=" << surf.raw_polished_tiles
                  << ") | mean σ_z=" << fmtD(surf.mean_ground_sigma_m * 100.0, 1)
                  << " cm | slope mean=" << fmtD(surf.mean_slope_deg, 1) << "° max="
                  << fmtD(surf.max_slope_deg, 1) << "° | ground=" << surf.ground_points
                  << ", obs=" << surf.obstacle_points << ", canopy=" << surf.canopy_points
                  << ", under=" << surf.underground_points << ".";
              appendLog(oss.str());
            }, Qt::QueuedConnection);
      });
}

void MainWindow::onRisingHeightFilterPreviewChanged() {
  if (last_rising_cloud_id_ == 0u || !cloud_layers_.count(last_rising_cloud_id_)) {
    return;
  }
  if (!chk_rp_filt_live_ || !spn_rp_filt_min_cm_ || !spn_rp_filt_max_cm_) {
    return;
  }

  const float min_m = static_cast<float>(spn_rp_filt_min_cm_->value() * 0.01);
  const float max_m = static_cast<float>(spn_rp_filt_max_cm_->value() * 0.01);
  if (chk_rp_filt_live_->isChecked()) {
    auto& r = cloud_layers_.at(last_rising_cloud_id_);
    if (!r.visible) {
      r.visible = true;
      viewport_->updateCloudLayerStyle(
          r.id, r.visible, r.color_mode_override, r.tint, r.point_size_scale);
      rebuildSceneTree(LayerKind::Cloud, r.id);
    }
    const int mode = (chk_rp_filt_invert_ && chk_rp_filt_invert_->isChecked()) ? 2 : 1;
    viewport_->setCloudLayerScalarFilter(last_rising_cloud_id_, mode, min_m, max_m);
  } else {
    viewport_->setCloudLayerScalarFilter(last_rising_cloud_id_, 0, -1e9f, 1e9f);
  }
}

void MainWindow::onExtractRisingHeightBand() {
  auto surf = recipe_step_override_.active ? recipe_step_override_.surface : last_rising_surface_;
  if (!surf || surf->valid_tiles == 0u) {
    appendLog("Run 'Rising Rigid Support Planes' first to establish the ground surface level.");
    return;
  }

  const CloudLayerRecord* src = nullptr;
  if (recipe_step_override_.active && recipe_step_override_.cloud_id != 0u &&
      cloud_layers_.count(recipe_step_override_.cloud_id)) {
    src = &cloud_layers_.at(recipe_step_override_.cloud_id);
  } else if (last_rising_cloud_id_ != 0u && cloud_layers_.count(last_rising_cloud_id_)) {
    src = &cloud_layers_.at(last_rising_cloud_id_);
  } else {
    src = activeCloudLayer();
  }
  if (!src || src->vertices.empty()) {
    appendLog("No source point cloud available for surface height-band filtering.");
    return;
  }

  HeightBandFilterOptions fopts;
  const double lo_cm = std::min(spn_rp_filt_min_cm_->value(), spn_rp_filt_max_cm_->value());
  const double hi_cm = std::max(spn_rp_filt_min_cm_->value(), spn_rp_filt_max_cm_->value());
  fopts.min_height_m = static_cast<float>(lo_cm * 0.01);
  fopts.max_height_m = static_cast<float>(hi_cm * 0.01);
  fopts.invert = chk_rp_filt_invert_->isChecked();
  fopts.use_normal_distance = chk_rp_filt_normal_->isChecked();
  fopts.write_height_scalar = true;

  const bool height_color = chk_rp_height_color_ ? chk_rp_height_color_->isChecked() : false;
  auto src_pts = src->vertices;
  const std::string src_name = src->name;
  const std::uint32_t base_cid = src->id;

  launchWorker(
      "Filtering Points by Height Above Surface...",
      [this, surf = std::move(surf), src_pts = std::move(src_pts), src_name,
       base_cid, fopts, lo_cm, hi_cm, height_color]() mutable {
        HeightBandFilterStats fstats;
        auto filtered = filterPointsByHeightAboveSurface(*surf, src_pts, fopts, &fstats);

        QMetaObject::invokeMethod(
            this,
            [this, filtered = std::move(filtered), fstats, src_name,
             base_cid, fopts, lo_cm, hi_cm, height_color]() mutable {
              const std::string band_tag =
                  std::string(fopts.invert ? "Band ![" : "Band [") +
                  fmtD(lo_cm, 0) + ".." + fmtD(hi_cm, 0) + " cm]" +
                  (fopts.use_normal_distance ? " ⊥" : "");

              if (filtered.empty()) {
                appendLog(band_tag + ": 0 points matched (below=" +
                          std::to_string(fstats.below_points) + ", above=" +
                          std::to_string(fstats.above_points) + ").");
                return;
              }

              // Hide the full source cloud & turn off live preview so the freshly extracted band
              // stands out cleanly over the ground surface mesh.
              if (chk_rp_filt_live_) {
                chk_rp_filt_live_->blockSignals(true);
                chk_rp_filt_live_->setChecked(false);
                chk_rp_filt_live_->blockSignals(false);
              }
              if (base_cid != 0u && cloud_layers_.count(base_cid)) {
                auto& base_rec = cloud_layers_.at(base_cid);
                base_rec.visible = false;
                viewport_->setCloudLayerScalarFilter(base_cid, 0, -1e9f, 1e9f);
                viewport_->updateCloudLayerStyle(
                    base_rec.id, base_rec.visible, base_rec.color_mode_override,
                    base_rec.tint, base_rec.point_size_scale);
              }

              const double pct =
                  100.0 * static_cast<double>(fstats.kept_points) /
                  static_cast<double>(std::max<std::size_t>(1u, fstats.input_points));

              CloudLayerRecord rec;
              rec.id = allocateLayerId();
              rec.name = band_tag;
              rec.params_summary =
                  "Source: " + src_name + " | " + band_tag +
                  " | kept " + std::to_string(fstats.kept_points) + "/" +
                  std::to_string(fstats.input_points) + " (" + fmtD(pct, 1) + "%) in " +
                  fmtD(fstats.elapsed_ms, 1) + " ms";
              rec.vertices = std::move(filtered);
              rec.visible = true;
              rec.color_mode_override = height_color ? 4 : 0;  // Height Turbo or True RGB
              rec.tint = nextDistinctColor();
              rec.point_size_scale = 1.0f;

              const std::uint32_t new_cid = rec.id;
              cloud_order_.push_back(new_cid);
              cloud_layers_[new_cid] = std::move(rec);
              active_cloud_id_ = new_cid;
              if (recipe_running_ && active_recipe_node_id_ > 0) {
                recipe_bus_.clouds[{active_recipe_node_id_, "cloud"}] = new_cid;
                registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, new_cid);
              }

              const auto& added = cloud_layers_.at(new_cid);
              viewport_->upsertCloudLayer(
                  added.id, added.vertices, added.visible, added.color_mode_override,
                  added.tint, added.point_size_scale);
              rebuildSceneTree(LayerKind::Cloud, new_cid);

              std::ostringstream oss;
              oss << band_tag << " extracted " << fstats.kept_points << " / " << fstats.input_points
                  << " pts (" << fmtD(pct, 1) << "% | below=" << fstats.below_points
                  << ", above=" << fstats.above_points << ") in " << fmtD(fstats.elapsed_ms, 1)
                  << " ms.";
              appendLog(oss.str());
            }, Qt::QueuedConnection);
      });
}

void MainWindow::onBuildNoGoZones() {
  auto surf = recipe_step_override_.active ? recipe_step_override_.surface : last_rising_surface_;
  if (!surf || surf->valid_tiles == 0u) {
    appendLog("Run 'Rising Rigid Support Planes' first to establish the ground surface and local noise σ_z.");
    return;
  }

  const CloudLayerRecord* src = nullptr;
  if (recipe_step_override_.active && recipe_step_override_.cloud_id != 0u &&
      cloud_layers_.count(recipe_step_override_.cloud_id)) {
    src = &cloud_layers_.at(recipe_step_override_.cloud_id);
  } else if (last_rising_cloud_id_ != 0u && cloud_layers_.count(last_rising_cloud_id_)) {
    src = &cloud_layers_.at(last_rising_cloud_id_);
  } else {
    src = activeCloudLayer();
  }
  if (!src || src->vertices.empty()) {
    appendLog("No source point cloud available to generate No-Go zones.");
    return;
  }

  NoGoZoneOptions ngopts;
  const double lo_cm = std::min(spn_rp_filt_min_cm_->value(), spn_rp_filt_max_cm_->value());
  const double hi_cm = std::max(spn_rp_filt_min_cm_->value(), spn_rp_filt_max_cm_->value());
  ngopts.cell_size_m = static_cast<float>(spn_nogo_cell_->value());
  ngopts.min_obstacle_height_m = static_cast<float>(lo_cm * 0.01);
  ngopts.max_obstacle_height_m = static_cast<float>(hi_cm * 0.01);
  ngopts.use_normal_distance = chk_rp_filt_normal_ ? chk_rp_filt_normal_->isChecked() : false;
  ngopts.use_adaptive_noise_floor = chk_nogo_adaptive_->isChecked();
  ngopts.min_vertical_span_m = static_cast<float>(spn_nogo_vspan_cm_->value() * 0.01);
  ngopts.min_points_per_cell = spn_nogo_min_pts_->value();
  ngopts.min_cluster_cells = spn_nogo_min_cluster_->value();
  ngopts.max_traversable_slope_deg = static_cast<float>(spn_nogo_max_slope_->value());
  ngopts.mark_bridged_occluded = chk_nogo_occluded_->isChecked();
  ngopts.robot_inflation_radius_m = static_cast<float>(spn_nogo_inflate_->value());

  const bool show_trav = chk_nogo_show_trav_->isChecked();
  const bool add_obs_cloud = chk_nogo_add_cloud_->isChecked();
  const bool include_infl = (ngopts.robot_inflation_radius_m > 1e-3f);
  auto src_pts = src->vertices;
  const std::string src_name = src->name;
  const std::uint32_t base_cid = src->id;

  launchWorker(
      "Building Adaptive No-Go Zone & Obstacle Map (OpenMP)...",
      [this, surf = std::move(surf), src_pts = std::move(src_pts), src_name,
       base_cid, ngopts, lo_cm, hi_cm, show_trav, add_obs_cloud, include_infl]() mutable {
        std::vector<OctreeVertex> verified_obs;
        NoGoZoneMap nogo = buildNoGoZoneMap(
            *surf, src_pts, ngopts, add_obs_cloud ? &verified_obs : nullptr);
        TriangleMesh nogo_mesh = buildNoGoZoneMesh(nogo, include_infl, show_trav, 0.06f);

        QMetaObject::invokeMethod(
            this,
            [this, nogo = std::move(nogo), nogo_mesh = std::move(nogo_mesh),
             verified_obs = std::move(verified_obs), src_name, base_cid,
             ngopts, lo_cm, hi_cm, add_obs_cloud]() mutable {
              if (nogo.width <= 0 || nogo.height <= 0) {
                appendLog("No-Go Zone builder produced an empty grid.");
                return;
              }
              last_nogo_map_ = std::make_shared<NoGoZoneMap>(std::move(nogo));
              const auto& ng_map = *last_nogo_map_;
              if (recipe_running_ && active_recipe_node_id_ > 0) {
                recipe_bus_.nogos[{active_recipe_node_id_, "nogo_map"}] = last_nogo_map_;
              }

              const std::string tag =
                  "NoGo [" + fmtD(lo_cm, 0) + ".." + fmtD(hi_cm, 0) + " cm] r=" +
                  fmtD(ng_map.cell_size_m, 2) + "m";

              std::uint32_t select_id = 0;
              LayerKind select_kind = LayerKind::None;

              if (!nogo_mesh.indices.empty()) {
                MeshLayerRecord mrec;
                mrec.id = allocateLayerId();
                mrec.name = tag;
                mrec.params_summary =
                    "Source: " + src_name + " | " + std::to_string(ng_map.width) + "×" +
                    std::to_string(ng_map.height) + " cells | trav=" +
                    fmtD(ng_map.traversable_area_m2, 0) + " m², nogo=" +
                    fmtD(ng_map.nogo_area_m2, 0) + " m² (obs=" +
                    std::to_string(ng_map.obstacle_cells) + ", steep=" +
                    std::to_string(ng_map.steep_cells) + ", infl=" +
                    std::to_string(ng_map.inflated_cells) + ") (" + fmtD(ng_map.elapsed_ms, 1) + " ms)";
                mrec.mesh = std::move(nogo_mesh);
                mrec.visible = true;
                mrec.wireframe = false;
                mrec.use_solid_color = false;  // Vertex colors: Crimson=Obs, Orange=Steep, Violet=Occ, Amber=Infl
                mrec.solid_color = Eigen::Vector3f(0.92f, 0.20f, 0.20f);
                mrec.opacity = 0.78f;
                mesh_order_.push_back(mrec.id);
                mesh_layers_[mrec.id] = std::move(mrec);
                select_id = mesh_order_.back();
                select_kind = LayerKind::Mesh;
                const auto& added_m = mesh_layers_.at(select_id);
                viewport_->upsertMeshLayer(
                    added_m.id, added_m.mesh, added_m.visible, added_m.wireframe,
                    added_m.use_solid_color, added_m.solid_color, added_m.opacity);
              }

              if (add_obs_cloud && !verified_obs.empty()) {
                if (chk_rp_filt_live_) {
                  chk_rp_filt_live_->blockSignals(true);
                  chk_rp_filt_live_->setChecked(false);
                  chk_rp_filt_live_->blockSignals(false);
                }
                if (base_cid != 0u && cloud_layers_.count(base_cid)) {
                  auto& base_rec = cloud_layers_.at(base_cid);
                  base_rec.visible = false;
                  viewport_->setCloudLayerScalarFilter(base_cid, 0, -1e9f, 1e9f);
                  viewport_->updateCloudLayerStyle(
                      base_rec.id, base_rec.visible, base_rec.color_mode_override,
                      base_rec.tint, base_rec.point_size_scale);
                }

                CloudLayerRecord crec;
                crec.id = allocateLayerId();
                crec.name = "Obstacles [" + fmtD(lo_cm, 0) + ".." + fmtD(hi_cm, 0) + " cm]";
                crec.params_summary =
                    "Verified No-Go obstacles (" + std::to_string(verified_obs.size()) +
                    " pts, vspan≥" + fmtD(ngopts.min_vertical_span_m * 100.0, 0) + "cm, adapt=" +
                    std::string(ngopts.use_adaptive_noise_floor ? "ON" : "OFF") + ")";
                crec.vertices = std::move(verified_obs);
                crec.visible = true;
                crec.color_mode_override = 0;  // True RGB (cars, trunks, bushes clearly recognizable)
                crec.tint = Eigen::Vector3f(0.95f, 0.22f, 0.22f);
                crec.point_size_scale = 1.15f;
                const std::uint32_t obs_cid = crec.id;
                cloud_order_.push_back(obs_cid);
                cloud_layers_[obs_cid] = std::move(crec);
                active_cloud_id_ = obs_cid;
                if (recipe_running_ && active_recipe_node_id_ > 0) {
                  recipe_bus_.clouds[{active_recipe_node_id_, "obstacle_cloud"}] = obs_cid;
                }
                const auto& added_c = cloud_layers_.at(obs_cid);
                viewport_->upsertCloudLayer(
                    added_c.id, added_c.vertices, added_c.visible, added_c.color_mode_override,
                    added_c.tint, added_c.point_size_scale);
                if (select_id == 0u) {
                  select_kind = LayerKind::Cloud;
                  select_id = obs_cid;
                }
              }

              {
                const std::uint32_t ng_rg = createRunGroup(tag, "NoGo");
                if (select_kind == LayerKind::Mesh && select_id != 0u) {
                  registerLayerInRunGroup(ng_rg, LayerKind::Mesh, select_id);
                  if (active_recipe_run_group_id_ != 0u) {
                    registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Mesh, select_id);
                  }
                }
                if (add_obs_cloud && active_cloud_id_ != 0u && cloud_layers_.count(active_cloud_id_) &&
                    cloud_layers_.at(active_cloud_id_).name.rfind("Obstacles [", 0) == 0) {
                  registerLayerInRunGroup(ng_rg, LayerKind::Cloud, active_cloud_id_);
                  if (active_recipe_run_group_id_ != 0u) {
                    registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, active_cloud_id_);
                  }
                }
                refreshRunGroupCombo(ng_rg);
              }

              rebuildSceneTree(select_kind, select_id);

              std::ostringstream oss;
              oss << tag << " built in " << fmtD(ng_map.elapsed_ms, 1) << " ms | grid="
                  << ng_map.width << "×" << ng_map.height << " | trav=" << fmtD(ng_map.traversable_area_m2, 0)
                  << " m², nogo=" << fmtD(ng_map.nogo_area_m2, 0) << " m² (obs=" << ng_map.obstacle_cells
                  << ", steep=" << ng_map.steep_cells << ", occ=" << ng_map.occluded_cells
                  << ", infl=" << ng_map.inflated_cells << " cells | "
                  << ng_map.verified_obstacle_points << " obstacle pts | cached for TerraKin Plan).";
              appendLog(oss.str());
            }, Qt::QueuedConnection);
      });
}

void MainWindow::onRunTerrainMesh25D() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const double res = spn_mesh25d_res_->value();
  const double jump = spn_mesh25d_jump_->value();
  const auto cloud = src->vertices;
  const std::string src_name = src->name;

  launchWorker("Reconstructing 2.5D Terrain Mesh...", [this, cloud, res, jump, src_name]() {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<TerrainPoint> tpts;
    tpts.reserve(cloud.size());
    for (const auto& v : cloud) {
      tpts.push_back(TerrainPoint{v.x, v.y, v.z, SurfaceClass::Unknown, v.intensity >= 160});
    }
    TerrainBuildOptions opts;
    opts.resolution = res;
    opts.patch_radius = std::max(0.75, 2.0 * res);
    opts.filter_canopy_and_obstacles = true;
    opts.filter_disconnected_roofs = true;
    TerrainMap tmap = TerrainMap::buildFromPointCloud(tpts, opts);
    TriangleMesh mesh = reconstructTerrainMesh25D(tmap, jump);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this, [this, mesh = std::move(mesh), res, jump, src_name, ms]() mutable {
      if (mesh.indices.empty()) {
        appendLog("2.5D Terrain Mesh produced 0 triangles.");
        return;
      }
      MeshLayerRecord rec;
      rec.id = allocateLayerId();
      rec.name = "Mesh2.5D r=" + fmtD(res, 2) + "m j=" + fmtD(jump, 2) + "m";
      rec.params_summary = "Source: " + src_name + " | res=" + fmtD(res, 2) +
                           "m, max_jump=" + fmtD(jump, 2) + "m (" + fmtD(ms, 1) + " ms)";
      rec.mesh = std::move(mesh);
      rec.visible = true;
      rec.wireframe = false;
      rec.use_solid_color = !mesh_order_.empty();
      rec.solid_color = nextDistinctColor();
      rec.opacity = mesh_order_.empty() ? 0.95f : 0.72f;

      mesh_order_.push_back(rec.id);
      mesh_layers_[rec.id] = std::move(rec);
      const std::uint32_t mid = mesh_order_.back();
      const auto& added = mesh_layers_.at(mid);
      viewport_->upsertMeshLayer(
          added.id, added.mesh, added.visible, added.wireframe,
          added.use_solid_color, added.solid_color, added.opacity);
      rebuildSceneTree(LayerKind::Mesh, mid);
      appendLog("Added Mesh Layer '" + added.name + "': " +
                std::to_string(added.mesh.indices.size() / 3u) + " triangles (" +
                fmtD(ms, 1) + " ms).");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunPoissonMesh3D() {
  const auto* src = activeCloudLayer();
  if (!src || src->vertices.empty()) {
    appendLog("Active input cloud is empty. Extract a 3D ROI first.");
    return;
  }
  const int gdim = spn_poisson_dim_->value();
  const float alpha = static_cast<float>(spn_poisson_alpha_->value());
  const int band = spn_poisson_band_->value();
  auto cloud = src->vertices;
  const std::string src_name = src->name;

  launchWorker("Solving 3D Screened Poisson Surface (Eigen CG)...",
               [this, cloud = std::move(cloud), gdim, alpha, band, src_name]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t valid_n = 0;
    for (const auto& v : cloud) {
      if (v.nx != 0 || v.ny != 0 || v.nz != 0) ++valid_n;
    }
    if (valid_n < cloud.size() / 4) {
      estimateNormals3D(cloud, 0.75f, true);
    }
    TriangleMesh mesh = reconstructPoissonMesh3D(cloud, gdim, alpha, band);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    QMetaObject::invokeMethod(
        this, [this, mesh = std::move(mesh), gdim, alpha, band, src_name, ms]() mutable {
      if (mesh.indices.empty()) {
        appendLog("3D Screened Poisson produced 0 triangles.");
        return;
      }
      MeshLayerRecord rec;
      rec.id = allocateLayerId();
      rec.name = "Poisson d=" + std::to_string(gdim) + " α=" + fmtD(alpha, 1) +
                 " b=" + std::to_string(band);
      rec.params_summary = "Source: " + src_name + " | grid=" + std::to_string(gdim) +
                           ", alpha=" + fmtD(alpha, 1) + ", band=" + std::to_string(band) +
                           " (" + fmtD(ms, 1) + " ms)";
      rec.mesh = std::move(mesh);
      rec.visible = true;
      rec.wireframe = false;
      rec.use_solid_color = true;
      rec.solid_color = nextDistinctColor();
      rec.opacity = mesh_order_.empty() ? 0.90f : 0.68f;

      mesh_order_.push_back(rec.id);
      mesh_layers_[rec.id] = std::move(rec);
      const std::uint32_t mid = mesh_order_.back();
      const auto& added = mesh_layers_.at(mid);
      viewport_->upsertMeshLayer(
          added.id, added.mesh, added.visible, added.wireframe,
          added.use_solid_color, added.solid_color, added.opacity);
      rebuildSceneTree(LayerKind::Mesh, mid);
      appendLog("Added Mesh Layer '" + added.name + "': " +
                std::to_string(added.mesh.indices.size() / 3u) + " triangles (" +
                fmtD(ms, 1) + " ms).");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::updateStartGoalPreview() {
  float fallback_z = 0.0f;
  if (auto* r = activeRoiRecord()) fallback_z = r->visual.bmin.z();

  const Eigen::Vector3f s_pos(
      static_cast<float>(spn_start_x_->value()),
      static_cast<float>(spn_start_y_->value()),
      start_cone_.landed ? start_cone_.position.z() : fallback_z);
  const Eigen::Vector3f g_pos(
      static_cast<float>(spn_goal_x_->value()),
      static_cast<float>(spn_goal_y_->value()),
      goal_cone_.landed ? goal_cone_.position.z() : fallback_z);
  const Eigen::Vector3f s_norm =
      start_cone_.landed ? start_cone_.normal : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  const Eigen::Vector3f g_norm =
      goal_cone_.landed ? goal_cone_.normal : Eigen::Vector3f(0.0f, 0.0f, 1.0f);

  viewport_->setPreviewStartGoal(
      start_cone_.landed || spn_start_x_->value() != 15.0 || spn_start_y_->value() != 15.0,
      s_pos, static_cast<float>(spn_start_yaw_->value() * kPi / 180.0), s_norm,
      goal_cone_.landed || spn_goal_x_->value() != 60.0 || spn_goal_y_->value() != 60.0,
      g_pos, static_cast<float>(spn_goal_yaw_->value() * kPi / 180.0), g_norm);
}

void MainWindow::onViewportPointPicked(bool is_goal, float x, float y, float z) {
  setPickButtonsChecked(ViewportPickMode::None);

  ConeDropOptions dopts;
  dopts.cone_radius_m = spn_cone_radius_ ? static_cast<float>(spn_cone_radius_->value()) : 0.65f;
  dopts.snap_to_lowest_ground =
      chk_cone_drop_lowest_ ? chk_cone_drop_lowest_->isChecked() : true;

  ConeLandingResult landing;
  if (last_rising_surface_ && last_rising_surface_->valid_tiles > 0u) {
    double zg = 0.0;
    Eigen::Vector3d ng(0.0, 0.0, 1.0);
    double sig_z = 0.0;
    double upper_noise = 0.0;
    bool is_bridged = false;
    if (last_rising_surface_->evaluateGroundWithUncertainty(
            x, y, zg, ng, sig_z, upper_noise, &is_bridged) &&
        std::isfinite(zg)) {
      landing.landed = true;
      landing.position = Eigen::Vector3f(x, y, static_cast<float>(zg));
      const Eigen::Vector3f nf = ng.cast<float>();
      landing.normal = (nf.norm() > 1e-5f) ? nf.normalized() : Eigen::Vector3f(0.0f, 0.0f, 1.0f);
      landing.slope_deg = static_cast<float>(
          std::acos(std::clamp(static_cast<double>(landing.normal.z()), -1.0, 1.0)) * 180.0 / kPi);
      landing.roughness_m = static_cast<float>(sig_z);
      landing.overhead_clearance_m = std::numeric_limits<float>::infinity();

      const CloudLayerRecord* ref_cloud = nullptr;
      if (last_rising_cloud_id_ != 0u && cloud_layers_.count(last_rising_cloud_id_)) {
        ref_cloud = &cloud_layers_.at(last_rising_cloud_id_);
      } else {
        ref_cloud = activeCloudLayer();
      }
      if (ref_cloud != nullptr) {
        const float r2 = dopts.cone_radius_m * dopts.cone_radius_m;
        std::size_t sup = 0;
        float min_clr = std::numeric_limits<float>::infinity();
        for (const auto& v : ref_cloud->vertices) {
          const float dx = v.x - x;
          const float dy = v.y - y;
          if (dx * dx + dy * dy > r2) continue;
          const float dz = v.z - static_cast<float>(zg);
          if (std::abs(dz) <= 0.35f) ++sup;
          if (dz >= 1.80f && dz <= 8.0f && dz < min_clr) min_clr = dz;
        }
        landing.support_points = sup;
        landing.overhead_clearance_m = min_clr;
      }
    }
  }
  if (!landing.landed) {
    if (const auto* ac = activeCloudLayer(); ac != nullptr && !ac->vertices.empty()) {
      landing = dropConstructionCone(ac->vertices, x, y, z, dopts);
    }
  }
  if (!landing.landed && store_ && store_->isOpen()) {
    landing = dropConstructionConeOnOctree(*store_, x, y, z, dopts);
  }
  if (!landing.landed) {
    landing.landed = true;
    landing.position = Eigen::Vector3f(x, y, z);
    landing.normal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  }

  if (is_goal) {
    goal_cone_ = landing;
    spn_goal_x_->blockSignals(true);
    spn_goal_y_->blockSignals(true);
    spn_goal_x_->setValue(landing.position.x());
    spn_goal_y_->setValue(landing.position.y());
    spn_goal_x_->blockSignals(false);
    spn_goal_y_->blockSignals(false);
  } else {
    start_cone_ = landing;
    spn_start_x_->blockSignals(true);
    spn_start_y_->blockSignals(true);
    spn_start_x_->setValue(landing.position.x());
    spn_start_y_->setValue(landing.position.y());
    spn_start_x_->blockSignals(false);
    spn_start_y_->blockSignals(false);
  }

  // If both cones are landed, auto-align Start yaw toward Goal for immediate sensible planning.
  if (start_cone_.landed && goal_cone_.landed) {
    const double dx = goal_cone_.position.x() - start_cone_.position.x();
    const double dy = goal_cone_.position.y() - start_cone_.position.y();
    if (std::hypot(dx, dy) > 1.0) {
      const double yaw_deg = std::atan2(dy, dx) * 180.0 / kPi;
      spn_start_yaw_->blockSignals(true);
      spn_goal_yaw_->blockSignals(true);
      spn_start_yaw_->setValue(yaw_deg);
      spn_goal_yaw_->setValue(yaw_deg);
      spn_start_yaw_->blockSignals(false);
      spn_goal_yaw_->blockSignals(false);
    }
  }

  updateConeTelemetryLabels();
  updateStartGoalPreview();
  const std::string clr = std::isfinite(landing.overhead_clearance_m)
                              ? (fmtD(landing.overhead_clearance_m, 2) + " m")
                              : "open";
  appendLog(std::string(is_goal ? "Goal" : "Start") + " cone landed at (" +
            fmtD(landing.position.x(), 2) + ", " + fmtD(landing.position.y(), 2) +
            ", z=" + fmtD(landing.position.z(), 2) + "m) | slope=" +
            fmtD(landing.slope_deg, 1) + "°, rough=" + fmtD(landing.roughness_m * 100.0, 1) +
            "cm, clearance=" + clr + " (" + std::to_string(landing.support_points) + " pts).");
  lbl_status_->setText("Ready");
}

void MainWindow::onRunSyntheticCityGen() {
  SyntheticCityConfig cfg;
  cfg.seed = static_cast<std::uint32_t>(spn_city_seed_->value());
  cfg.size_x_m = static_cast<float>(spn_city_size_->value());
  cfg.size_y_m = static_cast<float>(spn_city_size_->value());
  cfg.grid_blocks_x = spn_city_blocks_->value();
  cfg.grid_blocks_y = spn_city_blocks_->value();
  cfg.max_hill_slope_deg = static_cast<float>(spn_city_slope_->value());
  cfg.alley_width_m = static_cast<float>(spn_city_alley_->value());
  cfg.curb_height_m = static_cast<float>(spn_city_curb_->value());
  cfg.speed_bump_height_m = static_cast<float>(spn_city_bump_->value());
  cfg.bridge_clearance_m = static_cast<float>(spn_city_bridge_->value());
  cfg.building_density = static_cast<float>(spn_city_bldg_dens_->value());
  cfg.tree_count = spn_city_trees_->value();
  cfg.parked_car_count = spn_city_cars_->value();
  cfg.point_density_m2 = static_cast<float>(spn_city_pts_m2_->value());
  cfg.lidar_noise_std_m = static_cast<float>(spn_city_noise_cm_->value()) * 0.01f;
  cfg.include_roundabout = chk_city_roundabout_->isChecked();
  const bool auto_cones = chk_city_auto_cones_->isChecked();

  launchWorker("Generating Procedural 3D Synthetic City & LiDAR Cloud...",
               [this, cfg, auto_cones]() {
    const auto t0 = std::chrono::steady_clock::now();
    SyntheticCityStats stats;
    auto pts = generateSyntheticCity(cfg, &stats);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();

    QMetaObject::invokeMethod(
        this,
        [this, pts = std::move(pts), stats, cfg, auto_cones, ms]() mutable {
      if (pts.empty()) {
        appendLog("Synthetic city generator returned 0 points.");
        return;
      }

      CloudLayerRecord crec;
      crec.id = allocateLayerId();
      crec.name = "City seed=" + std::to_string(cfg.seed) + " (" +
                  fmtD(cfg.size_x_m, 0) + "m, " + fmtD(cfg.max_hill_slope_deg, 0) + "°)";
      crec.params_summary = "Buildings=" + std::to_string(stats.buildings_placed) +
                            ", Trees=" + std::to_string(stats.trees_placed) +
                            ", Cars=" + std::to_string(stats.cars_placed) +
                            ", Bridges=" + std::to_string(stats.bridges_placed) +
                            " | curb=" + fmtD(cfg.curb_height_m, 2) + "m, alley=" +
                            fmtD(cfg.alley_width_m, 1) + "m (" + fmtD(ms, 1) + " ms)";
      crec.vertices = std::move(pts);
      crec.visible = true;
      crec.color_mode_override = 0;  // True RGB shows asphalt, stripes, curbs, brick, foliage, cars!
      crec.tint = nextDistinctColor();
      crec.point_size_scale = 1.0f;

      const std::uint32_t cid = crec.id;
      cloud_order_.push_back(cid);
      cloud_layers_[cid] = std::move(crec);
      active_cloud_id_ = cid;

      const auto& added = cloud_layers_.at(cid);
      octree_visible_ = false;
      viewport_->setShowOctree(false);
      viewport_->upsertCloudLayer(
          added.id, added.vertices, added.visible, added.color_mode_override,
          added.tint, added.point_size_scale);

      // Fit active ROI box & camera to the new city.
      Eigen::Vector3f bmin(0.0f, 0.0f, -1.0f);
      Eigen::Vector3f bmax(cfg.size_x_m, cfg.size_y_m, 30.0f);
      if (auto* r = activeRoiRecord()) {
        r->visual.bmin = bmin;
        r->visual.bmax = bmax;
        syncRoiSpinboxesFromActiveRoi();
        syncAllRoiBoxesToViewport();
      }
      viewport_->focusCameraOnBox(bmin, bmax);

      if (auto_cones) {
        onViewportPointPicked(false, stats.suggested_start.x(),
                              stats.suggested_start.y(), stats.suggested_start.z());
        onViewportPointPicked(true, stats.suggested_goal.x(),
                              stats.suggested_goal.y(), stats.suggested_goal.z());
      }

      rebuildSceneTree(LayerKind::Cloud, cid);
      appendLog("Generated " + added.name + ": " + std::to_string(stats.total_points) +
                " pts (" + std::to_string(stats.buildings_placed) + " buildings, " +
                std::to_string(stats.trees_placed) + " trees, " +
                std::to_string(stats.cars_placed) + " cars, " +
                std::to_string(stats.bridges_placed) + " bridges) in " + fmtD(ms, 1) + " ms.");
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onRunSeededGroundGrow() {
  if (!start_cone_.landed) {
    appendLog("Drop a Start construction cone first (click 'Drop Start Cone' or Shift+Click on a road).");
    return;
  }

  GroundGrowOptions gopts;
  gopts.surfel_cell_m = static_cast<float>(spn_grow_cell_->value());
  gopts.max_step_m = static_cast<float>(spn_grow_step_->value());
  gopts.max_normal_diff_deg = static_cast<float>(spn_grow_angle_->value());
  gopts.max_slope_deg = static_cast<float>(spn_grow_slope_->value());
  gopts.max_roughness_m = static_cast<float>(spn_grow_rough_->value());
  gopts.gap_bridge_cells = spn_grow_bridge_->value();
  gopts.export_surfel_mesh = chk_grow_mesh_->isChecked();

  const bool wave_color = chk_grow_wave_color_->isChecked();
  const float auto_margin = static_cast<float>(spn_grow_margin_->value());
  const Eigen::Vector3f seed_pos = start_cone_.position;
  const bool has_goal = goal_cone_.landed;
  const Eigen::Vector3f goal_pos = goal_cone_.position;

  // Decide source cloud: prefer active cloud if it already contains Start (and Goal);
  // otherwise auto-extract a clean corridor ROI directly from the out-of-core .tkoc Octree!
  bool use_active_cloud = false;
  std::vector<OctreeVertex> cloud_copy;
  std::string src_desc;

  if (const auto* ac = activeCloudLayer(); ac != nullptr && !ac->vertices.empty()) {
    float xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
    for (const auto& v : ac->vertices) {
      xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
      ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
    }
    const bool has_s = (seed_pos.x() >= xmin - 1.0f && seed_pos.x() <= xmax + 1.0f &&
                        seed_pos.y() >= ymin - 1.0f && seed_pos.y() <= ymax + 1.0f);
    const bool has_g = !has_goal || (goal_pos.x() >= xmin - 1.0f && goal_pos.x() <= xmax + 1.0f &&
                                     goal_pos.y() >= ymin - 1.0f && goal_pos.y() <= ymax + 1.0f);
    if (has_s && has_g) {
      use_active_cloud = true;
      cloud_copy = ac->vertices;
      src_desc = ac->name;
    }
  }

  auto s = store_;
  if (!use_active_cloud && (!s || !s->isOpen())) {
    appendLog("No cloud loaded covering the dropped Start cone.");
    return;
  }

  launchWorker("Growing Drivable Ground Manifold from Start Cone...",
               [this, use_active_cloud, cloud_copy = std::move(cloud_copy), s, src_desc,
                seed_pos, has_goal, goal_pos, gopts, auto_margin, wave_color]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    std::string used_src = src_desc;
    if (!use_active_cloud) {
      const float x0 = std::min(seed_pos.x(), has_goal ? goal_pos.x() : seed_pos.x()) - auto_margin;
      const float x1 = std::max(seed_pos.x(), has_goal ? goal_pos.x() : seed_pos.x()) + auto_margin;
      const float y0 = std::min(seed_pos.y(), has_goal ? goal_pos.y() : seed_pos.y()) - auto_margin;
      const float y1 = std::max(seed_pos.y(), has_goal ? goal_pos.y() : seed_pos.y()) + auto_margin;
      const auto& hdr = s->header();
      cloud_copy = s->extractRoiVertices(
          Eigen::Vector3f(x0, y0, hdr.bbox_min[2] - 1.0f),
          Eigen::Vector3f(x1, y1, hdr.bbox_max[2] + 1.0f),
          2000000);
      used_src = "AutoCorridor(±" + fmtD(auto_margin, 0) + "m)";
    }

    const GroundGrowResult gres =
        growDrivableGroundFromSeeds(cloud_copy, {seed_pos}, has_goal, goal_pos, gopts);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();

    QMetaObject::invokeMethod(
        this,
        [this, cloud_copy = std::move(cloud_copy), gres = std::move(gres),
         gopts, used_src, has_goal, wave_color, ms]() mutable {
      if (gres.reachable_surfels == 0) {
        appendLog("Ground Grow found 0 reachable surfels at Start cone — try loosening Max Step or Max Roughness.");
        return;
      }

      const std::string tag =
          "GroundGrow Δh=" + fmtD(gopts.max_step_m, 2) + "m θ=" + fmtD(gopts.max_normal_diff_deg, 0) + "°";

      CloudLayerRecord crec;
      crec.id = allocateLayerId();
      crec.name = tag;
      crec.params_summary = "Source: " + used_src + " | cell=" + fmtD(gopts.surfel_cell_m, 2) +
                            "m, Δh=" + fmtD(gopts.max_step_m, 2) + "m, area=" +
                            fmtD(gres.grown_area_m2, 0) + "m² (" + fmtD(ms, 1) + " ms)";
      crec.vertices = std::move(cloud_copy);
      crec.visible = true;
      crec.color_mode_override = wave_color ? 4 : 5;  // 4=Geodesic Wave Scalar, 5=Class (Ground/Canopy/Obs)
      crec.tint = nextDistinctColor();
      cloud_order_.push_back(crec.id);
      cloud_layers_[crec.id] = std::move(crec);
      active_cloud_id_ = cloud_order_.back();

      const auto& added_c = cloud_layers_.at(active_cloud_id_);
      viewport_->upsertCloudLayer(
          added_c.id, added_c.vertices, added_c.visible, added_c.color_mode_override,
          added_c.tint, added_c.point_size_scale);

      std::uint32_t gg_mid = 0u;
      if (gopts.export_surfel_mesh && !gres.manifold_mesh.indices.empty()) {
        MeshLayerRecord mrec;
        mrec.id = allocateLayerId();
        mrec.name = "Manifold Δh=" + fmtD(gopts.max_step_m, 2) + "m";
        mrec.params_summary = "Seeded Ground Grow manifold | cell=" + fmtD(gopts.surfel_cell_m, 2) +
                              "m, Δh=" + fmtD(gopts.max_step_m, 2) + "m, area=" +
                              fmtD(gres.grown_area_m2, 0) + "m²";
        mrec.mesh = std::move(gres.manifold_mesh);
        mrec.visible = true;
        mrec.wireframe = false;
        mrec.use_solid_color = true;
        mrec.solid_color = nextDistinctColor();
        mrec.opacity = 0.72f;
        mesh_order_.push_back(mrec.id);
        mesh_layers_[mrec.id] = std::move(mrec);
        gg_mid = mesh_order_.back();
        const auto& added_m = mesh_layers_.at(gg_mid);
        viewport_->upsertMeshLayer(
            added_m.id, added_m.mesh, added_m.visible, added_m.wireframe,
            added_m.use_solid_color, added_m.solid_color, added_m.opacity);
      }
      {
        const std::uint32_t gg_rg = createRunGroup(tag, "GroundGrow");
        registerLayerInRunGroup(gg_rg, LayerKind::Cloud, active_cloud_id_);
        if (gg_mid != 0u) registerLayerInRunGroup(gg_rg, LayerKind::Mesh, gg_mid);
        refreshRunGroupCombo(gg_rg);
      }

      octree_visible_ = false;
      viewport_->setShowOctree(false);
      rebuildSceneTree(LayerKind::Cloud, active_cloud_id_);

      std::string msg = tag + ": " + std::to_string(gres.reachable_surfels) + "/" +
                        std::to_string(gres.total_surfels) + " surfels (" +
                        fmtD(gres.grown_area_m2, 0) + " m², " +
                        std::to_string(gres.reachable_points) + " pts) in " +
                        fmtD(ms, 1) + " ms.";
      if (has_goal) {
        msg += gres.goal_reached ? " [GOAL REACHABLE!]" : " [GOAL NOT REACHED — inspect frontier]";
      }
      appendLog(msg);
    }, Qt::QueuedConnection);
  });
}

void MainWindow::onOpenBevLabDialog() {
  if (!bev_dialog_) {
    bev_dialog_ = new BevInspectorDialog(this);
    connect(bev_dialog_, &BevInspectorDialog::seedPickedInBev,
            this, &MainWindow::onViewportPointPicked);
    connect(bev_dialog_, &BevInspectorDialog::requestProjectTo3D,
            this, &MainWindow::onProjectBevTo3D);
  }
  std::uint32_t target_id = 0;
  if (selected_kind_ == LayerKind::BevStack && bev_layers_.count(selected_id_)) {
    target_id = selected_id_;
  } else if (!bev_order_.empty()) {
    target_id = bev_order_.back();
  }
  if (target_id != 0 && bev_layers_.count(target_id)) {
    const auto& r = bev_layers_.at(target_id);
    bev_dialog_->setBevStack(r.id, r.name, r.bev);
  }
  bev_dialog_->show();
  bev_dialog_->raise();
  bev_dialog_->activateWindow();
}

void MainWindow::onProjectBevTo3D(std::uint32_t bev_id, bool scalar_is_edt, bool create_mesh) {
  auto it = bev_layers_.find(bev_id);
  if (it == bev_layers_.end() || !it->second.bev || it->second.bev->empty()) {
    appendLog("Selected BEV stack is empty.");
    return;
  }
  const auto bev_ptr = it->second.bev;
  auto pts = it->second.source_vertices;
  const std::string bev_name = it->second.name;

  if (!pts.empty()) {
    projectBevToPointCloud(*bev_ptr, pts, scalar_is_edt);

    CloudLayerRecord crec;
    crec.id = allocateLayerId();
    crec.name = "3D-From-" + bev_name;
    crec.params_summary = "Back-projected from " + bev_name +
                          (scalar_is_edt ? " (scalar=EDT m)" : " (scalar=Edge)");
    crec.vertices = std::move(pts);
    crec.visible = true;
    crec.color_mode_override = 5;  // Class (Green=Reachable Road, Cyan=Canopy, Purple=Roof, Red=Barrier)
    crec.tint = nextDistinctColor();
    cloud_order_.push_back(crec.id);
    cloud_layers_[crec.id] = std::move(crec);
    active_cloud_id_ = cloud_order_.back();

    const auto& added_c = cloud_layers_.at(active_cloud_id_);
    viewport_->upsertCloudLayer(
        added_c.id, added_c.vertices, added_c.visible, added_c.color_mode_override,
        added_c.tint, added_c.point_size_scale);
  }

  std::uint32_t bev_mid = 0u;
  if (create_mesh) {
    TriangleMesh mesh = extractBevDrivableMesh(*bev_ptr, true, 0.50f);
    if (!mesh.indices.empty()) {
      MeshLayerRecord mrec;
      mrec.id = allocateLayerId();
      mrec.name = "RoadMesh-" + bev_name;
      mrec.params_summary = "2D BEV Drivable Road Mesh | gsd=" + fmtD(bev_ptr->gsd_m, 2) +
                            "m, area=" + fmtD(bev_ptr->reachable_area_m2, 0) + "m²";
      mrec.mesh = std::move(mesh);
      mrec.visible = true;
      mrec.wireframe = false;
      mrec.use_solid_color = true;
      mrec.solid_color = nextDistinctColor();
      mrec.opacity = 0.72f;
      mesh_order_.push_back(mrec.id);
      mesh_layers_[mrec.id] = std::move(mrec);
      bev_mid = mesh_order_.back();
      const auto& added_m = mesh_layers_.at(bev_mid);
      viewport_->upsertMeshLayer(
          added_m.id, added_m.mesh, added_m.visible, added_m.wireframe,
          added_m.use_solid_color, added_m.solid_color, added_m.opacity);
    }
  }
  {
    const std::uint32_t bev_rg = createRunGroup("BEV: " + bev_name, "BEV");
    if (active_cloud_id_ != 0u && cloud_layers_.count(active_cloud_id_)) {
      registerLayerInRunGroup(bev_rg, LayerKind::Cloud, active_cloud_id_);
    }
    if (bev_mid != 0u) registerLayerInRunGroup(bev_rg, LayerKind::Mesh, bev_mid);
    refreshRunGroupCombo(bev_rg);
  }

  octree_visible_ = false;
  viewport_->setShowOctree(false);
  rebuildSceneTree(LayerKind::Cloud, active_cloud_id_);
  appendLog("Projected 2D BEV mask '" + bev_name + "' back onto 3D Scene.");
}

void MainWindow::onRunOrthoBev() {
  OrthoBevOptions opts;
  opts.gsd_m = static_cast<float>(spn_bev_gsd_->value());
  opts.hole_fill_iters = spn_bev_hole_iters_->value();
  opts.bilateral_smooth = chk_bev_bilateral_->isChecked();
  opts.depth_edge_thresh_m = static_cast<float>(spn_bev_depth_edge_->value());
  opts.normal_edge_thresh_deg = static_cast<float>(spn_bev_norm_edge_->value());
  opts.max_slope_deg = static_cast<float>(spn_bev_max_slope_->value());
  opts.max_roughness_m = static_cast<float>(spn_bev_max_rough_->value());
  opts.morph_close_radius = spn_bev_morph_close_->value();
  opts.morph_open_radius = spn_bev_morph_open_->value();
  opts.road_close_radius = spn_bev_road_close_->value();
  opts.max_enclosed_hole_area_m2 = static_cast<float>(spn_bev_max_hole_area_->value());
  opts.road_close_max_dz_m = std::max(0.06f, opts.depth_edge_thresh_m);

  const bool auto_proj = chk_bev_auto_project_->isChecked();
  const bool auto_mesh = chk_bev_auto_mesh_->isChecked();
  const bool has_start = start_cone_.landed;
  const Eigen::Vector2f start_xy = start_cone_.position.head<2>();
  const bool has_goal = goal_cone_.landed;
  const Eigen::Vector2f goal_xy = goal_cone_.position.head<2>();

  std::vector<OctreeVertex> src_pts;
  std::string src_name;
  bool need_extract = false;
  Eigen::Vector3f roi_min = Eigen::Vector3f::Zero();
  Eigen::Vector3f roi_max = Eigen::Vector3f::Zero();

  if (const auto* ac = activeCloudLayer(); ac != nullptr && !ac->vertices.empty()) {
    src_pts = ac->vertices;
    src_name = ac->name;
  } else if (store_ && store_->isOpen()) {
    need_extract = true;
    if (auto* r = activeRoiRecord()) {
      roi_min = r->visual.bmin;
      roi_max = r->visual.bmax;
      src_name = r->name;
    } else {
      const auto& hdr = store_->header();
      roi_min = Eigen::Vector3f(hdr.bbox_min[0], hdr.bbox_min[1], hdr.bbox_min[2]);
      roi_max = Eigen::Vector3f(hdr.bbox_max[0], hdr.bbox_max[1], hdr.bbox_max[2]);
      src_name = octree_name_;
    }
  } else {
    appendLog("Open a .tkoc cloud or extract an ROI before building an Orthographic BEV stack.");
    return;
  }

  auto s = store_;
  launchWorker("Building 12-Channel float32 Orthographic BEV Stack...",
               [this, src_pts = std::move(src_pts), src_name, need_extract, s, roi_min, roi_max,
                opts, has_start, start_xy, has_goal, goal_xy, auto_proj, auto_mesh]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    if (need_extract && s && s->isOpen()) {
      src_pts = s->extractRoiVertices(roi_min, roi_max, 2500000);
    }
    auto bev_ptr = std::make_shared<OrthoBevStack>(
        buildOrthoBevStack(src_pts, opts, has_start, start_xy, has_goal, goal_xy));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();

    QMetaObject::invokeMethod(
        this,
        [this, bev_ptr = std::move(bev_ptr), src_pts = std::move(src_pts),
         src_name, opts, auto_proj, auto_mesh, ms]() mutable {
      if (!bev_ptr || bev_ptr->empty()) {
        appendLog("Orthographic BEV generation returned an empty grid.");
        return;
      }
      BevLayerRecord rec;
      rec.id = allocateLayerId();
      rec.name = "BEV gsd=" + fmtD(bev_ptr->gsd_m, 2) + "m Δh=" + fmtD(opts.depth_edge_thresh_m, 2) + "m";
      rec.params_summary = "Source: " + src_name + " | " + std::to_string(bev_ptr->width) + "×" +
                           std::to_string(bev_ptr->height) + " px, normEdge=" +
                           fmtD(opts.normal_edge_thresh_deg, 0) + "°, close=" +
                           std::to_string(opts.morph_close_radius) + "px (" + fmtD(ms, 1) + " ms)";
      rec.bev = bev_ptr;
      rec.source_vertices = std::move(src_pts);
      const std::uint32_t bid = rec.id;
      bev_order_.push_back(bid);
      bev_layers_[bid] = std::move(rec);

      rebuildSceneTree(LayerKind::BevStack, bid);
      onOpenBevLabDialog();
      if (auto_proj || auto_mesh) {
        onProjectBevTo3D(bid, true, auto_mesh);
      }

      std::string msg = "Built " + bev_layers_.at(bid).name + " (" +
                        std::to_string(bev_ptr->width) + "×" + std::to_string(bev_ptr->height) +
                        " px, reachable=" + fmtD(bev_ptr->reachable_area_m2, 0) +
                        " m², closedHoles=" + std::to_string(bev_ptr->closed_hole_pixels) +
                        " px, maxEDT=" + fmtD(bev_ptr->max_edt_m, 2) + " m) in " +
                        fmtD(ms, 1) + " ms.";
      if (bev_ptr->has_goal) {
        msg += bev_ptr->goal_reached ? " [GOAL REACHED]" : " [GOAL BLOCKED]";
      }
      appendLog(msg);
    }, Qt::QueuedConnection);
  });
}

void MainWindow::populatePlanTable(const std::vector<PlanRowMetrics>& rows) {
  tbl_plan_results_->setRowCount(static_cast<int>(rows.size()));
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    const auto& r = rows[static_cast<std::size_t>(i)];
    const std::string tag = r.status_tag.empty() ? (r.ok ? "OK" : "NO") : r.status_tag;
    tbl_plan_results_->setItem(i, 0, new QTableWidgetItem(QString::fromStdString(r.method)));
    auto* st_item = new QTableWidgetItem(QString::fromStdString(tag));
    st_item->setTextAlignment(Qt::AlignCenter);
    st_item->setForeground(r.ok ? QColor(24, 154, 72) : QColor(208, 56, 56));
    tbl_plan_results_->setItem(i, 1, st_item);
    tbl_plan_results_->setItem(i, 2, new QTableWidgetItem(r.ok ? QString::fromStdString(fmtD(r.length_m, 1)) : "-"));
    tbl_plan_results_->setItem(i, 3, new QTableWidgetItem(r.ok ? QString::fromStdString(fmtD(r.feas_pct, 1)) : "-"));
    tbl_plan_results_->setItem(i, 4, new QTableWidgetItem(r.ok ? QString::fromStdString(fmtD(r.max_roll_deg, 1)) : "-"));
    tbl_plan_results_->setItem(i, 5, new QTableWidgetItem(r.ok ? QString::fromStdString(fmtD(r.min_belly_m, 2)) : "-"));

    auto* vol_item = new QTableWidgetItem(
        (r.ok && r.swept_audited) ? QString::fromStdString(fmtD(r.swept_volume_m3, 1)) : "-");
    vol_item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    if (r.ok && r.swept_audited) {
      vol_item->setToolTip(QString::fromStdString(
          "Occupied swept 3D volume: " + fmtD(r.swept_volume_m3, 2) + " m³"));
    }
    tbl_plan_results_->setItem(i, 6, vol_item);

    auto* pts_item = new QTableWidgetItem(
        (r.ok && r.swept_audited) ? QString::number(static_cast<qulonglong>(r.intruding_pts)) : "-");
    pts_item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    if (r.ok && r.swept_audited) {
      pts_item->setForeground(r.intruding_pts == 0u ? QColor(24, 154, 72) : QColor(220, 32, 64));
      QFont f = pts_item->font();
      if (r.intruding_pts > 0u) f.setBold(true);
      pts_item->setFont(f);
      pts_item->setToolTip(QString::fromStdString(
          "Points strictly inside swept vehicle OBBs: " + std::to_string(r.intruding_pts) +
          " (max penetration " + fmtD(r.max_penetration_m * 100.0, 1) + " cm)"));
    }
    tbl_plan_results_->setItem(i, 7, pts_item);

    auto* hvol_item = new QTableWidgetItem(
        (r.ok && r.swept_audited) ? QString::fromStdString(fmtD(r.intersected_volume_m3, 3)) : "-");
    hvol_item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    if (r.ok && r.swept_audited) {
      hvol_item->setForeground(r.intruding_pts == 0u ? QColor(24, 154, 72) : QColor(220, 32, 64));
      hvol_item->setToolTip(QString::fromStdString(
          "Intersected 3D volume: " + fmtD(r.intersected_volume_m3, 3) + " m³ (" +
          fmtD(r.intersection_ratio_pct, 2) + "% of swept volume)"));
    }
    tbl_plan_results_->setItem(i, 8, hvol_item);

    tbl_plan_results_->setItem(i, 9, new QTableWidgetItem(QString::fromStdString(fmtD(r.time_ms, 1))));
  }
}

void MainWindow::stopReplayPlayback() {
  if (replay_timer_) {
    replay_timer_->stop();
  }
  if (btn_replay_play_) {
    btn_replay_play_->blockSignals(true);
    btn_replay_play_->setChecked(false);
    btn_replay_play_->setText(trU8("▶"));
    btn_replay_play_->blockSignals(false);
  }
}

void MainWindow::bindReplayPlanRun(std::uint32_t plan_id) {
  stopReplayPlayback();
  active_replay_plan_id_ = 0u;
  if (!cmb_replay_traj_ || !sld_replay_ || !btn_replay_play_ || !lbl_replay_telemetry_) {
    return;
  }

  cmb_replay_traj_->blockSignals(true);
  cmb_replay_traj_->clear();
  auto it = plan_runs_.find(plan_id);
  if (it == plan_runs_.end() || it->second.replays.empty()) {
    cmb_replay_traj_->blockSignals(false);
    sld_replay_->setEnabled(false);
    btn_replay_play_->setEnabled(false);
    lbl_replay_telemetry_->setText(
        trU8("Run planning (or select a Plan layer with a feasible route) to preview 3D vehicle pose."));
    if (viewport_) {
      viewport_->setVehiclePoseVisual(VehiclePoseVisual{});
    }
    return;
  }

  active_replay_plan_id_ = plan_id;
  for (const auto& rep : it->second.replays) {
    cmb_replay_traj_->addItem(makeColorSwatchIcon(rep.color), QString::fromStdString(rep.label));
  }
  // Default to the last replay in single-vehicle mode (TerraKin SE2) or first in 5-vehicle mode.
  const int def_idx = (it->second.replays.size() == 3u && it->second.replays[2].label == "TerraKin SE2")
                          ? 2
                          : 0;
  cmb_replay_traj_->setCurrentIndex(def_idx);
  cmb_replay_traj_->blockSignals(false);

  sld_replay_->blockSignals(true);
  sld_replay_->setValue(0);
  sld_replay_->setEnabled(true);
  sld_replay_->blockSignals(false);
  btn_replay_play_->setEnabled(true);
  updateReplayVehicleVisual();
}

void MainWindow::updateReplayVehicleVisual() {
  if (!viewport_ || active_replay_plan_id_ == 0u || !cmb_replay_traj_ || !sld_replay_) {
    return;
  }
  auto it = plan_runs_.find(active_replay_plan_id_);
  if (it == plan_runs_.end() || it->second.replays.empty()) {
    viewport_->setVehiclePoseVisual(VehiclePoseVisual{});
    return;
  }
  const int tidx = std::clamp(
      cmb_replay_traj_->currentIndex(), 0, static_cast<int>(it->second.replays.size()) - 1);
  const auto& rep = it->second.replays[static_cast<std::size_t>(tidx)];
  if (rep.states.empty()) {
    viewport_->setVehiclePoseVisual(VehiclePoseVisual{});
    return;
  }

  const double frac = static_cast<double>(sld_replay_->value()) /
                      static_cast<double>(std::max(1, sld_replay_->maximum()));
  const std::size_t idx = std::min<std::size_t>(
      rep.states.size() - 1u,
      static_cast<std::size_t>(std::llround(frac * static_cast<double>(rep.states.size() - 1u))));

  VehiclePoseVisual vis;
  vis.active = true;
  vis.base_type = rep.vehicle.base_type;
  vis.position = rep.ground_points[idx];
  vis.normal = rep.ground_normals[idx];
  vis.yaw_rad = static_cast<float>(rep.states[idx].yaw);
  vis.length = static_cast<float>(rep.vehicle.length);
  vis.width = static_cast<float>(rep.vehicle.width);
  vis.height = static_cast<float>(rep.vehicle.height);
  vis.wheelbase = static_cast<float>(rep.vehicle.wheelbase);
  vis.track_width = static_cast<float>(rep.vehicle.track_width);
  vis.ground_clearance = static_cast<float>(rep.vehicle.ground_clearance);
  vis.steer_angle_rad = rep.steer_rad[idx];
  vis.feasible = (rep.feasible[idx] != 0u);
  vis.color = rep.color;
  viewport_->setVehiclePoseVisual(vis);

  if (lbl_replay_telemetry_) {
    const float ov = rep.overhead_m[idx];
    const std::string clr_str = std::isfinite(ov) ? (fmtD(ov, 2) + "m") : "open";
    const std::string belly_str = std::isfinite(rep.belly_m[idx]) ? (fmtD(rep.belly_m[idx], 2) + "m") : "-";
    std::ostringstream oss;
    oss << rep.label << " [" << static_cast<int>(std::round(frac * 100.0)) << "%] | "
        << "Pitch " << fmtD(rep.pitch_deg[idx], 1) << "° / Roll " << fmtD(rep.roll_deg[idx], 1)
        << "° | Belly " << belly_str << " | Clear " << clr_str << " | "
        << (vis.feasible ? "FEASIBLE" : ("LIMIT: " + rep.limit_reason[idx]));
    lbl_replay_telemetry_->setText(QString::fromStdString(oss.str()));
  }
}

void MainWindow::applySweptAuditLayers(
    std::uint32_t plan_id,
    const std::vector<SweptVolumeAuditResult>& audits,
    const std::string& cloud_name) {
  auto pit = plan_runs_.find(plan_id);
  if (pit == plan_runs_.end()) return;
  auto& rec = pit->second;
  if (rec.run_group_id == 0u || !run_groups_.count(rec.run_group_id)) {
    rec.run_group_id = createRunGroup(rec.name, "Plan");
    registerLayerInRunGroup(rec.run_group_id, LayerKind::PlanRun, plan_id);
  }
  const std::uint32_t plan_rg = rec.run_group_id;

  std::ostringstream sum;
  std::size_t total_routes = 0u;
  std::size_t total_hits = 0u;
  double total_occ_m3 = 0.0;
  double total_int_m3 = 0.0;
  std::uint32_t last_cloud_id = 0u;
  std::uint32_t last_mesh_id = 0u;

  for (const auto& a : audits) {
    ++total_routes;
    total_occ_m3 += a.occupied_volume_m3;
    total_int_m3 += a.intersected_volume_m3;
    total_hits += a.intruding_point_count;

    // Update matching row in PlanRunRecord::rows.
    for (auto& row : rec.rows) {
      if (row.method == a.label) {
        row.swept_audited = true;
        row.swept_volume_m3 = a.occupied_volume_m3;
        row.intruding_pts = a.intruding_point_count;
        row.intersected_volume_m3 = a.intersected_volume_m3;
        row.intersection_ratio_pct = a.intersection_ratio_pct;
        row.max_penetration_m = a.max_penetration_m;
        break;
      }
    }

    // 1) Translucent 3D Occupied Swept Volume mesh (clean voxels in vehicle/teal tint,
    //    colliding voxels highlighted in vivid orange-red right inside the volume).
    if (!a.occupied_volume_mesh.indices.empty()) {
      MeshLayerRecord mrec;
      mrec.id = allocateLayerId();
      mrec.name = "OccupiedVol: " + a.label + " (" + fmtD(a.occupied_volume_m3, 1) + " m³)";
      mrec.params_summary =
          "Swept 3D OBB union @ voxel=" + fmtD(a.voxel_size_m, 2) + "m, z∈[" +
          fmtD(a.z_min_local_m, 2) + ", " + fmtD(a.z_max_local_m, 2) + "]m | " +
          std::to_string(a.occupied_voxel_count) + " voxels (" +
          fmtD(a.occupied_volume_m3, 2) + " m³) vs " + cloud_name;
      mrec.mesh = a.occupied_volume_mesh;
      mrec.visible = true;
      mrec.wireframe = false;
      mrec.use_solid_color = false;
      mrec.solid_color = Eigen::Vector3f(0.14f, 0.84f, 0.56f);
      mrec.opacity = 0.28f;
      mesh_order_.push_back(mrec.id);
      last_mesh_id = mrec.id;
      const auto& stored = (mesh_layers_[mrec.id] = std::move(mrec));
      registerLayerInRunGroup(plan_rg, LayerKind::Mesh, stored.id);
      if (active_recipe_run_group_id_ != 0u) {
        registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Mesh, stored.id);
      }
      viewport_->upsertMeshLayer(
          stored.id, stored.mesh, stored.visible, stored.wireframe,
          stored.use_solid_color, stored.solid_color, stored.opacity);
    }

    // 2) Distinct high-contrast Intersection Sub-Volume mesh + Prominent Intruding Point Cloud.
    if (a.intersects && !a.intersection_volume_mesh.indices.empty()) {
      MeshLayerRecord irec;
      irec.id = allocateLayerId();
      irec.name = "IntersectVol: " + a.label + " (" + fmtD(a.intersected_volume_m3, 3) + " m³)";
      irec.params_summary =
          "Colliding voxels: " + std::to_string(a.colliding_voxel_count) + " (" +
          fmtD(a.intersected_volume_m3, 3) + " m³, " + fmtD(a.intersection_ratio_pct, 2) +
          "% of swept vol), max pen=" + fmtD(a.max_penetration_m * 100.0, 1) + " cm";
      irec.mesh = a.intersection_volume_mesh;
      irec.visible = true;
      irec.wireframe = false;
      irec.use_solid_color = false;
      irec.solid_color = Eigen::Vector3f(1.00f, 0.16f, 0.12f);
      irec.opacity = 0.66f;
      mesh_order_.push_back(irec.id);
      last_mesh_id = irec.id;
      const auto& stored = (mesh_layers_[irec.id] = std::move(irec));
      registerLayerInRunGroup(plan_rg, LayerKind::Mesh, stored.id);
      if (active_recipe_run_group_id_ != 0u) {
        registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Mesh, stored.id);
      }
      viewport_->upsertMeshLayer(
          stored.id, stored.mesh, stored.visible, stored.wireframe,
          stored.use_solid_color, stored.solid_color, stored.opacity);
    }

    if (!a.intruding_points.empty()) {
      CloudLayerRecord crec;
      crec.id = allocateLayerId();
      crec.name = "IntrusionPts: " + a.label + " (" + std::to_string(a.intruding_point_count) + " pts)";
      crec.params_summary =
          "Points inside occupied 3D vehicle volume vs " + cloud_name +
          " | max pen=" + fmtD(a.max_penetration_m * 100.0, 1) + " cm, mean=" +
          fmtD(a.mean_penetration_m * 100.0, 1) + " cm | poses=" +
          std::to_string(a.affected_pose_count) + "/" + std::to_string(a.dense_pose_count) +
          " | cls(G/C/O/U)=" + std::to_string(a.intruding_ground_cls) + "/" +
          std::to_string(a.intruding_canopy_cls) + "/" +
          std::to_string(a.intruding_obstacle_cls) + "/" +
          std::to_string(a.intruding_other_cls);
      crec.vertices = a.intruding_points;
      crec.visible = true;
      // Mode 0 (RGB) renders the vivid orange-red -> neon magenta-crimson penetration ramp
      // baked into every intruding vertex at 2.8x point scale so they stand out unmistakably.
      crec.color_mode_override = 0;
      crec.tint = Eigen::Vector3f(1.00f, 0.08f, 0.36f);
      crec.point_size_scale = 2.8f;
      cloud_order_.push_back(crec.id);
      last_cloud_id = crec.id;
      const auto& stored = (cloud_layers_[crec.id] = std::move(crec));
      registerLayerInRunGroup(plan_rg, LayerKind::Cloud, stored.id);
      if (active_recipe_run_group_id_ != 0u) {
        registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::Cloud, stored.id);
      }
      viewport_->upsertCloudLayer(
          stored.id, stored.vertices, stored.visible, stored.color_mode_override,
          stored.tint, stored.point_size_scale);
    }

    if (total_routes > 1u) sum << "\n";
    sum << a.label << ": Vol=" << fmtD(a.occupied_volume_m3, 2) << " m³ | ";
    if (!a.intersects) {
      sum << "CLEAN (0 pts, 0.000 m³)";
    } else {
      sum << "INTERSECTS " << a.intruding_point_count << " pts, "
          << fmtD(a.intersected_volume_m3, 3) << " m³ (" << fmtD(a.intersection_ratio_pct, 2)
          << "%), max pen " << fmtD(a.max_penetration_m * 100.0, 1) << " cm, "
          << a.affected_pose_count << "/" << a.dense_pose_count << " poses";
    }

    appendLog("  [SweptVol] " + a.label + " | Occupied=" + fmtD(a.occupied_volume_m3, 2) +
              " m³ (" + std::to_string(a.occupied_voxel_count) + " vox @ " +
              fmtD(a.voxel_size_m, 2) + "m, z∈[" + fmtD(a.z_min_local_m, 2) + "," +
              fmtD(a.z_max_local_m, 2) + "]m) | Intersects=" +
              (a.intersects ? "YES" : "NO") + " | IntrudingPts=" +
              std::to_string(a.intruding_point_count) + " | IntersectVol=" +
              fmtD(a.intersected_volume_m3, 3) + " m³ (" + fmtD(a.intersection_ratio_pct, 2) +
              "%) | MaxPen=" + fmtD(a.max_penetration_m * 100.0, 1) +
              " cm | Poses=" + std::to_string(a.affected_pose_count) + "/" +
              std::to_string(a.dense_pose_count) + " | Cls(G/C/O/U)=" +
              std::to_string(a.intruding_ground_cls) + "/" +
              std::to_string(a.intruding_canopy_cls) + "/" +
              std::to_string(a.intruding_obstacle_cls) + "/" +
              std::to_string(a.intruding_other_cls));
  }

  if (total_routes == 0u) {
    rec.swept_summary = "No matching routes in selected scope to audit.";
  } else {
    rec.swept_summary = sum.str();
  }

  populatePlanTable(rec.rows);
  if (lbl_swept_summary_) {
    lbl_swept_summary_->setText(QString::fromStdString(rec.swept_summary));
  }
  (void)last_cloud_id;
  (void)last_mesh_id;
  (void)total_occ_m3;
  (void)total_int_m3;
  (void)total_hits;
  rebuildSceneTree(LayerKind::PlanRun, plan_id);
}

void MainWindow::onRunSweptVolumeAudit() {
  std::uint32_t pid = 0u;
  if (selected_kind_ == LayerKind::PlanRun && plan_runs_.count(selected_id_)) {
    pid = selected_id_;
  } else if (active_replay_plan_id_ != 0u && plan_runs_.count(active_replay_plan_id_)) {
    pid = active_replay_plan_id_;
  } else if (!plan_order_.empty()) {
    pid = plan_order_.back();
  }
  if (pid == 0u) {
    appendLog("Run TerraKin Route Planning first (or select a Plan layer) before auditing swept volumes.");
    return;
  }
  runSweptVolumeAuditForPlan(pid);
}

void MainWindow::runSweptVolumeAuditForPlan(std::uint32_t plan_id) {
  auto pit = plan_runs_.find(plan_id);
  if (pit == plan_runs_.end() || pit->second.replays.empty()) {
    appendLog("Selected Plan layer has no planned trajectories to audit.");
    return;
  }

  // Prefer the active cloud layer (or fall back to the plan's original source cloud).
  const CloudLayerRecord* cloud_rec = activeCloudLayer();
  if ((!cloud_rec || cloud_rec->vertices.empty()) && pit->second.source_cloud_id != 0u &&
      cloud_layers_.count(pit->second.source_cloud_id)) {
    cloud_rec = &cloud_layers_.at(pit->second.source_cloud_id);
  }
  if (!cloud_rec || cloud_rec->vertices.empty()) {
    appendLog("No point cloud layer available for swept-volume intersection check.");
    return;
  }

  const int scope = cmb_swept_scope_ ? cmb_swept_scope_->currentIndex() : 0;
  const std::string sel_label =
      cmb_replay_traj_ ? cmb_replay_traj_->currentText().toStdString() : std::string();
  const auto& rec = pit->second;

  auto isRowAccepted = [&](const std::string& label) -> bool {
    for (const auto& r : rec.rows) {
      if (r.method == label) return r.ok && r.status_tag == "OK";
    }
    return true;
  };

  std::vector<PlanTrajectoryReplay> targets;
  for (const auto& rep : rec.replays) {
    if (scope == 0 && !isRowAccepted(rep.label)) continue;
    if (scope == 1 && !sel_label.empty() && rep.label != sel_label) continue;
    targets.push_back(rep);
  }
  if (targets.empty() && scope == 0) {
    // Fallback if all succeeded routes carry WARN status: audit them instead of returning blank.
    targets = rec.replays;
    appendLog("No strict 'OK' routes in " + rec.name + "; auditing all planned routes (WARN) instead.");
  }
  if (targets.empty()) {
    appendLog("No matching trajectories selected for swept-volume analysis.");
    return;
  }

  SweptVolumeAuditOptions opts;
  opts.voxel_size_m = spn_swept_voxel_ ? spn_swept_voxel_->value() : 0.15;
  opts.use_ground_clearance = chk_swept_clearance_ ? chk_swept_clearance_->isChecked() : true;
  opts.build_volume_mesh = true;

  const auto cloud_verts = cloud_rec->vertices;
  const std::string cloud_name = cloud_rec->name;

  launchWorker(
      "Computing 3D Swept Occupied Volumes & Point-Cloud Intrusion (OpenMP)...",
      [this, plan_id, targets = std::move(targets), cloud_verts = std::move(cloud_verts),
       cloud_name, opts]() {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<SweptVolumeAuditResult> audits;
        audits.reserve(targets.size());
        for (const auto& rep : targets) {
          std::vector<VehiclePose3D> poses;
          poses.reserve(rep.states.size());
          for (std::size_t i = 0; i < rep.states.size(); ++i) {
            VehiclePose3D p;
            p.ground_pos = rep.ground_points[i];
            p.ground_normal = rep.ground_normals[i];
            p.yaw_rad = static_cast<float>(rep.states[i].yaw);
            poses.push_back(p);
          }
          SweptVolumeAuditOptions local_opts = opts;
          local_opts.free_voxel_color =
              (rep.color.norm() > 0.1f) ? (0.45f * rep.color + 0.55f * Eigen::Vector3f(0.14f, 0.86f, 0.58f))
                                        : Eigen::Vector3f(0.14f, 0.84f, 0.56f);
          audits.push_back(analyzeRouteSweptVolume(rep.vehicle, poses, cloud_verts, local_opts, rep.label));
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();

        QMetaObject::invokeMethod(
            this,
            [this, plan_id, audits = std::move(audits), cloud_name, ms]() {
              appendLog("Swept 3D Volume & Point-Cloud Intrusion Audit finished in " +
                        fmtD(ms, 1) + " ms against '" + cloud_name + "':");
              applySweptAuditLayers(plan_id, audits, cloud_name);
            },
            Qt::QueuedConnection);
      });
}

void MainWindow::onRunTerraKinPlanning() {
  const CloudLayerRecord* src = nullptr;
  if (recipe_step_override_.active && recipe_step_override_.cloud_id != 0u &&
      cloud_layers_.count(recipe_step_override_.cloud_id)) {
    src = &cloud_layers_.at(recipe_step_override_.cloud_id);
  } else if (last_rising_surface_ && last_rising_surface_->valid_tiles > 0u &&
             last_rising_cloud_id_ != 0u && cloud_layers_.count(last_rising_cloud_id_)) {
    src = &cloud_layers_.at(last_rising_cloud_id_);
  } else {
    src = activeCloudLayer();
  }
  if (!src || src->vertices.empty()) {
    appendLog("Extract an ROI into a Cloud Layer (and optionally run Rising Planes) before planning.");
    return;
  }
  if (vehicles_.empty()) {
    appendLog("No vehicle models loaded. Cannot run TerraKin planning.");
    return;
  }

  const bool compare_all_5 = (cmb_plan_mode_ != nullptr && cmb_plan_mode_->currentIndex() == 1);
  const int vidx = std::clamp(cmb_vehicle_->currentIndex(), 0,
                              static_cast<int>(vehicles_.size()) - 1);
  const VehicleModel selected_vehicle = vehicles_[static_cast<std::size_t>(vidx)];

  std::vector<VehicleModel> compare_vehicles;
  if (compare_all_5) {
    const std::size_t core_n = std::min(vehicle_library_.coreCount(), vehicles_.size());
    for (std::size_t i = 0; i < core_n; ++i) {
      compare_vehicles.push_back(vehicles_[i]);
    }
    if (compare_vehicles.empty()) {
      compare_vehicles = VehicleLibrary::coreArchetypes();
    }
  }

  PlanRequest req;
  req.start = {spn_start_x_->value(), spn_start_y_->value(),
               spn_start_yaw_->value() * kPi / 180.0, 0.0};
  req.goal = {spn_goal_x_->value(), spn_goal_y_->value(),
              spn_goal_yaw_->value() * kPi / 180.0, 0.0};
  req.timeout_sec = 8.0;

  const double res = spn_plan_res_->value();
  const bool sep_canopy = chk_plan_canopy_->isChecked();
  const bool filt_roofs = chk_plan_roofs_->isChecked();
  const double rp_obs_min_m =
      spn_rp_filt_min_cm_ ? std::clamp(spn_rp_filt_min_cm_->value() * 0.01, 0.15, 0.60) : 0.25;
  const auto cloud = src->vertices;
  const std::string src_name = src->name;
  const std::uint32_t src_cloud_id = src->id;
  const auto surf = recipe_step_override_.active ? recipe_step_override_.surface : last_rising_surface_;
  const auto nogo = recipe_step_override_.active ? recipe_step_override_.nogo : last_nogo_map_;
  const float run_z_offset = static_cast<float>(plan_order_.size()) * 0.20f;
  const bool auto_swept_audit = chk_swept_auto_ ? chk_swept_auto_->isChecked() : true;
  const int swept_scope = cmb_swept_scope_ ? cmb_swept_scope_->currentIndex() : 0;
  SweptVolumeAuditOptions swept_opts;
  swept_opts.voxel_size_m = spn_swept_voxel_ ? spn_swept_voxel_->value() : 0.15;
  swept_opts.use_ground_clearance = chk_swept_clearance_ ? chk_swept_clearance_->isChecked() : true;
  swept_opts.build_volume_mesh = true;

  const std::string busy_label = compare_all_5
                                     ? "Comparing All 5 Core Vehicles (TerraKin SE2, OpenMP)..."
                                     : "Running B1 + B2 + TerraKin SE(2) Planners...";

  launchWorker(
      busy_label,
      [this, cloud, surf, nogo, selected_vehicle, compare_vehicles, compare_all_5,
       req, res, sep_canopy, filt_roofs, rp_obs_min_m, src_name, src_cloud_id, run_z_offset,
       auto_swept_audit, swept_scope, swept_opts]() {
        const auto t_map0 = std::chrono::steady_clock::now();
        TerrainMap tmap;
        const bool used_rising = (surf && surf->valid_tiles > 0u);
        const bool used_nogo = used_rising && (nogo && nogo->width > 0 && nogo->height > 0);
        if (used_rising) {
          RisingTerrainMapOptions rtopts;
          rtopts.resolution_m = res;
          rtopts.min_obstacle_height_m = rp_obs_min_m;
          rtopts.vertical_obstacle_max_m = sep_canopy ? 2.00 : 4.50;
          rtopts.max_overhead_check_m = sep_canopy ? 5.00 : 4.50;
          rtopts.mark_bridged_as_obstacle = filt_roofs;
          tmap = buildTerrainMapFromRisingSurface(*surf, cloud, rtopts, used_nogo ? nogo.get() : nullptr);
        } else {
          std::vector<TerrainPoint> tpts;
          tpts.reserve(cloud.size());
          for (const auto& v : cloud) {
            tpts.push_back(TerrainPoint{v.x, v.y, v.z, SurfaceClass::Asphalt, v.intensity >= 160});
          }
          TerrainBuildOptions topts;
          topts.resolution = res;
          topts.patch_radius = std::max(0.75, 2.0 * res);
          topts.filter_canopy_and_obstacles = sep_canopy;
          topts.filter_disconnected_roofs = filt_roofs;
          tmap = TerrainMap::buildFromPointCloud(tpts, topts);
        }
        const double map_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_map0).count();

        if (tmap.width() <= 0 || tmap.height() <= 0) {
          QMetaObject::invokeMethod(
              this,
              [this]() { appendLog("TerraKin Planning aborted: TerrainMap grid is empty."); },
              Qt::QueuedConnection);
          return;
        }

        const TraversabilityEvaluator eval;
        PathLayerVisual pvis;
        pvis.visible = true;
        std::vector<PlanRowMetrics> rows;
        std::vector<PlanTrajectoryReplay> replays;

        auto sampleGroundZ = [&](double wx, double wy) -> float {
          if (used_rising) {
            double zg = 0.0;
            Eigen::Vector3d ng(0.0, 0.0, 1.0);
            if (surf->evaluateGround(wx, wy, zg, ng) && std::isfinite(zg)) {
              return static_cast<float>(zg);
            }
          }
          int ix = 0, iy = 0;
          if (tmap.worldToGrid(wx, wy, ix, iy) && tmap.at(ix, iy).valid) {
            return static_cast<float>(tmap.at(ix, iy).elevation);
          }
          return 0.0f;
        };

        const RisingPlaneResult* surf_raw = used_rising ? surf.get() : nullptr;

        std::vector<std::string> diag_notes;

        auto diagnoseFailure = [&](const VehicleModel& veh, const PlanResult& pr) -> std::string {
          const auto ps = eval.evaluatePose(tmap, veh, req.start.x, req.start.y, req.start.yaw);
          if (!ps.feasible) {
            diag_notes.push_back(
                veh.name + " Start pose rejected: " + toString(ps.limiting_factor) +
                " (rough=" + fmtD(ps.max_roughness, 3) + "/" + fmtD(veh.max_roughness, 3) +
                "m, step=" + fmtD(ps.max_step, 3) + "/" + fmtD(veh.max_step_height, 3) +
                "m, pitch=" + fmtD(std::abs(ps.pitch_rad) * 180.0 / kPi, 1) + "/" +
                fmtD(veh.max_pitch_deg, 1) + "°, roll=" +
                fmtD(std::abs(ps.roll_rad) * 180.0 / kPi, 1) + "/" +
                fmtD(veh.effectiveRollLimitRad() * 180.0 / kPi, 1) + "°)");
            return "S:" + shortLimitingTag(ps.limiting_factor);
          }
          const auto pg = eval.evaluatePose(tmap, veh, req.goal.x, req.goal.y, req.goal.yaw);
          if (!pg.feasible) {
            diag_notes.push_back(
                veh.name + " Goal pose rejected: " + toString(pg.limiting_factor) +
                " (rough=" + fmtD(pg.max_roughness, 3) + "/" + fmtD(veh.max_roughness, 3) +
                "m, step=" + fmtD(pg.max_step, 3) + "/" + fmtD(veh.max_step_height, 3) +
                "m, pitch=" + fmtD(std::abs(pg.pitch_rad) * 180.0 / kPi, 1) + "/" +
                fmtD(veh.max_pitch_deg, 1) + "°, roll=" +
                fmtD(std::abs(pg.roll_rad) * 180.0 / kPi, 1) + "/" +
                fmtD(veh.effectiveRollLimitRad() * 180.0 / kPi, 1) + "°)");
            return "G:" + shortLimitingTag(pg.limiting_factor);
          }
          // Count dominant limiting factor across map cells so user sees why corridor closed.
          const auto t2d = eval.evaluate(tmap, veh);
          std::array<std::size_t, 12> lf_cnt{};
          std::size_t valid_n = 0, feas_n = 0;
          for (int iy = 0; iy < t2d.height(); ++iy) {
            for (int ix = 0; ix < t2d.width(); ++ix) {
              if (!tmap.at(ix, iy).valid) continue;
              ++valid_n;
              if (t2d.at(ix, iy).feasible) ++feas_n;
              else ++lf_cnt[static_cast<std::size_t>(t2d.at(ix, iy).limiting_factor)];
            }
          }
          LimitingFactor top_lf = LimitingFactor::VerticalObstacle;
          std::size_t top_cnt = 0;
          for (std::size_t k = 2; k < lf_cnt.size(); ++k) {
            if (lf_cnt[k] > top_cnt) {
              top_cnt = lf_cnt[k];
              top_lf = static_cast<LimitingFactor>(k);
            }
          }
          const double fpct = 100.0 * static_cast<double>(feas_n) /
                              static_cast<double>(std::max<std::size_t>(1u, valid_n));
          diag_notes.push_back(
              veh.name + " blocked mid-corridor (" + pr.message + "; map feas=" +
              fmtD(fpct, 1) + "%, top constraint=" + toString(top_lf) + ")");
          return "Blocked";
        };

        if (!compare_all_5) {
          const TraversabilityMap dummy_trav = eval.evaluate(tmap, selected_vehicle);
          const std::array<std::pair<HybridAStarMode, Eigen::Vector3f>, 3> modes = {{
              {HybridAStarMode::StandardBinary, Eigen::Vector3f(1.00f, 0.36f, 0.36f)},
              {HybridAStarMode::IsotropicTraversability, Eigen::Vector3f(1.00f, 0.74f, 0.20f)},
              {HybridAStarMode::TerraKinSE2, Eigen::Vector3f(0.24f, 0.76f, 1.00f)},
          }};
          const std::array<std::string, 3> labels = {"B1 Binary", "B2 Isotropic", "TerraKin SE2"};
          const double veh_step = std::clamp(
              std::max(2.2 * res, 0.45 * selected_vehicle.wheelbase), 0.95, 1.85);
          const float strip_w = std::clamp(static_cast<float>(selected_vehicle.width), 0.80f, 2.60f);

          for (std::size_t m = 0; m < 3; ++m) {
            HybridAStarOptions hopts;
            hopts.mode = modes[m].first;
            hopts.xy_resolution = res;
            hopts.step_length = veh_step;
            hopts.collision_substeps = 5;
            const HybridAStarPlanner planner(hopts);

            const auto t0 = std::chrono::steady_clock::now();
            const PlanResult pr = planner.plan(tmap, dummy_trav, selected_vehicle, req);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();

            PlanRowMetrics r;
            r.method = labels[m];
            r.ok = pr.success;
            r.time_ms = ms;
            if (pr.success && !pr.trajectory.empty()) {
              const auto aud = auditTrajectory(tmap, selected_vehicle, eval, pr.trajectory);
              r.length_m = aud.path_length_m;
              r.feas_pct = 100.0 * aud.feasible_ratio;
              r.max_roll_deg = aud.max_abs_roll_deg;
              r.min_belly_m = aud.min_belly_clearance_m;
              r.status_tag = (aud.infeasible_poses == 0u) ? "OK" : "WARN";

              auto rep = buildReplayFromTrajectory(
                  labels[m], selected_vehicle, modes[m].second, pr.trajectory, tmap, eval, surf_raw);

              RenderTrajectory rt;
              rt.label = labels[m];
              rt.color = modes[m].second;
              rt.width_m = strip_w;
              // Flush terrain drape (10..18 cm above ground), stacked gently so TerraKin SE2 sits on top.
              rt.ground_offset_m = 0.10f + 0.18f * run_z_offset + static_cast<float>(m) * 0.035f;
              rt.points = rep.ground_points;
              rt.normals = rep.ground_normals;
              pvis.trajectories.push_back(std::move(rt));
              replays.push_back(std::move(rep));
            } else {
              r.status_tag = (m == 2u) ? diagnoseFailure(selected_vehicle, pr) : "NoPath";
            }
            rows.push_back(std::move(r));
          }
        } else {
          const std::array<Eigen::Vector3f, 5> palette = {{
              Eigen::Vector3f(0.24f, 0.86f, 1.00f),  // Motorcycle (Bright Sky Cyan)
              Eigen::Vector3f(0.24f, 0.96f, 0.54f),  // AGV (Bright Mint Emerald)
              Eigen::Vector3f(0.38f, 0.68f, 1.00f),  // Passenger Car (Electric Blue)
              Eigen::Vector3f(1.00f, 0.78f, 0.22f),  // Jeep (Luminous Amber)
              Eigen::Vector3f(1.00f, 0.40f, 0.40f),  // Truck (Bright Coral Red)
          }};

          const std::size_t nv = compare_vehicles.size();
          struct SlotOut {
            PlanRowMetrics row;
            bool has_traj = false;
            RenderTrajectory rtraj;
            PlanTrajectoryReplay replay;
            std::string fail_msg;
          };
          std::vector<SlotOut> veh_results(nv);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
          for (int i = 0; i < static_cast<int>(nv); ++i) {
            const auto& veh = compare_vehicles[static_cast<std::size_t>(i)];
            const Eigen::Vector3f col = palette[static_cast<std::size_t>(i) % palette.size()];
            const TraversabilityMap dummy_trav = eval.evaluate(tmap, veh);

            HybridAStarOptions hopts;
            hopts.mode = HybridAStarMode::TerraKinSE2;
            hopts.xy_resolution = res;
            hopts.step_length = std::clamp(std::max(2.2 * res, 0.45 * veh.wheelbase), 0.95, 1.85);
            hopts.collision_substeps = 5;
            const HybridAStarPlanner planner(hopts);

            const auto t0 = std::chrono::steady_clock::now();
            const PlanResult pr = planner.plan(tmap, dummy_trav, veh, req);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();

            SlotOut out;
            out.row.method = veh.name;
            out.row.ok = pr.success;
            out.row.time_ms = ms;
            if (pr.success && !pr.trajectory.empty()) {
              const auto aud = auditTrajectory(tmap, veh, eval, pr.trajectory);
              out.row.length_m = aud.path_length_m;
              out.row.feas_pct = 100.0 * aud.feasible_ratio;
              out.row.max_roll_deg = aud.max_abs_roll_deg;
              out.row.min_belly_m = aud.min_belly_clearance_m;
              out.row.status_tag = (aud.infeasible_poses == 0u) ? "OK" : "WARN";

              out.replay = buildReplayFromTrajectory(
                  veh.name, veh, col, pr.trajectory, tmap, eval, surf_raw);
              out.has_traj = true;
              out.rtraj.label = veh.name;
              out.rtraj.color = col;
              out.rtraj.width_m = std::clamp(static_cast<float>(veh.width), 0.80f, 2.60f);
              // Wider vehicles sit slightly lower so narrower strips remain crisp on top.
              out.rtraj.ground_offset_m =
                  0.10f + 0.18f * run_z_offset + static_cast<float>(nv - 1u - static_cast<std::size_t>(i)) * 0.03f;
              out.rtraj.points = out.replay.ground_points;
              out.rtraj.normals = out.replay.ground_normals;
            } else {
              out.fail_msg = pr.message;
            }
            veh_results[static_cast<std::size_t>(i)] = std::move(out);
          }

          rows.reserve(nv);
          for (std::size_t i = 0; i < nv; ++i) {
            auto& sl = veh_results[i];
            if (!sl.row.ok) {
              PlanResult dummy_pr;
              dummy_pr.message = sl.fail_msg;
              sl.row.status_tag = diagnoseFailure(compare_vehicles[i], dummy_pr);
            }
            rows.push_back(std::move(sl.row));
            if (sl.has_traj) {
              pvis.trajectories.push_back(std::move(sl.rtraj));
              replays.push_back(std::move(sl.replay));
            }
          }
        }

        pvis.has_start = true;
        pvis.start_pos = Eigen::Vector3f(
            static_cast<float>(req.start.x),
            static_cast<float>(req.start.y),
            sampleGroundZ(req.start.x, req.start.y));
        pvis.start_yaw = static_cast<float>(req.start.yaw);
        pvis.has_goal = true;
        pvis.goal_pos = Eigen::Vector3f(
            static_cast<float>(req.goal.x),
            static_cast<float>(req.goal.y),
            sampleGroundZ(req.goal.x, req.goal.y));
        pvis.goal_yaw = static_cast<float>(req.goal.yaw);

        const std::string terrain_src =
            used_nogo ? "RisingPlanes+NoGo" : (used_rising ? "RisingPlanes" : "RawCloud");

        // Automatic 3D Swept Occupied Volume & Point-Cloud Intrusion Audit on accepted routes.
        std::vector<SweptVolumeAuditResult> swept_audits;
        if (auto_swept_audit && !replays.empty()) {
          auto isAcceptedRow = [&](const std::string& lbl) -> bool {
            for (const auto& r : rows) {
              if (r.method == lbl) return r.ok && r.status_tag == "OK";
            }
            return true;
          };
          std::vector<std::size_t> target_indices;
          for (std::size_t ri = 0; ri < replays.size(); ++ri) {
            if (swept_scope == 0 && !isAcceptedRow(replays[ri].label)) continue;
            target_indices.push_back(ri);
          }
          if (target_indices.empty() && swept_scope == 0) {
            for (std::size_t ri = 0; ri < replays.size(); ++ri) target_indices.push_back(ri);
          }
          swept_audits.reserve(target_indices.size());
          for (const std::size_t ri : target_indices) {
            const auto& rep = replays[ri];
            std::vector<VehiclePose3D> poses;
            poses.reserve(rep.states.size());
            for (std::size_t k = 0; k < rep.states.size(); ++k) {
              VehiclePose3D p;
              p.ground_pos = rep.ground_points[k];
              p.ground_normal = rep.ground_normals[k];
              p.yaw_rad = static_cast<float>(rep.states[k].yaw);
              poses.push_back(p);
            }
            SweptVolumeAuditOptions lopts = swept_opts;
            lopts.free_voxel_color =
                (rep.color.norm() > 0.1f)
                    ? (0.45f * rep.color + 0.55f * Eigen::Vector3f(0.14f, 0.86f, 0.58f))
                    : Eigen::Vector3f(0.14f, 0.84f, 0.56f);
            swept_audits.push_back(
                analyzeRouteSweptVolume(rep.vehicle, poses, cloud, lopts, rep.label));
          }
        }

        QMetaObject::invokeMethod(
            this,
            [this, pvis = std::move(pvis), rows = std::move(rows), replays = std::move(replays),
             diag_notes = std::move(diag_notes), swept_audits = std::move(swept_audits),
             vname = selected_vehicle.name, compare_all_5, src_name, src_cloud_id,
             terrain_src, res, map_ms]() mutable {
              PlanRunRecord rec;
              rec.id = allocateLayerId();
              rec.source_cloud_id = src_cloud_id;
              rec.name = compare_all_5
                             ? ("Plan #" + std::to_string(plan_order_.size() + 1u) + ": 5-Vehicle Compare")
                             : ("Plan #" + std::to_string(plan_order_.size() + 1u) + ": " + vname);
              rec.params_summary =
                  "Terrain: " + terrain_src + " (" + src_name + ", res=" + fmtD(res, 2) +
                  "m, map=" + fmtD(map_ms, 0) + "ms) | " +
                  (compare_all_5 ? "5 Core Vehicles (TerraKin SE2)" : ("Vehicle: " + vname));
              pvis.id = rec.id;
              rec.visual = std::move(pvis);
              rec.rows = std::move(rows);
              rec.replays = std::move(replays);

              plan_order_.push_back(rec.id);
              const std::uint32_t plan_rg = createRunGroup(rec.name, "Plan");
              rec.run_group_id = plan_rg;
              plan_runs_[rec.id] = std::move(rec);
              const std::uint32_t pid = plan_order_.back();
              registerLayerInRunGroup(plan_rg, LayerKind::PlanRun, pid);
              if (active_recipe_run_group_id_ != 0u) {
                registerLayerInRunGroup(active_recipe_run_group_id_, LayerKind::PlanRun, pid);
              }
              if (recipe_running_ && active_recipe_node_id_ > 0) {
                recipe_bus_.plans[{active_recipe_node_id_, "plan"}] = pid;
              }
              refreshRunGroupCombo(plan_rg);
              const auto& added = plan_runs_.at(pid);
              viewport_->upsertPathLayer(added.visual);
              populatePlanTable(added.rows);
              bindReplayPlanRun(pid);
              rebuildSceneTree(LayerKind::PlanRun, pid);

              int ok_count = 0;
              for (const auto& row : added.rows) {
                if (row.ok) ++ok_count;
              }
              appendLog("Added Plan Layer '" + added.name + "' [" + terrain_src +
                        ", map " + fmtD(map_ms, 1) + " ms | " + std::to_string(ok_count) + "/" +
                        std::to_string(added.rows.size()) + " feasible].");
              for (const auto& dn : diag_notes) {
                appendLog("  [Diag] " + dn);
              }
              if (!swept_audits.empty()) {
                applySweptAuditLayers(pid, swept_audits, src_name);
              } else if (lbl_swept_summary_) {
                lbl_swept_summary_->setText(
                    trU8("No routes auto-audited; click 'Analyze Swept Volumes & Plot Intrusion -> 3D' to inspect."));
              }
            },
            Qt::QueuedConnection);
      });
}

void MainWindow::onStatsUpdated(const ViewportStats& stats) {
  std::ostringstream oss;
  oss << "Points: " << stats.rendered_points
      << " | Tris: " << stats.rendered_triangles
      << " | Nodes: " << stats.visible_nodes << "/" << stats.cached_nodes
      << " | VRAM: " << fmtD(stats.vram_mb, 1) << " MB"
      << " | FPS: " << fmtD(stats.fps, 1);
  if (stats.refining) {
    oss << " [streaming]";
  }
  lbl_stats_->setText(QString::fromStdString(oss.str()));
}

}  // namespace tkp::studio
