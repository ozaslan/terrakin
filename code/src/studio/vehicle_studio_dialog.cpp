#include "tkp/studio/vehicle_studio_dialog.hpp"

#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QMenu>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace tkp::studio {

namespace {

constexpr double kPi = 3.14159265358979323846;

QString trU8(const char* s) { return QString::fromUtf8(s); }

std::string fmtV(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

QDoubleSpinBox* makeSpin(
    double lo, double hi, double val, double step, int dec, const char* suffix = "") {
  auto* s = new QDoubleSpinBox();
  s->setRange(lo, hi);
  s->setSingleStep(step);
  s->setDecimals(dec);
  s->setValue(val);
  if (suffix[0] != '\0') s->setSuffix(trU8(suffix));
  return s;
}

QWidget* makePair(QWidget* a, QWidget* b) {
  auto* w = new QWidget();
  auto* hl = new QHBoxLayout(w);
  hl->setContentsMargins(0, 0, 0, 0);
  hl->setSpacing(4);
  hl->addWidget(a, 1);
  hl->addWidget(b, 1);
  return w;
}

int baseTypeToIndex(const std::string& bt) {
  const std::string n = VehicleLibrary::normalizeBaseType(bt);
  if (n == "motorcycle") return 0;
  if (n == "agv") return 1;
  if (n == "passenger_car") return 2;
  if (n == "jeep") return 3;
  if (n == "truck") return 4;
  return 5;
}

std::string indexToBaseType(int idx) {
  switch (idx) {
    case 0: return "motorcycle";
    case 1: return "agv";
    case 2: return "passenger_car";
    case 3: return "jeep";
    case 4: return "truck";
    default: return "custom";
  }
}

QString baseTypeLabel(const std::string& bt) {
  const std::string n = VehicleLibrary::normalizeBaseType(bt);
  if (n == "motorcycle") return "Motorcycle";
  if (n == "agv") return "AGV";
  if (n == "passenger_car") return "Passenger Car";
  if (n == "jeep") return "Jeep";
  if (n == "truck") return "Truck";
  return "Custom";
}

}  // namespace

// ============================================================================
// Live 3-View CAD Blueprint Canvas (Side Pitch, Front Roll/Tip, Top Steering)
// ============================================================================
class VehicleBlueprintCanvas : public QWidget {
 public:
  explicit VehicleBlueprintCanvas(QWidget* parent = nullptr) : QWidget(parent) {
    setMinimumHeight(235);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  }

  void setModel(const VehicleModel& m) {
    model_ = m;
    update();
  }

 protected:
  void paintEvent(QPaintEvent*) override {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(18, 23, 33));

    const int pad = 8;
    const int avail_w = std::max(60, width() - 4 * pad);
    const int panel_w = avail_w / 3;
    const int panel_h = std::max(60, height() - 2 * pad);

    const QRect r_side(pad, pad, panel_w, panel_h);
    const QRect r_front(2 * pad + panel_w, pad, panel_w, panel_h);
    const QRect r_top(3 * pad + 2 * panel_w, pad, width() - (3 * pad + 2 * panel_w) - pad, panel_h);

    drawPanelFrame(p, r_side, QString("SIDE VIEW  |  Max Pitch ±%1°").arg(model_.max_pitch_deg, 0, 'f', 1));
    drawPanelFrame(p, r_front, QString("FRONT VIEW  |  Max Roll ±%1°").arg(model_.max_roll_deg, 0, 'f', 1));
    const QString steer_hdr =
        (model_.locomotion == LocomotionType::TrackedSkidSteer)
            ? QString("TOP VIEW  |  0-Turn Skid-Steer")
            : QString("TOP VIEW  |  δ=%1°  R=%2m")
                  .arg(model_.effectiveMaxSteeringAngleDeg(), 0, 'f', 1)
                  .arg(model_.min_turning_radius, 0, 'f', 2);
    drawPanelFrame(p, r_top, steer_hdr);

    drawSideView(p, r_side.adjusted(8, 24, -8, -8));
    drawFrontView(p, r_front.adjusted(8, 24, -8, -8));
    drawTopView(p, r_top.adjusted(8, 24, -8, -8));
  }

 private:
  void drawPanelFrame(QPainter& p, const QRect& r, const QString& title) const {
    p.setPen(QPen(QColor(52, 65, 86), 1.0));
    p.setBrush(QColor(24, 30, 42));
    p.drawRoundedRect(r, 6, 6);

    // Subtle engineering grid
    p.setPen(QPen(QColor(34, 43, 59), 1.0));
    for (int x = r.left() + 20; x < r.right(); x += 20) {
      p.drawLine(x, r.top() + 22, x, r.bottom() - 2);
    }
    for (int y = r.top() + 24; y < r.bottom(); y += 20) {
      p.drawLine(r.left() + 2, y, r.right() - 2, y);
    }

    p.setPen(QColor(186, 204, 228));
    QFont f = p.font();
    f.setPointSize(8);
    f.setBold(true);
    p.setFont(f);
    p.drawText(QRect(r.left() + 8, r.top() + 3, r.width() - 16, 18),
               Qt::AlignLeft | Qt::AlignVCenter, title);
  }

  void drawCgCrosshair(QPainter& p, double cx, double cy) const {
    p.setPen(QPen(QColor(250, 204, 21), 1.6));
    p.setBrush(Qt::NoBrush);
    p.drawEllipse(QPointF(cx, cy), 4.5, 4.5);
    p.drawLine(QPointF(cx - 7, cy), QPointF(cx + 7, cy));
    p.drawLine(QPointF(cx, cy - 7), QPointF(cx, cy + 7));
  }

  void drawSideView(QPainter& p, const QRect& r) const {
    p.save();
    p.setClipRect(r);

    const double L = std::max(0.5, model_.length);
    const double H = std::max(0.3, model_.height);
    const double WB = std::clamp(model_.wheelbase, 0.2, L * 0.92);
    const double GC = std::clamp(model_.ground_clearance, 0.02, H * 0.55);
    const double CG = std::clamp(model_.effectiveCgHeight(), 0.08, H * 0.92);

    const double scale = std::min((r.width() * 0.68) / L, (r.height() * 0.52) / H);
    const double cx = r.center().x();
    const double ground_y = r.bottom() - r.height() * 0.24;

    // Horizontal reference dashed line
    p.setPen(QPen(QColor(90, 108, 134), 1.0, Qt::DashLine));
    p.drawLine(QPointF(r.left() + 4, ground_y), QPointF(r.right() - 4, ground_y));

    // Rotate scene to visualize max longitudinal pitch climb
    p.translate(cx, ground_y);
    p.rotate(-std::clamp(model_.max_pitch_deg, 0.0, 45.0));

    // Ground ramp line
    p.setPen(QPen(QColor(52, 211, 153), 2.0));
    p.drawLine(QPointF(-r.width() * 0.65, 0.0), QPointF(r.width() * 0.65, 0.0));

    const double half_l = 0.5 * L * scale;
    const double h_px = H * scale;
    const double gc_px = GC * scale;
    const double wheel_r = std::clamp(std::min(gc_px * 1.15 + 3.0, h_px * 0.28), 5.0, 22.0);
    const double half_wb = 0.5 * WB * scale;

    // Draw archetype-specific side body silhouette
    const std::string bt = VehicleLibrary::normalizeBaseType(model_.base_type);
    QPainterPath body;
    if (bt == "motorcycle") {
      body.moveTo(-half_l * 0.85, -wheel_r * 1.1);
      body.lineTo(-half_l * 0.25, -h_px * 0.62);
      body.lineTo(half_l * 0.20, -h_px * 0.72);
      body.lineTo(half_l * 0.52, -h_px);
      body.lineTo(half_l * 0.82, -h_px * 0.60);
      body.lineTo(half_l * 0.60, -gc_px);
      body.lineTo(-half_l * 0.55, -gc_px);
      body.closeSubpath();
    } else if (bt == "agv") {
      body.addRoundedRect(QRectF(-half_l, -h_px * 0.72, 2.0 * half_l, h_px * 0.72 - gc_px), 4, 4);
      // Top LiDAR mast dome
      body.addRect(QRectF(-half_l * 0.22, -h_px, half_l * 0.44, h_px * 0.28));
    } else if (bt == "truck") {
      // Cargo box + forward cab
      body.moveTo(-half_l, -gc_px);
      body.lineTo(-half_l, -h_px);
      body.lineTo(half_l * 0.42, -h_px);
      body.lineTo(half_l * 0.42, -h_px * 0.82);
      body.lineTo(half_l * 0.88, -h_px * 0.82);
      body.lineTo(half_l, -h_px * 0.48);
      body.lineTo(half_l, -gc_px);
      body.closeSubpath();
    } else if (bt == "jeep") {
      // Boxy high-clearance 4x4 profile
      body.moveTo(-half_l, -gc_px);
      body.lineTo(-half_l, -h_px * 0.96);
      body.lineTo(half_l * 0.28, -h_px * 0.96);
      body.lineTo(half_l * 0.46, -h_px * 0.60);
      body.lineTo(half_l, -h_px * 0.56);
      body.lineTo(half_l, -gc_px);
      body.closeSubpath();
    } else {
      // Passenger car / custom sedan
      body.moveTo(-half_l, -gc_px);
      body.lineTo(-half_l, -h_px * 0.56);
      body.lineTo(-half_l * 0.62, -h_px * 0.64);
      body.lineTo(-half_l * 0.34, -h_px);
      body.lineTo(half_l * 0.24, -h_px);
      body.lineTo(half_l * 0.56, -h_px * 0.60);
      body.lineTo(half_l, -h_px * 0.48);
      body.lineTo(half_l, -gc_px);
      body.closeSubpath();
    }

    p.setPen(QPen(QColor(56, 189, 248), 1.8));
    p.setBrush(QColor(56, 189, 248, 55));
    p.drawPath(body);

    // Wheels (or tracks for AGV)
    p.setPen(QPen(QColor(226, 232, 240), 1.6));
    p.setBrush(QColor(30, 41, 59));
    if (model_.locomotion == LocomotionType::TrackedSkidSteer) {
      p.drawRoundedRect(QRectF(-half_wb - wheel_r, -2.0 * wheel_r,
                               2.0 * (half_wb + wheel_r), 2.0 * wheel_r),
                        wheel_r, wheel_r);
    } else {
      p.drawEllipse(QPointF(-half_wb, -wheel_r), wheel_r, wheel_r);
      p.drawEllipse(QPointF(half_wb, -wheel_r), wheel_r, wheel_r);
    }

    // Center of Gravity marker
    drawCgCrosshair(p, 0.0, -CG * scale);
    p.restore();

    // Dimension telemetry footer
    p.setPen(QColor(148, 163, 184));
    QFont f = p.font();
    f.setPointSize(7);
    p.setFont(f);
    p.drawText(QRect(r.left() + 2, r.bottom() - 14, r.width() - 4, 14), Qt::AlignCenter,
               QString("L=%1m  H=%2m  WB=%3m  GC=%4m")
                   .arg(L, 0, 'f', 2).arg(H, 0, 'f', 2).arg(WB, 0, 'f', 2).arg(GC, 0, 'f', 2));
  }

  void drawFrontView(QPainter& p, const QRect& r) const {
    p.save();
    p.setClipRect(r);

    const double W = std::max(0.3, model_.width);
    const double H = std::max(0.3, model_.height);
    const double TW = std::clamp(model_.track_width, 0.12, W);
    const double GC = std::clamp(model_.ground_clearance, 0.02, H * 0.55);
    const double CG = std::clamp(model_.effectiveCgHeight(), 0.08, H * 0.92);

    const double scale = std::min((r.width() * 0.58) / W, (r.height() * 0.55) / H);
    const double cx = r.center().x();
    const double ground_y = r.bottom() - r.height() * 0.24;

    p.setPen(QPen(QColor(90, 108, 134), 1.0, Qt::DashLine));
    p.drawLine(QPointF(r.left() + 4, ground_y), QPointF(r.right() - 4, ground_y));

    p.translate(cx, ground_y);
    p.rotate(std::clamp(model_.max_roll_deg, 0.0, 45.0));

    // Cross-slope ground line
    p.setPen(QPen(QColor(251, 146, 60), 2.0));
    p.drawLine(QPointF(-r.width() * 0.65, 0.0), QPointF(r.width() * 0.65, 0.0));

    const double half_w = 0.5 * W * scale;
    const double h_px = H * scale;
    const double gc_px = GC * scale;
    const double half_tw = 0.5 * TW * scale;
    const double tire_w = std::clamp(half_w * 0.24, 4.0, 14.0);
    const double tire_h = std::clamp(gc_px * 1.4 + 6.0, 10.0, h_px * 0.45);

    // Chassis body
    p.setPen(QPen(QColor(56, 189, 248), 1.8));
    p.setBrush(QColor(56, 189, 248, 55));
    const std::string bt = VehicleLibrary::normalizeBaseType(model_.base_type);
    if (bt == "motorcycle") {
      // Narrow motorcycle body + handlebar width indicator
      const double body_hw = std::max(5.0, half_w * 0.36);
      p.drawRoundedRect(QRectF(-body_hw, -h_px * 0.85, 2.0 * body_hw, h_px * 0.85 - gc_px), 5, 5);
      p.setPen(QPen(QColor(226, 232, 240), 2.2));
      p.drawLine(QPointF(-half_w, -h_px * 0.82), QPointF(half_w, -h_px * 0.82));
      p.setBrush(QColor(30, 41, 59));
      p.drawRoundedRect(QRectF(-tire_w * 0.6, -tire_h, tire_w * 1.2, tire_h), 3, 3);
    } else {
      p.drawRoundedRect(QRectF(-half_w, -h_px, 2.0 * half_w, h_px - gc_px), 4, 4);
      // Left & right tires
      p.setPen(QPen(QColor(226, 232, 240), 1.5));
      p.setBrush(QColor(30, 41, 59));
      p.drawRoundedRect(QRectF(-half_tw - 0.5 * tire_w, -tire_h, tire_w, tire_h), 2, 2);
      p.drawRoundedRect(QRectF(half_tw - 0.5 * tire_w, -tire_h, tire_w, tire_h), 2, 2);
    }

    // Stability triangle from CG to wheel contact points (quasi-static tip-over geometry)
    const double cg_y = -CG * scale;
    if (!model_.active_roll_balance) {
      p.setPen(QPen(QColor(250, 204, 21, 170), 1.1, Qt::DashLine));
      p.drawLine(QPointF(0.0, cg_y), QPointF(-half_tw, 0.0));
      p.drawLine(QPointF(0.0, cg_y), QPointF(half_tw, 0.0));
    }
    drawCgCrosshair(p, 0.0, cg_y);
    p.restore();

    const double eff_roll_deg = model_.effectiveRollLimitRad() * 180.0 / kPi;
    p.setPen(QColor(148, 163, 184));
    QFont f = p.font();
    f.setPointSize(7);
    p.setFont(f);
    p.drawText(QRect(r.left() + 2, r.bottom() - 14, r.width() - 4, 14), Qt::AlignCenter,
               QString("W=%1m  TW=%2m  EffRoll=%3°")
                   .arg(W, 0, 'f', 2).arg(TW, 0, 'f', 2).arg(eff_roll_deg, 0, 'f', 1));
  }

  void drawTopView(QPainter& p, const QRect& r) const {
    p.save();
    p.setClipRect(r);

    const double L = std::max(0.5, model_.length);
    const double W = std::max(0.3, model_.width);
    const double WB = std::clamp(model_.wheelbase, 0.2, L * 0.92);
    const double TW = std::clamp(model_.track_width, 0.12, W);

    const double scale = std::min((r.width() * 0.44) / W, (r.height() * 0.62) / L);
    const double cx = r.left() + r.width() * 0.36;
    const double cy = r.center().y();

    const double half_l = 0.5 * L * scale;
    const double half_w = 0.5 * W * scale;
    const double half_wb = 0.5 * WB * scale;
    const double half_tw = 0.5 * TW * scale;

    // Turning arc preview
    if (model_.locomotion == LocomotionType::TrackedSkidSteer) {
      const double diag_r = std::hypot(half_l, half_w) + 6.0;
      p.setPen(QPen(QColor(52, 211, 153, 210), 1.5, Qt::DashLine));
      p.setBrush(Qt::NoBrush);
      p.drawEllipse(QPointF(cx, cy), diag_r, diag_r);
    } else if (model_.min_turning_radius > 0.1) {
      const double r_px = std::min(model_.min_turning_radius * scale, static_cast<double>(r.width()) * 2.2);
      const double icr_x = cx + r_px;
      const double icr_y = cy + half_wb;
      p.setPen(QPen(QColor(52, 211, 153, 210), 1.5, Qt::DashLine));
      p.setBrush(Qt::NoBrush);
      p.drawEllipse(QPointF(icr_x, icr_y), r_px, r_px);
      // ICR dot if inside viewport
      if (icr_x < r.right() - 4) {
        p.setBrush(QColor(52, 211, 153));
        p.drawEllipse(QPointF(icr_x, icr_y), 3.0, 3.0);
      }
    }

    // Vehicle footprint rectangle (front = upward, -Y)
    p.setPen(QPen(QColor(56, 189, 248), 1.8));
    p.setBrush(QColor(56, 189, 248, 55));
    p.drawRoundedRect(QRectF(cx - half_w, cy - half_l, 2.0 * half_w, 2.0 * half_l), 5, 5);

    // Forward direction chevron
    p.setPen(QPen(QColor(250, 204, 21), 1.8));
    p.drawLine(QPointF(cx, cy - half_l * 0.72), QPointF(cx - 5, cy - half_l * 0.42));
    p.drawLine(QPointF(cx, cy - half_l * 0.72), QPointF(cx + 5, cy - half_l * 0.42));

    // Wheels (front steered by max_steering_angle_deg)
    const double steer_deg = (model_.locomotion == LocomotionType::TrackedSkidSteer)
                                 ? 0.0
                                 : model_.effectiveMaxSteeringAngleDeg();
    const double wl = std::clamp(half_l * 0.34, 6.0, 18.0);
    const double ww = std::clamp(half_w * 0.28, 3.0, 8.0);
    auto drawWheel = [&](double wx, double wy, double angle_deg) {
      p.save();
      p.translate(wx, wy);
      p.rotate(angle_deg);
      p.setPen(QPen(QColor(248, 250, 252), 1.3));
      p.setBrush(QColor(15, 23, 42));
      p.drawRoundedRect(QRectF(-0.5 * ww, -0.5 * wl, ww, wl), 2, 2);
      p.restore();
    };

    const std::string bt = VehicleLibrary::normalizeBaseType(model_.base_type);
    if (bt == "motorcycle") {
      drawWheel(cx, cy - half_wb, steer_deg);
      drawWheel(cx, cy + half_wb, 0.0);
    } else {
      drawWheel(cx - half_tw, cy - half_wb, steer_deg);
      drawWheel(cx + half_tw, cy - half_wb, steer_deg);
      drawWheel(cx - half_tw, cy + half_wb, 0.0);
      drawWheel(cx + half_tw, cy + half_wb, 0.0);
    }
    p.restore();

    p.setPen(QColor(148, 163, 184));
    QFont f = p.font();
    f.setPointSize(7);
    p.setFont(f);
    const QString foot =
        (model_.locomotion == LocomotionType::TrackedSkidSteer)
            ? QString("Point-Turn (R_min=0.0 m)  |  %1 kg").arg(model_.mass_kg, 0, 'f', 0)
            : QString("Max Steer=%1°  |  R_min=%2 m")
                  .arg(model_.effectiveMaxSteeringAngleDeg(), 0, 'f', 1)
                  .arg(model_.min_turning_radius, 0, 'f', 2);
    p.drawText(QRect(r.left() + 2, r.bottom() - 14, r.width() - 4, 14), Qt::AlignCenter, foot);
  }

  VehicleModel model_;
};

// ============================================================================
// VehicleStudioDialog
// ============================================================================
VehicleStudioDialog::VehicleStudioDialog(
    VehicleLibrary* library,
    std::string persist_path,
    int initial_index,
    QWidget* parent)
    : QDialog(parent),
      library_(library),
      persist_path_(std::move(persist_path)) {
  setWindowTitle("Vehicle Type & Geometry Studio");
  resize(1040, 680);

  auto* root = new QHBoxLayout(this);
  root->setContentsMargins(10, 10, 10, 10);
  root->setSpacing(10);

  // ===== Left Sidebar: Immutable Core Archetypes + User Variations =====
  auto* left_col = new QVBoxLayout();
  left_col->setSpacing(6);

  auto* lbl_list = new QLabel(trU8("Vehicle Types (🔒 Core | ✦ Custom)"), this);
  lbl_list->setStyleSheet("font-weight: 700;");
  left_col->addWidget(lbl_list);

  list_vehicles_ = new QListWidget(this);
  list_vehicles_->setMinimumWidth(220);
  list_vehicles_->setMaximumWidth(255);
  connect(list_vehicles_, &QListWidget::currentRowChanged,
          this, &VehicleStudioDialog::onListRowChanged);
  left_col->addWidget(list_vehicles_, 1);

  btn_new_custom_ = new QPushButton(trU8("+ New Custom Vehicle Type"), this);
  btn_new_custom_->setToolTip(trU8(
      "Sıfırdan yeni bir özel araç tipi tanımlar (kemik araç tipleri hiçbir zaman değiştirilmez)."));
  connect(btn_new_custom_, &QPushButton::clicked,
          this, &VehicleStudioDialog::onNewCustomVehicle);
  left_col->addWidget(btn_new_custom_);

  root->addLayout(left_col);

  // ===== Right Workspace: Live 3-View Blueprint + Compact 2-Column Parameter Editor =====
  auto* right_col = new QVBoxLayout();
  right_col->setSpacing(8);

  lbl_lock_banner_ = new QLabel("", this);
  lbl_lock_banner_->setProperty("role", "banner");
  lbl_lock_banner_->setWordWrap(true);
  right_col->addWidget(lbl_lock_banner_);

  canvas_ = new VehicleBlueprintCanvas(this);
  right_col->addWidget(canvas_, 1);

  // 2-column compact parameter panels
  auto* cols = new QHBoxLayout();
  cols->setSpacing(8);

  // -- Column 1: Geometry & Chassis --
  auto* grp_geom = new QGroupBox(trU8("Geometry & Chassis (Ebatlar)"), this);
  auto* f_geom = new QFormLayout(grp_geom);
  f_geom->setSpacing(5);

  cmb_base_type_ = new QComboBox(grp_geom);
  cmb_base_type_->addItems({"Motorcycle", "AGV", "Passenger Car", "Jeep", "Truck", "Custom"});
  cmb_locomotion_ = new QComboBox(grp_geom);
  cmb_locomotion_->addItems({
      "Wheeled Ackermann", "Wheeled Articulated", "Tracked / Skid-Steer (0-Turn)"});

  spn_length_ = makeSpin(0.40, 25.0, 4.55, 0.10, 2, " m");
  spn_width_ = makeSpin(0.30, 5.0, 1.85, 0.05, 2, " m");
  spn_height_ = makeSpin(0.25, 6.0, 1.48, 0.05, 2, " m");
  spn_clearance_ = makeSpin(0.02, 1.50, 0.15, 0.02, 2, " m");
  spn_wheelbase_ = makeSpin(0.20, 18.0, 2.72, 0.10, 2, " m");
  spn_track_width_ = makeSpin(0.12, 4.5, 1.58, 0.05, 2, " m");
  spn_cg_height_ = makeSpin(0.00, 4.0, 0.56, 0.05, 2, " m");
  spn_cg_height_->setSpecialValueText("Auto (0.42·H)");
  spn_mass_ = makeSpin(10.0, 100000.0, 1550.0, 50.0, 0, " kg");

  f_geom->addRow("Silhouette:", cmb_base_type_);
  f_geom->addRow("Locomotion:", cmb_locomotion_);
  f_geom->addRow("Length | Width:", makePair(spn_length_, spn_width_));
  f_geom->addRow("Height | Clearance:", makePair(spn_height_, spn_clearance_));
  f_geom->addRow("Wheelbase | Track:", makePair(spn_wheelbase_, spn_track_width_));
  f_geom->addRow("CG Height | Mass:", makePair(spn_cg_height_, spn_mass_));
  cols->addWidget(grp_geom, 1);

  // -- Column 2: Slope, Steering & Terrain Limits --
  auto* grp_kin = new QGroupBox(trU8("Slope, Steering & Kinematics (Eğim ve Dönüş)"), this);
  auto* f_kin = new QFormLayout(grp_kin);
  f_kin->setSpacing(5);

  spn_max_pitch_ = makeSpin(2.0, 55.0, 15.0, 1.0, 1, " °");
  spn_max_roll_ = makeSpin(2.0, 55.0, 12.0, 1.0, 1, " °");
  spn_max_steer_ = makeSpin(1.0, 75.0, 28.0, 1.0, 1, " °");
  spn_min_radius_ = makeSpin(0.0, 50.0, 5.12, 0.25, 2, " m");
  spn_max_speed_ = makeSpin(0.2, 60.0, 22.0, 1.0, 1, " m/s");
  spn_max_accel_ = makeSpin(0.1, 15.0, 3.0, 0.2, 1, " m/s²");
  spn_max_step_ = makeSpin(0.01, 1.20, 0.10, 0.02, 2, " m");
  spn_max_rough_ = makeSpin(0.01, 0.60, 0.04, 0.01, 2, " m");
  chk_active_balance_ = new QCheckBox(trU8("Active Roll Balance (2-Wheel Motorcycle)"), grp_kin);

  f_kin->addRow("Max Pitch | Roll:", makePair(spn_max_pitch_, spn_max_roll_));
  f_kin->addRow("Max Steer | R_min:", makePair(spn_max_steer_, spn_min_radius_));
  f_kin->addRow("Speed | Accel:", makePair(spn_max_speed_, spn_max_accel_));
  f_kin->addRow("Max Step | Rough:", makePair(spn_max_step_, spn_max_rough_));
  f_kin->addRow(chk_active_balance_);
  cols->addWidget(grp_kin, 1);

  right_col->addLayout(cols);

  lbl_live_summary_ = new QLabel("", this);
  lbl_live_summary_->setProperty("role", "toolhint");
  lbl_live_summary_->setWordWrap(true);
  right_col->addWidget(lbl_live_summary_);

  // Bottom action bar (minimal buttons!)
  auto* act_row = new QHBoxLayout();
  act_row->setSpacing(6);

  btn_primary_save_ = new QPushButton("Save as New Variation...", this);
  btn_primary_save_->setProperty("role", "primary");
  connect(btn_primary_save_, &QPushButton::clicked,
          this, &VehicleStudioDialog::onPrimarySaveClicked);

  btn_revert_ = new QPushButton("Revert", this);
  connect(btn_revert_, &QPushButton::clicked, this, &VehicleStudioDialog::onRevertForm);

  btn_more_ = new QToolButton(this);
  btn_more_->setText(trU8("⋯"));
  btn_more_->setPopupMode(QToolButton::InstantPopup);
  btn_more_->setFixedWidth(30);
  btn_more_->setStyleSheet("QToolButton::menu-indicator { image: none; }");
  auto* more_menu = new QMenu(btn_more_);
  act_save_as_ = more_menu->addAction(trU8("Save As New Variation..."));
  act_rename_ = more_menu->addAction(trU8("Rename Variation..."));
  act_delete_ = more_menu->addAction(trU8("Delete Variation"));
  connect(act_save_as_, &QAction::triggered, this, &VehicleStudioDialog::onSaveAsVariation);
  connect(act_rename_, &QAction::triggered, this, &VehicleStudioDialog::onRenameSelected);
  connect(act_delete_, &QAction::triggered, this, &VehicleStudioDialog::onDeleteSelected);
  btn_more_->setMenu(more_menu);

  auto* btn_close = new QPushButton("Done", this);
  connect(btn_close, &QPushButton::clicked, this, &QDialog::accept);

  act_row->addWidget(btn_primary_save_);
  act_row->addWidget(btn_revert_);
  act_row->addWidget(btn_more_);
  act_row->addStretch(1);
  act_row->addWidget(btn_close);
  right_col->addLayout(act_row);

  root->addLayout(right_col, 1);

  // Wire live change signals
  connect(cmb_base_type_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &VehicleStudioDialog::onAnyParamChanged);
  connect(cmb_locomotion_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &VehicleStudioDialog::onLocomotionChanged);
  for (auto* s : {spn_length_, spn_width_, spn_height_, spn_clearance_, spn_track_width_,
                  spn_cg_height_, spn_mass_, spn_max_pitch_, spn_max_roll_,
                  spn_max_speed_, spn_max_accel_, spn_max_step_, spn_max_rough_}) {
    connect(s, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, &VehicleStudioDialog::onAnyParamChanged);
  }
  connect(spn_wheelbase_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, [this](double) {
            if (updating_form_) return;
            if (cmb_locomotion_->currentIndex() != 2) {
              onSteeringAngleChanged(spn_max_steer_->value());
            } else {
              onAnyParamChanged();
            }
          });
  connect(spn_max_steer_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, &VehicleStudioDialog::onSteeringAngleChanged);
  connect(spn_min_radius_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
          this, &VehicleStudioDialog::onTurningRadiusChanged);
  connect(chk_active_balance_, &QCheckBox::toggled,
          this, &VehicleStudioDialog::onAnyParamChanged);

  rebuildList(initial_index);
}

int VehicleStudioDialog::selectedVehicleIndex() const {
  return std::max(0, list_vehicles_->currentRow());
}

void VehicleStudioDialog::rebuildList(int select_row) {
  list_vehicles_->blockSignals(true);
  list_vehicles_->clear();
  if (library_ != nullptr) {
    const auto& list = library_->vehicles();
    for (std::size_t i = 0; i < list.size(); ++i) {
      const auto& v = list[i];
      const QString prefix = v.is_builtin ? trU8("🔒 ") : trU8("✦ ");
      auto* item = new QListWidgetItem(prefix + QString::fromStdString(v.name), list_vehicles_);
      if (v.is_builtin) {
        item->setToolTip(trU8("Kemik araç tipi (kilitli) — değiştirildiğinde yeni varyasyon olarak kaydedilir."));
      } else {
        item->setToolTip(QString("User variation (base: %1)").arg(baseTypeLabel(v.base_type)));
      }
    }
    if (!list.empty()) {
      const int clamped = std::clamp(select_row, 0, static_cast<int>(list.size()) - 1);
      list_vehicles_->setCurrentRow(clamped);
      current_row_ = clamped;
    }
  }
  list_vehicles_->blockSignals(false);
  onListRowChanged(list_vehicles_->currentRow());
}

void VehicleStudioDialog::loadModelIntoForm(const VehicleModel& v) {
  updating_form_ = true;
  cmb_base_type_->setCurrentIndex(baseTypeToIndex(v.base_type));
  const int loco_idx = (v.locomotion == LocomotionType::WheeledArticulated)
                           ? 1
                           : ((v.locomotion == LocomotionType::TrackedSkidSteer) ? 2 : 0);
  cmb_locomotion_->setCurrentIndex(loco_idx);
  spn_length_->setValue(v.length);
  spn_width_->setValue(v.width);
  spn_height_->setValue(v.height);
  spn_wheelbase_->setValue(v.wheelbase);
  spn_track_width_->setValue(v.track_width);
  spn_clearance_->setValue(v.ground_clearance);
  spn_cg_height_->setValue(v.cg_height);
  spn_mass_->setValue(v.mass_kg);
  spn_max_pitch_->setValue(v.max_pitch_deg);
  spn_max_roll_->setValue(v.max_roll_deg);

  const bool skid = (v.locomotion == LocomotionType::TrackedSkidSteer);
  spn_max_steer_->setEnabled(!skid);
  spn_min_radius_->setEnabled(!skid);
  spn_max_steer_->setValue(skid ? 75.0 : v.effectiveMaxSteeringAngleDeg());
  spn_min_radius_->setValue(skid ? 0.0 : v.min_turning_radius);

  spn_max_speed_->setValue(v.max_speed);
  spn_max_accel_->setValue(v.max_accel);
  spn_max_step_->setValue(v.max_step_height);
  spn_max_rough_->setValue(v.max_roughness);
  chk_active_balance_->setChecked(v.active_roll_balance);
  updating_form_ = false;
  form_dirty_ = false;
  updateModeControls();
  updateLiveReadoutAndPreview();
}

VehicleModel VehicleStudioDialog::captureFormModel(const std::string& name_override) const {
  VehicleModel v;
  if (library_ != nullptr && current_row_ >= 0 &&
      static_cast<std::size_t>(current_row_) < library_->size()) {
    // Inherit surface multipliers from the selected base vehicle so planner costs remain calibrated.
    v.surface_cost_multiplier =
        library_->vehicles()[static_cast<std::size_t>(current_row_)].surface_cost_multiplier;
    v.name = library_->vehicles()[static_cast<std::size_t>(current_row_)].name;
  }
  if (!name_override.empty()) {
    v.name = name_override;
  }
  v.base_type = indexToBaseType(cmb_base_type_->currentIndex());
  v.is_builtin = false;
  const int li = cmb_locomotion_->currentIndex();
  v.locomotion = (li == 1) ? LocomotionType::WheeledArticulated
                           : ((li == 2) ? LocomotionType::TrackedSkidSteer
                                        : LocomotionType::WheeledAckermann);
  v.length = spn_length_->value();
  v.width = spn_width_->value();
  v.height = spn_height_->value();
  v.wheelbase = spn_wheelbase_->value();
  v.track_width = spn_track_width_->value();
  v.ground_clearance = spn_clearance_->value();
  v.cg_height = spn_cg_height_->value();
  v.mass_kg = spn_mass_->value();
  v.max_pitch_deg = spn_max_pitch_->value();
  v.max_roll_deg = spn_max_roll_->value();
  if (v.locomotion == LocomotionType::TrackedSkidSteer) {
    v.max_steering_angle_deg = 90.0;
    v.min_turning_radius = 0.0;
  } else {
    v.max_steering_angle_deg = spn_max_steer_->value();
    v.min_turning_radius = spn_min_radius_->value();
  }
  v.max_speed = spn_max_speed_->value();
  v.max_accel = spn_max_accel_->value();
  v.max_step_height = spn_max_step_->value();
  v.max_roughness = spn_max_rough_->value();
  v.active_roll_balance = chk_active_balance_->isChecked();
  return VehicleLibrary::sanitizeVehicle(v, false);
}

void VehicleStudioDialog::updateModeControls() {
  const bool valid = (library_ != nullptr && current_row_ >= 0 &&
                      static_cast<std::size_t>(current_row_) < library_->size());
  const bool is_core = valid && library_->isCoreIndex(static_cast<std::size_t>(current_row_));

  if (!valid) {
    lbl_lock_banner_->setText("No vehicle selected.");
    btn_primary_save_->setEnabled(false);
    btn_revert_->setEnabled(false);
    act_save_as_->setEnabled(false);
    act_rename_->setEnabled(false);
    act_delete_->setEnabled(false);
    return;
  }

  const auto& cur = library_->vehicles()[static_cast<std::size_t>(current_row_)];
  if (is_core) {
    lbl_lock_banner_->setText(trU8(
        form_dirty_
            ? "🔒 Core Archetype (Locked — modified): Core types cannot be overwritten. Click 'Save as New Variation...' to save your changes."
            : "🔒 Core Archetype (Locked): Built-in reference vehicle. Edit any parameter below and save as a new variation."));
    btn_primary_save_->setText(trU8("Save as New Variation..."));
    btn_primary_save_->setEnabled(true);
    btn_revert_->setEnabled(form_dirty_);
    act_save_as_->setEnabled(true);
    act_rename_->setEnabled(false);
    act_delete_->setEnabled(false);
  } else {
    lbl_lock_banner_->setText(QString::fromStdString(
        "✦ Custom Variation: " + cur.name +
        " (Base: " + baseTypeLabel(cur.base_type).toStdString() + ")" +
        (form_dirty_ ? "  •  Unsaved edits" : "")));
    btn_primary_save_->setText(trU8("Save Changes"));
    btn_primary_save_->setEnabled(form_dirty_);
    btn_revert_->setEnabled(form_dirty_);
    act_save_as_->setEnabled(true);
    act_rename_->setEnabled(true);
    act_delete_->setEnabled(true);
  }
}

void VehicleStudioDialog::updateLiveReadoutAndPreview() {
  const VehicleModel m = captureFormModel();
  canvas_->setModel(m);

  const double eff_roll_deg = m.effectiveRollLimitRad() * 180.0 / kPi;
  const double static_tip_deg =
      std::atan(m.track_width / (2.0 * std::max(m.effectiveCgHeight(), 1e-3))) * 0.85 * 180.0 / kPi;
  std::ostringstream oss;
  oss << "Footprint: " << fmtV(m.length, 2) << " × " << fmtV(m.width, 2)
      << " × " << fmtV(m.height, 2) << " m  |  Effective CG: " << fmtV(m.effectiveCgHeight(), 2)
      << " m  |  Pitch: ±" << fmtV(m.max_pitch_deg, 1) << "°  |  Effective Roll: ±"
      << fmtV(eff_roll_deg, 1) << "°";
  if (m.active_roll_balance) {
    oss << " (active balance)";
  } else {
    oss << " (static tip 0.85×: " << fmtV(static_tip_deg, 1) << "°)";
  }
  if (m.locomotion == LocomotionType::TrackedSkidSteer) {
    oss << "  |  Turn: 0-radius point turn";
  } else {
    oss << "  |  Ackermann R_min: " << fmtV(m.min_turning_radius, 2)
        << " m @ δ=" << fmtV(m.effectiveMaxSteeringAngleDeg(), 1) << "°";
  }
  lbl_live_summary_->setText(QString::fromStdString(oss.str()));
}

void VehicleStudioDialog::onListRowChanged(int row) {
  if (library_ == nullptr || row < 0 || static_cast<std::size_t>(row) >= library_->size()) {
    return;
  }
  current_row_ = row;
  loadModelIntoForm(library_->vehicles()[static_cast<std::size_t>(row)]);
}

void VehicleStudioDialog::onAnyParamChanged() {
  if (updating_form_) return;
  form_dirty_ = true;
  updateModeControls();
  updateLiveReadoutAndPreview();
}

void VehicleStudioDialog::onSteeringAngleChanged(double deg) {
  if (updating_form_) return;
  if (cmb_locomotion_->currentIndex() != 2) {
    const double rad = std::clamp(deg, 1.0, 75.0) * kPi / 180.0;
    const double r_min = std::max(0.20, spn_wheelbase_->value()) / std::tan(rad);
    updating_form_ = true;
    spn_min_radius_->setValue(std::clamp(r_min, spn_min_radius_->minimum(), spn_min_radius_->maximum()));
    updating_form_ = false;
  }
  form_dirty_ = true;
  updateModeControls();
  updateLiveReadoutAndPreview();
}

void VehicleStudioDialog::onTurningRadiusChanged(double radius_m) {
  if (updating_form_) return;
  if (cmb_locomotion_->currentIndex() != 2 && radius_m > 0.1) {
    const double deg = std::atan(std::max(0.20, spn_wheelbase_->value()) / radius_m) * 180.0 / kPi;
    updating_form_ = true;
    spn_max_steer_->setValue(std::clamp(deg, spn_max_steer_->minimum(), spn_max_steer_->maximum()));
    updating_form_ = false;
  }
  form_dirty_ = true;
  updateModeControls();
  updateLiveReadoutAndPreview();
}

void VehicleStudioDialog::onLocomotionChanged(int idx) {
  if (updating_form_) return;
  const bool skid = (idx == 2);
  updating_form_ = true;
  spn_max_steer_->setEnabled(!skid);
  spn_min_radius_->setEnabled(!skid);
  if (skid) {
    spn_min_radius_->setValue(0.0);
  } else {
    const double rad = std::clamp(spn_max_steer_->value(), 1.0, 75.0) * kPi / 180.0;
    spn_min_radius_->setValue(std::max(0.20, spn_wheelbase_->value()) / std::tan(rad));
  }
  updating_form_ = false;
  form_dirty_ = true;
  updateModeControls();
  updateLiveReadoutAndPreview();
}

void VehicleStudioDialog::onPrimarySaveClicked() {
  if (library_ == nullptr || current_row_ < 0 ||
      static_cast<std::size_t>(current_row_) >= library_->size()) {
    return;
  }
  if (library_->isCoreIndex(static_cast<std::size_t>(current_row_))) {
    // Core archetypes are strictly immutable: always save edits as a new variation.
    onSaveAsVariation();
    return;
  }
  const VehicleModel updated = captureFormModel();
  if (library_->updateUserVariation(static_cast<std::size_t>(current_row_), updated)) {
    form_dirty_ = false;
    persistLibrary();
    updateModeControls();
    updateLiveReadoutAndPreview();
    emit libraryChanged(current_row_);
  }
}

void VehicleStudioDialog::onSaveAsVariation() {
  if (library_ == nullptr) return;
  const std::string base_name =
      (current_row_ >= 0 && static_cast<std::size_t>(current_row_) < library_->size())
          ? library_->vehicles()[static_cast<std::size_t>(current_row_)].name
          : "Custom Vehicle";
  const QString suggestion = QString::fromStdString(library_->suggestVariationName(base_name));

  bool ok = false;
  const QString raw_name = QInputDialog::getText(
      this, "Save as New Vehicle Variation", "New variation name:",
      QLineEdit::Normal, suggestion, &ok);
  if (!ok) return;
  const std::string new_name = raw_name.trimmed().toStdString();
  if (new_name.empty()) return;

  if (library_->isCoreName(new_name)) {
    QMessageBox::warning(
        this, "Core Type Protected",
        "That name belongs to a locked core vehicle type. Please choose a distinct variation name.");
    return;
  }
  if (library_->nameExists(new_name)) {
    QMessageBox::warning(
        this, "Duplicate Name",
        "A vehicle with that name already exists. Please choose a unique variation name.");
    return;
  }

  VehicleModel variation = captureFormModel(new_name);
  std::size_t new_idx = 0;
  if (library_->addVariation(variation, &new_idx)) {
    persistLibrary();
    rebuildList(static_cast<int>(new_idx));
    emit libraryChanged(static_cast<int>(new_idx));
  }
}

void VehicleStudioDialog::onNewCustomVehicle() {
  if (library_ == nullptr) return;
  const QString suggestion = QString::fromStdString(library_->suggestVariationName("Custom Vehicle"));
  bool ok = false;
  const QString raw_name = QInputDialog::getText(
      this, "New Custom Vehicle Type", "Vehicle type name:",
      QLineEdit::Normal, suggestion, &ok);
  if (!ok) return;
  const std::string new_name = raw_name.trimmed().toStdString();
  if (new_name.empty()) return;

  if (library_->isCoreName(new_name) || library_->nameExists(new_name)) {
    QMessageBox::warning(
        this, "Name Unavailable",
        "Cannot overwrite a core archetype or duplicate an existing vehicle name.");
    return;
  }

  VehicleModel custom;
  custom.name = new_name;
  custom.base_type = "custom";
  custom.is_builtin = false;
  custom.locomotion = LocomotionType::WheeledAckermann;
  custom.length = 3.20;
  custom.width = 1.55;
  custom.height = 1.40;
  custom.wheelbase = 2.05;
  custom.track_width = 1.32;
  custom.ground_clearance = 0.22;
  custom.cg_height = 0.55;
  custom.max_steering_angle_deg = 32.0;
  custom.syncTurningRadiusFromSteering();
  custom.mass_kg = 950.0;
  custom.max_speed = 14.0;
  custom.max_accel = 2.5;
  custom.max_pitch_deg = 22.0;
  custom.max_roll_deg = 16.0;
  custom.max_step_height = 0.16;
  custom.max_roughness = 0.08;

  std::size_t new_idx = 0;
  if (library_->addVariation(custom, &new_idx)) {
    persistLibrary();
    rebuildList(static_cast<int>(new_idx));
    emit libraryChanged(static_cast<int>(new_idx));
  }
}

void VehicleStudioDialog::onRenameSelected() {
  if (library_ == nullptr || current_row_ < 0 ||
      static_cast<std::size_t>(current_row_) >= library_->size() ||
      library_->isCoreIndex(static_cast<std::size_t>(current_row_))) {
    return;
  }
  const std::string cur_name = library_->vehicles()[static_cast<std::size_t>(current_row_)].name;
  bool ok = false;
  const QString raw_name = QInputDialog::getText(
      this, "Rename Vehicle Variation", "New name:",
      QLineEdit::Normal, QString::fromStdString(cur_name), &ok);
  if (!ok) return;
  const std::string new_name = raw_name.trimmed().toStdString();
  if (new_name.empty() || new_name == cur_name) return;

  if (!library_->renameUserVariation(static_cast<std::size_t>(current_row_), new_name)) {
    QMessageBox::warning(
        this, "Rename Failed",
        "Core archetypes cannot be renamed, and variation names must be unique.");
    return;
  }
  persistLibrary();
  rebuildList(current_row_);
  emit libraryChanged(current_row_);
}

void VehicleStudioDialog::onDeleteSelected() {
  if (library_ == nullptr || current_row_ < 0 ||
      static_cast<std::size_t>(current_row_) >= library_->size() ||
      library_->isCoreIndex(static_cast<std::size_t>(current_row_))) {
    return;
  }
  if (library_->deleteUserVariation(static_cast<std::size_t>(current_row_))) {
    persistLibrary();
    const int next_row = std::max(0, current_row_ - 1);
    rebuildList(next_row);
    emit libraryChanged(next_row);
  }
}

void VehicleStudioDialog::onRevertForm() {
  if (library_ == nullptr || current_row_ < 0 ||
      static_cast<std::size_t>(current_row_) >= library_->size()) {
    return;
  }
  loadModelIntoForm(library_->vehicles()[static_cast<std::size_t>(current_row_)]);
}

void VehicleStudioDialog::persistLibrary() {
  if (library_ != nullptr && !persist_path_.empty()) {
    library_->saveUserVariationsToYaml(persist_path_);
  }
}

}  // namespace tkp::studio
