#include "tkp/studio/bev_inspector.hpp"

#include <QFileDialog>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollArea>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace tkp::studio {

namespace {

std::string fmtB(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

}  // namespace

class BevImageCanvas : public QWidget {
 public:
  explicit BevImageCanvas(QWidget* parent = nullptr) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(520, 420);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  }

  void setImage(const QImage& img, bool allow_pixel_pick) {
    image_ = img;
    allow_pick_ = allow_pixel_pick;
    update();
  }

  std::function<void(int, int)> on_hover;
  std::function<void(int, int, Qt::KeyboardModifiers)> on_click;

 protected:
  void paintEvent(QPaintEvent*) override {
    QPainter p(this);
    p.fillRect(rect(), QColor(20, 24, 32));
    if (image_.isNull()) {
      p.setPen(QColor(180, 190, 205));
      p.drawText(rect(), Qt::AlignCenter, "No Orthographic BEV Image generated yet.");
      draw_rect_ = QRect();
      return;
    }
    const QSize scaled = image_.size().scaled(size() - QSize(12, 12), Qt::KeepAspectRatio);
    const int x0 = (width() - scaled.width()) / 2;
    const int y0 = (height() - scaled.height()) / 2;
    draw_rect_ = QRect(x0, y0, scaled.width(), scaled.height());
    p.setRenderHint(QPainter::SmoothPixmapTransform, false);  // Keep crisp pixel grid!
    p.drawImage(draw_rect_, image_);
    p.setPen(QColor(80, 96, 120));
    p.drawRect(draw_rect_);
  }

  bool widgetToImagePixel(const QPoint& pt, int& ix, int& iy) const {
    if (!allow_pick_ || image_.isNull() || draw_rect_.isEmpty() || !draw_rect_.contains(pt)) {
      return false;
    }
    const double u = static_cast<double>(pt.x() - draw_rect_.left()) / static_cast<double>(draw_rect_.width());
    const double v = static_cast<double>(pt.y() - draw_rect_.top()) / static_cast<double>(draw_rect_.height());
    ix = std::clamp(static_cast<int>(std::floor(u * image_.width())), 0, image_.width() - 1);
    iy = std::clamp(static_cast<int>(std::floor(v * image_.height())), 0, image_.height() - 1);
    return true;
  }

  void mouseMoveEvent(QMouseEvent* ev) override {
    int ix = 0, iy = 0;
    if (on_hover && widgetToImagePixel(ev->pos(), ix, iy)) {
      on_hover(ix, iy);
    }
  }

  void mousePressEvent(QMouseEvent* ev) override {
    if (ev->button() != Qt::LeftButton) return;
    int ix = 0, iy = 0;
    if (on_click && widgetToImagePixel(ev->pos(), ix, iy)) {
      on_click(ix, iy, ev->modifiers());
    }
  }

 private:
  QImage image_;
  QRect draw_rect_;
  bool allow_pick_ = true;
};

BevInspectorDialog::BevInspectorDialog(QWidget* parent) : QDialog(parent) {
  setWindowTitle("Orthographic BEV Multi-Channel Image Lab (float32)");
  resize(1060, 760);

  auto* root = new QVBoxLayout(this);
  root->setContentsMargins(8, 8, 8, 8);
  root->setSpacing(6);

  lbl_header_ = new QLabel("No BEV stack loaded.", this);
  lbl_header_->setProperty("role", "banner");
  root->addWidget(lbl_header_);

  // Top controls bar
  auto* top_row = new QHBoxLayout();
  top_row->setSpacing(6);

  top_row->addWidget(new QLabel("Channel:", this));
  cmb_channel_ = new QComboBox(this);
  for (int i = 0; i < static_cast<int>(BevChannel::Count); ++i) {
    cmb_channel_->addItem(QString::fromStdString(bevChannelName(static_cast<BevChannel>(i))));
  }
  cmb_channel_->setCurrentIndex(static_cast<int>(BevChannel::DrivableMask));
  cmb_channel_->setToolTip(QString::fromUtf8(
      "Ortografik BEV yığınındaki 12 float32 kanalından istediğinizi anında görüntüler."));
  connect(cmb_channel_, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &BevInspectorDialog::refreshRenderedImage);
  top_row->addWidget(cmb_channel_, 1);

  chk_montage_ = new QCheckBox("6-Panel Montage", this);
  chk_montage_->setToolTip(QString::fromUtf8(
      "RGB, Z_ground, Normals, Combined Edges, EDT Clearance ve Drivable Mask kanallarını aynı anda 2×3 ızgarada gösterir."));
  connect(chk_montage_, &QCheckBox::toggled, this, [this](bool on) {
    montage_mode_ = on;
    cmb_channel_->setEnabled(!on);
    refreshRenderedImage();
  });
  top_row->addWidget(chk_montage_);

  chk_markers_ = new QCheckBox("Start/Goal Dots", this);
  chk_markers_->setChecked(true);
  connect(chk_markers_, &QCheckBox::toggled, this, &BevInspectorDialog::refreshRenderedImage);
  top_row->addWidget(chk_markers_);

  btn_pick_start_ = new QPushButton("2D Pick Start", this);
  btn_pick_start_->setCheckable(true);
  btn_pick_start_->setToolTip(QString::fromUtf8(
      "2B ortografik görüntü üzerinde bir yola tıklayarak 3B Başlangıç konisini yerleştirir ve 2B flood-fill'i anında günceller (veya Shift+Tık)."));
  connect(btn_pick_start_, &QPushButton::clicked, this, [this](bool checked) {
    click_pick_mode_ = checked ? 1 : 0;
    if (checked) btn_pick_goal_->setChecked(false);
    if (checked && chk_montage_->isChecked()) chk_montage_->setChecked(false);
  });
  top_row->addWidget(btn_pick_start_);

  btn_pick_goal_ = new QPushButton("2D Pick Goal", this);
  btn_pick_goal_->setCheckable(true);
  btn_pick_goal_->setToolTip(QString::fromUtf8(
      "2B ortografik görüntü üzerinde hedefe tıklayarak 3B Hedef konisini yerleştirir ve erişilebilirliği anında test eder (veya Ctrl+Tık)."));
  connect(btn_pick_goal_, &QPushButton::clicked, this, [this](bool checked) {
    click_pick_mode_ = checked ? 2 : 0;
    if (checked) btn_pick_start_->setChecked(false);
    if (checked && chk_montage_->isChecked()) chk_montage_->setChecked(false);
  });
  top_row->addWidget(btn_pick_goal_);

  root->addLayout(top_row);

  // Canvas
  canvas_ = new BevImageCanvas(this);
  canvas_->on_hover = [this](int px, int py) { onCanvasHover(px, py); };
  canvas_->on_click = [this](int px, int py, Qt::KeyboardModifiers m) { onCanvasClicked(px, py, m); };
  root->addWidget(canvas_, 1);

  // Bottom bar: Back-project to 3D + Export PNGs
  auto* bot_row = new QHBoxLayout();
  bot_row->setSpacing(6);

  chk_proj_edt_ = new QCheckBox("3D Scalar = EDT Clearance", this);
  chk_proj_edt_->setChecked(true);
  chk_proj_edt_->setToolTip(QString::fromUtf8(
      "3B buluta geri yansıtırken scalar kanalına EDT koridor açıklığını (kapalıysa kenar skorunu) yazar."));
  bot_row->addWidget(chk_proj_edt_);

  chk_proj_mesh_ = new QCheckBox("+ Drivable Mesh", this);
  chk_proj_mesh_->setChecked(true);
  chk_proj_mesh_->setToolTip(QString::fromUtf8(
      "2B görüntü işlemeden çıkan ulaşılabilir yol maskesinden ayrıca 3B üçgen ağ katmanı ekler."));
  bot_row->addWidget(chk_proj_mesh_);

  auto* btn_proj = new QPushButton("Project 2D Mask -> 3D Scene", this);
  btn_proj->setProperty("role", "primary");
  btn_proj->setToolTip(QString::fromUtf8(
      "2B ortografik kenar/EDT/flood-fill sonucunu 3B nokta bulutu ve yüzey ağı katmanı olarak ana sahneye aktarır."));
  connect(btn_proj, &QPushButton::clicked, this, [this]() {
    if (bev_ && !bev_->empty()) {
      emit requestProjectTo3D(layer_id_, chk_proj_edt_->isChecked(), chk_proj_mesh_->isChecked());
    }
  });
  bot_row->addWidget(btn_proj);

  bot_row->addStretch(1);

  auto* btn_save_ch = new QPushButton("Save Channel PNG...", this);
  btn_save_ch->setToolTip(QString::fromUtf8("Şu an görünen tekil kanalı PNG olarak kaydeder."));
  connect(btn_save_ch, &QPushButton::clicked, this, &BevInspectorDialog::onSaveActivePng);
  bot_row->addWidget(btn_save_ch);

  auto* btn_save_mon = new QPushButton("Save 6-Panel Figure PNG...", this);
  btn_save_mon->setToolTip(QString::fromUtf8(
      "Makale ve sunumlar için 6 kanallı etiketli 2×3 karşılaştırma şeklini PNG olarak kaydeder."));
  connect(btn_save_mon, &QPushButton::clicked, this, &BevInspectorDialog::onSaveMontagePng);
  bot_row->addWidget(btn_save_mon);

  root->addLayout(bot_row);

  lbl_probe_ = new QLabel(
      "Hover over any pixel for exact metric telemetry | Shift+Click = Start, Ctrl+Click = Goal.", this);
  root->addWidget(lbl_probe_);
}

void BevInspectorDialog::setBevStack(
    std::uint32_t layer_id,
    const std::string& title,
    std::shared_ptr<OrthoBevStack> bev) {
  layer_id_ = layer_id;
  title_ = title;
  bev_ = std::move(bev);
  if (bev_ && !bev_->empty()) {
    std::ostringstream oss;
    oss << title_ << "  |  " << bev_->width << " × " << bev_->height
        << " px @ " << fmtB(bev_->gsd_m, 2) << " m/px  |  Reachable: "
        << fmtB(bev_->reachable_area_m2, 0) << " m²  |  Closed holes: "
        << bev_->closed_hole_pixels << " px  |  Max EDT: "
        << fmtB(bev_->max_edt_m, 2) << " m";
    if (bev_->has_goal) {
      oss << (bev_->goal_reached ? "  |  GOAL REACHED" : "  |  GOAL BLOCKED");
    }
    lbl_header_->setText(QString::fromStdString(oss.str()));
  } else {
    lbl_header_->setText("Empty BEV stack.");
  }
  refreshRenderedImage();
}

QImage BevInspectorDialog::buildSingleChannelImage(BevChannel ch) const {
  if (!bev_ || bev_->empty()) return QImage();
  std::vector<std::uint8_t> rgb;
  renderBevChannelRgb8(*bev_, ch, rgb, chk_markers_->isChecked());
  QImage img(bev_->width, bev_->height, QImage::Format_RGB888);
  for (int row = 0; row < bev_->height; ++row) {
    std::memcpy(
        img.scanLine(row),
        rgb.data() + static_cast<std::size_t>(row) * bev_->width * 3u,
        static_cast<std::size_t>(bev_->width) * 3u);
  }
  return img;
}

QImage BevInspectorDialog::buildSixPanelMontageImage() const {
  if (!bev_ || bev_->empty()) return QImage();
  static constexpr std::array<BevChannel, 6> kPanels = {
      BevChannel::Rgb,
      BevChannel::GroundElevation,
      BevChannel::SurfaceNormal,
      BevChannel::CombinedEdge,
      BevChannel::EdtClearance,
      BevChannel::DrivableMask};

  const int cell_w = std::clamp(bev_->width, 320, 560);
  const int cell_h = std::max(
      200, static_cast<int>(std::round(static_cast<double>(cell_w) * bev_->height / std::max(1, bev_->width))));
  const int hdr_h = 24;
  const int pad = 8;
  const int total_w = 3 * cell_w + 4 * pad;
  const int total_h = 2 * (cell_h + hdr_h) + 3 * pad;

  QImage out(total_w, total_h, QImage::Format_RGB888);
  out.fill(QColor(245, 247, 250));
  QPainter p(&out);
  p.setRenderHint(QPainter::Antialiasing, true);
  QFont f = p.font();
  f.setPointSize(10);
  f.setBold(true);
  p.setFont(f);

  for (int i = 0; i < 6; ++i) {
    const int col = i % 3;
    const int row = i / 3;
    const int x0 = pad + col * (cell_w + pad);
    const int y0 = pad + row * (cell_h + hdr_h + pad);

    p.setPen(QColor(15, 23, 42));
    p.drawText(QRect(x0, y0, cell_w, hdr_h), Qt::AlignVCenter | Qt::AlignLeft,
               QString::fromStdString(bevChannelName(kPanels[static_cast<std::size_t>(i)])));

    const QImage sub = buildSingleChannelImage(kPanels[static_cast<std::size_t>(i)]);
    p.drawImage(QRect(x0, y0 + hdr_h, cell_w, cell_h), sub);
    p.setPen(QColor(148, 163, 184));
    p.drawRect(QRect(x0, y0 + hdr_h, cell_w, cell_h));
  }
  return out;
}

void BevInspectorDialog::refreshRenderedImage() {
  if (!bev_ || bev_->empty()) {
    canvas_->setImage(QImage(), false);
    return;
  }
  if (montage_mode_) {
    canvas_->setImage(buildSixPanelMontageImage(), false);
  } else {
    const auto ch = static_cast<BevChannel>(cmb_channel_->currentIndex());
    canvas_->setImage(buildSingleChannelImage(ch), true);
  }
}

void BevInspectorDialog::onCanvasHover(int px, int py) {
  if (!bev_ || bev_->empty() || montage_mode_) return;
  const int ix = px;
  const int iy = bev_->height - 1 - py;
  if (!bev_->inBounds(ix, iy)) return;

  const std::size_t idx = static_cast<std::size_t>(iy) * bev_->width + ix;
  const Eigen::Vector2f xy = bev_->pixelToWorld(ix, iy);
  if (!bev_->valid[idx]) {
    lbl_probe_->setText(QString::fromStdString(
        "World (" + fmtB(xy.x(), 2) + ", " + fmtB(xy.y(), 2) + ") | VOID / NO DATA"));
    return;
  }
  const std::string clr = std::isfinite(bev_->overhead_clearance[idx])
                              ? (fmtB(bev_->overhead_clearance[idx], 2) + "m")
                              : "open";
  const char* state = (bev_->drivable_mask[idx] == 2u)
                          ? "REACHABLE ROAD"
                          : ((bev_->drivable_mask[idx] == 1u) ? "DISCONNECTED FLAT" : "BARRIER/EDGE");
  std::ostringstream oss;
  oss << "World (" << fmtB(xy.x(), 2) << ", " << fmtB(xy.y(), 2) << ") | Z_gnd="
      << fmtB(bev_->z_ground[idx], 2) << "m | Clear=" << clr
      << " | Slope=" << fmtB(bev_->slope_deg[idx], 1) << "° | DepthEdge="
      << fmtB(bev_->depth_edge[idx], 2) << "m | NormEdge="
      << fmtB(bev_->normal_edge[idx], 1) << "° | EDT="
      << fmtB(bev_->edt_clearance[idx], 2) << "m | " << state;
  lbl_probe_->setText(QString::fromStdString(oss.str()));
}

void BevInspectorDialog::onCanvasClicked(int px, int py, Qt::KeyboardModifiers mods) {
  if (!bev_ || bev_->empty() || montage_mode_) return;
  const int ix = px;
  const int iy = bev_->height - 1 - py;
  if (!bev_->inBounds(ix, iy)) return;

  const bool is_start = (click_pick_mode_ == 1) || ((mods & Qt::ShiftModifier) != 0);
  const bool is_goal = (click_pick_mode_ == 2) || ((mods & Qt::ControlModifier) != 0);
  if (!is_start && !is_goal) return;

  click_pick_mode_ = 0;
  btn_pick_start_->setChecked(false);
  btn_pick_goal_->setChecked(false);

  const std::size_t idx = static_cast<std::size_t>(iy) * bev_->width + ix;
  const Eigen::Vector2f xy = bev_->pixelToWorld(ix, iy);
  const float wz = bev_->valid[idx] ? bev_->z_ground[idx] : bev_->z_min;

  // Instantaneous (< 5 ms) 2D flood-fill update right inside the BEV lab!
  if (is_goal) {
    runBevSeededFloodFill(*bev_, bev_->has_start_seed, bev_->start_xy, true, xy);
  } else {
    runBevSeededFloodFill(*bev_, true, xy, bev_->has_goal, bev_->goal_xy);
  }
  setBevStack(layer_id_, title_, bev_);
  emit seedPickedInBev(is_goal, xy.x(), xy.y(), wz);
}

void BevInspectorDialog::onSaveActivePng() {
  if (!bev_ || bev_->empty()) return;
  const QString f = QFileDialog::getSaveFileName(
      this, "Save BEV Channel PNG", "ortho_bev_channel.png", "PNG Image (*.png)");
  if (f.isEmpty()) return;
  const QImage img = montage_mode_
                         ? buildSixPanelMontageImage()
                         : buildSingleChannelImage(static_cast<BevChannel>(cmb_channel_->currentIndex()));
  img.save(f);
}

void BevInspectorDialog::onSaveMontagePng() {
  if (!bev_ || bev_->empty()) return;
  const QString f = QFileDialog::getSaveFileName(
      this, "Save 6-Panel Publication Montage PNG", "ortho_bev_montage.png", "PNG Image (*.png)");
  if (f.isEmpty()) return;
  buildSixPanelMontageImage().save(f);
}

}  // namespace tkp::studio
