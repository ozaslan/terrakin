#pragma once

#include "tkp/proc/ortho_bev.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QImage>
#include <QLabel>
#include <QPushButton>

#include <cstdint>
#include <memory>
#include <string>

namespace tkp::studio {

class BevImageCanvas;

// Interactive 2D Multi-Channel Orthographic BEV Image Processing Lab.
// Lets users inspect all 12 float32 channels (individually or in a 6-panel montage),
// hover for live metric pixel telemetry, Shift/Ctrl+Click in 2D to drop 3D Start/Goal cones,
// re-run 2D seeded flood-fill in < 5 ms, project results back to 3D, and export PNG figures.
class BevInspectorDialog : public QDialog {
  Q_OBJECT

 public:
  explicit BevInspectorDialog(QWidget* parent = nullptr);

  void setBevStack(
      std::uint32_t layer_id,
      const std::string& title,
      std::shared_ptr<OrthoBevStack> bev);

  std::uint32_t currentLayerId() const { return layer_id_; }
  std::shared_ptr<OrthoBevStack> currentBev() const { return bev_; }

 signals:
  void seedPickedInBev(bool is_goal, float wx, float wy, float wz);
  void requestProjectTo3D(std::uint32_t bev_layer_id, bool scalar_is_edt, bool create_mesh);

 private slots:
  void refreshRenderedImage();
  void onCanvasHover(int px, int py);
  void onCanvasClicked(int px, int py, Qt::KeyboardModifiers mods);
  void onSaveActivePng();
  void onSaveMontagePng();

 private:
  QImage buildSingleChannelImage(BevChannel ch) const;
  QImage buildSixPanelMontageImage() const;

  std::uint32_t layer_id_ = 0;
  std::string title_;
  std::shared_ptr<OrthoBevStack> bev_;
  bool montage_mode_ = false;
  int click_pick_mode_ = 0;  // 0 = Shift/Ctrl, 1 = Start click, 2 = Goal click

  QLabel* lbl_header_ = nullptr;
  QComboBox* cmb_channel_ = nullptr;
  QCheckBox* chk_montage_ = nullptr;
  QCheckBox* chk_markers_ = nullptr;
  QPushButton* btn_pick_start_ = nullptr;
  QPushButton* btn_pick_goal_ = nullptr;
  QCheckBox* chk_proj_edt_ = nullptr;
  QCheckBox* chk_proj_mesh_ = nullptr;
  BevImageCanvas* canvas_ = nullptr;
  QLabel* lbl_probe_ = nullptr;
};

}  // namespace tkp::studio

