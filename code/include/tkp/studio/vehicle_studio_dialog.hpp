#pragma once

#include "tkp/vehicle/vehicle_library.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QToolButton>

#include <cstddef>
#include <string>

namespace tkp::studio {

class VehicleBlueprintCanvas;

class VehicleStudioDialog : public QDialog {
  Q_OBJECT

 public:
  explicit VehicleStudioDialog(
      VehicleLibrary* library,
      std::string persist_path,
      int initial_index = 0,
      QWidget* parent = nullptr);

  int selectedVehicleIndex() const;

 signals:
  void libraryChanged(int active_index);

 private slots:
  void onListRowChanged(int row);
  void onAnyParamChanged();
  void onSteeringAngleChanged(double deg);
  void onTurningRadiusChanged(double radius_m);
  void onLocomotionChanged(int idx);
  void onPrimarySaveClicked();
  void onSaveAsVariation();
  void onNewCustomVehicle();
  void onRenameSelected();
  void onDeleteSelected();
  void onRevertForm();

 private:
  void rebuildList(int select_row);
  void loadModelIntoForm(const VehicleModel& v);
  VehicleModel captureFormModel(const std::string& name_override = "") const;
  void updateModeControls();
  void updateLiveReadoutAndPreview();
  void persistLibrary();

  VehicleLibrary* library_ = nullptr;
  std::string persist_path_;
  bool updating_form_ = false;
  bool form_dirty_ = false;
  int current_row_ = 0;

  QListWidget* list_vehicles_ = nullptr;
  QPushButton* btn_new_custom_ = nullptr;

  VehicleBlueprintCanvas* canvas_ = nullptr;
  QLabel* lbl_lock_banner_ = nullptr;
  QLabel* lbl_live_summary_ = nullptr;

  QComboBox* cmb_base_type_ = nullptr;
  QComboBox* cmb_locomotion_ = nullptr;
  QDoubleSpinBox* spn_length_ = nullptr;
  QDoubleSpinBox* spn_width_ = nullptr;
  QDoubleSpinBox* spn_height_ = nullptr;
  QDoubleSpinBox* spn_wheelbase_ = nullptr;
  QDoubleSpinBox* spn_track_width_ = nullptr;
  QDoubleSpinBox* spn_clearance_ = nullptr;
  QDoubleSpinBox* spn_cg_height_ = nullptr;
  QDoubleSpinBox* spn_mass_ = nullptr;

  QDoubleSpinBox* spn_max_pitch_ = nullptr;
  QDoubleSpinBox* spn_max_roll_ = nullptr;
  QDoubleSpinBox* spn_max_steer_ = nullptr;
  QDoubleSpinBox* spn_min_radius_ = nullptr;
  QDoubleSpinBox* spn_max_speed_ = nullptr;
  QDoubleSpinBox* spn_max_accel_ = nullptr;
  QDoubleSpinBox* spn_max_step_ = nullptr;
  QDoubleSpinBox* spn_max_rough_ = nullptr;
  QCheckBox* chk_active_balance_ = nullptr;

  QPushButton* btn_primary_save_ = nullptr;
  QPushButton* btn_revert_ = nullptr;
  QToolButton* btn_more_ = nullptr;
  QAction* act_save_as_ = nullptr;
  QAction* act_rename_ = nullptr;
  QAction* act_delete_ = nullptr;
};

}  // namespace tkp::studio
