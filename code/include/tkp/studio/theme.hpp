#pragma once

#include <QApplication>
#include <QColor>
#include <QFont>
#include <QPalette>
#include <QString>

namespace tkp::studio {

enum class ThemeMode {
  LightEngineering = 0,
  GraphiteDark = 1
};

inline QString buildStyleSheet(ThemeMode mode) {
  if (mode == ThemeMode::LightEngineering) {
    return QString::fromUtf8(R"QSS(
      QMainWindow, QDialog {
        background-color: #EDF1F7;
        color: #111827;
      }
      QWidget {
        color: #111827;
      }
      QMenuBar {
        background-color: #FFFFFF;
        color: #0F172A;
        border-bottom: 1px solid #CBD5E1;
        padding: 2px 6px;
        spacing: 4px;
      }
      QMenuBar::item {
        background: transparent;
        color: #0F172A;
        padding: 5px 11px;
        border-radius: 4px;
      }
      QMenuBar::item:selected, QMenuBar::item:pressed {
        background-color: #DBEAFE;
        color: #1D4ED8;
      }
      QMenu {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #94A3B8;
        border-radius: 5px;
        padding: 5px 0px;
      }
      QMenu::item {
        padding: 6px 26px 6px 18px;
        background-color: transparent;
        color: #0F172A;
      }
      QMenu::item:selected {
        background-color: #2563EB;
        color: #FFFFFF;
      }
      QMenu::item:disabled {
        color: #94A3B8;
      }
      QMenu::separator {
        height: 1px;
        background: #E2E8F0;
        margin: 4px 10px;
      }
      QToolBar {
        background-color: #F8FAFC;
        border-bottom: 1px solid #CBD5E1;
        spacing: 3px;
        padding: 3px 6px;
      }
      QToolBar::separator {
        width: 1px;
        background-color: #CBD5E1;
        margin: 4px 4px;
      }
      QToolButton {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 5px;
        padding: 3px 7px;
      }
      QToolButton:hover {
        background-color: #EFF6FF;
        border-color: #3B82F6;
        color: #1D4ED8;
      }
      QToolButton:pressed, QToolButton:checked {
        background-color: #2563EB;
        border-color: #1D4ED8;
        color: #FFFFFF;
      }
      QToolButton[role="tooltile"] {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 6px 4px;
      }
      QToolButton[role="tooltile"]:hover {
        background-color: #EFF6FF;
        border-color: #3B82F6;
        color: #1D4ED8;
      }
      QToolButton[role="tooltile"]:checked {
        background-color: #2563EB;
        border: 1.5px solid #1D4ED8;
        color: #FFFFFF;
      }
      QFrame[role="docktitle"] {
        background-color: #E2E8F0;
        border-bottom: 1px solid #CBD5E1;
      }
      QLabel[role="docklabel"] {
        color: #0F172A;
        font-weight: 700;
      }
      QTabWidget::pane {
        border: 1px solid #CBD5E1;
        border-radius: 5px;
        background-color: #F8FAFC;
        top: -1px;
      }
      QTabBar::tab {
        background-color: #E2E8F0;
        color: #334155;
        border: 1px solid #CBD5E1;
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        padding: 6px 12px;
        margin-right: 3px;
      }
      QTabBar::tab:selected {
        background-color: #FFFFFF;
        color: #1D4ED8;
        border-bottom: 2px solid #2563EB;
      }
      QTabBar::tab:hover:!selected {
        background-color: #F1F5F9;
        color: #0F172A;
      }
      QGroupBox {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
      }
      QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 6px;
        color: #1E40AF;
        background-color: #FFFFFF;
      }
      QFrame[role="toolcard"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
      }
      QLabel[role="toolheader"] {
        color: #1E3A8A;
        font-weight: 700;
      }
      QLabel[role="toolhint"] {
        color: #475569;
      }
      QPushButton {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #94A3B8;
        border-radius: 5px;
        padding: 5px 10px;
      }
      QPushButton:hover {
        background-color: #EFF6FF;
        border-color: #2563EB;
        color: #1D4ED8;
      }
      QPushButton:pressed {
        background-color: #DBEAFE;
      }
      QPushButton:disabled {
        background-color: #F1F5F9;
        color: #94A3B8;
        border-color: #CBD5E1;
      }
      QPushButton[role="mini"] {
        padding: 2px 7px;
      }
      QPushButton[role="primary"] {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #1D4ED8;
      }
      QPushButton[role="primary"]:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
      }
      QPushButton[role="primary"]:disabled {
        background-color: #93C5FD;
        border-color: #93C5FD;
        color: #F8FAFC;
      }
      QPushButton[role="danger"] {
        background-color: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        padding: 2px 7px;
      }
      QPushButton[role="danger"]:hover {
        background-color: #DC2626;
        color: #FFFFFF;
        border-color: #B91C1C;
      }
      QPushButton[role="dockbtn"] {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #94A3B8;
        border-radius: 4px;
        padding: 2px 8px;
      }
      QPushButton[role="dockbtn"]:hover {
        background-color: #DBEAFE;
        border-color: #2563EB;
        color: #1D4ED8;
      }
      QPushButton[role="dockback"] {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #1D4ED8;
        border-radius: 4px;
        padding: 2px 9px;
      }
      QPushButton[role="dockback"]:hover {
        background-color: #1D4ED8;
      }
      QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #94A3B8;
        border-radius: 4px;
        padding: 3px 6px;
        min-height: 20px;
      }
      QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
        border: 1.5px solid #2563EB;
      }
      QComboBox QAbstractItemView {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #94A3B8;
        selection-background-color: #2563EB;
        selection-color: #FFFFFF;
      }
      QTreeWidget, QTableWidget, QPlainTextEdit {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        border-radius: 5px;
        alternate-background-color: #F8FAFC;
      }
      QTreeWidget::item {
        padding: 3px 4px;
      }
      QTreeWidget::item:selected {
        background-color: #DBEAFE;
        color: #1E3A8A;
      }
      QTreeWidget::item:hover:!selected {
        background-color: #F1F5F9;
      }
      QHeaderView::section {
        background-color: #E2E8F0;
        color: #0F172A;
        padding: 4px 6px;
        border: none;
        border-right: 1px solid #CBD5E1;
        border-bottom: 1px solid #CBD5E1;
      }
      QCheckBox {
        spacing: 6px;
        color: #1E293B;
      }
      QLabel[role="banner"] {
        background-color: #DBEAFE;
        color: #1E3A8A;
        border: 1px solid #93C5FD;
        border-radius: 5px;
        padding: 5px 8px;
      }
      QStatusBar {
        background-color: #FFFFFF;
        color: #1E293B;
        border-top: 1px solid #CBD5E1;
      }
      QProgressBar {
        background-color: #E2E8F0;
        border: 1px solid #CBD5E1;
        border-radius: 4px;
        text-align: center;
        color: #0F172A;
      }
      QProgressBar::chunk {
        background-color: #2563EB;
        border-radius: 3px;
      }
      QToolTip {
        background-color: #0F172A;
        color: #F8FAFC;
        border: 1px solid #38BDF8;
        border-radius: 5px;
        padding: 6px 10px;
      }
      QScrollBar:vertical {
        background: #F1F5F9;
        width: 10px;
        border-radius: 5px;
      }
      QScrollBar::handle:vertical {
        background: #94A3B8;
        min-height: 24px;
        border-radius: 5px;
      }
      QScrollBar::handle:vertical:hover {
        background: #64748B;
      }
      QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
      }
    )QSS");
  }

  // High-contrast Graphite Studio Dark (never black-on-black).
  return QString::fromUtf8(R"QSS(
    QMainWindow, QDialog {
      background-color: #242933;
      color: #ECEFF4;
    }
    QWidget {
      color: #ECEFF4;
    }
    QMenuBar {
      background-color: #2E3440;
      color: #F8FAFC;
      border-bottom: 1px solid #4C566A;
      padding: 2px 6px;
      spacing: 4px;
    }
    QMenuBar::item {
      background: transparent;
      color: #F8FAFC;
      padding: 5px 11px;
      border-radius: 4px;
    }
    QMenuBar::item:selected, QMenuBar::item:pressed {
      background-color: #3B82F6;
      color: #FFFFFF;
    }
    QMenu {
      background-color: #323946;
      color: #F8FAFC;
      border: 1px solid #64748B;
      border-radius: 5px;
      padding: 5px 0px;
    }
    QMenu::item {
      padding: 6px 26px 6px 18px;
      background-color: transparent;
      color: #F8FAFC;
    }
    QMenu::item:selected {
      background-color: #3B82F6;
      color: #FFFFFF;
    }
    QMenu::item:disabled {
      color: #6B7280;
    }
    QMenu::separator {
      height: 1px;
      background: #4C566A;
      margin: 4px 10px;
    }
    QToolBar {
      background-color: #2B313D;
      border-bottom: 1px solid #4C566A;
      spacing: 3px;
      padding: 3px 6px;
    }
    QToolBar::separator {
      width: 1px;
      background-color: #4C566A;
      margin: 4px 4px;
    }
    QToolButton {
      background-color: #384050;
      color: #F1F5F9;
      border: 1px solid #525D73;
      border-radius: 5px;
      padding: 3px 7px;
    }
    QToolButton:hover {
      background-color: #465064;
      border-color: #60A5FA;
      color: #FFFFFF;
    }
    QToolButton:pressed, QToolButton:checked {
      background-color: #3B82F6;
      border-color: #60A5FA;
      color: #FFFFFF;
    }
    QToolButton[role="tooltile"] {
      background-color: #343B4A;
      color: #F1F5F9;
      border: 1px solid #525D73;
      border-radius: 6px;
      padding: 6px 4px;
    }
    QToolButton[role="tooltile"]:hover {
      background-color: #424B5E;
      border-color: #60A5FA;
      color: #FFFFFF;
    }
    QToolButton[role="tooltile"]:checked {
      background-color: #2563EB;
      border: 1.5px solid #93C5FD;
      color: #FFFFFF;
    }
    QFrame[role="docktitle"] {
      background-color: #323946;
      border-bottom: 1px solid #4C566A;
    }
    QLabel[role="docklabel"] {
      color: #F8FAFC;
      font-weight: 700;
    }
    QTabWidget::pane {
      border: 1px solid #4C566A;
      border-radius: 5px;
      background-color: #2A303C;
      top: -1px;
    }
    QTabBar::tab {
      background-color: #323946;
      color: #CBD5E1;
      border: 1px solid #4C566A;
      border-bottom: none;
      border-top-left-radius: 5px;
      border-top-right-radius: 5px;
      padding: 6px 12px;
      margin-right: 3px;
    }
    QTabBar::tab:selected {
      background-color: #3D4657;
      color: #93C5FD;
      border-bottom: 2px solid #60A5FA;
    }
    QTabBar::tab:hover:!selected {
      background-color: #384050;
      color: #FFFFFF;
    }
    QGroupBox {
      background-color: #2E3440;
      border: 1px solid #4C566A;
      border-radius: 6px;
      margin-top: 10px;
      padding: 10px 8px 8px 8px;
    }
    QGroupBox::title {
      subcontrol-origin: margin;
      subcontrol-position: top left;
      left: 10px;
      padding: 0 6px;
      color: #93C5FD;
      background-color: #2E3440;
    }
    QFrame[role="toolcard"] {
      background-color: #2E3440;
      border: 1px solid #4C566A;
      border-radius: 6px;
    }
    QLabel[role="toolheader"] {
      color: #93C5FD;
      font-weight: 700;
    }
    QLabel[role="toolhint"] {
      color: #CBD5E1;
    }
    QPushButton {
      background-color: #3B4354;
      color: #F8FAFC;
      border: 1px solid #5B667D;
      border-radius: 5px;
      padding: 5px 10px;
    }
    QPushButton:hover {
      background-color: #485266;
      border-color: #60A5FA;
    }
    QPushButton:pressed {
      background-color: #2563EB;
    }
    QPushButton:disabled {
      background-color: #2A303C;
      color: #64748B;
      border-color: #3E4656;
    }
    QPushButton[role="mini"] {
      padding: 2px 7px;
    }
    QPushButton[role="primary"] {
      background-color: #2563EB;
      color: #FFFFFF;
      border: 1px solid #60A5FA;
    }
    QPushButton[role="primary"]:hover {
      background-color: #3B82F6;
    }
    QPushButton[role="danger"] {
      background-color: #4C262B;
      color: #FCA5A5;
      border: 1px solid #EF4444;
      padding: 2px 7px;
    }
    QPushButton[role="danger"]:hover {
      background-color: #DC2626;
      color: #FFFFFF;
    }
    QPushButton[role="dockbtn"] {
      background-color: #3F4758;
      color: #F8FAFC;
      border: 1px solid #64748B;
      border-radius: 4px;
      padding: 2px 8px;
    }
    QPushButton[role="dockbtn"]:hover {
      background-color: #3B82F6;
      border-color: #93C5FD;
    }
    QPushButton[role="dockback"] {
      background-color: #3B82F6;
      color: #FFFFFF;
      border: 1px solid #93C5FD;
      border-radius: 4px;
      padding: 2px 9px;
    }
    QPushButton[role="dockback"]:hover {
      background-color: #2563EB;
    }
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
      background-color: #373E4D;
      color: #F8FAFC;
      border: 1px solid #5B667D;
      border-radius: 4px;
      padding: 3px 6px;
      min-height: 20px;
    }
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
      border: 1.5px solid #60A5FA;
    }
    QComboBox QAbstractItemView {
      background-color: #323946;
      color: #F8FAFC;
      border: 1px solid #64748B;
      selection-background-color: #3B82F6;
      selection-color: #FFFFFF;
    }
    QTreeWidget, QTableWidget, QPlainTextEdit {
      background-color: #282E39;
      color: #F1F5F9;
      border: 1px solid #4C566A;
      border-radius: 5px;
      alternate-background-color: #2E3542;
    }
    QTreeWidget::item {
      padding: 3px 4px;
    }
    QTreeWidget::item:selected {
      background-color: #2563EB;
      color: #FFFFFF;
    }
    QTreeWidget::item:hover:!selected {
      background-color: #384050;
    }
    QHeaderView::section {
      background-color: #363E4D;
      color: #F1F5F9;
      padding: 4px 6px;
      border: none;
      border-right: 1px solid #4C566A;
      border-bottom: 1px solid #4C566A;
    }
    QCheckBox {
      spacing: 6px;
      color: #E2E8F0;
    }
    QLabel[role="banner"] {
      background-color: #1E3A5F;
      color: #BAE6FD;
      border: 1px solid #38BDF8;
      border-radius: 5px;
      padding: 5px 8px;
    }
    QStatusBar {
      background-color: #2E3440;
      color: #E2E8F0;
      border-top: 1px solid #4C566A;
    }
    QProgressBar {
      background-color: #363E4D;
      border: 1px solid #525D73;
      border-radius: 4px;
      text-align: center;
      color: #F8FAFC;
    }
    QProgressBar::chunk {
      background-color: #3B82F6;
      border-radius: 3px;
    }
    QToolTip {
      background-color: #1A202C;
      color: #F8FAFC;
      border: 1px solid #60A5FA;
      border-radius: 5px;
      padding: 6px 10px;
    }
    QScrollBar:vertical {
      background: #282E39;
      width: 10px;
      border-radius: 5px;
    }
    QScrollBar::handle:vertical {
      background: #525D73;
      min-height: 24px;
      border-radius: 5px;
    }
    QScrollBar::handle:vertical:hover {
      background: #6B7894;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
      height: 0px;
    }
  )QSS");
}

inline void applyApplicationTheme(QApplication& app, ThemeMode mode) {
  QFont ui_font = app.font();
  ui_font.setPointSizeF(9.5);
  ui_font.setHintingPreference(QFont::PreferFullHinting);
  ui_font.setStyleStrategy(QFont::PreferAntialias);
  app.setFont(ui_font);

  QPalette pal;
  if (mode == ThemeMode::LightEngineering) {
    pal.setColor(QPalette::Window, QColor(0xED, 0xF1, 0xF7));
    pal.setColor(QPalette::WindowText, QColor(0x11, 0x18, 0x27));
    pal.setColor(QPalette::Base, QColor(0xFF, 0xFF, 0xFF));
    pal.setColor(QPalette::AlternateBase, QColor(0xF8, 0xFA, 0xFC));
    pal.setColor(QPalette::Text, QColor(0x0F, 0x17, 0x2A));
    pal.setColor(QPalette::Button, QColor(0xFF, 0xFF, 0xFF));
    pal.setColor(QPalette::ButtonText, QColor(0x0F, 0x17, 0x2A));
    pal.setColor(QPalette::Highlight, QColor(0x25, 0x63, 0xEB));
    pal.setColor(QPalette::HighlightedText, Qt::white);
    pal.setColor(QPalette::ToolTipBase, QColor(0x0F, 0x17, 0x2A));
    pal.setColor(QPalette::ToolTipText, QColor(0xF8, 0xFA, 0xFC));
  } else {
    pal.setColor(QPalette::Window, QColor(0x24, 0x29, 0x33));
    pal.setColor(QPalette::WindowText, QColor(0xEC, 0xEF, 0xF4));
    pal.setColor(QPalette::Base, QColor(0x28, 0x2E, 0x39));
    pal.setColor(QPalette::AlternateBase, QColor(0x2E, 0x35, 0x42));
    pal.setColor(QPalette::Text, QColor(0xF1, 0xF5, 0xF9));
    pal.setColor(QPalette::Button, QColor(0x3B, 0x43, 0x54));
    pal.setColor(QPalette::ButtonText, QColor(0xF8, 0xFA, 0xFC));
    pal.setColor(QPalette::Highlight, QColor(0x3B, 0x82, 0xF6));
    pal.setColor(QPalette::HighlightedText, Qt::white);
    pal.setColor(QPalette::ToolTipBase, QColor(0x1A, 0x20, 0x2C));
    pal.setColor(QPalette::ToolTipText, QColor(0xF8, 0xFA, 0xFC));
  }
  app.setPalette(pal);
  app.setStyleSheet(buildStyleSheet(mode));
}

}  // namespace tkp::studio
