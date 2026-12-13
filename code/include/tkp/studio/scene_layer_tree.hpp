#pragma once

#include <QFocusEvent>
#include <QMouseEvent>
#include <QStyle>
#include <QStyleOptionViewItem>
#include <QTreeWidget>
#include <QTreeWidgetItemIterator>

#include <algorithm>

namespace tkp::studio {

// QTreeWidget enhanced with Photoshop / Blender-style drag-swipe visibility painting:
// pressing the left mouse button on any layer checkbox flips its visibility state and
// sets the paint target (Checked or Unchecked); holding the left button while gliding
// vertically up or down across other checkable rows paints every crossed row to that
// exact same visibility state without skipping rows on fast swipes.
class SceneLayerTreeWidget : public QTreeWidget {
  Q_OBJECT

 public:
  explicit SceneLayerTreeWidget(QWidget* parent = nullptr) : QTreeWidget(parent) {}

  // Exact hit rectangle (with a small ergonomic margin) for column 0's checkbox indicator.
  QRect checkboxRectForItem(QTreeWidgetItem* item) const {
    if (!item || !(item->flags() & Qt::ItemIsUserCheckable)) return QRect();
    const QModelIndex idx = indexFromItem(item, 0);
    if (!idx.isValid()) return QRect();
    QStyleOptionViewItem opt = viewOptions();
    opt.rect = visualRect(idx);
    if (!opt.rect.isValid()) return QRect();
    opt.features |= QStyleOptionViewItem::HasCheckIndicator;
    opt.checkState = item->checkState(0);
    const QRect r = style()->subElementRect(QStyle::SE_ItemViewItemCheckIndicator, &opt, this);
    if (!r.isValid()) return QRect();
    return r.adjusted(-3, -3, 3, 3);
  }

  bool isSwipingCheckState() const { return swiping_check_; }

 protected:
  void mousePressEvent(QMouseEvent* event) override {
    if (event->button() == Qt::LeftButton) {
      QTreeWidgetItem* item = itemAt(event->pos());
      if (item && (item->flags() & Qt::ItemIsUserCheckable)) {
        const QRect cb = checkboxRectForItem(item);
        if (cb.isValid() && cb.contains(event->pos())) {
          // Checked -> Unchecked; Unchecked or PartiallyChecked -> Checked.
          swipe_target_ = (item->checkState(0) == Qt::Checked) ? Qt::Unchecked : Qt::Checked;
          swiping_check_ = true;
          swipe_last_y_ = event->pos().y();
          item->setCheckState(0, swipe_target_);
          viewport()->setCursor(Qt::PointingHandCursor);
          event->accept();
          return;
        }
      }
    }
    QTreeWidget::mousePressEvent(event);
  }

  void mouseDoubleClickEvent(QMouseEvent* event) override {
    if (event->button() == Qt::LeftButton) {
      QTreeWidgetItem* item = itemAt(event->pos());
      if (item && (item->flags() & Qt::ItemIsUserCheckable)) {
        const QRect cb = checkboxRectForItem(item);
        if (cb.isValid() && cb.contains(event->pos())) {
          // Rapid double-click on a checkbox toggles visibility cleanly instead of firing
          // row double-click actions (such as Set Active Cloud or Open BEV Lab).
          swipe_target_ = (item->checkState(0) == Qt::Checked) ? Qt::Unchecked : Qt::Checked;
          swiping_check_ = true;
          swipe_last_y_ = event->pos().y();
          item->setCheckState(0, swipe_target_);
          viewport()->setCursor(Qt::PointingHandCursor);
          event->accept();
          return;
        }
      }
    }
    QTreeWidget::mouseDoubleClickEvent(event);
  }

  void mouseMoveEvent(QMouseEvent* event) override {
    if (swiping_check_) {
      if (!(event->buttons() & Qt::LeftButton)) {
        swiping_check_ = false;
        viewport()->unsetCursor();
        event->accept();
        return;
      }
      const int cur_y = event->pos().y();
      const int y_lo = std::min(swipe_last_y_, cur_y);
      const int y_hi = std::max(swipe_last_y_, cur_y);
      applySwipeRange(y_lo, y_hi);
      swipe_last_y_ = cur_y;
      event->accept();
      return;
    }
    QTreeWidget::mouseMoveEvent(event);
  }

  void mouseReleaseEvent(QMouseEvent* event) override {
    if (swiping_check_ && event->button() == Qt::LeftButton) {
      swiping_check_ = false;
      viewport()->unsetCursor();
      event->accept();
      return;
    }
    QTreeWidget::mouseReleaseEvent(event);
  }

  void focusOutEvent(QFocusEvent* event) override {
    if (swiping_check_) {
      swiping_check_ = false;
      viewport()->unsetCursor();
    }
    QTreeWidget::focusOutEvent(event);
  }

 private:
  void applySwipeRange(int y_lo, int y_hi) {
    // Collect crossed visible checkable items first so slot side-effects never invalidate iteration.
    std::vector<QTreeWidgetItem*> crossed;
    for (QTreeWidgetItemIterator it(this, QTreeWidgetItemIterator::Enabled); *it; ++it) {
      QTreeWidgetItem* item = *it;
      if (!(item->flags() & Qt::ItemIsUserCheckable)) continue;
      const QRect vr = visualItemRect(item);
      if (!vr.isValid()) continue;
      if (vr.top() <= y_hi && vr.bottom() >= y_lo) {
        if (item->checkState(0) != swipe_target_) {
          crossed.push_back(item);
        }
      }
    }
    for (QTreeWidgetItem* item : crossed) {
      if (item->checkState(0) != swipe_target_) {
        item->setCheckState(0, swipe_target_);
      }
    }
  }

  bool swiping_check_ = false;
  Qt::CheckState swipe_target_ = Qt::Checked;
  int swipe_last_y_ = 0;
};

}  // namespace tkp::studio
