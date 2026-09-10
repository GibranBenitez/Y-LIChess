import sys, os, glob, json
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QGraphicsView, QGraphicsScene,
    QGraphicsEllipseItem, QGraphicsPolygonItem,
    QFileDialog, QPushButton, QCheckBox, QToolBar,
    QLabel, QDialog, QHBoxLayout, QVBoxLayout, QMessageBox
)
from PyQt5.QtGui import QPixmap, QPainter, QPen, QPolygonF, QImage, QColor, QBrush
from PyQt5.QtCore import Qt, QPointF

# -- new helper functions --

def calculate_grid_lines(pts, divisions=8):
    """
    Given four corner points pts (in order), compute the inner grid lines
    by mapping the unit-square grid through a homography.
    Returns a list of ((x0,y0), (x1,y1)) tuples for each line.
    """
    # src square and dst quadrilateral
    src = np.array([[0,0],[1,0],[1,1],[0,1]], np.float32)
    dst = np.array([[p.x(), p.y()] if hasattr(p, 'x') else [p[0], p[1]]
                    for p in pts], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    lines = []
    for i in range(1, divisions):
        u = i / float(divisions)
        # vertical
        vline = np.array([[[u,0]], [[u,1]]], np.float32)
        gl = cv2.perspectiveTransform(vline, H).reshape(2,2)
        lines.append((tuple(gl[0]), tuple(gl[1])))
        # horizontal
        hline = np.array([[[0,u]], [[1,u]]], np.float32)
        gh = cv2.perspectiveTransform(hline, H).reshape(2,2)
        lines.append((tuple(gh[0]), tuple(gh[1])))
    return lines

def save_board_and_grid_to_json(border_pts, grid_lines, json_path="./corners.json"):
    """
    Saves the board border points and grid line endpoints to a JSON file.
    - border_pts: list of 4 corner points (QPointF or [x,y])
    - grid_lines: list of ((x0,y0),(x1,y1))
    """
    # normalize border
    border = []
    for pt in border_pts:
        if hasattr(pt, 'x'):
            border.append([int(pt.x()), int(pt.y())])
        else:
            border.append([int(pt[0]), int(pt[1])])
    # normalize lines
    lines = []
    for (s, e) in grid_lines:
        lines.append({
            "start": [int(s[0]), int(s[1])],
            "end":   [int(e[0]), int(e[1])]
        })
    data = {"border": border, "grid_lines": lines}
    with open(json_path, "w") as f:
        json.dump(data, f)


class CornerHandle(QGraphicsEllipseItem):
    def __init__(self, x, y, r=5):
        super().__init__(-r, -r, 2*r, 2*r)
        self.setPos(x, y)
        self.setBrush(QBrush(Qt.red))
        self.setFlags(
            QGraphicsEllipseItem.ItemIsMovable |
            QGraphicsEllipseItem.ItemSendsScenePositionChanges
        )
        self.setZValue(1)
    def mousePressEvent(self, event):
        self.scene().views()[0].selected_handle = self
        super().mousePressEvent(event)
    def itemChange(self, change, value):
        if change == QGraphicsEllipseItem.ItemPositionChange:
            self.scene().views()[0].updateOverlay()
        return super().itemChange(change, value)


class ImageViewer(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setScene(QGraphicsScene(self))
        self.pixmap_item = None
        self.handles = []
        self.overlay_items = []
        self.selected_handle = None
        self.setDragMode(QGraphicsView.NoDrag)
        self._panning = False
        self._lastPanPoint = QPointF()

    def setImage(self, pixmap):
        self.scene().clear()
        self.pixmap_item = self.scene().addPixmap(pixmap)
        self.handles = []
        self.selected_handle = None
        self.overlay_items = []
        self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            item = self.itemAt(event.pos())
            if isinstance(item, QGraphicsEllipseItem) and item in self.handles:
                super().mousePressEvent(event)
                return
            if len(self.handles) < 4:
                pos = self.mapToScene(event.pos())
                h = CornerHandle(pos.x(), pos.y())
                self.scene().addItem(h)
                self.handles.append(h)
                self.updateOverlay()
                return
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._lastPanPoint = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.pos() - self._lastPanPoint
            self._lastPanPoint = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def updateOverlay(self):
        # clear previous overlay items
        for it in self.overlay_items:
            self.scene().removeItem(it)
        self.overlay_items.clear()
        # only draw if enabled and exactly 4 corner points
        if not self.parent().overlay_checkbox.isChecked(): return
        if len(self.handles) != 4: return
        pts = [h.pos() for h in self.handles]
        # draw border
        poly = QPolygonF(pts)
        pen_border = QPen(QColor(0, 255, 0), 5)
        brush_border = QBrush(QColor(0, 255, 0, 30))
        border_item = QGraphicsPolygonItem(poly)
        border_item.setPen(pen_border)
        border_item.setBrush(brush_border)
        border_item.setZValue(0)
        self.scene().addItem(border_item)
        self.overlay_items.append(border_item)
        # draw grid
        pen_grid = QPen(QColor(0, 255, 255), 3)
        grid_lines = calculate_grid_lines(pts, divisions=8)
        for (s, e) in grid_lines:
            line = self.scene().addLine(s[0], s[1], e[0], e[1], pen_grid)
            line.setZValue(0)
            self.overlay_items.append(line)

    def getCropPolygon(self):
        return [h.pos() for h in self.handles]
    

class GridPreviewDialog(QDialog):
    def __init__(self, orig_img, pts, padding, parent=None):
        super().__init__(parent)
        self.orig = orig_img
        self.pts = pts
        self.pad = padding
        self.setWindowTitle("Grid Preview")
        self.size_label = QLabel(self)
        self.size_label.setAlignment(Qt.AlignCenter)
        self.size_label.setStyleSheet("font-weight: bold; font-size: 14pt;")
        self.preview_lbl = QLabel(self)
        self.preview_lbl.setAlignment(Qt.AlignCenter)
        # buttons
        btn_accept = QPushButton("Accept")
        btn_cancel = QPushButton("Cancel")
        btn_accept.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(btn_accept)
        btn_layout.addWidget(btn_cancel)
        # layout
        layout = QVBoxLayout(self)
        layout.addWidget(self.size_label)
        layout.addWidget(self.preview_lbl)
        layout.addLayout(btn_layout)
        # draw once
        self.drawPreview()

    def drawPreview(self):
        pts = self.pts
        pad = self.pad
        xs = [int(p.x()) for p in pts]
        ys = [int(p.y()) for p in pts]
        x0 = max(min(xs) - pad, 0)
        x1 = min(max(xs) + pad, self.orig.shape[1])
        y0 = max(min(ys) - pad, 0)
        y1 = min(max(ys) + pad, self.orig.shape[0])
        crop = self.orig[y0:y1, x0:x0+(x1-x0)]
        h, w, ch = crop.shape
        self.size_label.setText(f"New size: {w}x{h} pix")
        img = QImage(crop.data.tobytes(), w, h, ch*w, QImage.Format_BGR888)
        pix = QPixmap.fromImage(img)

        painter = QPainter(pix)
        # draw border in local coords
        local = [(p.x()-x0, p.y()-y0) for p in pts]
        pen_b = QPen(QColor(0, 255, 0), 5)
        brush_b = QBrush(QColor(0, 255, 0, 30))
        painter.setPen(pen_b)
        painter.setBrush(brush_b)
        poly = QPolygonF([QPointF(x,y) for x,y in local])
        painter.drawPolygon(poly)

        # draw grid via our helper
        painter.setPen(QPen(QColor(0, 255, 255), 3))
        grid_lines = calculate_grid_lines(local, divisions=8)
        for (s, e) in grid_lines:
            painter.drawLine(QPointF(*s), QPointF(*e))
        painter.end()

        self.preview_lbl.setPixmap(pix)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select reference image", filter="Images (*.jpg)")
        if not fname:
            sys.exit()
        self.image_path = fname
        self.pad = 10
        self.viewer = ImageViewer(self)
        self.setCentralWidget(self.viewer)
        self.overlay_checkbox = QCheckBox("Show Overlay (A)")
        self.overlay_checkbox.setChecked(True)
        self.overlay_checkbox.setShortcut("A")
        self.overlay_checkbox.stateChanged.connect(self.viewer.updateOverlay)
        crop_btn = QPushButton("Grid (Ctrl+P)")
        crop_btn.setShortcut("Ctrl+P")
        crop_btn.clicked.connect(self.onGrid)
        tb = QToolBar(self)
        tb.addWidget(self.overlay_checkbox)
        tb.addWidget(crop_btn)
        self.addToolBar(tb)
        pix = QPixmap(self.image_path)
        self.viewer.setImage(pix)
        # ——— load fixed corners if they exist ———
        fixed_file = os.path.join(".", "corners_fixed.txt")
        if os.path.exists(fixed_file):
            with open(fixed_file) as f:
                lines = f.read().splitlines()
            # clear any default handles
            self.viewer.handles = []
            for l in lines:
                x, y = map(int, l.split(','))
                h = CornerHandle(x, y)
                self.viewer.scene().addItem(h)
                self.viewer.handles.append(h)
            # redraw the green overlay if it's on
            self.viewer.updateOverlay()

    def onGrid(self):
        pts = self.viewer.getCropPolygon()
        if len(pts) != 4:
            QMessageBox.warning(self, "Error", "Please define exactly 4 corner points.")
            return

        img = cv2.imread(self.image_path)
        dlg = GridPreviewDialog(img, pts, self.pad, self)
        if dlg.exec_() == QDialog.Accepted:
            # write corners.txt as before
            coords_file = os.path.join(".", "corners.txt")
            with open(coords_file, "w") as f:
                for p in pts:
                    f.write(f"{int(p.x())},{int(p.y())}\n")

            # now also save the full grid into JSON
            grid = calculate_grid_lines(pts, divisions=8)
            save_board_and_grid_to_json(pts, grid, json_path="./corners.json")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.setWindowTitle("Chessboard Grid Tool")
    win.showMaximized()
    sys.exit(app.exec_())
