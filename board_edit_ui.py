# board_edit_ui.py
from typing import List, Tuple, Union
from pathlib import Path
import shutil

from PyQt5 import QtCore, QtGui, QtWidgets
from chessboard_area import ImageViewer, CornerHandle, calculate_grid_lines, save_board_and_grid_to_json

class EditorPane(QtWidgets.QWidget):
    """
    ImageViewer + Apply/Cancel, with a live-updating background pixmap.
    Overlay checkbox is hidden and always ON to satisfy ImageViewer.
    """
    clickedApply  = QtCore.pyqtSignal()
    clickedCancel = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

        # Hidden checkbox required by ImageViewer's updateOverlay()
        self.overlay_checkbox = QtWidgets.QCheckBox(self)
        self.overlay_checkbox.setChecked(True)
        self.overlay_checkbox.setVisible(False)

        # Viewer
        self.viewer = ImageViewer(self)  # expects parent to have overlay_checkbox
        self.overlay_checkbox.stateChanged.connect(self.viewer.updateOverlay)

        # Background pixmap item for LIVE frames (handles won’t be cleared)
        self._bg_item = QtWidgets.QGraphicsPixmapItem()
        self._bg_item.setZValue(-100)  # behind handles/overlay
        self.viewer.scene().addItem(self._bg_item)
        self._fit_done = False  # do fitInView only once

        # Buttons
        btn_cancel = QtWidgets.QPushButton("Cancel", self)
        btn_apply  = QtWidgets.QPushButton("Apply", self)
        btn_cancel.clicked.connect(self.clickedCancel)
        btn_apply.clicked.connect(self.clickedApply)

        # Shortcuts
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self, activated=self.clickedCancel.emit)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Return), self, activated=self.clickedApply.emit)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Enter),  self, activated=self.clickedApply.emit)

        # Layout (no visible checkbox row)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(btn_cancel)
        row.addWidget(btn_apply)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(self.viewer, 1)
        lay.addLayout(row)

    def showEvent(self, ev: QtGui.QShowEvent):
        super().showEvent(ev)
        if not self._bg_item.pixmap().isNull():
            QtCore.QTimer.singleShot(0, lambda: self.viewer.fitInView(self._bg_item, QtCore.Qt.KeepAspectRatio))

    # ---------- live helpers ----------
    def prime_live_view(self, img: QtGui.QImage):
        """Set the very first frame and fit once."""
        pix = QtGui.QPixmap.fromImage(img)
        self._bg_item.setPixmap(pix)
        if not self._fit_done:
            self.viewer.setSceneRect(self._bg_item.boundingRect())
            self.viewer.fitInView(self._bg_item, QtCore.Qt.KeepAspectRatio)  # immediate (tiny safety)
            # deferred fit after the widget is laid out / maximized
            QtCore.QTimer.singleShot(0, lambda: self.viewer.fitInView(self._bg_item, QtCore.Qt.KeepAspectRatio))
            self._fit_done = True
        self.viewer.updateOverlay()

    def update_live_frame(self, img: QtGui.QImage):
        """Update background pixmap every frame without touching handles."""
        # Optional light throttle while dragging (keeps UX smooth)
        if QtWidgets.QApplication.mouseButtons() & QtCore.Qt.LeftButton:
            # skip every other frame during drag
            if getattr(self, "_skip_toggle", False):
                self._skip_toggle = False
                return
            self._skip_toggle = True

        pix = QtGui.QPixmap.fromImage(img)
        self._bg_item.setPixmap(pix)
        # No re-fit on every frame; it’s expensive and causes jitter.
        # Overlay draws on top of the live image:
        self.viewer.updateOverlay()

    # ---------- corner/grid API (unchanged for your MainWindow) ----------
    def set_initial_corners(self, border_xy):
        """border_xy: [[x,y], ...] in full-frame px."""
        for h in getattr(self.viewer, "handles", []):
            self.viewer.scene().removeItem(h)
        self.viewer.handles = []
        for (x, y) in border_xy:
            h = CornerHandle(float(x), float(y))
            self.viewer.scene().addItem(h)
            self.viewer.handles.append(h)
        self.viewer.updateOverlay()

    def get_points(self):
        """Return 4 corner points as [[x,y], ...]."""
        pts_q = self.viewer.getCropPolygon()
        return [[float(p.x()), float(p.y())] for p in pts_q]

    def get_grid_lines(self):
        """Return grid lines as [((x0,y0),(x1,y1)), ...]."""
        pts_q = self.viewer.getCropPolygon()
        gl = calculate_grid_lines(pts_q, divisions=8)
        return [((float(s[0]), float(s[1])), (float(e[0]), float(e[1]))) for (s, e) in gl]


# ------------------------------------------------------------
# Full window factory: Live (label) + Edit (EditorPane) pages
# ------------------------------------------------------------
def create_full_window(parent: QtWidgets.QWidget):
    """
    Build a QMainWindow with a QStackedWidget:
      page 0 = Live QLabel (always present)
      page 1 = EditorPane (apply/cancel inside)
    Returns (full_win, full_stack, full_live_label, editor_pane)
    """
    full_win = QtWidgets.QMainWindow(parent)
    full_win.setWindowTitle("Full Camera")
    full_win.resize(1280, 720)
    full_win.setWindowState(full_win.windowState() | QtCore.Qt.WindowMaximized)

    full_stack = QtWidgets.QStackedWidget(full_win)

    # page 0: live
    full_live_label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
    full_live_label.setScaledContents(True)  # let the label scale the pixmap
    full_live_label.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                  QtWidgets.QSizePolicy.Expanding)
    page_live = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(page_live)
    v.setContentsMargins(0, 0, 0, 0)
    v.addWidget(full_live_label)

    # page 1: editor
    editor_pane = EditorPane(full_win)

    full_stack.addWidget(page_live)      # index 0
    full_stack.addWidget(editor_pane)    # index 1
    full_win.setCentralWidget(full_stack)

    return full_win, full_stack, full_live_label, editor_pane

# ------------------------------------------------------------
# JSON save with backup helper
# ------------------------------------------------------------
def backup_and_save_json(
    json_path: Union[str, Path],
    pts_xy: List[List[float]],
    grid_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> Path:
    """
    Back up existing chessboard.json (to chessboard_oldYYMMDD_HHMMSS.json)
    and write the new one using your save_board_and_grid_to_json().
    Returns the backup path if created, else None.
    """
    json_path = Path(json_path)
    backup_path = None
    if json_path.exists():
        ts = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
        backup_path = json_path.with_name(f"chessboard_old{ts}.json")
        try:
            shutil.copyfile(str(json_path), str(backup_path))
        except Exception as e:
            print(f"[WARN] Could not backup JSON: {e}")
            backup_path = None

    # convert back to QPointF list for your saver (it accepts QPointF or list)
    pts_q = [QtCore.QPointF(x, y) for (x, y) in pts_xy]
    # convert grid lines back to [[x,y],[x,y]] lists
    gl_json = [([s[0], s[1]], [e[0], e[1]]) for (s, e) in grid_lines]

    # chessboard_area saver expects points and list-of-start/end items
    save_board_and_grid_to_json(pts_q, gl_json, json_path=str(json_path))
    return backup_path