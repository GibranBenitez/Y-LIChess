import sys
import os
import json
import cv2
import chess, chess.engine, chess.svg, cairosvg
from PyQt5 import QtCore, QtGui, QtWidgets

drills = ["8/8/8/3k4/8/8/8/R3K2R", "8/8/8/4R3/2k5/5R2/8/4K3", "8/6k1/8/8/8/8/3Q3K/8", 
            "8/8/4KP2/8/8/2k5/8/8", "1R6/8/2K5/k7/8/8/8/8", "8/8/2k5/8/2K5/3BB3/8/8"]

class CameraSelectDialog(QtWidgets.QDialog):
    def __init__(self, indices=range(0, 3), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Camera")
        self.resize(600, 400)
        # Probe the cameras and grab one frame each
        self.available = []
        self.previews = {}
        for idx in indices:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    self.available.append(idx)
                    # BGR->RGB, then to QPixmap
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    bytes_per_line = ch * w
                    qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
                    pix = QtGui.QPixmap.fromImage(qimg)
                    # scale down for the preview pane
                    self.previews[idx] = pix.scaled(320, 240, QtCore.Qt.KeepAspectRatio)
        if not self.available:
            QtWidgets.QMessageBox.critical(self, "No Cameras", "No available cameras found in indices 0–2.")
            self.reject()
            return
        # Build UI: list on left, preview on right
        self.list_widget = QtWidgets.QListWidget()
        for idx in self.available:
            self.list_widget.addItem(f"Camera {idx}")
        self.list_widget.setCurrentRow(0)
        self.preview_label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        self.preview_label.setPixmap(self.previews[self.available[0]])
        # Update preview when selection changes
        self.list_widget.currentRowChanged.connect(self._on_row_changed)
        # OK / Cancel buttons
        btn_ok = QtWidgets.QPushButton("OK")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_ok)
        # Layout everything
        hlayout = QtWidgets.QHBoxLayout()
        hlayout.addWidget(self.list_widget)
        hlayout.addWidget(self.preview_label)
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.addLayout(hlayout)
        main_layout.addLayout(btn_layout)

    def _on_row_changed(self, row):
        cam_idx = self.available[row]
        self.preview_label.setPixmap(self.previews[cam_idx])

    def selected_camera(self):
        return self.available[self.list_widget.currentRow()]

class SelectDrillDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Make all fonts bigger
        font = self.font()
        font.setPointSize(14)  # e.g. 14pt, adjust as you like
        self.setFont(font)

        self.setWindowTitle("Drill Selection")
        self.resize(660, 300)
        # We pick drills at indices 0, 2, and 4
        self.drill_indices = [0, 2, 4]
        self.radio_buttons = []
        # Main horizontal layout for radio+preview columns
        cols_layout = QtWidgets.QHBoxLayout()
        for idx in self.drill_indices:
            col = QtWidgets.QVBoxLayout()
            # Radio button
            label = ['Easy', 'Medium', 'Hard'][self.drill_indices.index(idx)]
            rb = QtWidgets.QRadioButton(label)
            rb.setFocusPolicy(QtCore.Qt.StrongFocus)
            if idx == self.drill_indices[0]:
                rb.setChecked(True)
            col.addWidget(rb, alignment=QtCore.Qt.AlignHCenter)
            self.radio_buttons.append(rb)
            # Render SVG preview to QPixmap
            board = chess.Board(drills[idx])
            svg = chess.svg.board(board=board, size=300)
            png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
            qimg = QtGui.QImage.fromData(png_bytes)
            pix = QtGui.QPixmap.fromImage(qimg)
            lbl = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
            lbl.setPixmap(pix)
            col.addWidget(lbl)
            cols_layout.addLayout(col)
        # OK / Cancel buttons
        btn_ok = QtWidgets.QPushButton("OK")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        # Pack layouts
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.addLayout(cols_layout)
        main_layout.addLayout(btn_layout)
        # Keyboard shortcuts # Space = OK, Escape = Cancel
        sc_space = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self)
        sc_space.activated.connect(self.accept)
        sc_esc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        sc_esc.activated.connect(self.reject)
        # Tab/Shift+Tab and Left/Right arrows to navigate radio buttons
        sc_tab = QtWidgets.QShortcut(QtGui.QKeySequence("Tab"), self)
        sc_tab.activated.connect(self._focus_next_radio)
        sc_backtab = QtWidgets.QShortcut(QtGui.QKeySequence("Shift+Tab"), self)
        sc_backtab.activated.connect(self._focus_prev_radio)
        sc_right = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Right), self)
        sc_right.activated.connect(self._focus_next_radio)
        sc_left = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Left), self)
        sc_left.activated.connect(self._focus_prev_radio)
        # Set initial focus to first radio
        self.radio_buttons[0].setFocus()

    def _focus_next_radio(self):
        # Move focus and selection to next radio button
        n = len(self.radio_buttons)
        for i, rb in enumerate(self.radio_buttons):
            if rb.hasFocus() or rb.isChecked():
                next_i = (i + 1) % n
                self.radio_buttons[next_i].setChecked(True)
                self.radio_buttons[next_i].setFocus()
                break

    def _focus_prev_radio(self):
        # Move focus and selection to previous radio button
        n = len(self.radio_buttons)
        for i, rb in enumerate(self.radio_buttons):
            if rb.hasFocus() or rb.isChecked():
                prev_i = (i - 1) % n
                self.radio_buttons[prev_i].setChecked(True)
                self.radio_buttons[prev_i].setFocus()
                break

    def selected_drill_index(self):
        # After exec_(), returns the chosen global drills index (0, 2, or 4).
        for rb, idx in zip(self.radio_buttons, self.drill_indices):
            if rb.isChecked():
                return idx
        return None