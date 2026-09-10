#!/usr/bin/env python3
import sys
import os
import json
import platform
import shutil
import cv2
import numpy as np
import torch
from pathlib import Path
import chess, chess.engine, chess.svg, cairosvg
from PyQt5 import QtCore, QtGui, QtWidgets

# YOLO imports (from your detect_template.py environment)
from models.common import DetectMultiBackend
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.augmentations import letterbox
from utils.plots import Annotator
from utils.torch_utils import select_device

from FEN_logic import infer_move_from_placement, analyze_infer_failure, get_game_state, diff_squares, get_game_state
from FEN_generator import ini_fens, padding_from_border, adjust_border_for_crop, compute_homography, build_cells, assign_piece_to_square, generate_fen, detect_orient

from board_edit_ui import create_full_window, backup_and_save_json

# Imports for lichess online
from online_setup_dialog import OnlineGameDialog, MatchmakerWorker, progress_bar
from lichess_worker import LichessWorker
import berserk
from status_panel import StatusPanel, parse_mmss_to_ms, fmt_ms
from drills_windows import CameraSelectDialog, SelectDrillDialog, drills

#
IDX_CAM = 0
# Where per-session captures/PGNs are written. Relative to this file so it
# works regardless of the machine or the working directory the app is launched from.
live_PATH = str(Path(__file__).parent / "sessions")
name_capture = "livechess"

# Colors and class names
class_names = ['_', 'b', 'kg', 'n', 'p', 'q', 'r', 'B', 'KG', 'N', 'P', 'Q', 'R']
COLOR_PALETTE_BGR = [
    ( 28,  26, 228), (  0,   0,   0), (216,  99,  67), (117,   0,   0),
    (244, 212,  66), (180,  30, 145), (144, 153,  70), (  0,   0, 128),
    (  0, 128, 128), ( 75,  25, 230), (230,  50, 240), ( 75, 180,  60),
    ( 49, 130, 245)]
cls2piece = {1:'b',2:'k',3:'n',4:'p',5:'q',6:'r',7:'B',8:'K',9:'N',10:'P',11:'Q',12:'R'}
cells   = build_cells()
# normalized dets for FEN-generator
def to_float(x):
    return x.cpu().item() if torch.is_tensor(x) else float(x)

def _camera_backend():
    """Pick a cv2.VideoCapture backend appropriate for the current OS.
    (DSHOW is Windows-only; on Linux/Mac cv2.VideoCapture() with no backend
    argument lets OpenCV pick a working one, e.g. V4L2 or AVFoundation.)"""
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY

def open_camera(index):
    """Open a webcam by index using an OS-appropriate backend."""
    return cv2.VideoCapture(index, _camera_backend())

def find_stockfish():
    """Locate a Stockfish UCI engine binary.
    Preference order:
      1) A binary bundled next to this script matching the current OS
         (stockfish_20011801_x64.exe on Windows, stockfish/stockfish.bin elsewhere).
      2) A 'stockfish' executable available on PATH (e.g. installed via
         `sudo apt install stockfish` / `brew install stockfish`).
    Raises FileNotFoundError with setup instructions if none is found.
    """
    here = Path(__file__).parent
    system = platform.system()
    if system == "Windows":
        candidates = [here / "stockfish_20011801_x64.exe", here / "stockfish.exe"]
    else:
        candidates = [here / "stockfish", here / "stockfish.bin"]
    for c in candidates:
        if c.is_file():
            return str(c)
    on_path = shutil.which("stockfish")
    if on_path:
        return on_path
    raise FileNotFoundError(
        "Could not find a Stockfish engine.\n"
        "- Windows: keep stockfish_20011801_x64.exe next to this script (included in this repo).\n"
        "- Linux: install it, e.g. `sudo apt install stockfish`, or place a 'stockfish' binary next to this script.\n"
        "- macOS: install it, e.g. `brew install stockfish`, or place a 'stockfish' binary next to this script."
    )

class DetectionThread(QtCore.QThread):
    roi_frame = QtCore.pyqtSignal(QtGui.QImage)
    full_frame = QtCore.pyqtSignal(QtGui.QImage)
    modelReady = QtCore.pyqtSignal()

    def __init__(self, json_path, model_path, camera_index=1,
                 img_size=416, conf_thres=0.55, iou_thres=0.45,
                 frame_skip=5, line_thickness=3, expos = 10,
                 hide_labels=False, hide_conf=False):
        super().__init__()
        self.json_path = json_path
        self.model_path = model_path
        self.camera_index = camera_index
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.frame_skip = frame_skip
        self.line_thickness = line_thickness
        self.hide_labels = hide_labels
        self.hide_conf = hide_conf
        self.running = False
        self.overlay = False
        self._load_json()
        # Model loading happens in run(), on this QThread's own thread, not here —
        # __init__ runs on whichever thread constructs us (usually the GUI thread),
        # and loading a YOLO model onto the GPU takes long enough to freeze the UI
        # if done synchronously here.
        self._last_roi = None
        self.expos = expos
        self._count = 0
        self._pending_cam_index = None
        self._pending_model_path = None

    def _load_json(self):
        with open(self.json_path, 'r') as f:
            data = json.load(f)
        self.border = data['border']  # list of 4 [x,y]
        self.grid_lines = [(g['start'], g['end']) for g in data['grid_lines']]
        # self.padding = [116, 80, 44, 45]  # up, down, left, right
        self.padding = padding_from_border(self.border)

    def _load_model(self):
        device = select_device('')
        self.model = DetectMultiBackend(self.model_path, device=device, dnn=False, data=None, fp16=False)
        self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
        self.img_size = check_img_size(self.img_size, s=self.stride)

    def run(self):
        self._load_model()
        self.modelReady.emit()
        self.cap = open_camera(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.running = True
        def adjust_exposure(img, delta=80):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[..., 2] = np.clip(hsv[..., 2] + delta, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        while self.running:
            # hot-swap the YOLO weights if requested, in place on this same thread —
            # reusing the existing CUDA context/camera handle instead of spinning up
            # a second thread that touches CUDA and the camera concurrently, which is
            # what change_weights() used to do and could crash the process natively.
            if self._pending_model_path is not None:
                new_path = self._pending_model_path
                self._pending_model_path = None
                self.model_path = new_path
                self._load_model()
                self.modelReady.emit()
            # hot-switch camera if requested
            if self._pending_cam_index is not None:
                new_idx = self._pending_cam_index
                self._pending_cam_index = None
                try:
                    if self.cap is not None:
                        self.cap.release()
                except Exception:
                    pass
                self.camera_index = new_idx
                self.cap = open_camera(self.camera_index)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                QtCore.QThread.msleep(150)  # small warmup to avoid a bad first read
            ret, frame = self.cap.read()
            if not ret:
                continue
            self._last_full_raw = frame.copy()
            self._count += 1
            # Emit full frame
            rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_full.shape
            bytes_per_line = ch * w
            img_full = QtGui.QImage(rgb_full.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            self.full_frame.emit(img_full)
            if self.expos != 0:
                frame = adjust_exposure(frame, self.expos)
            # Compute crop coords
            xs = [p[0] for p in self.border]
            ys = [p[1] for p in self.border]
            x0 = max(min(xs) - self.padding[2], 0)
            x1 = min(max(xs) + self.padding[3], w)
            y0 = max(min(ys) - self.padding[0], 0)
            y1 = min(max(ys) + self.padding[1], h)
            roi = frame[y0:y1, x0:x1]
            # Perform detection every N frames
            if self._count % self.frame_skip == 0 or self._last_roi is None:
                annotated = self._detect_and_annotate(roi)
                self._last_roi = annotated
            else:
                annotated = self._last_roi
            # Emit ROI frame
            rgb_roi = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            h2, w2, ch2 = rgb_roi.shape
            bytes_line2 = ch2 * w2
            img_roi = QtGui.QImage(rgb_roi.data, w2, h2, bytes_line2, QtGui.QImage.Format_RGB888)
            self.roi_frame.emit(img_roi)
            # yield to GUI thread to prevent backlog
            QtCore.QThread.msleep(1)
        self.cap.release()

    def stop(self):
        self.running = False

    def _detect(self, img):
        im0 = img.copy()
        # letterbox to square (preserve aspect)
        img_padded, ratio, (pad_w, pad_h) = letterbox(im0, self.img_size, stride=self.stride, auto=False)
        # preprocess
        im = img_padded[:, :, ::-1].transpose(2, 0, 1)
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(self.model.device)
        im = im.half() if self.model.fp16 else im.float()
        im /= 255.0
        if im.ndimension() == 3:
            im = im.unsqueeze(0)
        # inference + NMS
        pred = self.model(im, augment=False, visualize=False)
        det = non_max_suppression(pred, self.conf_thres, self.iou_thres, None, False, max_det=100)[0]
        if det is None or len(det) == 0:
            return None
        # scale boxes back to im0
        det[:, :4] = scale_boxes(img_padded.shape[:2], det[:, :4], im0.shape[:2]).round()
        return det

    def _detect_and_annotate(self, img):
        im0 = img.copy()
        det = self._detect(im0)
        # no detections
        if det is None or len(det) == 0:
            return im0
        # annotate
        annotator = Annotator(im0, line_width=self.line_thickness)
        for *xyxy, conf, cls in det:
            cls_i = int(cls)
            if self.hide_labels:
                label = None
            else:
                label = class_names[cls_i] if self.hide_conf else f"{class_names[cls_i]} {conf:.2f}"
            annotator.box_label(xyxy, label, color=COLOR_PALETTE_BGR[cls_i])

        return annotator.result()

    @QtCore.pyqtSlot(int)
    def set_camera_index(self, idx: int):
        self._pending_cam_index = int(idx)

    @QtCore.pyqtSlot(str)
    def set_model_path(self, path: str):
        self._pending_model_path = str(path)

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, camera_index=1, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.setWindowTitle("Y-LIChess OTB")
        self.thread_params = {}
        # Central ROI display
        self.label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        self.setCentralWidget(self.label)
        # Full frame window (created on demand)
        self.full_win_label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        # Detection thread
        script_dir = Path(__file__).parent
        json_path = script_dir / 'chessboard.json'
        # weights = script_dir / 'weights/chess_mtap_wood180/best.pt'
        # weights = script_dir / 'weights/chess_mtap_plastic/best.pt'
        weights = script_dir / 'weights/chess_mtap_union/best.pt'
        self.thread_params = dict(
            json_path=str(json_path), model_path=str(weights),
            camera_index=self.camera_index, img_size=416,
            conf_thres=0.55, iou_thres=0.45, frame_skip=5,
            line_thickness=3, expos = 0, hide_labels=False, 
            hide_conf=False)
        self._start_thread(self.thread_params)
        self._create_menu()
        # Shortcut to enter board‐edit mode
        self.orientation = chess.WHITE
        self.from_init = False
        self.resize(416, 416)
        self.move(0, 0)  # X=0, Y=0 puts window at top-left
        self.drill_id = -1
        # Game inits
        self.outpath = name_capture
        self.board = None
        self.current_game = None
        self.node = None
        # Chess engine
        self.eng_depth = 15
        self.eng_level = 5
        self.engine = None
        try:
            self._engine_setup()
        except FileNotFoundError as e:
            QtWidgets.QMessageBox.warning(self, "Stockfish not found", str(e))
        # Modes online(lichess) offline(stockfish/drills)
        self.play_mode = "local"
        # Shortcut to start drill selection
        self.escp = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        self.escp.activated.connect(self._start_drills)
        # Global SPACE shortcut (no dialogs own it anymore)
        self._space_sc = QtWidgets.QShortcut(QtGui.QKeySequence("Shift+Space"), self)
        self._space_sc.activated.connect(self._enter_online_play)
        self.lichess_worker = None
        self.lichess_thread = None
        self.full_win = None
        self.full_stack = None
        self.full_live_label = None
        self.editor_pane = None
        self.result_user = False
        self.status_panel = None
        self._poll_flag = False

    def _on_resign_button(self):
        if self.drill_id >= 0:
            self._stop_board_poll()
            self.end_the_game()
            self.status_panel.show_drill("Drill Mode", moves=0, hint="Solve in as few moves as possible.")
        elif self.finish_game():
            print("resigned by the user")

    def _on_new_game_button(self):
        if self.drill_id >= 0:
            print("Next drill")
            self._stop_board_poll()
            self.end_the_game()
            self.drill_id = (self.drill_id + 1) % len(drills)
            fen = drills[self.drill_id]
            self.status_panel.show_drill("Drill Mode", moves=0, hint="Solve in as few moves as possible.")
            self._fen_onboard(fen, msg="Set up the Drill")
        elif self.play_mode == "online":
            self._enter_online_play()
        else:
            self.trigger_action(True)

    def _engine_setup(self, eng_path=None):
        if eng_path is None:
            eng_path = find_stockfish()
        self.engine = chess.engine.SimpleEngine.popen_uci(eng_path)
        self.engine.configure({"Skill Level": self.eng_level}) 
        print(f"Stockfish started with Skill Level: {self.eng_level} & depth: {self.eng_depth}")

    def _start_drills(self):
        dlg = SelectDrillDialog(self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            if self.from_init:
                if self.finish_game():
                    self._stop_board_poll()
                    if self.status_panel:
                        self.status_panel.reset_to_idle(hide=True)
                        self.status_panel.close()
                else:
                    return
            if self.engine:
                self.engine.quit()
            self.eng_level = 20
            self.eng_depth = 15
            try:
                self._engine_setup()
            except FileNotFoundError as e:
                QtWidgets.QMessageBox.warning(self, "Stockfish not found", str(e))
                return
            self.engine_menu.setEnabled(False)
            self.drill_id = dlg.selected_drill_index()
            self._stop_board_poll()
            fen = drills[self.drill_id]
            if not self.status_panel:
                self.status_panel = StatusPanel(self)
                self.status_panel.newGameRequested.connect(self._on_new_game_button)
                self.status_panel.resignRequested.connect(self._on_resign_button)
            self.status_panel.reset_to_idle(hide=True)
            self.status_panel.hide_controls()
            self.status_panel.start_for_local_drill('white')
            self.status_panel.reposition_next_to(self)
            self.status_panel.show_drill("Drill Mode", moves=0, hint="Solve in as few moves as possible.")
            self._fen_onboard(fen, msg="Set up the Drill")
        else:
            return

    def _enter_online_play(self):
        if self.from_init:
            print("starting online game but game in progress")
            if self.finish_game():
                if self.status_panel:
                    self.status_panel.reset_to_idle(hide=False)
                    self.status_panel.close()
            else:
                return
        self._stop_board_poll()
        self.play_mode = "online"
        # Tear down anything online
        self._stop_online_worker()
        self._clear_online_state()
        # Reset chess/drill state
        self._reset_game_state()
        self.trigger_action(True)

    def _start_online_game_dialog(self) -> bool:
        """Ask for token/mode/time, wait (non-blocking) for a match, then
        bring up the StatusPanel and start the LichessWorker stream."""
        dlg = OnlineGameDialog(self, default_token="")
        if dlg.exec_() != dlg.Accepted:
            self.play_mode = "local"
            if self.status_panel:
                self.status_panel.reset_to_idle(hide=False)
                self.status_panel.close()
            return False
        token, mode, mins, inc, rated, username = dlg.get_parameters()
        self._inc_ms = int(inc) * 1000
        # Matchmaking (polling worker + progress dialog + local event loop)
        mm_worker = MatchmakerWorker(token, mode, mins, inc, rated, username)
        mm_thread = QtCore.QThread(self)
        mm_worker.moveToThread(mm_thread)
        # nicer progress dialog (uses the helper you added earlier)
        prog = progress_bar("Lichess — Matchmaking", "Searching for a match...")
        loop = QtCore.QEventLoop(self)
        done  = {"v": False}
        result = {"gid": ""}
        def _resolve(kind: str, gid: str = ""):
            if done["v"]:
                return
            print(kind)
            done["v"] = True
            try:
                prog.canceled.disconnect(_on_cancel)
            except Exception:
                pass
            result["gid"] = gid
            if loop.isRunning():
                loop.quit()
        def _on_found(gid: str):
            _resolve("found", gid or "")
        def _on_error(msg: str):
            QtWidgets.QMessageBox.critical(self, "Lichess error", msg)
            _resolve("error", "")
        def _on_cancel():
            try:
                mm_worker.stop()  # ask worker to cancel seek/challenge + stop timer
            except Exception:
                pass
            _resolve("cancel", "")
        # 4) Wire signals and start
        mm_worker.finished.connect(_on_found)
        mm_worker.error.connect(_on_error)
        mm_thread.started.connect(mm_worker.start)
        prog.canceled.connect(_on_cancel)
        mm_thread.start()
        prog.show()
        loop.exec_()
        prog.close()
        # 5) Teardown the matchmaker thread — strictly ordered
        try:
            mm_worker.finished.disconnect(_on_found)
            mm_worker.error.disconnect(_on_error)
        except Exception:
            pass
        mm_thread.quit()
        mm_thread.wait(1000)
        mm_worker.deleteLater()
        mm_thread.deleteLater()
        game_id = result["gid"]
        if not self.status_panel:
            self.status_panel = StatusPanel(self)
            self.status_panel.newGameRequested.connect(self._on_new_game_button)
            self.status_panel.resignRequested.connect(self._on_resign_button)
        self.status_panel.reset_to_idle(hide=False)
        if not game_id:
            return False  # user cancelled or failed to create a game
        # --- SUCCESS: continue like before, but now safely on GUI thread ---
        self.from_init = True
        self.result_user = False
        timestamp = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
        self.outpath = f"lichessgame_{timestamp}"
        print(f"\nStarting Lichess game ID: {game_id} ({self.outpath})")
        self.board = chess.Board()
        self.current_game = chess.pgn.Game()
        self.node = self.current_game
        self.orientation = chess.WHITE
        my_color = 'white' if self.orientation == chess.WHITE else 'black'
        # Start the LichessWorker that streams game state/moves
        self.status_panel.start_for_online_game(my_color)
        self.status_panel.reposition_next_to(self)
        self.status_panel.show_in_game_controls()
        self.lichess_worker = LichessWorker(token, game_id)
        self.lichess_thread = QtCore.QThread(self)
        self.lichess_worker.moveToThread(self.lichess_thread)
        self.lichess_thread.started.connect(self.lichess_worker.start)
        self.lichess_worker.opponentMoved.connect(self._on_opponent_move)
        self.lichess_worker.timeUpdated.connect(self._on_time_updated)
        self.lichess_worker.gameEnded.connect(self._on_game_ended)
        self.lichess_thread.start()
        return True

    def _start_local_game(self):
        if self.from_init:
            print("starting local game but game in progress...")
            if self.finish_game():
                if self.status_panel:
                    self.status_panel.reset_to_idle(hide=False)
                    self.status_panel.close()
            else:
                return
        self._stop_board_poll()
        self.play_mode = "local"
        # Tear down anything online
        self._stop_online_worker()
        self._clear_online_state()
        # Reset chess/drill state
        self._reset_game_state()
        if self.engine:
            self.engine.quit()
        try:
            self._engine_setup()
        except FileNotFoundError as e:
            QtWidgets.QMessageBox.warning(self, "Stockfish not found", str(e))
            return
        self.engine_menu.setEnabled(True)
        # Start local game stuff:
        self.from_init = True
        self.result_user = False
        timestamp = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
        self.outpath = f"livegame_{timestamp}"
        print(f"Started local game: {self.outpath}")
        self.board = chess.Board()
        self.current_game = chess.pgn.Game()
        self.node = self.current_game
        if self.orientation:
            my_color = 'white' if self.orientation == chess.WHITE else 'black'
        else:
            self.orientation = chess.WHITE
            my_color = 'white'
        if not self.status_panel:
            self.status_panel = StatusPanel(self)
            self.status_panel.newGameRequested.connect(self._on_new_game_button)
            self.status_panel.resignRequested.connect(self._on_resign_button)
        self.status_panel.reset_to_idle(hide=False)
        self.status_panel.start_for_local_game(my_color)
        self.status_panel.reposition_next_to(self)
        self.status_panel.show_in_game_controls()
        self._last_turn_for_panel = None
        self.status_panel.show_clocks(
            "Make your move",
            opp_str="00:00",   # seed opponent clock
            you_str="00:00",   # seed your clock
            your_turn=True,
            online=False)
        svg = chess.svg.board(board=self.board, size=480, orientation=self.orientation)
        png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
        self.status_panel.show_board(
            png_bytes,
            "Starting Game\n Make your move",               
            keep_ticking=True,      
            show_mini=False)

    def start_game_from(self, fen=""):
        if self.from_init and len(fen)<1:
            if self.finish_game():
                if self.status_panel:
                    self.status_panel.reset_to_idle(hide=True)
                    self.status_panel.close()
            else:
                return
        elif fen:
            temp_board = chess.Board(fen)
            b_state, id_state = get_game_state(temp_board)
            if id_state > 0:
                gameres = "Check!"
                gameres = "Draw!" if id_state>2 else "Checkmate!" 
                dlge = QtWidgets.QDialog(self)
                font = dlge.font()
                font.setPointSize(14)
                dlge.setFont(font)
                dlge.setWindowTitle("Wrong Position")
                msg = QtWidgets.QLabel(f"The game can't start!!\nThe position is {gameres}", dlge)
                layout = QtWidgets.QVBoxLayout(dlge)
                layout.addWidget(msg)
                dlge.show()
                return
            dlg = QtWidgets.QDialog(self)
            font = dlg.font()
            font.setPointSize(14)
            dlg.setFont(font)
            dlg.setWindowTitle("Start New Game?")
            msg = QtWidgets.QLabel("Do you want to start a new game from this position?", dlg)
            btn_start = QtWidgets.QPushButton("Start", dlg)
            btn_cancel = QtWidgets.QPushButton("Cancel", dlg)
            btn_layout = QtWidgets.QHBoxLayout()
            btn_layout.addWidget(btn_start)
            btn_layout.addWidget(btn_cancel)
            layout = QtWidgets.QVBoxLayout(dlg)
            layout.addWidget(msg)
            layout.addLayout(btn_layout)
            # shortcuts: Space = accept, Escape = cancel
            sc_space = QtWidgets.QShortcut(QtGui.QKeySequence("Space"), dlg)
            sc_space.activated.connect(dlg.accept)
            sc_x = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), dlg)
            sc_x.activated.connect(dlg.reject)
            btn_start.clicked.connect(dlg.accept)
            btn_cancel.clicked.connect(dlg.reject)
            if dlg.exec_() == QtWidgets.QDialog.Accepted:
                self.from_init = True
                self.result_user = False
                self._stop_board_poll()
                timestamp = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
                self.outpath = f"livegame_{timestamp}"
                self.board = chess.Board(fen)
                self.current_game = chess.pgn.Game()
                self.current_game.headers["FEN"] = self.board.fen()
                self.current_game.headers["SetUp"] = "1"
                self.node = self.current_game
                self.orientation = chess.WHITE
                move_tit = "Starting Game\n Make your move"
                my_color = 'white' if self.orientation == chess.WHITE else 'black'
                if not self.status_panel:
                    self.status_panel = StatusPanel(self)
                    self.status_panel.newGameRequested.connect(self._on_new_game_button)
                    self.status_panel.resignRequested.connect(self._on_resign_button)
                self.status_panel.reset_to_idle(hide=False)
                self.status_panel.start_for_local_game(my_color)
                self.status_panel.reposition_next_to(self)
                self.status_panel.show_in_game_controls()
                self._last_turn_for_panel = None
                self.status_panel.show_clocks(
                    "Make your move",
                    opp_str="00:00",   # seed opponent clock
                    you_str="00:00",   # seed your clock
                    your_turn=True,
                    online=False)
                self._fen_onboard(fen, msg="Make your move:")
            else:
                self.from_init = False
                self.outpath = name_capture
                self.board = None
                self.orientation = chess.WHITE
                self.current_game = None
                self.node = None

    def _start_board_poll(self, fn, interval_ms=1200):
        self._stop_board_poll()
        self._board_poll_timer = QtCore.QTimer(self)
        self._board_poll_timer.setInterval(interval_ms)
        self._board_poll_timer.timeout.connect(fn)
        self._board_poll_timer.start()
        self._poll_flag = True

    def _stop_board_poll(self):
        t = getattr(self, "_board_poll_timer", None)
        if t and t.isActive():
            t.stop()
        self._board_poll_timer = None
        self._poll_flag = False

    def _show_clocks_once_per_turn(self, title: str, your_turn: bool, opp_str: str, you_str: str):
        # Only (re)issue a show_clocks when the turn flips, to avoid resetting timers.
        prev = getattr(self, "_last_turn_for_panel", None)
        if prev is not None and prev == your_turn:
            return
        self._last_turn_for_panel = your_turn
        self.status_panel.show_clocks(
            title,
            opp_str=opp_str,          
            you_str=you_str,
            your_turn=your_turn,
            online=(self.play_mode == "online"),
        )

    def _stop_detection_thread(self, thread, timeout_ms=2000):
        """Ask a DetectionThread to exit its run() loop and wait for it to actually
        finish before returning. terminate() forcibly kills the OS thread wherever
        it happens to be — including mid camera-read or mid CUDA inference — which
        can crash the whole process (no Python traceback, just a silent exit) if a
        new DetectionThread starts loading a model on the GPU at the same moment.
        So terminate() is only a last resort if a clean stop genuinely hangs."""
        if thread is None:
            return
        try:
            thread.stop()
        except Exception:
            pass
        if thread.isRunning() and not thread.wait(timeout_ms):
            thread.terminate()
            thread.wait()

    def _start_thread(self, params):
        # If an existing DetectionThread is running, stop it
        old = getattr(self, 'thread', None)
        if isinstance(old, DetectionThread):
            self._stop_detection_thread(old)
        # Create and start a new thread
        self.thread = DetectionThread(**params)
        # Connect with blocking queued connection to prevent backlog during window moves
        self.thread.roi_frame.connect(self.update_roi, QtCore.Qt.BlockingQueuedConnection)
        self.thread.full_frame.connect(self.update_full, QtCore.Qt.BlockingQueuedConnection)
        self.thread.start()

    def _create_menu(self):
        menu_bar = self.menuBar()
        # Actions
        at_menu = menu_bar.addMenu("Actions")
        self.act_detect_board = QtWidgets.QAction("Detect Board", self)
        self.act_detect_board.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space))
        self.act_detect_board.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        self.act_detect_board.triggered.connect(self.trigger_action)  
        at_menu.addAction(self.act_detect_board)
        drill_play = QtWidgets.QAction("Play Checkmate Drills", self, shortcut="Ctrl+D")
        drill_play.triggered.connect(self._start_drills)
        at_menu.addAction(drill_play)
        local_play = QtWidgets.QAction("Play Local Game", self, shortcut="Ctrl+P")
        local_play.triggered.connect(lambda: (self.trigger_action(True)))
        at_menu.addAction(local_play)
        online_play = QtWidgets.QAction("Play Online Game", self, shortcut="Ctrl+O")
        online_play.triggered.connect(self._enter_online_play)
        at_menu.addAction(online_play)
        at_menu.addSeparator()
        at_menu.addAction(QtWidgets.QAction("Exit", self, shortcut="Alt+Q", triggered=self.close))
        # Settings
        set_menu = menu_bar.addMenu("Settings")
        act_overlay = QtWidgets.QAction("Show Overlay", self, shortcut="B", checkable=True)
        act_overlay.triggered.connect(self.toggle_overlay)
        set_menu.addAction(act_overlay)
        act_edit = QtWidgets.QAction("Edit Board Area", self, shortcut="Ctrl+B")
        act_edit.triggered.connect(self.enter_edit_mode)
        set_menu.addAction(act_edit)
        set_menu.addSeparator()
        act_weights = QtWidgets.QAction("YOLO Weights", self)
        act_weights.triggered.connect(self.change_weights)
        set_menu.addAction(act_weights)
        act_cam = QtWidgets.QAction("Camera Index", self)
        act_cam.triggered.connect(self.set_camera)
        set_menu.addAction(act_cam)
        act_skip = QtWidgets.QAction("Frame Skip", self)
        act_skip.triggered.connect(self.set_frame_skip)
        set_menu.addAction(act_skip)
        set_menu.addSeparator()
        set_menu.addAction(QtWidgets.QAction("Image Size", self, triggered=self.set_img_size))
        set_menu.addAction(QtWidgets.QAction("Exposure", self, triggered=self.set_exposure))
        # Engine menu
        self.engine_menu = menu_bar.addMenu("Engine")
        act_eng_params = QtWidgets.QAction("Engine Parameters", self)
        act_eng_params.triggered.connect(self.change_engine_params)
        self.engine_menu.addAction(act_eng_params)
        # Help
        help_menu = menu_bar.addMenu("Help")
        act_about = QtWidgets.QAction("About", self)
        act_about.triggered.connect(self.about)
        help_menu.addAction(act_about)

    def _stop_online_worker(self):
        # Tear down any running Lichess worker
        if getattr(self, "lichess_thread", None):
            try:
                self.worker.stop()
            except Exception:
                pass
            self.lichess_thread.quit()
            self.lichess_thread.wait()
            self.worker = None
            self.lichess_thread = None
        # stop any fallback polling/cancel shortcuts you added earlier
        if getattr(self, "_online_timer", None):
            try: self._online_timer.stop()
            except Exception: pass
            self._online_timer = None
        if getattr(self, "_online_cancel_shortcut", None):
            try: self._online_cancel_shortcut.activated.disconnect()
            except Exception: pass
            self._online_cancel_shortcut = None

    def _clear_online_state(self):
        # Forget cached online deltas so we don't compare against stale FEN/moves
        self._last_online_fen = None
        self._last_move_count = 0

    def _reset_game_state(self):
        # Ensure we’re not “in a game” nor “in a drill”
        self.from_init = False
        self.board = None
        self.current_game = None
        self.node = None
        self.drill_id = -1
        self.eng_level = 5
        self.eng_depth = 15
        self.outpath = name_capture

    @QtCore.pyqtSlot(str)
    def _on_opponent_move(self, uci):
        # use your GUI’s board (self.board), which already has history
        move = chess.Move.from_uci(uci)
        try:
            san = self.board.san(move) if move else ""
        except Exception as e:
            print(f"Problem with trash emit of LichessWorker.")
            print(f"     Error: {e}")
            return
        san = self.board.san(move) if move else ""
        if move:
            self.node = self.node.add_variation(move)
            self.board.push(move)
            b_state, id_state = get_game_state(self.board)
            mtitle = f"Opponent moved: {san} ({b_state})" if id_state>0 else f"Opponent moved: {san}"
            print(mtitle)
            self._fen_onboard(self.board.fen().split()[0], msg=mtitle, sf_move=move, san_move=san)
        else:
            print(f"Opponent does not move yet")

    @QtCore.pyqtSlot(str, str)
    def _on_time_updated(self, w_str, b_str):
        self.statusBar().showMessage(f"Clocks → White: {w_str}   Black: {b_str}")
        if not self.status_panel:
            return
        # 1) remember latest server strings for anchoring your online clock
        self.status_panel.update_online_times(w_str, b_str)
        # 2) compute perspective-correct labels
        if self.orientation == chess.WHITE:
            you, opp = (w_str, b_str)
        else:
            you, opp = (b_str, w_str)
        # 3) flip-aware show: only when the turn changes do we re-show & re-anchor
        your_turn = (self.board.turn == self.orientation)
        title = "Make your move" if your_turn else "Waiting for opponent's move..."
        self._show_clocks_once_per_turn(title, your_turn, opp, you)

    @QtCore.pyqtSlot(str)
    def _on_game_ended(self, result):
        if self.board.move_stack:
            move = self.board.move_stack[-1]  # the most recent move
            svg = chess.svg.board(board=self.board, lastmove=move, size=480, orientation=self.orientation)
        else:
            svg = chess.svg.board(board=self.board, size=480, orientation=self.orientation)  # no move yet
        png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
        print(f"result_user={self.result_user}")
        if self.result_user:
            result_title = f"{result} by the User"
        else:
            result_title = f"{result} by the Opponent"
        w_snap, b_snap = self.status_panel.snapshot_online_strings()
        self.status_panel.update_online_times(w_snap, b_snap)
        self.status_panel.show_game_over(png_bytes, title="Game Over", result_text=result_title, online=True)
        self._stop_board_poll()
        self.end_the_game()

    @QtCore.pyqtSlot(bool)
    def toggle_overlay(self, checked):
        self.thread.overlay = checked

    @QtCore.pyqtSlot(QtGui.QImage)
    def update_roi(self, qimg):
        pix = QtGui.QPixmap.fromImage(qimg)
        if self.thread.overlay:
            pix = self._apply_overlay(pix, roi=True)
        pix_w = pix.scaledToWidth(960, QtCore.Qt.SmoothTransformation)  # fixed size 
        self.label.setPixmap(pix_w)

    @QtCore.pyqtSlot(QtGui.QImage)
    def update_full(self, qimg):
        if not self.full_win or not self.full_win.isVisible():
            return
        if not self.full_stack:
            return

        page = self.full_stack.currentIndex()
        if page == 0:
            if self.full_live_label:
                self.full_live_label.setPixmap(QtGui.QPixmap.fromImage(qimg))
        elif page == 1:
            if self.editor_pane:
                # feed the live frame to the editor pane
                self.editor_pane.update_live_frame(qimg)

    def _apply_overlay(self, pixmap, roi):
        painter = QtGui.QPainter(pixmap)
        pen = QtGui.QPen(QtGui.QColor(0,255,0), 3)
        brush = QtGui.QBrush(QtGui.QColor(0,255,0,50))
        painter.setPen(pen); painter.setBrush(brush)
        pts = [QtCore.QPointF(p[0], p[1]) for p in self.thread.border]
        if roi:
            # adjust by crop offset
            xs = [pt.x() for pt in pts]; ys = [pt.y() for pt in pts]
            x0 = min(xs) - self.thread.padding[2]; y0 = min(ys) - self.thread.padding[0]
            pts = [QtCore.QPointF(p.x()-x0, p.y()-y0) for p in pts]
        poly = QtGui.QPolygonF(pts)
        painter.drawPolygon(poly)
        # grid lines
        pen2 = QtGui.QPen(QtGui.QColor(0,255,255), 2)
        painter.setPen(pen2)
        for s,e in self.thread.grid_lines:
            p1 = QtCore.QPointF(*s); p2 = QtCore.QPointF(*e)
            if roi:
                p1 -= QtCore.QPointF(x0, y0); p2 -= QtCore.QPointF(x0, y0)
            painter.drawLine(p1, p2)
        painter.end()
        return pixmap

    def enter_edit_mode(self):
        self.open_full()
        if not hasattr(self.thread, "_last_full_raw") or self.thread._last_full_raw is None:
            QtWidgets.QMessageBox.warning(self, "No Frame", "No full-frame snapshot available yet.")
            return
        # Prime the live view once with the latest frame
        bgr = self.thread._last_full_raw
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        self.editor_pane.prime_live_view(qimg)
        # Load existing corners
        self.editor_pane.set_initial_corners([[p[0], p[1]] for p in self.thread.border])
        # Switch to Edit page
        self.full_stack.setCurrentIndex(1)

    def open_full(self):
        if self.full_win is None:
            (self.full_win,
             self.full_stack,
             self.full_live_label,
             self.editor_pane) = create_full_window(self)
            # editor buttons
            self.editor_pane.clickedApply.connect(self.apply_edit)
            self.editor_pane.clickedCancel.connect(self.cancel_edit)
            # when user clicks the window X, tear everything down cleanly
            def _on_full_close(ev):
                self.full_live_label = None
                self.editor_pane     = None
                self.full_stack      = None
                self.full_win        = None
                ev.accept()
            self.full_win.closeEvent = _on_full_close
        # show Live page and place window 
        self.full_stack.setCurrentIndex(0)
        # g = self.geometry()
        # self.full_win.move(g.x() + g.width() + 10, max(0, g.y() - 20))
        # self.full_win.move(g.x() + 2, max(0, g.y() - 36))
        self.full_win.show()
        self.full_win.raise_()

    def apply_edit(self):
        try:
            pts = self.editor_pane.get_points()              # [[x,y], x4]
            grid_lines = self.editor_pane.get_grid_lines()   # [((x0,y0),(x1,y1)), ...]
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Apply Failed", f"{e}")
            return
        # Save JSON with backup
        json_path = Path(__file__).parent / "chessboard.json"
        backup_and_save_json(json_path, pts, grid_lines)
        # Update in-memory immediately
        self.thread.border = [[int(x), int(y)] for (x, y) in pts]
        self.thread.padding = padding_from_border([[int(x), int(y)] for (x, y) in pts])
        self.thread.grid_lines = grid_lines
        print("Board position updated:")
        print(self.thread.border, self.thread.padding)
        # Back to Live page
        self.full_stack.setCurrentIndex(0)
        # close the full window entirely
        if self.full_win:
            self.full_win.close()   # closeEvent will null the refs

    def cancel_edit(self):
        if self.full_win:
            self.full_win.close()   # closeEvent will null the refs

    def trigger_action(self, ini_check = False):
        # Re-run detection on the latest ROI to capture raw image and dets
        if not hasattr(self.thread, '_last_full_raw'):
            QtWidgets.QMessageBox.warning(self, "Error", "No frame available for capture.")
            return
        full = self.thread._last_full_raw  # BGR image
        move_tit = "Detected Board"
        # Compute crop coords same as run()
        xs = [p[0] for p in self.thread.border]
        ys = [p[1] for p in self.thread.border]
        x0 = max(min(xs) - self.thread.padding[2], 0)
        x1 = min(max(xs) + self.thread.padding[3], full.shape[1])
        y0 = max(min(ys) - self.thread.padding[0], 0)
        y1 = min(max(ys) + self.thread.padding[1], full.shape[0])
        im0 = full[y0:y1, x0:x1].copy()
        H0, W0 = im0.shape[0], im0.shape[1]
        # Run inference to get dets array
        det = self.thread._detect(im0)
        if det is None or len(det)==0:
            print("===No pieces & No detections to generate position.===")
            return
        # Build FEN
        adj_pts = adjust_border_for_crop(self.thread.border, self.thread.padding)
        Hmat    = compute_homography(adj_pts)
        norm_dets = []
        for *xyxy, conf, cls in det:
            x1,y1,x2,y2 = xyxy
            xcn = ((x1+x2)/2)/W0; ycn = ((y1+y2)/2)/H0
            wn  = (x2-x1)/W0; hn  = (y2-y1)/H0
            xcn, ycn, wn, hn = map(to_float, (xcn, ycn, wn, hn))
            norm_dets.append((int(cls), xcn, ycn, wn, hn))
        _board = assign_piece_to_square(Hmat, norm_dets, W0, H0, cls2piece, cells)
        fen   = generate_fen(_board)
        move = None
        res = None
        id_state = 0
        start_flag = False
        # check if it is the inital position (means starting a game)
        if fen in ini_fens:
            if self.play_mode == "local":
                # prompt the user to start a new game
                dlg = QtWidgets.QDialog(self)
                dlg.setWindowTitle("Start New Game?")
                # Bigger font for all text/buttons
                font = dlg.font()
                font.setPointSize(14)
                dlg.setFont(font)
                if ini_check:
                    msg = QtWidgets.QLabel("Start a game vs Stockfish?", dlg)
                else:
                    msg = QtWidgets.QLabel("Initial position detected.\nStart a game vs Stockfish?", dlg)
                btn_start = QtWidgets.QPushButton("Start", dlg)
                btn_cancel = QtWidgets.QPushButton("Cancel", dlg)
                btn_layout = QtWidgets.QHBoxLayout()
                btn_layout.addWidget(btn_start)
                btn_layout.addWidget(btn_cancel)
                layout = QtWidgets.QVBoxLayout(dlg)
                layout.addWidget(msg)
                layout.addLayout(btn_layout)
                # shortcuts: Space = accept, Escape = cancel
                sc_space = QtWidgets.QShortcut(QtGui.QKeySequence("Space"), dlg)
                sc_space.activated.connect(dlg.accept)
                sc_x = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), dlg)
                sc_x.activated.connect(dlg.reject)
                btn_start.clicked.connect(dlg.accept)
                btn_cancel.clicked.connect(dlg.reject)
                if dlg.exec_() == QtWidgets.QDialog.Accepted:
                    start_flag = True
                else:
                    start_flag = False
                    if ini_check:
                        return
            if start_flag or ini_check:
                self.orientation, fen = detect_orient(norm_dets, Hmat, W0, H0, cls2piece, fen)
                if self.play_mode == "online":
                    if self._start_online_game_dialog():
                        self.engine_menu.setEnabled(False)
                        self._fen_onboard(self.board.fen().split()[0], msg="Set Board for LichessGame")
                else:
                    self._start_local_game()
                return
            else:
                self._reset_game_state()
                your_turn = None
            svg = chess.svg.board(board=chess.Board(fen), size=480, orientation=self.orientation)
        elif ini_check:
            self._stop_board_poll()
            self._reset_game_state()
            self.orientation, fen = detect_orient(norm_dets, Hmat, W0, H0, cls2piece, fen)
            fen_init = ini_fens[0] if self.orientation == chess.WHITE else ini_fens[1]
            if not self.status_panel:
                self.status_panel = StatusPanel(self)
                self.status_panel.newGameRequested.connect(self._on_new_game_button)
                self.status_panel.resignRequested.connect(self._on_resign_button)
            self.status_panel.reset_to_idle(hide=True)
            self.status_panel.reposition_next_to(self)
            _, src, dst = analyze_infer_failure(chess.Board(fen_init), fen, True)
            square_indices = src + dst
            svg = chess.svg.board(board=chess.Board(fen), squares=chess.SquareSet(square_indices), size=480, orientation=self.orientation)
            png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
            self.status_panel.show_game_over(png_bytes, title="Please set up the board first!", result_text="No initial position detected!")
            return
        else:
            if self.from_init:
                fen = fen[::-1] if self.orientation == chess.BLACK else fen
                move = infer_move_from_placement(self.board, fen)
                your_turn = (self.board.turn == self.orientation)
                if move and your_turn:
                    san_move = self.board.san(move)
                    self.node = self.node.add_variation(move)
                    self.board.push(move)
                    b_state, id_state = get_game_state(self.board)
                    move_tit = f"You moved: {san_move} ({b_state})" if id_state>0 else f"You moved: {san_move}"
                    print(move_tit)
                    svg = chess.svg.board(board=self.board, lastmove=move, size=480, orientation=self.orientation)
                    your_turn = (self.board.turn == self.orientation)
                    if self.play_mode == "online":
                        self.lichess_worker.send_move(move.uci())
                    else:
                        self.status_panel.set_turn(False)
                elif not your_turn:
                    opp_color = 'BLACK' if self.orientation == chess.WHITE else 'WHITE'
                    _, src, dst = analyze_infer_failure(self.board, fen, True)
                    square_indices = src + dst
                    svg = chess.svg.board(board=self.board, lastmove=move, squares=chess.SquareSet(square_indices), size=480, orientation=self.orientation)
                    png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
                    self.status_panel.show_game_over(png_bytes, title=f"Not {opp_color}'s turn yet!", result_text="Please wait for opponent's move!", 
                        online=True, stop_clock=False)
                    return
                else:
                    res, src, dst = analyze_infer_failure(self.board, fen)
                    move_tit = f"Invalid move: {res}"
                    square_indices = src + dst
                    if len(square_indices) > 0:
                        svg = chess.svg.board(board=chess.Board(fen), squares=chess.SquareSet(square_indices), size=480, orientation=self.orientation)
                    else:
                        svg = chess.svg.board(board=chess.Board(fen), size=480, orientation=self.orientation)
                    if not self._poll_flag:
                        self.save_capture_bundle(full, im0, norm_dets, self.thread.border, self.thread.padding, "error_")
            else:
                self.board = None
                self.current_game = None
                self.node = None
                your_turn = None
                self.orientation, fen = detect_orient(norm_dets, Hmat, W0, H0, cls2piece, fen)
                svg = chess.svg.board(board=chess.Board(fen), size=480, orientation=self.orientation)
        # Render FEN to QImage
        png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))

        if self.drill_id >= 0 and self.play_mode == "local":  #check if drills are being played
            if move and self.from_init:
                self.status_panel.bump_drill_moves()
            elif self.from_init and res:
                self.status_panel.show_drill_board_feedback(png_bytes, f"Invalid: {res}")
        elif move and self.from_init:
            # Just show the clocks page with the correct title and whose turn it is.
            if self.status_panel and your_turn:     # created at game start
                self.status_panel.show_clocks(
                    move_tit + "\nThis is a bug (NeverShown?)",
                    opp_str=None, you_str=None,         # no anchoring here
                    your_turn=your_turn,
                    online=(self.play_mode == "online")
                )
            elif self.play_mode == "online":
                w_snap, b_snap = self.status_panel.snapshot_online_strings()
                self.status_panel.update_online_times(w_snap, b_snap)
                w_ms, b_ms = parse_mmss_to_ms(w_snap), parse_mmss_to_ms(b_snap)
                # Add increment to the side that just moved (you), then anchor once
                if self.status_panel._my_is_white:
                    w_ms += getattr(self, "_inc_ms", 0)
                else:
                    b_ms += getattr(self, "_inc_ms", 0)
                self.status_panel.update_online_times(white_str=fmt_ms(w_ms), black_str=fmt_ms(b_ms))
                self.status_panel.show_clocks(
                    move_tit + "\nWaiting for opponent's move...",
                    opp_str=None, you_str=None,         # no anchoring here
                    your_turn=your_turn,
                    online=(self.play_mode == "online"))
        else:
            my_color = 'white' if self.orientation == chess.WHITE else 'black'
            if not self.status_panel:
                self.status_panel = StatusPanel(self)
                self.status_panel.newGameRequested.connect(self._on_new_game_button)
                self.status_panel.resignRequested.connect(self._on_resign_button)
                self.status_panel.reset_to_idle(hide=True)
                self.status_panel.hide_controls()
                self.status_panel.start_for_local_game(my_color)
                self.status_panel.page_clocks.reset_local()
                self.status_panel.reposition_next_to(self)
            self.status_panel.show_board(png_bytes, move_tit, show_mini=(self.play_mode == "online" and self.from_init))
            if not self.from_init:
                self.save_capture_bundle(full, im0, norm_dets, self.thread.border, self.thread.padding)
            return

        # main_geo = self.geometry()
        # x = main_geo.x() + main_geo.width() + 2
        # y = main_geo.y() - 35
        # dlg.move(x, y)
        if move and self.from_init:
            # Save raw capture and annotations
            self.save_capture_bundle(full, im0, norm_dets, self.thread.border, self.thread.padding)
            if id_state > 1:  # check if it is draw or checkmate
                print("Game Over")
                if self.drill_id >= 0 and self.play_mode == "local":  #check if drills are being played
                    self.end_the_game()
                    if id_state > 2:
                        self.status_panel.show_game_over(png_bytes, title="Drill ended in DRAW!", result_text="Stalemate by the User")
                    else:
                        if self.drill_id < len(drills) -1:
                            gameres = "Checkmate"
                        else:
                            gameres = "Checkmate\nAll drills finished!"
                        self.status_panel.show_game_over(png_bytes, title=f"Drill complete in {self.status_panel.drill_moves()} moves", result_text=gameres)
                else:  #normal game finished
                    self.drill_id = -1
                    self.result_user = True
                    if self.play_mode == "local":
                        if self.board.move_stack:
                            move = self.board.move_stack[-1]  # the most recent move
                            svg = chess.svg.board(board=self.board, lastmove=move, size=480, orientation=self.orientation)
                            png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
                        gameres = "Stalemate by the User" if id_state>2 else "Checkmate by the User" 
                        self.status_panel.show_game_over(png_bytes, title="Game Over", result_text=gameres)
                        print("Game finished and thats it")
                        self.end_the_game()
            elif self.play_mode == "local" and not your_turn:  
                print("Stockfish turn...")
                result = self.engine.play(self.board, limit=chess.engine.Limit(depth=self.eng_depth))
                sf_move = result.move
                uci_sf = sf_move.uci()
                san_sf = self.board.san(sf_move)
                self.node = self.node.add_variation(sf_move)
                self.board.push(sf_move)
                b_state, id_state = get_game_state(self.board)
                move_tit = f"Stockfish moved: {san_sf} ({b_state})" if id_state>0 else f"Stockfish moved: {san_sf}"
                print(move_tit)
                if id_state > 1:  # check if it is draw or checkmate
                    print("Game Over")
                    self.result_user = False
                    gameres = "Draw by Stockfish" if id_state>2 else "Checkmate by Stockfish" 
                    move = self.board.move_stack[-1]  # the most recent move
                    svg = chess.svg.board(board=self.board, lastmove=move, size=480, orientation=self.orientation)
                    png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
                    self.status_panel.show_game_over(png_bytes, title="Game Over", result_text=gameres)
                    self.end_the_game()
                else:
                    self._fen_onboard(self.board.fen(), msg=move_tit, sf_move=sf_move, san_move=san_sf)

    def _fen_onboard(self, fen, msg="", square_indices=[], san_move="", sf_move=None):
        # Build SVG
        board = chess.Board(fen)
        if square_indices:
            if sf_move is None:
                svg = chess.svg.board(board=board, size=480,
                                      squares=chess.SquareSet(square_indices),
                                      orientation=self.orientation)
            else:
                svg = chess.svg.board(board=board, lastmove=sf_move, size=480,
                                      squares=chess.SquareSet(square_indices),
                                      orientation=self.orientation)
        elif sf_move:
            svg = chess.svg.board(board=board, lastmove=sf_move, size=480,
                                  orientation=self.orientation)
        else:
            svg = chess.svg.board(board=board, size=480, orientation=self.orientation)
        png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
        # Decide which page to show on the StatusPanel
        is_make_your_move = msg.startswith("M")  # "Make your move:"
        if is_make_your_move and sf_move is None:
            # User’s turn → show clocks page (no board)
            your_turn = True
            title = "Make your move"
            self._stop_board_poll()
            if self.drill_id >= 0 and self.play_mode == "local":
                self.status_panel.show_drill(title="Your turn", hint="Try a forcing move.")
            else:
                self.status_panel.show_clocks(title, opp_str=None, you_str=None,
                                          your_turn=your_turn,
                                          online=(self.play_mode == "online"))
        else:
            # Waiting on opponent move to be placed OTB → show board page (pause clocks)
            title_bits = []
            title_bits.append(msg)
            if square_indices:
                title_bits.append("Try Again!")
            title = "\n".join(title_bits)
            if self.drill_id >= 0 and self.play_mode == "local":
                self.status_panel.show_drill_controls()
            else:
                self.status_panel.show_in_game_controls()
            if self.play_mode == "online":
                self.status_panel.set_turn(True)
            keep = (self.play_mode == "local")
            self.status_panel.show_board(png_bytes, title, keep_ticking=keep, show_mini=(self.play_mode == "online" and self.from_init))
            self._start_board_poll(lambda: self.check_fen_onboard(fen, msg, san_move, sf_move))

    def check_fen_onboard(self, fen, mtitle="", san_move="", sf_move=None):
        # Re-run detection on the latest ROI to capture raw image and detections from
        # init, to determine whether this is a drill or a regular move.
        if not hasattr(self.thread, '_last_full_raw'):
            QtWidgets.QMessageBox.warning(self, "Error", "No frame available for capture.")
            return
        full = self.thread._last_full_raw  # BGR image
        # Compute crop coords same as run()
        xs = [p[0] for p in self.thread.border]
        ys = [p[1] for p in self.thread.border]
        x0 = max(min(xs) - self.thread.padding[2], 0)
        x1 = min(max(xs) + self.thread.padding[3], full.shape[1])
        y0 = max(min(ys) - self.thread.padding[0], 0)
        y1 = min(max(ys) + self.thread.padding[1], full.shape[0])
        im0 = full[y0:y1, x0:x1].copy()
        H0, W0 = im0.shape[0], im0.shape[1]
        # Run inference to get dets array
        det = self.thread._detect(im0)
        if det is None or len(det)==0:
            print("===No pieces & No detections to generate position.===")
            return
        # Build FEN
        adj_pts = adjust_border_for_crop(self.thread.border, self.thread.padding)
        Hmat    = compute_homography(adj_pts)
        norm_dets = []
        for *xyxy, conf, cls in det:
            x1,y1,x2,y2 = xyxy
            xcn = ((x1+x2)/2)/W0; ycn = ((y1+y2)/2)/H0
            wn  = (x2-x1)/W0; hn  = (y2-y1)/H0
            xcn, ycn, wn, hn = map(to_float, (xcn, ycn, wn, hn))
            norm_dets.append((int(cls), xcn, ycn, wn, hn))
        _board = assign_piece_to_square(Hmat, norm_dets, W0, H0, cls2piece, cells)
        fen_onboard = generate_fen(_board)
        squares_ids = diff_squares(fen, fen_onboard)
        if self.from_init:
            if len(squares_ids)>0:
                if sf_move is None:
                    self._fen_onboard(fen, msg=mtitle, square_indices=squares_ids)
                else:
                    self._fen_onboard(fen, msg=mtitle, square_indices=squares_ids, san_move=san_move, sf_move=sf_move)
            else:
                self.save_capture_bundle(full, im0, norm_dets, self.thread.border, self.thread.padding)
                self._fen_onboard(fen, msg="Make your move:")
        elif self.play_mode == "local":
            if len(squares_ids)>0:
                self._fen_onboard(fen, msg="Set up the Drill", square_indices=squares_ids)
            else:
                self.from_init = True
                self.result_user = False
                timestamp = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
                self.outpath = f"liveDrill_{timestamp}"
                print(f"Started drill game: {self.outpath}")
                self.board = chess.Board(fen)
                self.current_game = chess.pgn.Game()
                self.current_game.headers["FEN"] = self.board.fen()
                self.current_game.headers["SetUp"] = "1"
                self.node = self.current_game
                self._fen_onboard(fen, msg="Make your move:")

    def finish_game(self, Mesg=""):
        # Called when Space then Escape is pressed in the position dialog.
        # Prompt user to confirm finishing the game
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Confirm Finish Game")
        # Bigger font for all text/buttons
        font = dlg.font()
        font.setPointSize(14)
        dlg.setFont(font)
        msg = QtWidgets.QLabel(
            f"{Mesg}Do you want to resign the current game?", dlg)
        btn_accept = QtWidgets.QPushButton("Accept", dlg)
        btn_cancel = QtWidgets.QPushButton("Cancel", dlg)
        # Layout buttons
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_accept)
        # Main layout
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(msg)
        layout.addLayout(btn_layout)
        # Shortcuts: Space = accept, Escape = cancel
        sc_space = QtWidgets.QShortcut(QtGui.QKeySequence("Space"), dlg)
        sc_space.activated.connect(dlg.accept)
        sc_esc = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), dlg)
        sc_esc.activated.connect(dlg.reject)
        btn_accept.clicked.connect(dlg.accept)
        btn_cancel.clicked.connect(dlg.reject)
        # Execute dialog and check result
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return False # User cancelled, do nothing
        self._stop_board_poll()
        self.result_user = True
        if self.play_mode == "online" and getattr(self, "lichess_worker", None):
            try:
                self.lichess_worker.resign() 
            except Exception as e:
                print(f"Resign error: {e}")
        else:
            svg = chess.svg.board(board=self.board, size=480, orientation=self.orientation)
            png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
            self.status_panel.show_game_over(png_bytes, title="Game Over", result_text="User Resigned")
            self.end_the_game()
        return True

    def end_the_game(self):
        if self.from_init:
            pgn_text = str(self.current_game)
            pgn_dir = os.path.join(live_PATH, self.outpath)
            print(f"Finished game: {self.outpath}")
            os.makedirs(pgn_dir, exist_ok=True)
            fname = f"game_in_pgn"
            with open(os.path.join(pgn_dir, f"{fname}.txt"), 'w',encoding="utf-8") as f:
                f.write(pgn_text)
            self.from_init = False
            self.current_game = None
            self.node = None
            self.outpath = name_capture
            self.orientation = chess.WHITE
            self.board = None

    def save_capture_bundle(self, full, im0, norm_dets, board_pts, padding, msg=""):
        # --- folders (same names as your snippet, plus crops/) ---
        base_dir = os.path.join(live_PATH, self.outpath)
        cap_dir  = os.path.join(base_dir, "captures")
        crop_dir = os.path.join(base_dir, "crops")
        ann_dir  = os.path.join(base_dir, "annots")
        os.makedirs(cap_dir, exist_ok=True)
        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(ann_dir,  exist_ok=True)
        # --- timestamp + filename stem (same format) ---
        timestamp = QtCore.QDateTime.currentDateTime().toString("yyMMdd_HHmmss")
        fname = f"{msg}{name_capture}_{timestamp}"
        # --- images ---
        # full frame → captures
        cv2.imwrite(os.path.join(cap_dir, f"{fname}.jpg"), full)
        # crop → crops
        cv2.imwrite(os.path.join(crop_dir, f"{fname}.jpg"), im0)
        # --- yolo annots (normalized) ---
        ann_path = os.path.join(ann_dir, f"{fname}.txt")
        with open(ann_path, "w") as f:
            for cls, xcn, ycn, wn, hn in norm_dets:
                f.write(f"{cls} {xcn:.6f} {ycn:.6f} {wn:.6f} {hn:.6f}\n")
        # --- board_info.json (one per session; overwrite) ---
        def _to_int_pair(pt):
            x, y = pt
            return [int(x), int(y)]
        top, bottom, left, right = map(int, padding)
        info = {
            "timestamp": timestamp,
            "frame_size_px": [int(full.shape[1]), int(full.shape[0])],  # [W, H]
            "crop_size_px":  [int(im0.shape[1]),  int(im0.shape[0])],   # [Wc, Hc]
            "board_px":      [_to_int_pair(p) for p in board_pts],      # 4 points, full-frame px
            "padding_px":    {"top": top, "right": right, "bottom": bottom, "left": left},
        }
        with open(os.path.join(base_dir, "board_info.json"), "w") as jf:
            json.dump(info, jf)

    def change_weights(self):
        # Let user pick a .pt file, starting the browser in weights/ instead of
        # wherever the dialog last was (or the working directory, on first use).
        weights_dir = str(Path(__file__).parent / "weights")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select Weights", weights_dir, "Model Weights (*.pt)")
        if not path:
            return
        # Reload the model in place on the already-running DetectionThread instead of
        # tearing it down and spinning up a new one: recreating the thread meant a new
        # CUDA context and a camera close+reopen happening right as the old thread was
        # being stopped, which could crash the whole process natively. Swapping the
        # model on the same thread/CUDA context/camera handle avoids that entirely —
        # the camera feed doesn't even pause.
        progress = QtWidgets.QProgressDialog("Loading weights...", None, 0, 0, self)
        progress.setWindowModality(QtCore.Qt.ApplicationModal)
        progress.show()

        def _on_model_ready():
            progress.close()
            try:
                self.thread.modelReady.disconnect(_on_model_ready)
            except (TypeError, RuntimeError):
                pass  # already disconnected, e.g. if the thread was replaced meanwhile

        self.thread.modelReady.connect(_on_model_ready)
        QtCore.QMetaObject.invokeMethod(self.thread, "set_model_path",
            QtCore.Qt.QueuedConnection, QtCore.Q_ARG(str, path))

    def change_engine_params(self):
        # Dialog to set depth and skill level
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Engine Parameters")
        font = dlg.font()
        font.setPointSize(14)
        dlg.setFont(font)
        layout = QtWidgets.QFormLayout(dlg)
        # Depth spin box
        sb_depth = QtWidgets.QSpinBox(dlg)
        sb_depth.setRange(1, 99)
        sb_depth.setValue(self.eng_depth)
        layout.addRow("Search Depth:", sb_depth)
        # Skill level spin box
        sb_level = QtWidgets.QSpinBox(dlg)
        sb_level.setRange(0, 20)
        sb_level.setValue(self.eng_level)
        layout.addRow("Skill Level:", sb_level)
        # OK / Cancel
        btn_ok = QtWidgets.QPushButton("OK", dlg)
        btn_cancel = QtWidgets.QPushButton("Cancel", dlg)
        btn_ok.clicked.connect(dlg.accept)
        btn_cancel.clicked.connect(dlg.reject)
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        layout.addRow(btn_layout)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            # Update parameters
            self.eng_depth = sb_depth.value()
            self.eng_level = sb_level.value()
            # Restart engine with new settings
            if self.engine:
                self.engine.quit()
            try:
                self._engine_setup()
            except FileNotFoundError as e:
                QtWidgets.QMessageBox.warning(self, "Stockfish not found", str(e))

    def set_camera(self):
        idx, ok = QtWidgets.QInputDialog.getInt(self, "Camera Index", "Index:",
                                                self.thread.camera_index, 0, 10, 1)
        if ok and idx != self.thread.camera_index:
            QtCore.QMetaObject.invokeMethod(self.thread, "set_camera_index",
                QtCore.Qt.QueuedConnection, QtCore.Q_ARG(int, idx))

    def set_frame_skip(self):
        val, ok = QtWidgets.QInputDialog.getInt(self, "Frame Skip", "Skip every N frames:",
                                                self.thread.frame_skip, 1, 30, 1)
        if ok:
            self.thread.frame_skip = val

    def set_exposure(self):
        val, ok = QtWidgets.QInputDialog.getInt(self, "Exposure",
            "Current Delta:", self.thread.expos,   # current default
            -80, 100, 5)
        if not ok:
            return
        # Just update the thread’s img_size on the fly
        self.thread.expos = val
        QtWidgets.QMessageBox.information(
            self, "Note",
            f"Image exposure delta set to {val}\n"
            "New value will apply on next detection batch.")

    def set_img_size(self):
        val, ok = QtWidgets.QInputDialog.getInt(self, "Image Size",
            "Network input size (px):", self.thread.img_size,   # current default
            32, 1024, 32)
        if not ok:
            return
        self.thread.img_size = val
        QtWidgets.QMessageBox.information(
            self, "Note",
            f"YOLO network input size set to {val}px\n"
            "New value will apply on next detection batch.")

    def about(self):
        QtWidgets.QMessageBox.about(self, "About Y-LIChess",
                                    "YOLO Live GUI\nVersion 1.0\n(c) 2025 Bega@TakahashiLab")

    def closeEvent(self, event):
        # signal thread to stop and wait for it to actually exit
        self._stop_detection_thread(self.thread)
        if self.engine:
            self.engine.quit()
        # close any extra window
        if self.full_win:
            self.full_win.close()
        event.accept()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    # dlg = CameraSelectDialog(indices=range(0,2))
    # if dlg.exec_() != QtWidgets.QDialog.Accepted:
    #     sys.exit(0)
    # cam_idx = dlg.selected_camera()
    # print(f"User chose camera index {cam_idx}")
    cam_idx = IDX_CAM
    win = MainWindow(camera_index=cam_idx)
    win.show()
    sys.exit(app.exec_())