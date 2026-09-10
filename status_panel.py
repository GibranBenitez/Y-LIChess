from PyQt5 import QtCore, QtGui, QtWidgets

# ------------------------------------------------------------
# StatusPanel
#   Small non-modal window that shows either
#   1) Clocks page (opponent + you) or
#   2) Board page (SVG/PNG snapshot prompting OTB replication)
#
# Public API:
#   start_for_local_game(my_color: str) -> None
#   start_for_online_game(my_color: str) -> None
#
#   show_clocks(title: str, opp_str: str, you_str: str, your_turn: bool, online: bool) -> None
#   show_board(svg_png_bytes: bytes, title: str) -> None
#
#   update_online_times(white_str: str, black_str: str) -> None
#   set_turn(is_your_turn: bool) -> None           # (local)
#   pause_both_local() -> None                      # (local)
#   resume_local_for(is_your_turn: bool) -> None    # (local)
#   reposition_next_to(main_window: QMainWindow) -> None
#   set_colors(my_color: str) -> None  # 'white' or 'black'
# ------------------------------------------------------------


# ---------- helpers ----------

def parse_mmss_to_ms(s: str) -> int:
    """Parse "MM:SS" (or "M:SS") into milliseconds. Returns 0 on failure."""
    try:
        parts = s.strip().split(":")
        if len(parts) != 2:
            return 0
        m = int(parts[0])
        sec = int(parts[1])
        return (m * 60 + sec) * 1000
    except Exception:
        return 0


def fmt_ms(ms: int) -> str:
    if ms < 0:
        ms = 0
    s, _ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    return f"{int(m):02d}:{int(s):02d}"


def contrasting_text_on(bg: QtGui.QColor) -> QtGui.QColor:
    """Pick black/white text depending on background luminance."""
    # Relative luminance simple approximation
    r, g, b = bg.redF(), bg.greenF(), bg.blueF()
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return QtGui.QColor(0, 0, 0) if lum > 0.5 else QtGui.QColor(255, 255, 255)


# ---------- pages ----------

class ClocksPage(QtWidgets.QWidget):
    timeTick = QtCore.pyqtSignal(str, str, bool, bool)  # (w_str, b_str, white_turn, online)
    """Two big clocks with a title. Opponent on top, You at bottom."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._online = False
        self._my_is_white = True
        self._your_turn = True

        # online timing anchors
        self._last_white_str = "00:00"
        self._last_black_str = "00:00"
        self._anchor_ms_epoch = 0  # when we received last server times

        # local accumulators (ms)
        self._you_elapsed = 0
        self._opp_elapsed = 0

        # timers
        self._tick = QtCore.QTimer(self)
        self._tick.setInterval(1000)  # 1 Hz
        self._tick.timeout.connect(self._on_tick)

        # UI
        self.title = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.title.setStyleSheet("font-weight: 600; font-size: 17pt;")

        self.opp_box = QtWidgets.QFrame()
        self.you_box = QtWidgets.QFrame()
        for box in (self.opp_box, self.you_box):
            box.setFrameShape(QtWidgets.QFrame.NoFrame)
            box.setStyleSheet("border-radius: 12px; padding: 12px;")

        self.opp_label = QtWidgets.QLabel("00:00", alignment=QtCore.Qt.AlignCenter)
        self.you_label = QtWidgets.QLabel("00:00", alignment=QtCore.Qt.AlignCenter)
        for lab in (self.opp_label, self.you_label):
            lab.setStyleSheet("font-weight: 700; font-size: 36pt;")

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.title)
        lay.addSpacing(6)
        lay.addWidget(self.opp_box)
        lay.addSpacing(6)
        lay.addWidget(self.you_box)

        inner_opp = QtWidgets.QVBoxLayout(self.opp_box)
        inner_opp.setContentsMargins(8, 8, 8, 8)
        inner_opp.addWidget(self.opp_label)

        inner_you = QtWidgets.QVBoxLayout(self.you_box)
        inner_you.setContentsMargins(8, 8, 8, 8)
        inner_you.addWidget(self.you_label)

        # default colors for black/white backgrounds
        self._white_bg = QtGui.QColor("white")
        self._black_bg = QtGui.QColor("black")
        self._red_fg = QtGui.QColor(220, 0, 0)

        self._apply_colors()

    def snapshot_strings(self):
        # make sure labels are up to date
        self._refresh_clocks()
        you = self.you_label.text()
        opp = self.opp_label.text()
        # return (white, black)
        if self._my_is_white:
            return you, opp
        else:
            return opp, you

    # --- configuration ---
    def set_online(self, is_online: bool):
        self._online = is_online

    def set_my_color(self, my_color: str):
        self._my_is_white = (str(my_color).lower().startswith("w"))
        self._apply_colors()

    def _apply_colors(self):
        # opponent color is opposite of mine
        opp_is_white = not self._my_is_white
        opp_bg = self._white_bg if opp_is_white else self._black_bg
        you_bg = self._white_bg if self._my_is_white else self._black_bg
        opp_fg = contrasting_text_on(opp_bg)
        you_fg = contrasting_text_on(you_bg)
        self.opp_box.setStyleSheet(
            f"background-color: {opp_bg.name()}; border-radius: 12px; padding: 12px;"
        )
        self.you_box.setStyleSheet(
            f"background-color: {you_bg.name()}; border-radius: 12px; padding: 12px;"
        )
        self.opp_label.setStyleSheet(
            f"font-weight: 700; font-size: 36pt; color: {opp_fg.name()};"
        )
        self.you_label.setStyleSheet(
            f"font-weight: 700; font-size: 36pt; color: {you_fg.name()};"
        )

    # --- online timing ---
    def update_online_times(self, white_str: str, black_str: str):
        """Store last server strings and reset anchor. We show them at next show_clocks()."""
        self._last_white_str = white_str
        self._last_black_str = black_str
        self._anchor_ms_epoch = int(QtCore.QDateTime.currentMSecsSinceEpoch())

    def _online_you_ms_now(self) -> int:
        # "your" side string to ms at anchor minus elapsed
        now = int(QtCore.QDateTime.currentMSecsSinceEpoch())
        elapsed = now - self._anchor_ms_epoch
        if self._my_is_white:
            base = parse_mmss_to_ms(self._last_white_str)
        else:
            base = parse_mmss_to_ms(self._last_black_str)
        return max(0, base - elapsed)

    def _online_opp_ms_now(self) -> int:
        now = int(QtCore.QDateTime.currentMSecsSinceEpoch())
        elapsed = now - self._anchor_ms_epoch
        if self._my_is_white:
            base = parse_mmss_to_ms(self._last_black_str)  # opponent is black
        else:
            base = parse_mmss_to_ms(self._last_white_str)  # opponent is white
        return max(0, base - elapsed)

    def _online_opp_str(self) -> str:
        # Opponent clock shown exactly as last server string (no local interpolation)
        return self._last_black_str if self._my_is_white else self._last_white_str

    # --- local timing ---
    def reset_local(self):
        # ensure we’re in local mode and fully zeroed
        self._online = False
        self._your_turn = True
        self._you_elapsed = 0
        self._opp_elapsed = 0
        self._last_white_str = "00:00"
        self._last_black_str = "00:00"
        self._anchor_ms_epoch = 0   # forget any prior anchors
        if self._tick.isActive():
            self._tick.stop()       # no ticking until we explicitly start the new turn
        self._refresh_clocks()      # redraw “00:00 / 00:00”

    def set_turn(self, your_turn: bool):
        self._your_turn = your_turn
        if self._online:
            # Online: keep ticking every second on both turns so we can interpolate either side
            if not self._tick.isActive():
                self._tick.start()
        else:
            # local: also tick continuously; _on_tick decides which side to advance
            if not self._tick.isActive():
                self._tick.start()
        self._refresh_clocks()


    def pause_both_local(self):
        if self._tick.isActive():
            self._tick.stop()

    def resume_local_for(self, your_turn: bool):
        self._your_turn = your_turn
        if not self._online and not self._tick.isActive():
            self._tick.start()
        self._refresh_clocks()

    # --- UI update ---
    def set_title(self, text: str):
        self.title.setText(text)

    def set_values(self, opp_str: str, you_str: str):
        self.opp_label.setText(opp_str)
        self.you_label.setText(you_str)
        self._apply_active_styles()

    def _apply_active_styles(self):
        # Bold the active side (and dim the other slightly)
        active_box = self.you_box if self._your_turn else self.opp_box
        inactive_box = self.opp_box if self._your_turn else self.you_box
        active_box.setGraphicsEffect(None)
        # Dim inactive with a slight opacity
        effect = QtWidgets.QGraphicsOpacityEffect()
        effect.setOpacity(0.72)
        inactive_box.setGraphicsEffect(effect)
        # Red digits warning (online only) when <= 20 s for the active side
        if self._online:
            if self._your_turn:
                ms = self._online_you_ms_now()
                warn = (ms <= 20000)
                if warn:
                    self.you_label.setStyleSheet(self.you_label.styleSheet() + "; color: #FF3B30;")
                else:
                    self._apply_colors()  # reset
            else:
                ms = self._online_opp_ms_now()
                warn = (ms <= 20000)
                if warn:
                    self.opp_label.setStyleSheet(self.opp_label.styleSheet() + "; color: #FF3B30;")
                else:
                    self._apply_colors()  # reset
                # # ensure styles reset when switching
                # self._apply_colors()

    def _on_tick(self):
        if self._online:
            if self._your_turn:
                # You to move → your clock runs, opponent frozen to last server string
                opp_str = self._online_opp_str()
                you_ms  = self._online_you_ms_now()
                you_str = fmt_ms(you_ms)
            else:
                # Opponent to move → opponent clock runs, your clock frozen
                opp_ms  = self._online_opp_ms_now()
                opp_str = fmt_ms(opp_ms)
                you_str = self._last_white_str if self._my_is_white else self._last_black_str
            self.set_values(opp_str, you_str)
            # Map to (white, black) for the mini-clocks
            if self._my_is_white:
                w_str, b_str = you_str, opp_str
                white_turn = self._your_turn  # if it's your turn and you're white → white clock active
            else:
                w_str, b_str = opp_str, you_str
                white_turn = (not self._your_turn)  # if it's your turn and you're black → black clock active
            # Notify the board page mini-clocks
            self.timeTick.emit(w_str, b_str, white_turn, self._online)
        else:
            # Local: count-up for active side
            if self._your_turn:
                self._you_elapsed += 1000
            else:
                self._opp_elapsed += 1000
            self.set_values(fmt_ms(self._opp_elapsed), fmt_ms(self._you_elapsed))

    # call after mode/turn/values change
    def _refresh_clocks(self):
        if self._online:
            if self._your_turn:
                opp_str = self._online_opp_str()
                you_ms  = self._online_you_ms_now()
                you_str = fmt_ms(you_ms)
            else:
                opp_ms  = self._online_opp_ms_now()
                opp_str = fmt_ms(opp_ms)
                you_str = self._last_white_str if self._my_is_white else self._last_black_str
            self.set_values(opp_str, you_str)
            # Map you/opp to white/black based on perspective
            if self._my_is_white:
                w_str, b_str = you_str, opp_str
                white_turn = self._your_turn  # if it's your turn and you're white → white clock active
            else:
                w_str, b_str = opp_str, you_str
                white_turn = (not self._your_turn)  # if it's your turn and you're black → black clock active
            self.timeTick.emit(w_str, b_str, white_turn, self._online)
        else:
            self.set_values(fmt_ms(self._opp_elapsed), fmt_ms(self._you_elapsed))


class BoardPage(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.title = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.title.setStyleSheet("font-weight: 600; font-size: 15pt;")
        self.image = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)

        # Mini clocks (always white left, black right)
        self.w_mini = QtWidgets.QLabel("--:--", alignment=QtCore.Qt.AlignCenter)
        self.b_mini = QtWidgets.QLabel("--:--", alignment=QtCore.Qt.AlignCenter)
        self.w_mini.setFixedHeight(38)
        self.b_mini.setFixedHeight(38)
        self._W_STYLE_BASE = "background:#FFFFFF; color:#000000; border-radius:6px; padding:2px 8px; font-size:14pt;"
        self._B_STYLE_BASE = "background:#000000; color:#FFFFFF; border-radius:6px; padding:2px 8px; font-size:14pt;"
        self.w_mini.setStyleSheet(self._W_STYLE_BASE + " font-weight:400;")
        self.b_mini.setStyleSheet(self._B_STYLE_BASE + " font-weight:400;")

        # Wrap the row in a QWidget so we can show/hide it
        self.mini_wrap = QtWidgets.QWidget(self)
        self.mini_row = QtWidgets.QHBoxLayout(self.mini_wrap)
        self.mini_row.setContentsMargins(0, 0, 0, 0)
        self.mini_row.addStretch(1)
        self.mini_row.addWidget(self.w_mini)
        self.mini_row.addSpacing(12)
        self.mini_row.addWidget(self.b_mini)
        self.mini_row.addStretch(1)
        self.mini_wrap.setVisible(False)  # hidden by default

        self.result = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.result.setStyleSheet("font-weight: 600; font-size: 17pt; color:#B00020;")  # red-ish
        self.result.hide()

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.title)
        lay.addWidget(self.result)      # add result label here
        lay.addWidget(self.image)
        lay.addWidget(self.mini_wrap)   # ← add the wrap widget, not the layout

    def set_result(self, text: str = ""):
        if text:
            self.result.setText(text)
            self.result.show()
        else:
            self.result.hide()

    def set_mini_clocks_visible(self, visible: bool):
        self.mini_wrap.setVisible(bool(visible))

    @QtCore.pyqtSlot(str, str, bool, bool)
    def update_mini_clocks(self, w_str: str, b_str: str, white_turn: bool, online: bool):
        # Set text
        self.w_mini.setText(w_str or "--:--")
        self.b_mini.setText(b_str or "--:--")
        # Emphasize the active side by bolding; reset the other
        w_weight = "700" if white_turn else "400"
        b_weight = "700" if not white_turn else "400"
        self.w_mini.setStyleSheet(f"{self._W_STYLE_BASE} font-weight:{w_weight};")
        self.b_mini.setStyleSheet(f"{self._B_STYLE_BASE} font-weight:{b_weight};")

    def show_board(self, png_bytes: bytes, title: str):
        self.title.setText(title or "")
        qimg = QtGui.QImage.fromData(png_bytes)
        pix = QtGui.QPixmap.fromImage(qimg)
        self.image.setScaledContents(False)
        self.image.setPixmap(pix)
        self.image.adjustSize()

# ---------- main panel ----------
class StatusPanel(QtWidgets.QDialog):
    newGameRequested = QtCore.pyqtSignal()
    resignRequested  = QtCore.pyqtSignal()
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Status")
        self.setModal(False)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        self.setMinimumWidth(320)
        self._my_is_white = True

        self.stack = QtWidgets.QStackedWidget()
        self.page_clocks = ClocksPage()
        self.page_board = BoardPage()
        self.page_drill  = DrillPage()          # ← NEW
        self.stack.addWidget(self.page_clocks)
        self.stack.addWidget(self.page_board)
        self.stack.addWidget(self.page_drill)   # ← NEW
        # NEW: forward every tick to the board for its mini clocks
        self.page_clocks.timeTick.connect(self.page_board.update_mini_clocks)
        self.footer = QtWidgets.QWidget(self)
        footer_lay = QtWidgets.QHBoxLayout(self.footer)
        footer_lay.setContentsMargins(8, 6, 8, 6)
        footer_lay.addStretch(1)
        self.btn_resign = QtWidgets.QPushButton("Resign")
        self.btn_new    = QtWidgets.QPushButton("New Game")
        for b in (self.btn_resign, self.btn_new):
            b.setMinimumWidth(145)
            b.setStyleSheet("font-size: 14pt;")     # bigger text (keep your palette)
        footer_lay.addWidget(self.btn_resign)
        footer_lay.addSpacing(8)
        footer_lay.addWidget(self.btn_new)
        footer_lay.addStretch(1)
        self.footer.hide()  # default hidden

        # wire signals
        self.btn_resign.clicked.connect(self.resignRequested)
        self.btn_new.clicked.connect(self.newGameRequested)

        # main layout
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.stack)
        lay.addWidget(self.footer)
        # ESC closes the panel (optional)
        self._esc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        self._esc.activated.connect(self.close)

    def snapshot_online_strings(self):
        return self.page_clocks.snapshot_strings()

    def show_in_game_controls(self):
        self.footer.show()
        self.btn_resign.setEnabled(True)
        self.btn_new.setEnabled(False)
        self.btn_resign.setText("Resign")
        self.btn_new.setText("New Game")

    def show_game_over_controls(self):
        self.footer.show()
        self.btn_resign.setEnabled(False)
        self.btn_new.setEnabled(True)
        self.btn_resign.setText("Resign")
        self.btn_new.setText("New Game")

    def show_drill_controls(self):
        self.footer.show()
        self.btn_resign.setEnabled(True)
        self.btn_new.setEnabled(True)
        self.btn_resign.setText("Stop Drill")
        self.btn_new.setText("Next Drill")

    def hide_controls(self):
        self.footer.hide()

    def show_game_over(self, png_bytes: bytes, title: str, result_text: str, online: bool = False, stop_clock: bool = True):
        # Stop clocks
        if self.page_clocks._tick.isActive() and stop_clock:
            self.page_clocks._tick.stop()
        # Show board with result
        self.page_board.show_board(png_bytes, title or "Game Over")
        self.page_board.set_result(result_text)
        self.page_board.set_mini_clocks_visible(online)
        self.stack.setCurrentWidget(self.page_board)
        # Expose actions so user can start another or resign (resign is harmless on finished game)
        if stop_clock:
            self.show_game_over_controls()
        if "Drill" in title:
            self.btn_resign.setText("Stop Drill")
            self.btn_new.setText("Next Drill")
        QtCore.QTimer.singleShot(0, self._fit_to_content)
        self.show()

    # ---- API ----
    def set_colors(self, my_color: str):
        self._my_is_white = (str(my_color).lower().startswith("w"))
        self.page_clocks.set_my_color(my_color)

    def start_for_local_game(self, my_color: str):
        self.set_colors(my_color)
        self.page_clocks.set_online(False)
        self.page_clocks.reset_local()
        self.stack.setCurrentWidget(self.page_clocks)
        self.show()

    def start_for_online_game(self, my_color: str):
        self.set_colors(my_color)
        self.page_clocks.set_online(True)
        self.stack.setCurrentWidget(self.page_clocks)
        self.show()

    def show_clocks(self, title: str, opp_str: str, you_str: str, your_turn: bool, online: bool):
        self.stack.setCurrentWidget(self.page_clocks)
        self.page_clocks.set_online(online)
        self.page_clocks.set_title(title)
        if online:
            # Only re-anchor if caller gave fresh server strings
            if (opp_str is not None) and (you_str is not None):
                if self._my_is_white:
                    self.page_clocks.update_online_times(white_str=you_str, black_str=opp_str)
                else:
                    self.page_clocks.update_online_times(white_str=opp_str, black_str=you_str)
        else:
            # Local: only reset baselines if caller provided them
            if you_str is not None:
                self.page_clocks._you_elapsed = parse_mmss_to_ms(you_str)
            if opp_str is not None:
                self.page_clocks._opp_elapsed = parse_mmss_to_ms(opp_str)
        self.page_clocks.set_turn(your_turn)
        self.page_clocks._refresh_clocks()
        self.show()

    def show_board(self, png_bytes: bytes, title: str, *, keep_ticking: bool = False, show_mini: bool = False):
        # draw the board image on the board page
        self.page_board.set_result()
        self.page_board.show_board(png_bytes, title)
        self.page_board.set_mini_clocks_visible(show_mini)
        # control ticking
        if not keep_ticking:
            # pause local timers while the board is up (BUT only if caller asked us to)
            if not self.page_clocks._online:
                self.page_clocks.pause_both_local()
        self.stack.setCurrentWidget(self.page_board)
        QtCore.QTimer.singleShot(0, self._fit_to_content)
        self.show()

    def _fit_to_content(self):
        # Ensure layouts are up-to-date
        if self.stack.currentWidget() and self.stack.currentWidget().layout():
            self.stack.currentWidget().layout().activate()
        if self.layout():
            self.layout().activate()
        # Use the dialog’s full layout hint (includes footer if visible)
        hint = self.layout().sizeHint() if self.layout() else self.sizeHint()
        self.setFixedSize(hint)

    def update_online_times(self, white_str: str, black_str: str):
        self.page_clocks.update_online_times(white_str, black_str)
        # do not force a page switch here; values will show at next refresh

    def set_turn(self, is_your_turn: bool):
        self.page_clocks.set_turn(is_your_turn)

    # utility
    def reposition_next_to(self, main_window: QtWidgets.QMainWindow, dx: int = 12, dy: int = 0):
        if not main_window:
            return
        g = main_window.geometry()
        x = g.x() + g.width() + dx
        y = g.y() + dy
        self.move(x, y)

    # ---- Drill API ----
    def start_for_local_drill(self, my_color: str):
        """Enter drill mode: no clocks, just a move counter."""
        self.set_colors(my_color)  # still track color for consistency
        # Make sure clocks are not running in the background
        if self.page_clocks._tick.isActive():
            self.page_clocks._tick.stop()
        self.page_drill.reset("Drill mode")
        self.stack.setCurrentWidget(self.page_drill)
        self.show()

    def drill_set_moves(self, n: int):
        self.page_drill.set_moves(n)

    def drill_inc(self, k: int = 1):
        self.page_drill.inc(k)

    def drill_set_hint(self, text: str):
        """Optional: show a small hint line (e.g., 'Mate in 2', 'Try to minimize moves', etc.)."""
        self.page_drill.set_hint(text)

    def show_drill_board_feedback(self, png_bytes: bytes, title: str):
        """
        When a move is invalid during a drill, reuse the Board page to show highlights,
        then return to the Drill page on the next action if desired.
        """
        # Show the board picture with mini clocks hidden
        self.show_board(png_bytes, title, keep_ticking=False, show_mini=False)

    def show_drill(self, title: str = None, moves: int = None, hint: str = None):
        """Equivalent to show_clocks() but for the Drill page."""
        self.stack.setCurrentWidget(self.page_drill)
        if title is not None:
            self.page_drill.set_title(title)
        if moves is not None:
            self.page_drill.set_moves(moves)
        if hint is not None:
            self.page_drill.set_hint(hint)
        self.show_drill_controls()
        self.show()

    def bump_drill_moves(self, k: int = 1, title: str = None):
        """Convenience: increment the counter and (optionally) refresh the title."""
        self.stack.setCurrentWidget(self.page_drill)
        self.page_drill.inc(k)
        if title is not None:
            self.page_drill.set_title(title)
        self.show_drill_controls()
        self.show()

    def reset_to_idle(self, *, hide: bool = True):
        try:
            self.page_clocks._tick.stop()
        except Exception:
            pass
        self.page_clocks.set_online(False)
        if hasattr(self.page_clocks, "reset_local"):
            self.page_clocks.reset_local()
        self.stack.setCurrentWidget(self.page_clocks)
        if hasattr(self.page_board, "set_mini_clocks_visible"):
            self.page_board.set_mini_clocks_visible(False)
        if hide:
            self.hide_controls()  # <— single place that hides the footer

    def drill_moves(self):
        return self.page_drill._moves

# ---------- drills (move counter) ----------
class DrillPage(QtWidgets.QWidget):
    """Compact page for drill mode: shows a title and the number of moves used."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._moves = 0

        self.title = QtWidgets.QLabel("Drill mode", alignment=QtCore.Qt.AlignCenter)
        self.title.setStyleSheet("font-weight: 600; font-size: 18pt;")

        self.moves_label = QtWidgets.QLabel("Moves: 0", alignment=QtCore.Qt.AlignCenter)
        self.moves_label.setStyleSheet("font-size: 24pt; padding: 8px;")

        self.hint = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.hint.setStyleSheet("color: #666; padding: 4px; font-size: 13pt;")
        self.hint.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.title)
        lay.addSpacing(6)
        lay.addWidget(self.moves_label)
        lay.addSpacing(6)
        lay.addWidget(self.hint)

    # --- simple API ---
    def reset(self, title: str = "Drill mode"):
        self._moves = 0
        self.set_title(title)
        self._render()

    def set_title(self, text: str):
        self.title.setText(text or "")

    def set_hint(self, text: str = ""):
        self.hint.setText(text or "")

    def set_moves(self, n: int):
        self._moves = max(0, int(n))
        self._render()

    def inc(self, k: int = 1):
        self._moves = max(0, self._moves + int(k))
        self._render()

    def _render(self):
        self.moves_label.setText(f"Moves: {self._moves}")


# ---------- local test ----------
if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    panel = StatusPanel()

    # Simulate LOCAL mode start as White
    panel.start_for_local_game("white")
    panel.set_colors("white")
    panel.reposition_next_to(panel)  # just place it somewhere
    panel.show_clocks("Your move", opp_str="00:00", you_str="00:00", your_turn=True, online=False)

    # After 3 seconds, switch to BOARD page with a dummy pixmap
    def to_board():
        img = QtGui.QImage(300, 300, QtGui.QImage.Format_RGB32)
        img.fill(QtGui.QColor("#dddddd"))
        p = QtGui.QPainter(img)
        p.setPen(QtGui.QPen(QtGui.QColor("#333"), 4))
        p.drawRect(10, 10, 280, 280)
        p.end()
        ba = QtCore.QByteArray()
        buf = QtCore.QBuffer(ba)
        buf.open(QtCore.QIODevice.WriteOnly)
        img.save(buf, b"PNG")
        panel.show_board(bytes(ba), "Replicate opponent’s move OTB")
    QtCore.QTimer.singleShot(3000, to_board)

    sys.exit(app.exec_())
