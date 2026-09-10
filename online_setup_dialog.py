from PyQt5 import QtCore, QtGui, QtWidgets
import berserk
from berserk.exceptions import ResponseError
import time

def progress_bar(title="Lichess — Connecting",
                              text="Searching for a match...", button_flag = True):
    prog = QtWidgets.QProgressDialog(None)
    # Bigger font for all text/buttons
    font = prog.font()
    font.setPointSize(14)
    prog.setFont(font)

    prog.setLabelText(text) 
    prog.setWindowTitle(title)                 # window title (not truncated)
    prog.setCancelButtonText("Cancel" if button_flag else None)
    prog.setRange(0, 0)                        # indeterminate/busy
    prog.setWindowModality(QtCore.Qt.ApplicationModal)
    prog.setMinimumDuration(0)                 # show immediately

    # Center the label text and hide bar text
    for lbl in prog.findChildren(QtWidgets.QLabel):
        lbl.setAlignment(QtCore.Qt.AlignCenter)
    bar = prog.findChild(QtWidgets.QProgressBar)
    if bar:
        bar.setTextVisible(False)
    prog.resize(400, 60)                      # make it wider/taller

    return prog

class MatchmakerWorker(QtCore.QObject):
    """
    Polling-based matchmaker:
      - mode='challenge'  -> create challenge to a user, poll challenge status + current games
      - mode='seek'  -> create a seek, then poll current games
    Emits:
      - finished(game_id: str)  -> non-empty id when a game starts; "" if cancelled/no game
      - error(msg: str)         -> fatal error (network, API)
    """
    finished = QtCore.pyqtSignal(str)
    error    = QtCore.pyqtSignal(str)

    def __init__(self, token: str, mode: str, minutes: int, increment: int,
                 rated: bool, username: str = "", parent=None):
        super().__init__(parent)
        self._token     = token
        self._mode      = mode            # 'seek' | 'challenge'
        self._minutes   = int(minutes)
        self._increment = int(increment)
        self._rated     = bool(rated)
        self._username  = username.strip()
        self._stop      = False
        self._client    = None
        self._challenge_id = None
        self._timer     = None
        self._deadline  = 0  # ms epoch when we give up (optional)
        self._stopped = False
        self._emitted = False

    def _emit_finished_once(self, gid: str):
        if self._emitted:
            return
        self._emitted = True
        self.finished.emit(gid)

    @QtCore.pyqtSlot()
    def start(self):
        try:
            session = berserk.TokenSession(self._token)
            # No streaming here; default client is fine
            self._client  = berserk.Client(session=session)
        except Exception as e:
            self.error.emit(f"Auth/session error: {e}")
            return

        try:
            if self._mode == "challenge":
                if not self._username:
                    self.error.emit("Please enter a username to challenge.")
                    return
                ch = self._client.challenges.create(
                    username=self._username,
                    rated=self._rated,
                    clock_limit=self._minutes * 60,
                    clock_increment=self._increment,
                    variant="standard",
                    color="white"
                )
                self._challenge_id = ch.get("id")
                if not self._challenge_id:
                    self.error.emit("Challenge did not return an id.")
                    return
            else:
                # Lobby seek (random opponent)
                self._client.board.seek(
                    time=self._minutes,
                    increment=self._increment,
                    rated=self._rated,
                    variant="standard",
                    color="white"
                )
        except Exception as e:
            self.error.emit(f"Failed to create seek/challenge: {e}")
            return
        # Optional timeout (e.g. 120s total)
        self._deadline = int(time.time() * 1000) + 120_000
        # Start a polling timer inside this worker's thread
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(750)  # 0.75s cadence
        self._timer.timeout.connect(self._poll_once)
        self._timer.start()
        self._stop = False

    @QtCore.pyqtSlot()
    def stop(self):
        self._stop = True
        # Try to cancel the seek/challenge to be nice (ignore failures)
        try:
            if self._mode == "challenge" and self._challenge_id:
                self._client.challenges.cancel(self._challenge_id)
            else:
                self._client.board.cancel_seek()
        except Exception:
            pass
        if self._timer and self._timer.isActive():
            self._timer.stop()
        self.finished.emit("")

    def _poll_once(self):
        if self._stop:
            self._timer.stop()
            return
        # give up after deadline
        if int(time.time() * 1000) > self._deadline:
            self._timer.stop()
            self.finished.emit("")
            return
        try:
            # (A) Challenge: check challenge status; if accepted, a game will show up in "current games"
            if self._mode == "challenge" and self._challenge_id:
                try:
                    status = self._client.challenges.get_status(self._challenge_id)
                    st = (status or {}).get("challenge", {}).get("status", "")
                    if st in ("declined", "canceled"):
                        self._timer.stop()
                        self.finished.emit("")
                        return
                    # if accepted/created, just proceed to check current games
                except Exception:
                    # transient errors are okay; still try to find current games
                    pass

            # (B) Poll current/ongoing games and pick the newest id
            game_id = self._pick_current_game_id()
            if game_id:
                self._timer.stop()
                self._emit_finished_once(game_id)
                return

        except Exception as e:
            self._timer.stop()
            self.error.emit(str(e))

    def _pick_current_game_id(self) -> str:
        """
        Poll an endpoint that lists current games.
        Berserk provides different helpers depending on version. We try a few.
        Return the most recent game id, or "" if none.
        """
        # Try common helpers first
        # 1) client.games.get_ongoing() (some versions expose this)
        if hasattr(self._client, "games") and hasattr(self._client.games, "get_ongoing"):
            games = self._client.games.get_ongoing() or []
            gid = self._extract_latest_game_id(games)
            if gid:
                return gid

        # 2) client.account.get_ongoing() (other versions)
        if hasattr(self._client, "account") and hasattr(self._client.account, "get_ongoing"):
            games = self._client.account.get_ongoing() or {}
            # often under games["nowPlaying"]
            now = games.get("nowPlaying") if isinstance(games, dict) else games
            gid = self._extract_latest_game_id(now or [])
            if gid:
                return gid

        # 3) fallback: client.games.get_current_games() (older helper name)
        if hasattr(self._client, "games") and hasattr(self._client.games, "get_current_games"):
            games = self._client.games.get_current_games() or []
            gid = self._extract_latest_game_id(games)
            if gid:
                return gid

        return ""

    @staticmethod
    def _extract_latest_game_id(items) -> str:
        """
        Given a list of game dicts (various shapes), pick an id.
        We simply return the first item that has an 'id' key.
        """
        try:
            for g in items:
                gid = g.get("gameId") or g.get("id")
                if gid:
                    return str(gid)
        except Exception:
            pass
        return ""

class OnlineGameDialog(QtWidgets.QDialog):
    """
    Dialog to collect Lichess credentials and match parameters:
      - Token
      - Rated vs Casual
      - Opponent: Random seek or Challenge user (with username)
      - Time control (minutes, increment)
    Returns via get_parameters(): (token, mode, minutes, increment, rated, username)
    """
    def __init__(self, parent=None, default_token=""):
        super().__init__(parent)
        font = self.font()
        font.setPointSize(14)
        self.setFont(font)
        self.setWindowTitle("Start Online Game")
        self.resize(650, 240)
        # --- Token ---
        lbl_token  = QtWidgets.QLabel("Lichess API Token:", self)
        self.le_token = QtWidgets.QLineEdit(self)
        self.le_token.setText(default_token)
        # --- Game type (Rated/Casual) ---
        self.rb_casual = QtWidgets.QRadioButton("Casual")
        self.rb_rated  = QtWidgets.QRadioButton("Rated")
        self.rb_casual.setChecked(True)  # default
        grp_mode = QtWidgets.QButtonGroup(self)
        grp_mode.addButton(self.rb_casual)
        grp_mode.addButton(self.rb_rated)
        game_type_lay = QtWidgets.QHBoxLayout()
        game_type_lay.addWidget(self.rb_casual)
        game_type_lay.addWidget(self.rb_rated)        
        game_type_lay.addStretch(1)
        # --- Opponent choice ---
        self.rb_random = QtWidgets.QRadioButton("Random opponent")
        self.rb_user   = QtWidgets.QRadioButton("Challenge user")
        self.rb_random.setChecked(True)
        self.le_username = QtWidgets.QLineEdit()
        self.le_username.setPlaceholderText("Lichess username to challenge")
        self.le_username.setEnabled(False)
        def _toggle_username():
            self.le_username.setEnabled(self.rb_user.isChecked())
        self.rb_random.toggled.connect(_toggle_username)
        self.rb_user.toggled.connect(_toggle_username)
        _toggle_username()  # apply initial state
        grp_opp  = QtWidgets.QButtonGroup(self)
        grp_opp.addButton(self.rb_random)
        grp_opp.addButton(self.rb_user)
        # Opponent chooser layout (goes as the 'Opponent' row)
        opp_lay = QtWidgets.QVBoxLayout()
        opp_lay.addWidget(self.rb_random)
        row_user = QtWidgets.QHBoxLayout()
        row_user.addWidget(self.rb_user)
        row_user.addWidget(self.le_username, 1)
        opp_lay.addLayout(row_user)
        # --- Time control ---
        lbl_tc = QtWidgets.QLabel("Time Control:", self)
        self.sb_minutes   = QtWidgets.QSpinBox(self); self.sb_minutes.setRange(1, 180); self.sb_minutes.setValue(5)
        self.sb_increment = QtWidgets.QSpinBox(self); self.sb_increment.setRange(0, 60); self.sb_increment.setValue(5)
        tc_layout = QtWidgets.QHBoxLayout()
        tc_layout.addWidget(QtWidgets.QLabel("Min:"))
        tc_layout.addWidget(self.sb_minutes)
        tc_layout.addSpacing(16)
        tc_layout.addWidget(QtWidgets.QLabel("Inc:"))
        tc_layout.addWidget(self.sb_increment)
        tc_layout.addStretch(1)
        # --- Buttons ---
        btn_ok     = QtWidgets.QPushButton("OK", self)
        btn_cancel = QtWidgets.QPushButton("Cancel", self)
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch(1)
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        # --- Form layout (final assembly) ---
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(16, 16, 16, 16)   # outer padding
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(18)               # space between every row
        form.addRow(lbl_token, self.le_token)
        form.addRow("Game Mode:", game_type_lay)
        form.addRow("Opponent:",  opp_lay)
        form.addRow(lbl_tc,       tc_layout)
        form.addRow(btn_layout)

    def _validate_token(self, token: str) -> bool:
        """Return True if token is a valid Lichess API token for this account."""
        try:
            session = berserk.TokenSession(token)
            client = berserk.Client(session=session)
            # A quick authenticated ping; raises if token is invalid/expired
            _ = client.account.get()
            return True
        except ResponseError:
            return False
        except Exception:
            # Network or unexpected error — treat as invalid for UX, user can retry
            return False

    def accept(self):
        """Validate token before accepting."""
        token = self.le_token.text().strip()
        if not token:
            QtWidgets.QMessageBox.warning(self, "Missing token",
                                          "Please paste your Lichess API token.")
            return
        # brief modal spinner so the UI doesn't look frozen
        prog = progress_bar(text="Validating token...", button_flag=False)
        prog.show()
        QtWidgets.QApplication.processEvents()
        ok = self._validate_token(token)
        prog.close()
        if not ok:
            QtWidgets.QMessageBox.critical(
                self, "Invalid token",
                "That token doesn’t seem to work.\n\n"
                "Please verify it is correct and has the required permissions.")
            return
        super().accept()

    def get_parameters(self):
        """
        Returns:
          token: str
          mode: 'seek' (random) or 'challenge'
          minutes: int
          increment: int
          rated: bool
          username: str ('' if mode == 'seek')
        """
        token = self.le_token.text().strip()
        mode  = 'challenge' if self.rb_user.isChecked() else 'seek'
        mins  = int(self.sb_minutes.value())
        inc   = int(self.sb_increment.value())
        # rated = bool(self.cb_rated.isChecked())
        rated = self.rb_rated.isChecked()
        user  = self.le_username.text().strip() if mode == 'challenge' else ""
        return token, mode, mins, inc, rated, user

if __name__ == "__main__":
    import sys
    from PyQt5 import QtCore, QtWidgets
    import chess
    from lichess_worker import LichessWorker

    black_start = True
    app = QtWidgets.QApplication(sys.argv)

    # 1) Ask for token/mode/time control
    dlg = OnlineGameDialog(default_token="")
    if dlg.exec_() != dlg.Accepted:
        print("Cancelled.")
        sys.exit(0)

    token, mode, mins, inc, rated, username = dlg.get_parameters()
    print(f"Token: {token}\nMode: {mode}\nTime: {mins}+{inc}")
    print(f"Rated: {rated}; vsUser: {username}")

    # 2) Non-blocking "waiting for opponent" using the polling MatchmakerWorker
    prog = progress_bar("Lichess — Matchmaking", "Searching for a match...")
    prog.setAutoClose(False)
    prog.setAutoReset(False)
    
    mm_worker = MatchmakerWorker(token, mode, mins, inc, rated, username)
    mm_thread = QtCore.QThread()
    mm_worker.moveToThread(mm_thread)

    loop = QtCore.QEventLoop()  # local event loop (exits on found/error/cancel)
    result = {"gid": ""}          # <-- define it here (same scope)
    done   = {"v": False}

    def _resolve(kind, gid=""):
        if done["v"]:
            return
        done["v"] = True
        print(kind)
        # stop listening to further Cancel presses
        try:
            prog.canceled.disconnect(_on_cancel)
        except Exception:
            pass
        result["gid"] = gid  # empty string means "no game"
        loop.quit()

    def _on_found(gid: str):
        print("FOUND:", gid)
        _resolve("found", gid or "")

    def _on_error(msg: str):
        print("ERROR:", msg)
        QtWidgets.QMessageBox.critical(None, "Lichess error", msg)
        _resolve("error", "")

    def _on_cancel():
        print("CANCEL")
        try:
            mm_worker.stop()   # tell worker to stop polling
            print("worker stopped")
        except Exception:
            pass
        _resolve("cancel", "")
        print("we send resolve")

    mm_worker.finished.connect(_on_found)
    mm_worker.error.connect(_on_error)
    mm_thread.started.connect(mm_worker.start)
    prog.canceled.connect(_on_cancel)

    mm_thread.start()
    prog.show()
    loop.exec_()          # returns when found/error/cancel
    prog.close()

    # Clean up the matchmaker thread without blocking the UI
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
    if not game_id:
        print("No game started.")
        sys.exit(0)

    print(f"\nStarting Lichess game ID: {game_id}")

    # 3) Spin up the in-game streaming worker (LichessWorker)
    game_worker = LichessWorker(token, game_id)
    game_thread = QtCore.QThread()
    game_worker.moveToThread(game_thread)
    game_thread.started.connect(game_worker.start)

    # Keep a chess.Board here to compute SAN from the full game history
    board = chess.Board()
    print("Until here all is OK")

    # Your LichessWorker may emit opponentMoved(uci) OR opponentMoved(uci, san).
    # Support both signatures gracefully:
    def on_opponent_move(*args):
        try:
            if len(args) == 2:
                uci, san = args
                print(f"Opponent moved: {san} ({uci})")
                # Keep local board in sync
                board.push(chess.Move.from_uci(uci))
            else:
                uci = args[0]
                move = chess.Move.from_uci(uci)
                san  = board.san(move)
                board.push(move)
                print(f"Opponent moved: {san} ({uci})")
        except Exception as e:
            print(f"Could not process opponent move: {args} -> {e}")

    game_worker.opponentMoved.connect(on_opponent_move)

    # If your LichessWorker exposes timeUpdated(w_str, b_str)
    try:
        game_worker.timeUpdated.connect(lambda w, b: print(f"Clocks → White: {w}   Black: {b}"))
    except Exception:
        pass

    game_worker.gameEnded.connect(lambda result: print(f"Game ended: {result}"))

    # Keep references alive
    _keepers = (mm_worker, game_worker, mm_thread, game_thread, prog)

    game_thread.start()
    print("Here is reached")

    # 4) Quick test: send a move after 5 seconds, then resign after 10 seconds
    def send_test_move(uci = "e2e4"):
        try:
            game_worker.send_move(uci)
            board.push(chess.Move.from_uci(uci))  # mirror locally for SAN continuity
            print(f"Sent move: {uci}")
        except Exception as e:
            print(f"Failed to send move: {e}")

    def send_resign():
        try:
            game_worker.resign()
            print("Sent resign.")
        except Exception as e:
            print(f"Failed to resign: {e}")

    if black_start:
        QtCore.QTimer.singleShot(15000, lambda: (send_test_move("e7e5")))
        QtCore.QTimer.singleShot(12000, lambda: (send_test_move("c7c6")))
        QtCore.QTimer.singleShot(15000, lambda: (send_test_move("g7g5")))
        # QtCore.QTimer.singleShot(10000, send_resign)
    else:
        QtCore.QTimer.singleShot(5000, lambda: (send_test_move("e2e4")))
        QtCore.QTimer.singleShot(10000, lambda: (send_test_move("g1f3")))
        QtCore.QTimer.singleShot(5000, lambda: (send_test_move("d2d4")))
        QtCore.QTimer.singleShot(10000, lambda: (send_test_move("c2c3")))
        QtCore.QTimer.singleShot(10000, send_resign)
    # IMPORTANT: run the Qt event loop so threads/signals work
    sys.exit(app.exec_())