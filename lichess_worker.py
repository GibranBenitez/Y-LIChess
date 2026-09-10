from PyQt5 import QtCore
import berserk
import chess
import datetime
from collections import deque
from berserk.exceptions import ResponseError

# Rook-leg → King-leg mapping for all castles
_CASTLE_R2K = {
    "e1h1": "e1g1",  # White O-O
    "e1a1": "e1c1",  # White O-O-O
    "e8h8": "e8g8",  # Black O-O
    "e8a8": "e8c8",  # Black O-O-O
    # (defensive extras; you likely won't see these but harmless to include)
    "h1e1": "e1g1", "a1e1": "e1c1", "h8e8": "e8g8", "a8e8": "e8c8",
}

def to_ms(val):
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, datetime.datetime):
        return int(val.timestamp() * 1000)
    return None

def fmt(ms):
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    return f"{int(m):02d}:{int(s):02d}"

def extract_clocks(raw):
    wt = raw.get("wtime")
    bt = raw.get("btime")
    return to_ms(wt), to_ms(bt)

class LichessWorker(QtCore.QObject):
    """
    Worker to interface with Lichess API.
    Emits signals on opponent moves, time updates, and game end.
    """
    opponentMoved = QtCore.pyqtSignal(str)        # uci
    timeUpdated  = QtCore.pyqtSignal(str, str)    # white clock "MM:SS", black clock "MM:SS"
    gameEnded    = QtCore.pyqtSignal(str)         # result string

    def __init__(self, token, game_id, parent=None):
        super().__init__(parent)
        self.token = token
        self.game_id = game_id
        session = berserk.TokenSession(token)
        self.client = berserk.Client(session=session)
        self._running = False
        self._last_move_count = 0
        self._sent_moves = deque()

    @QtCore.pyqtSlot()
    def start(self):
        """
        Begin streaming the game state, tracking clocks, moves, and end status.
        """
        # 1) Fetch initial state and check for non-started status
        state_stream = self.client.board.stream_game_state(self.game_id)
        initial = next(state_stream)
        status = initial.get('status', 'started')
        if status != 'started':
            self.gameEnded.emit(status)
            return
        # 2) Extract and emit initial clocks
        raw = initial.get('state', initial)
        w_ms, b_ms = extract_clocks(raw)
        self.timeUpdated.emit(fmt(w_ms), fmt(b_ms))
        # 3) Record any existing moves
        moves = raw.get('moves', '').split()
        self._last_move_count = len(moves)

        # 4) Stream updates
        self._running = True
        for event in self.client.board.stream_game_state(self.game_id):
            if not self._running:
                break
            # a) Always check status first
            status = event.get('status', 'started')
            if status != 'started':
                raw = event.get('state', event)   #check this is just for having the last move before the checkmate
                w_ms, b_ms = extract_clocks(raw)
                self.timeUpdated.emit(fmt(w_ms), fmt(b_ms))
                moves = raw.get('moves', '').split()
                if len(moves) > self._last_move_count:
                    uci = moves[-1]
                    # Normalize only for castling, keeping your outbox-first pattern
                    if uci in _CASTLE_R2K:
                        if self._sent_moves and self._sent_moves[0] == _CASTLE_R2K[uci]:
                            uci = self._sent_moves[0]
                    # if it’s one we ourselves sent, skip it
                    if self._sent_moves and uci == self._sent_moves[0]:
                        self._sent_moves.popleft()
                    else:
                        # true opponent move!
                        self.opponentMoved.emit(uci)
                    self._last_move_count = len(moves)
                self.gameEnded.emit(status)
                break
            # b) Extract and emit clocks
            raw = event.get('state', event)
            w_ms, b_ms = extract_clocks(raw)
            if w_ms is not None and b_ms is not None:
                self.timeUpdated.emit(fmt(w_ms), fmt(b_ms))
            # c) Detect new opponent move
            moves = raw.get('moves', '').split()
            if len(moves) > self._last_move_count:
                uci = moves[-1]
                # Normalize only for castling, keeping your outbox-first pattern
                if uci in _CASTLE_R2K:
                    if self._sent_moves and self._sent_moves[0] == _CASTLE_R2K[uci]:
                        uci = self._sent_moves[0]
                # if it’s one we ourselves sent, skip it
                if self._sent_moves and uci == self._sent_moves[0]:
                    self._sent_moves.popleft()
                else:
                    # true opponent move!
                    self.opponentMoved.emit(uci)
                self._last_move_count = len(moves)

    @QtCore.pyqtSlot(str)
    def send_move(self, uci):
        """
        Send a UCI move to the Lichess game via the API.
        """
        self._sent_moves.append(uci)
        try:
            self.client.board.make_move(self.game_id, move=uci)
        except ResponseError as e:
            print(f"Move rejected by Lichess: {e}")
        except Exception as e:
            print(f"Failed to send move: {e}")

    @QtCore.pyqtSlot()
    def stop(self):
        """
        Stop the streaming loop.
        """
        self._running = False

    @QtCore.pyqtSlot()
    def resign(self):
        """
        Resign the current Lichess game.
        We *don't* stop the stream here; the server will close the game and
        our streaming loop will emit `gameEnded` when it sees the final status.
        """
        try:
            self.client.board.resign_game(self.game_id)
        except ResponseError as e:
            print(f"Resign rejected by Lichess: {e}")
        except Exception as e:
            print(f"Failed to resign: {e}")

if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    from online_setup_dialog import OnlineGameDialog
    import signal

    # 1) Prompt user for token, opponent type, and time control
    app = QApplication(sys.argv)
    setup = OnlineGameDialog(default_token="")
    if setup.exec_() != setup.Accepted:
        sys.exit(0)
    token, mode, minutes, increment = setup.get_parameters()

    # 2) Create or seek the game and retrieve game_id
    session = berserk.TokenSession(token)
    client  = berserk.Client(session=session)
    if mode == 'maia':
        challenge = client.challenges.create(
            username="maia1",
            rated=False,
            clock_limit=minutes * 60,
            clock_increment=increment,
            variant="standard",
            color="white"
        )
    else:
        client.board.seek(
            time=minutes,
            increment=increment,
            rated=True,
            variant="standard",
            color="white"
        )
    game_id = None
    for event in client.board.stream_incoming_events():
        if event.get('type') == 'gameStart':
            game_id = event['game']['id']
            break
    if not game_id:
        print("Failed to start online game.")
        sys.exit(1)

    print(f"Starting Lichess game ID: {game_id}")

    # Prepare a persistent board for SAN conversion
    board = chess.Board()

    # 3) Spin up worker thread
    worker = LichessWorker(token, game_id)
    thread = QtCore.QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.start)

    # Replace the old print—now compute SAN from our board
    def on_opponent_move(uci):
        move = chess.Move.from_uci(uci)
        san  = board.san(move)   # uses full move history
        board.push(move)
        print(f"Opponent moved: {san} ({uci})")

    worker.opponentMoved.connect(on_opponent_move)
    worker.timeUpdated.connect(lambda w, b: print(f"Clocks → White: {w}   Black: {b}"))
    worker.gameEnded.connect(lambda result: print(f"Game ended: {result}"))
    thread.start()

    # 4) For quick test, send dummy move after 7 seconds
    uuci_s = 'e2e4'
    QtCore.QTimer.singleShot(7000, lambda: worker.send_move(uuci_s))
    board.push(chess.Move.from_uci(uuci_s))

    _interrupts = 0
    def handle_sigint(signum, frame):
        global _interrupts
        _interrupts += 1
        if _interrupts >= 2:
            # gracefully stop Qt
            QtCore.QCoreApplication.quit()
        else:
            print("Press Ctrl+C again to exit")

    # register it
    signal.signal(signal.SIGINT, handle_sigint)

    # … then below …
    sys.exit(app.exec_())


