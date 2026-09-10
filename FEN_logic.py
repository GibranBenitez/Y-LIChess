import chess.pgn
import chess
from typing import Optional, List, Tuple

TYPE_NAME = {
    chess.PAWN:   "PAWN",
    chess.KNIGHT: "KNIGHT",
    chess.BISHOP: "BISHOP",
    chess.ROOK:   "ROOK",
    chess.QUEEN:  "QUEEN",
    chess.KING:   "KING",
}

def diff_squares(fen1: str, fen2: str) -> List[int]:
    """
    Compare two FEN strings and return a list of square indices (0–63)
    where the piece on fen1 differs from the piece on fen2.

    Both fen1 and fen2 must be full six‑field FENs.
    """
    board1 = chess.Board(fen1)
    board2 = chess.Board(fen2)
    diffs: List[int] = [
        sq for sq in chess.SQUARES
        if board1.piece_at(sq) != board2.piece_at(sq)
    ]
    return diffs

def square_deltas(src: int, dst: int) -> Tuple[int, int]:
    """Return (file_delta, rank_delta) between two squares."""
    sf, sr = chess.square_file(src), chess.square_rank(src)
    df, dr = chess.square_file(dst), chess.square_rank(dst)
    return df - sf, dr - sr

def get_game_state(board: chess.Board):
    state_ = ""
    id_ = 0
    if board.is_checkmate():
        state_ = "Checkmate!"
        id_ = 2
    elif board.is_stalemate():
        state_ = "Draw due to stalemate"
        id_ = 3
    elif board.is_insufficient_material():
        state_ = "Draw due to insufficient material"
        id_ = 4
    elif board.can_claim_threefold_repetition():
        state_ = "Draw by threefold repetition"
        id_ = 5
    elif board.can_claim_fifty_moves():
        state_ = "Draw by the fifty-move rule"
        id_ = 5
    elif board.is_check():
        state_ = "Check"
        id_ = 1

    return state_, id_

def movement_pattern_ok(piece: chess.Piece, src: int, dst: int) -> bool:
    """
    Quick check if a piece of this type *could* move from src to dst in an empty board,
    ignoring blocks or checks.
    """
    df, dr = square_deltas(src, dst)
    adf, adr = abs(df), abs(dr)
    t = piece.piece_type

    if t == chess.KING:
        return max(adf, adr) == 1
    if t == chess.QUEEN:
        return (adf == adr) or (df == 0) or (dr == 0)
    if t == chess.ROOK:
        return (df == 0) or (dr == 0)
    if t == chess.BISHOP:
        return adf == adr
    if t == chess.KNIGHT:
        return (adf, adr) in [(1, 2), (2, 1)]
    if t == chess.PAWN:
        # only basic single‐step logic, no double‐push, en-passant or promotion here
        direction = 1 if piece.color == chess.WHITE else -1
        return df == 0 and dr == direction
    return False

def analyze_infer_failure(board: chess.Board, target_placement: str, squares_only: bool = False) -> List[str]:
    """
    Why didn’t any legal move produce target_placement?
    Returns a list of diagnostic messages in English.
    """
    reasons: List[str] = []

    # Build a temporary board for the target placement
    tmp = chess.Board()
    tmp.clear_board()
    tmp.set_board_fen(target_placement)

    src_map = board.piece_map()
    dst_map = tmp.piece_map()

    # 1) find which squares changed
    changed_src = [sq for sq in src_map if dst_map.get(sq) != src_map[sq]]
    changed_dst = [sq for sq in dst_map if src_map.get(sq) != dst_map[sq]]

    if squares_only:
        return "", changed_src, changed_dst

    reasons.append(
        f"Changed source squares ({len(changed_src)}): "
        + ", ".join(chess.square_name(sq) for sq in changed_src)
    )
    src_sqs = ", ".join(chess.square_name(sq) for sq in changed_src)
    reasons.append(
        f"Changed target squares ({len(changed_dst)}): "
        + ", ".join(chess.square_name(sq) for sq in changed_dst)
    )
    dst_sqs = ", ".join(chess.square_name(sq) for sq in changed_dst)
    mover = "White" if board.turn else "Black"

    # 2) total squares changed must be 2, 3 or 4
    total_changed = len(changed_src) + len(changed_dst)
    if total_changed > 4:
        reasons.append(
            f"Unexpected total of changed squares: {total_changed} "
            "(expected 2 for normal/capture, 3 for en-passant, 4 for castling)."
        )
        reason = f"Many pieces moved {len(changed_src)}\n{mover} to move"
        return reason, changed_src, changed_dst
    elif total_changed == 1:
        changed_ = changed_src if len(changed_src)>0 else changed_dst
        reason = f"A piece disapeared on {chess.square_name(changed_[0])}\n{mover} to move"
        return reason, changed_src, changed_dst
    elif total_changed == 0:
        return f"NO move done\n{mover} to move", [], []

    # 3) for each src square, check piece existence and color
    for sq in changed_src:
        piece = src_map.get(sq)
        if piece is None:
            reasons.append(f"No piece on source square {chess.square_name(sq)}.")
            reason = f"BUG: False start on {chess.square_name(sq)}."
            return reason, changed_src, changed_dst
        else:
            if piece.color != board.turn and sq != changed_dst[0]:
                _color = "WHITE" if piece.color == chess.WHITE else "BLACK"
                reasons.append(
                    f"{mover} to move, but piece on {chess.square_name(sq)} is {_color}."
                )
                reason = f"Not the turn of {_color}.\n{mover} to move"
                return reason, changed_src, changed_dst

            # if exactly one src→one dst, check movement pattern
            if len(changed_dst) == 1 and sq != changed_dst[0]:
                dst = changed_dst[0]
                if not movement_pattern_ok(piece, sq, dst):
                    df, dr = square_deltas(sq, dst)
                    reasons.append(
                        f"{piece.symbol().upper()} on {chess.square_name(sq)} "
                        f"cannot move to {chess.square_name(dst)} "
                        f"(delta file={df}, rank={dr}).")
                    piece_name = TYPE_NAME.get(piece.piece_type, "Unknown")
                    reason = f"Ilegal move from {piece_name}\n{mover} to move"
                    return reason, changed_src, changed_dst

    # 4) collect pseudo-legal candidates that match those squares
    candidates = [
        mv for mv in board.pseudo_legal_moves
        if mv.from_square in changed_src and mv.to_square in changed_dst
    ]

    # 5) test each candidate for full legality
    for mv in candidates:
        board.push(mv)
        if not board.is_legal(mv):
            reasons.append(f"Candidate {mv.uci()} would leave or pass through check.")
            board.pop()
            reason = f"Ilegal, {mover} is on Check."
            return reason, changed_src, changed_dst
        board.pop()
    # return reasons
    return f"Some reason\n{mover} to move", changed_src, changed_dst

def infer_move_from_placement(board: chess.Board, target_placement: str) -> Optional[chess.Move]:
    """
    Try all legal moves to reach target_placement. If none match,
    print detailed diagnostics and return None.
    """
    for move in board.legal_moves:
        board.push(move)
        if board.board_fen() == target_placement:
            board.pop()
            return move
        board.pop()
    return None

def main():
    board = chess.Board()  # starts from standard initial position
    game = chess.pgn.Game()
    node = game
    print("Starting position:", board.board_fen())

    while True:
        fen = input("Next FEN (empty to quit): ").strip()
        if not fen:
            break

        # attempt inference, allow retries on failure
        while True:
            move = infer_move_from_placement(board, fen)
            if move:
                node = node.add_variation(move)
                print("Inferred move:", move.uci(), board.san(move))
                board.push(move)
                break  # success, go back to asking for next FEN
            else:
                # no match → diagnostics
                print("Failed to infer a legal move. Detailed diagnostics:")
                # for line in analyze_infer_failure(board, fen):
                #     print(" -", line)
                res, src, dst = analyze_infer_failure(board, fen)
                print(res, src, dst)

            # inference failed: ask user if they want to retry or skip
            retry = input(
                "Move inference failed. Enter a new FEN to retry, "
                "or press ENTER to skip this FEN and continue: "
            ).strip()
            if not retry:
                print("Skipping this FEN.")
                break  # skip and go back to asking for next FEN
            fen = retry  # retry with new FEN

    pgn_text = str(game)
    print("\n=== PGN of the game ===")
    print(pgn_text)

if __name__ == "__main__":
    main()