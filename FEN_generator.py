#!/usr/bin/env python3
import os, cv2
import json
import numpy as np
import argparse
import chess
import chess.svg
import cairosvg

ini_fens = ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR', 
                'RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr')  # white_side_init, black_side_init

def save_fen_as_png(fen, out_path="position_temp.png", size=512, orient=chess.WHITE):
    """
    Render the given FEN to an SVG via python-chess, then convert and save as PNG.
    
    • fen:      the FEN string (only the piece‑placement field is used)
    • out_path: filename for the output PNG
    • size:     board image size in pixels (both width and height)
    """
    board = chess.Board(fen)
    # produce an SVG of the board
    svg_data = chess.svg.board(board=board, size=size, orientation=orient)
    # convert SVG → PNG
    cairosvg.svg2png(bytestring=svg_data.encode("utf-8"), write_to=out_path)
    print(f"Saved PNG of position to {out_path}")

def detect_orient(dets, H, W, H_img, cls2piece, fen):
    """
    Look for kings in the two rows closest to the camera (ranks 0 and 1),
    then pick the king with the larger v as the opponent and return the
    opposite color as the user’s side.  If neither king is found in those
    two rows, fall back to scanning all kings.
    """
    v_wk, v_bk = None, None
    # First pass: only kings in the bottom two ranks
    for cls, x, y, w, h in dets:
        piece = cls2piece[cls]
        if piece not in ('K', 'k'):
            continue
        # bottom‑center pixel
        px = x * W
        py = (y + h/2) * H_img
        # warp into unit coords
        uv = cv2.perspectiveTransform(np.array([[[px, py]]], np.float32), H)[0,0]
        v = float(uv[1])
        # estimate rank: 0 = bottom rank, 7 = top rank
        r_est = 7 - int(np.clip(v * 8, 0, 7))
        if r_est in (0, 1, 2):
            if piece == 'K':
                v_wk = v
            else:
                v_bk = v
    # If we found at least one king in ranks 0 or 1, use just those
    if v_wk is not None or v_bk is not None:
        # only one king found → that king is the opponent
        if v_wk is None:
            # print("   only black king near camera")
            return chess.WHITE, fen   # black king nearest → user is white
        if v_bk is None:
            # print("   only white king near camera")
            return chess.BLACK, fen[::-1]  # white king nearest → user is black
        # both found → whichever has larger v is nearer the camera
        if (v_wk > v_bk):
            # print("   white king nearer the camera")
            return chess.BLACK, fen[::-1]
        else:
            # print("   black king nearer the camera")
            return chess.WHITE, fen
    # fallback: default to WHITE
    print("   kings not detected")
    return chess.WHITE, fen

def flip_fen(fen: str):
    """
    Reverse the ranks in a FEN piece-placement string.
    e.g. 'rnbqkb1r/.../R1BQKBNR' → 'R1BQKBNR/.../rnbqkb1r'
    """
    ranks = fen.split('/')
    return '/'.join(ranks[::-1])

def save_board_overlay(img, border, out_path="board_overlay.png"):
    """
    Draw the 4‑point border + 8×8 grid (from homography) on a copy of img
    and write it to out_path.
    """
    overlay = img.copy()
    # draw border
    pts = border.reshape((-1,1,2)).astype(int)
    cv2.polylines(overlay, [pts], isClosed=True, color=(0,255,0), thickness=2)

    # compute inverse homography: unit→pixel
    unit = np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
    H_inv = cv2.getPerspectiveTransform(unit, border)

    # draw the 9 vertical & 9 horizontal lines in pixel space
    for i in range(1,8):
        # vertical in unit: (u=i/8, v=0→1)
        vline = np.array([[[i/8,0]], [[i/8,1]]], np.float32)
        pts = cv2.perspectiveTransform(vline, H_inv).reshape(2,2).astype(int)
        cv2.line(overlay, tuple(pts[0]), tuple(pts[1]), (0,255,0),1)

        # horizontal in unit: (u=0→1, v=i/8)
        hline = np.array([[[0,i/8]], [[1,i/8]]], np.float32)
        pts = cv2.perspectiveTransform(hline, H_inv).reshape(2,2).astype(int)
        cv2.line(overlay, tuple(pts[0]), tuple(pts[1]), (0,255,0),1)

    cv2.imwrite(out_path, overlay)
    print(f"Saved board overlay to {out_path}")


def save_raw_detections_overlay(img, dets, out_path="raw_dets.png"):
    """
    Draw each detection’s center (or bbox) on img and write it out.
    dets: list of (cls,x_norm,y_norm,w_norm,h_norm)
    """
    vis = img.copy()
    H_img, W_img = img.shape[:2]
    for cls, x,y,w,h in dets:
        px = int(x * W_img)
        py = int(y * H_img)
        cv2.circle(vis, (px,py), 6, (0,0,255), -1)
        # optional: draw bbox
        # x0, y0 = int((x-w/2)*W_img), int((y-h/2)*H_img)
        # x1, y1 = int((x+w/2)*W_img), int((y+h/2)*H_img)
        # cv2.rectangle(vis, (x0,y0),(x1,y1),(255,0,0),1)
    cv2.imwrite(out_path, vis)
    print(f"Saved raw detections overlay to {out_path}")


def save_warped_detections(H, dets, out_path="warped_dets.png", canvas_size=512):
    """
    Warp each detection center into unit‑square coords, then plot
    them on a blank canvas of size canvas_size×canvas_size.
    """
    canvas = np.zeros((canvas_size,canvas_size,3), np.uint8)
    for cls, x,y,w,h in dets:
        # use center of box
        # (you could also use bottom‐center or strip centroid)
        px = x * canvas_size  # we'll warp from unit→unit, so scale doesn't matter
        py = y * canvas_size
        uv = cv2.perspectiveTransform(
            np.array([[[px,py]]],np.float32), H
        )[0,0]
        u,v = uv
        # map u,v∈[0,1] to pixel coords on canvas
        cx = int(np.clip(u * canvas_size,  0, canvas_size-1))
        cy = int(np.clip(v * canvas_size,  0, canvas_size-1))
        cv2.circle(canvas, (cx,cy), 5, (0,255,255), -1)
    cv2.imwrite(out_path, canvas)
    print(f"Saved warped detections to {out_path}")

def load_image(path):
    """Load image and return (img, width, height)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    h, w = img.shape[:2]
    return img, w, h

def load_board_json(path):
    """
    Load chessboard JSON and return the 4‐corner border as a (4,2) float32 array.
    Expects keys "border" (list of 4 [x,y] corners in TL,TR,BR,BL order).
    """
    with open(path) as f:
        data = json.load(f)
    border = np.array(data['border'], dtype=np.float32)
    return border

def padding_from_border(border_full_px, scale=1.0, min_pad_px=0,
                         fracs=(0.182965, 0.126183, 0.050517, 0.051665)):
    """
    Compute automatic padding (top, bottom, left, right) from board corners.
    Args:
        border_full_px: (4,2) array-like of TL,TR,BR,BL corners in FULL image px.
        scale:          Global multiplier if you want all pads slightly larger/smaller.
        min_pad_px:     Lower bound (per side) in pixels after scaling.
        fracs:          (top_fr, bottom_fr, left_fr, right_fr) as fractions of (Hb,Hb,Wb,Wb).
               Given a board bbox 871x634 → padding top=116, bottom=80, left=44, right=45 then:
                               T_FR, B_FR, L_FR, R_FR = 0.182965, 0.126183, 0.050517, 0.051665
    Returns:
        (top, bottom, left, right) as integers.
    """
    border = np.asarray(border_full_px, dtype=float)
    xs, ys = border[:, 0], border[:, 1]
    Wb = float(xs.max() - xs.min())
    Hb = float(ys.max() - ys.min())
    t_fr, b_fr, l_fr, r_fr = fracs
    T = int(round(max(min_pad_px, scale * t_fr * Hb)))
    B = int(round(max(min_pad_px, scale * b_fr * Hb)))
    L = int(round(max(min_pad_px, scale * l_fr * Wb)))
    R = int(round(max(min_pad_px, scale * r_fr * Wb)))
    return T, B, L, R

def adjust_border_for_crop(border_pts, padding = [116, 80, 44, 45]):
    """
    border_pts : iterable of (x,y) in original-image coords
    padding    : [up, down, left, right] as used to obtain the cropped image
    returns: np.float32 array of shape (4,2) with coords in the cropped image
    """
    up, down, left, right = padding
    xs = [p[0] for p in border_pts]
    ys = [p[1] for p in border_pts]
    # exactly the same crop origin:
    x0 = max(min(xs) - left,   0)
    y0 = max(min(ys) - up,     0)
    # shift everything so (x0,y0) becomes (0,0)
    adjusted = [(x - x0, y - y0) for x,y in border_pts]
    return np.array(adjusted, dtype=np.float32)

def load_detections(path):
    """
    Load YOLO‐style detections from a .txt:
    each line: <cls> <x_center_norm> <y_center_norm> <w_norm> <h_norm>
    Returns list of (int(cls), float(x),float(y),float(w),float(h)).
    """
    dets = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = parts
            dets.append((int(cls), float(x), float(y), float(w), float(h)))
    return dets

def compute_homography(border):
    """
    Compute the transform that maps pixel coords → unit‐square coords.
    border: np.array of shape (4,2), order must match [[0,0],[1,0],[1,1],[0,1]].
    """
    unit = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float32)
    # H maps border (pixel) → unit (board)  
    H = cv2.getPerspectiveTransform(border, unit)
    return H

def build_cells():
    """
    Build a dict mapping (rank,file) → ((u0,v0),(u1,v1)) in unit‐square coords.
    board[0] is the bottom rank, board[7] is the top.
    """
    cells = {}
    for r in range(8):
        for f in range(8):
            u0 = f / 8.0
            u1 = (f+1) / 8.0
            # v=0 at top, v=1 at bottom in our unit frame
            v1 = 1 - (r / 8.0)
            v0 = 1 - ((r+1) / 8.0)
            cells[(r, f)] = ((u0, v0), (u1, v1))
    return cells

def assign_piece_to_square(H, dets, W, H_img, cls2piece, cells, strip_px=10):
    """
    For each detection, take the bottom‐strip of height strip_px,
    warp it into the unit frame, then pick among the 9 nearest cells
    the one with max overlap.
    Returns an 8×8 board array (None or FEN‐letter).
    """
    board = [[None]*8 for _ in range(8)]

    for cls, x, y, w, h in dets:
        # pixel coords of bottom‐center strip
        px_c   = x * W
        py_bot = (y + h/2) * H_img
        half_w = (w * W) / 2
        strip_h = strip_px

        # the 4 corners of that strip in image space
        strip_pts = np.array([[
            [px_c - half_w, py_bot - strip_h],
            [px_c + half_w, py_bot - strip_h],
            [px_c + half_w, py_bot       ],
            [px_c - half_w, py_bot       ],
        ]], dtype=np.float32)  # shape (1,4,2)

        # warp into unit coords
        uv = cv2.perspectiveTransform(strip_pts, H)[0]  # (4,2)
        u_min, v_min = uv[:,0].min(), uv[:,1].min()
        u_max, v_max = uv[:,0].max(), uv[:,1].max()
        u_ctr = float((u_min + u_max)/2)
        v_ctr = float((v_min + v_max)/2)

        # rough file/rank estimate
        f_est = int(np.clip(u_ctr * 8, 0, 7))
        r_est = 7 - int(np.clip(v_ctr * 8, 0, 7))

        # only check the 3×3 neighborhood around (r_est,f_est)
        candidates = [
            (r_est+dr, f_est+df)
            for dr in (-1,0,1) for df in (-1,0,1)
            if 0 <= r_est+dr < 8 and 0 <= f_est+df < 8
        ]

        best, bestA = None, 0.0
        for (r,f) in candidates:
            (u0,v0),(u1,v1) = cells[(r,f)]
            dx = max(0, min(u_max,u1) - max(u_min,u0))
            dy = max(0, min(v_max,v1) - max(v_min,v0))
            A  = dx * dy
            if A > bestA:
                bestA, best = A, (r,f)

        if best and bestA > 0:
            board[best[0]][best[1]] = cls2piece[cls]

    return board

def generate_fen(board):
    """
    Given an 8×8 array where each entry is None or a single-char piece,
    return the first FEN field as a string.
    """
    rows = []
    for row in board[::]:  # top rank first
        empty = 0
        fen_row = ''
        for cell in row:
            if cell is None:
                empty += 1
            else:
                if empty:
                    fen_row += str(empty)
                    empty = 0
                fen_row += cell
        if empty:
            fen_row += str(empty)
        rows.append(fen_row[::-1])
        # rows.append(fen_row)
    return '/'.join(rows)

def load_corners_and_padding(info_json_path):
    """
    Read 'board_info.json' saved by save_capture_bundle() and return the 4 board corners
    adjusted to the CROPPED image coordinates.

    JSON example (from your save_capture_bundle):
    {
      "timestamp": "251003_164118",
      "frame_size_px": [1920, 1080],
      "crop_size_px":  [988, 870],
      "board_px":      [[638,193],[1333,194],[1430,860],[531,867]],  # TL,TR,BR,BL in FULL frame
      "padding_px":    {"top":116,"right":45,"bottom":80,"left":44}
    }

    Returns:
        border_crop : np.ndarray, shape (4,2), float32, TL,TR,BR,BL **in crop coords**
    """
    with open(info_json_path, "r") as f:
        info = json.load(f)

    # Full-frame board corners (TL,TR,BR,BL) in pixels
    border_full = np.array(info["board_px"], dtype=np.float32)

    # Reuse existing adjust_border_for_crop(), which expects [up, down, left, right]
    pad = info.get("padding_px", {})
    top    = int(pad.get("top", 0))
    right  = int(pad.get("right", 0))
    bottom = int(pad.get("bottom", 0))
    left   = int(pad.get("left", 0))
    padding_ordered = [top, bottom, left, right]

    border_crop = adjust_border_for_crop(border_full, padding=padding_ordered)
    return border_crop

def main():
    p = argparse.ArgumentParser(description="Generate FEN PNG from a Y-LICHESS capture bundle.")
    p.add_argument("--base_dir", required=True,
                   help="Bundle directory containing crops/, annots/, board_info.json "
                        "(e.g. a folder produced by demo_YLiChess.py's save_capture_bundle(), "
                        "or one of the dataset's <board>_valid/<board>_train folders).")
    p.add_argument("--name", default="ALL",
                   help="Filename stem (e.g., 'livechess_YYMMDD_HHMMSS'). "
                        "Use 'ALL' to process every image under base_dir/crops.")
    p.add_argument("--size", type=int, default=512, help="Output PNG size (pixels)")
    p.add_argument("--save_debug", action="store_true", help="Also save debug overlays")
    p.add_argument("--version", choices=["new", "old"], default="new",
                   help="Choose corners reader: 'new' = load_corners_and_padding(board_info.json), "
                        "'old' = load_board_json(board_info.json)")
    args = p.parse_args()

    # Common paths
    if args.version == "new":
        crops_dir = os.path.join(args.base_dir, "crops")
        ann_dir   = os.path.join(args.base_dir, "annots")
    else:
        crops_dir = os.path.join(args.base_dir, "images")
        ann_dir   = os.path.join(args.base_dir, "labels")
    info_path = os.path.join(args.base_dir, "board_info.json")
    res_dir   = os.path.join(args.base_dir, "FENs")
    os.makedirs(res_dir, exist_ok=True)

    if not os.path.isdir(crops_dir):
        raise FileNotFoundError(f"Folder not found: {crops_dir}")
    if not os.path.isdir(ann_dir):
        raise FileNotFoundError(f"Folder not found: {ann_dir}")
    if not os.path.isfile(info_path):
        raise FileNotFoundError(f"board_info.json not found: {info_path}")

    # Select border loader
    def _load_border():
        if args.version == "new":
            return load_corners_and_padding(info_path)   # TL,TR,BR,BL in CROP coords
        else:
            return adjust_border_for_crop(load_board_json(info_path))  # legacy behavior

    # Determine which names to process
    if args.name.upper() == "ALL":
        # Process all images in crops/
        stems = []
        for fn in os.listdir(crops_dir):
            low = fn.lower()
            if low.endswith(".jpg") or low.endswith(".png"):
                stems.append(os.path.splitext(fn)[0])
        stems.sort()
        if not stems:
            raise FileNotFoundError(f"No images found under {crops_dir}")
    else:
        stems = [args.name]

    # Fixed class mapping (1..12)
    cls2piece = {
        1:'b', 2:'k', 3:'n', 4:'p', 5:'q', 6:'r',
        7:'B', 8:'K', 9:'N',10:'P',11:'Q',12:'R'
    }

    # Preload border once (same session JSON)
    border = _load_border()

    # Process each stem
    for stem in stems:
        crop_path = os.path.join(crops_dir, f"{stem}.jpg")
        if not os.path.isfile(crop_path):
            # try .png
            crop_path = os.path.join(crops_dir, f"{stem}.png")
            if not os.path.isfile(crop_path):
                print(f"[skip] crop not found for '{stem}'")
                continue

        dets_path = os.path.join(ann_dir, f"{stem}.txt")
        if not os.path.isfile(dets_path):
            print(f"[skip] dets not found for '{stem}': {dets_path}")
            continue

        out_png = os.path.join(res_dir, f"{stem}.png")

        # Load data
        img, W, H_img = load_image(crop_path)
        dets = load_detections(dets_path)  # (cls, x_n, y_n, w_n, h_n) normalized wrt crop

        # Build homography & grid
        H_unit = compute_homography(border)
        cells  = build_cells()

        # Optional debug renders
        if args.save_debug:
            dbg_dir = os.path.join(args.base_dir, "debug")
            os.makedirs(dbg_dir, exist_ok=True)
            save_board_overlay(img, border,        out_path=os.path.join(dbg_dir, f"{stem}_board.png"))
            save_raw_detections_overlay(img, dets, out_path=os.path.join(dbg_dir, f"{stem}_raw_dets.png"))
            save_warped_detections(H_unit, dets,   out_path=os.path.join(dbg_dir, f"{stem}_warped.png"))

        # Assign detections → squares → FEN
        board = assign_piece_to_square(H_unit, dets, W, H_img, cls2piece, cells)
        fen   = generate_fen(board)
        print(f"[{stem}] FEN (pre-orient): {fen}")

        # Decide orientation automatically (falls back to WHITE if unsure)
        orientation, fen_oriented = detect_orient(dets, H_unit, W, H_img, cls2piece, fen)
        print(f"[{stem}] Orientation: {'BLACK' if orientation == chess.BLACK else 'WHITE'}")
        print(f"[{stem}] FEN (final):  {fen_oriented}")

        # Render PNG
        save_fen_as_png(fen_oriented, orient=orientation, out_path=out_png, size=args.size)
        print(f"[{stem}] Saved PNG -> {out_png}")

if __name__ == "__main__":
    main()
