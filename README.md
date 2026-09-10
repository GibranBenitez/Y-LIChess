# Y-LIChess — YOLO-based Live & Interactive OTB Chess Recognition

This repository provides the official implementation of **[Live and Interactive Over-the-Board Chess Recognition with Multi-Board Evaluation and Few-Shot Adaptation](#bibtex)**.
This journal work substantially extends our IVCNZ 2025 paper, **[Y-LIChess: Live and Interactive Over-The-Board Chess Recognition and Play with YOLO](https://doi.org/10.1109/IVCNZ67716.2025.11281842)**, by introducing a controlled multi-board dataset and systematically evaluating cross-board transfer, leave-one-board-out (LOBO) generalization, union-board training, and few-shot adaptation.

This repository provides:
- **[Multi-Board Chess Dataset](#dataset)** — the four physical board domains used in the journal study.
- **[Interactive Y-LIChess Demo](#quick-start)** — the complete live OTB chess application for webcam-based OTB recognition and interactive play.
- **[Pretrained Models](#pretrained-models)** — four board-specific in-domain models and the union-board model.
- **[Demo Video](#demo-video)** — a short walkthrough of the interactive modes supported by Y-LIChess.

The demo detects chess pieces from a webcam feed, maps them to the calibrated board through homography, reconstructs FEN positions, validates legal moves, and supports local play against Stockfish, online play through Lichess, and checkmate drills.

> **Platform note:** The demo has been tested primarily on Windows. Webcam capture and Stockfish lookup are OS-aware and also support Linux/macOS, although the PyQt5 interface has not been extensively tested on those platforms.


## Demo Video

The following video provides an overview of the demo.

[![Watch the Y-LIChess demo](assets/ylichess_thumbnail.jpg)](https://youtu.be/4fjPpRQtYPg)

**[Watch the demo on YouTube](https://youtu.be/4fjPpRQtYPg)**

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/GibranBenitez/Y-LIChess.git
cd Y-LIChess
```

### 2. Create a Conda environment

The following example creates an environment using Python 3.9. We recommend using **conda-forge** so that Python and the native Cairo dependencies come from the same channel.

```bash
conda create --name chess_env -c conda-forge --override-channels python=3.9
conda activate chess_env
```

### 3. Install the native Cairo dependencies

CairoSVG requires native Cairo libraries that are not installed automatically by `pip`.

**Windows with Conda**

```bash
conda install -c conda-forge cairo fontconfig libiconv
```

**Linux (Debian/Ubuntu)**

```bash
sudo apt-get install libcairo2 libcairo2-dev
```

**macOS (Homebrew)**

```bash
brew install cairo pango
```

This step installs only the native Cairo libraries. The `cairosvg` Python package is installed from `requirements.txt` later.

### 4. Install PyTorch separately

This project requires **PyTorch 1.12 or newer** together with a compatible version of **torchvision**.

Install the appropriate CPU or CUDA build for your system from the official PyTorch installation page:

https://pytorch.org/get-started/locally/

Example for PyTorch 2.6 with CUDA 12.6:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
```

Other [PyTorch/CUDA combinations are available here](https://pytorch.org/get-started/previous-versions/)

Verify the installation:

```bash
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### 5. Install the remaining dependencies

All remaining Python dependencies are listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

Verify that CairoSVG can find the native libraries:

```bash
python -c "import cairosvg; print('CairoSVG is working')"
```

### 6. Run the application

```bash
python demo_YLiChess.py
```

The demo uses the **union-board model** by default. See [Pretrained Models](#pretrained-models) to switch between the available checkpoints.

---

## Board Calibration

Before starting a game, verify that the application correctly detects the physical chessboard. The board and camera are assumed to remain fixed during a session.

To edit the board area:

1. Open **Settings → Edit Board Area**, or press `Ctrl + B`.
2. Drag the red control points to the four corners of the physical chessboard.
3. Use the mouse scroll wheel if needed to zoom during calibration.
4. Check that the generated grid aligns with the board.
5. Click **Apply** to save the changes.

Repeat this process whenever the board or camera position changes.

---

## Playing Checkmate Drills

To start a checkmate drill:

1. Open **Actions → Play Checkmate Drills**, or press `Ctrl + D`.
2. Select an `Easy`, `Medium`, or `Hard` drill.
3. Arrange the physical pieces according to the position displayed by the application.
4. Wait for the application to recognize the position.
5. Make a legal move on the physical board.
6. Press the space bar to submit the detected board state.

After your move is registered, Stockfish calculates its response. The opponent's move is displayed in the application and must be reproduced manually on the physical board.

Continue playing and submitting moves until the position ends in checkmate or stalemate.

---

## Playing Locally Against Stockfish

If this is the first game of the session, or if the board or camera has moved, calibrate the board before starting.

The current version supports playing as **White** in Local mode.

To start a local game:

1. Arrange all pieces in the standard initial position.
2. Open **Actions → Play Local Game**, or press `Ctrl + P`.
3. Make your first move on the physical board.
4. Press the space bar to submit the detected position.
5. Wait for Stockfish to calculate its response.
6. Reproduce Stockfish's displayed move on the physical board.
7. Continue alternating moves until the game ends.

---

## Playing Online Through Lichess

Online play through Lichess includes matchmaking, live clocks, and synchronization of the opponent's moves.

The current version supports playing as **White** only and requires a free Lichess account.

### 1. Get a Lichess API token

1. Log in to [lichess.org](https://lichess.org).
2. Open [Personal API access tokens](https://lichess.org/account/oauth/token).
3. Click **New personal token**.
4. Give the token a description and grant at least the **Play games with the board API** (`board:play`, under `EXTERNAL PLAY`) scope.
5. Click **Create** and copy the generated token.

Lichess displays the token only once. Keep it private and never commit it to the repository.

### 2. Start an online game

If this is the first game of the session, or if the board or camera has moved, calibrate the board before starting.

1. Arrange all pieces in the standard initial position.
2. Open **Actions → Play Online Game**, or press `Ctrl + O`.
3. In the setup dialog:
   - Paste your token into **Lichess API Token**.
   - Choose **Casual** or **Rated** under **Game Mode**.
   - Under **Opponent**, select **Random opponent** for matchmaking or **Challenge user** and enter an exact Lichess username.
   - Set the time control (**Min** / **Inc**).
   - Click **OK**.
4. A **Searching for a match...** dialog appears while Y-LIChess waits for an opponent or for a direct challenge to be accepted. Click **Cancel** to abort.
5. Once matched, play proceeds similarly to a local game: reproduce the opponent's displayed move on the physical board, then make your response and press the space bar to submit it.
6. Continue until the game ends. The result is reported by Lichess.

---

## Pretrained Models

The repository includes five YOLOv5 checkpoints: four board-specific in-domain models and one union-board model trained jointly on all four physical board domains.

| Model | Training domain | Checkpoint | Purpose |
| --- | --- | --- | --- |
| LW | Light Wood | `weights/chess_mtap_wood180/best.pt` | In-domain model |
| BWP | Black-and-White Plastic | `weights/chess_mtap_plastic/best.pt` | In-domain model |
| DW | Dark Wood | `weights/chess_mtap_woodark/best.pt` | In-domain model |
| GM | Green Mat | `weights/chess_mtap_matgreen/best.pt` | In-domain model |
| **Union-board** | **LW + BWP + DW + GM** | `weights/chess_mtap_union/best.pt` | **Default general-purpose model** |

The **union-board model** is loaded by default in `demo_YLiChess.py`.
Use **Settings → YOLO Weights** in the application to switch between checkpoints at runtime.

---

## Required Assets

The following assets are required for the corresponding demo functionality:

- `chessboard.json`  
    - Stores board calibration information, including corner points and grid lines.
- `weights/chess_mtap_union/best.pt`  
    - Default YOLO checkpoint used by the demo. The other available checkpoints are listed [above](#pretrained-models).
- **Stockfish**  
    - Required for local games and checkmate drills.

### Stockfish setup

On **Windows**, the included `stockfish_20011801_x64.exe` is detected automatically.

On **Linux/macOS**, place a `stockfish` binary next to `demo_YLiChess.py`.
The application searches for a compatible Stockfish binary automatically through `find_stockfish()`. If none is found, it displays a warning instead of crashing. Local play and checkmate drills remain disabled until Stockfish is available, while online play through Lichess can still be used without a local engine.

---

## Dataset

The **Y-LIChess Multi-Board Chess Dataset** is the controlled dataset introduced in the journal study. It contains the same **205 reference chess positions** physically reproduced across four visually distinct chessboard domains:

| Domain | Description | Internal dataset name |
| --- | --- | --- |
| LW | Light Wood | `wood180` |
| BWP | Black-and-White Plastic | `plastic_bw` |
| DW | Dark Wood | `wood_dark` |
| GM | Green Mat | `mat_green` |

Each domain contains **180 training positions and 25 test positions**, producing **820 original images** across the four boards. 
The full dataset is hosted separately on Google Drive: **[Download the Multi-Board Chess Dataset](https://drive.google.com/drive/folders/1jR6Qt1lnrClc_Zx-mcWnwhB04eKggP7s)**

The Google Drive folder contains one `train`/`valid` zip pair per physical board domain:

```text
wood180_train.zip     / wood180_valid.zip      # Light Wood (LW)
plastic_bw_train.zip  / plastic_bw_valid.zip   # Black-and-White Plastic (BWP)
wood_dark_train.zip   / wood_dark_valid.zip    # Dark Wood (DW)
mat_green_train.zip   / mat_green_valid.zip    # Green Mat (GM)
```

Unzip each archive into its corresponding `<board>_train/` or `<board>_valid/` directory. Each extracted directory follows the same structure:

```text
<board>_<split>/
├── board_info.json   # Board calibration / capture-session metadata
├── captures/         # Full camera frames: id001_<board>.jpg, id002_<board>.jpg, ...
├── crops/            # ROI-cropped images used for training/evaluation
└── annots/           # YOLO-format bounding-box labels
```

The dataset is **not required to run the demo**. The pretrained models are already included under `weights/`. Download the dataset if you want to inspect the captured data, retrain models, or reproduce the experiments described in the paper.

The dataset and trained model weights are released under **CC BY 4.0**. See [`LICENSE-DATA`](LICENSE-DATA).

---

## Project Structure

The main Y-LIChess modules are organized as follows:

```text
demo_YLiChess.py           # Main application and entry point
FEN_logic.py               # Move inference and game-state comparison
FEN_generator.py           # Homography, square mapping, and FEN generation
board_edit_ui.py           # Manual chessboard-calibration interface
online_setup_dialog.py     # Lichess matchmaking and setup dialog
lichess_worker.py          # Lichess API worker thread using Berserk
status_panel.py            # Game clocks and status-panel widget
chessboard_area.py         # Chessboard grid and board-area utilities
drills_windows.py          # Camera selection and checkmate-drill interface
chessboard.json            # Stored board calibration
requirements.txt           # Python dependencies
weights/                   # Released trained checkpoints
```

The repository also includes the [YOLOv5 modules](https://github.com/ultralytics/yolov5) used by the application:

```text
models/
utils/
```

---

## Configuration

### Camera Index

The default camera index is defined by the `IDX_CAM` constant near the beginning of `demo_YLiChess.py`:

```python
IDX_CAM = 0
```

A different camera can also be selected at runtime from the application's camera menu without restarting the detection thread.

### YOLO Weights

The union-board model is the default recognition model. To switch to one of the board-specific checkpoints during runtime, use:

**Settings → YOLO Weights**

See [Pretrained Models](#pretrained-models) for the available checkpoints.

---

## Controls

| Shortcut | Action |
| --- | --- |
| `Ctrl + B` | Open manual board-calibration mode |
| `Space` | Reconstruct and submit the current board position |
| `Ctrl + D` | Open the checkmate-drill selection window |
| `Ctrl + P` | Start a local game against Stockfish |
| `Ctrl + O` | Start online play through Lichess |

---

## License

- **Code:** This repository builds directly on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5), which is licensed under **GPL-3.0**. Accordingly, the code in this repository is released under **GPL-3.0**. See [`LICENSE`](LICENSE).
- **Dataset and trained model weights:** Released under **CC BY 4.0**. See [`LICENSE-DATA`](LICENSE-DATA).

If you use Y-LIChess, the dataset, or the released models in your research, please cite the corresponding work below.

---

## BibTeX

The journal version, **Live and Interactive Over-the-Board Chess Recognition with Multi-Board Evaluation and Few-Shot Adaptation**, is currently under review. Its citation will be added here once a public bibliographic record is available.

For the Y-LIChess system introduced at IVCNZ 2025, please cite:

```bibtex
@inproceedings{benitezgarcia2025ylichess,
    author    = {Benitez-Garcia, Gibran and Takahashi, Hiroki},
    title     = {Y-LIChess: Live and Interactive Over-The-Board Chess Recognition and Play with YOLO},
    booktitle = {2025 40th International Conference on Image and Vision Computing New Zealand (IVCNZ)},
    pages     = {1--6},
    year      = {2025},
    publisher = {IEEE},
    doi       = {10.1109/IVCNZ67716.2025.11281842},
    url       = {https://doi.org/10.1109/IVCNZ67716.2025.11281842}
}
```