# Smart Mirror Body Measurement System (MDP)

Contact-free monocular camera measurement engine (`measure_engine`) built as the algorithmic foundation for the Smart Mirror Body Measurement System.

## Team

- **Shawn Shaibu Cherian** (`26BCE1820`)
- **Nithin Sandesh S** (`26BCE1821`)
- **Aakash Pon Alagappan** (`26BCE5637`)
- **Dhanaranjani R** (`26BEC1354`)
- **Kavya S** (`26BFT1001`)

## What It Does

- **ArUco Calibration**: Uses a 5.0 cm × 5.0 cm ArUco marker (ID 0, `DICT_4X4_50`) to map camera pixels to centimeters.
- **Object Segmentation & Tracking**: Extracts outer object boundaries while suppressing gripping hands, stabilizes readings, and checks framing/calibration gates before saving.
- **Snapshot Logging**: Saves measurements to `measurements.csv` and annotated frames to `captures/`.

## Setup & Usage

Requires Python 3.11+ and a built-in or USB camera.

```bash
git clone git@github.com:wwwrryyy/mdp-project.git
cd mdp-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Generate the 5.0 cm reference marker (`marker_id0_5cm.png`) and print it at 100% scale:
   ```bash
   python -m measure_engine.make_marker
   ```
2. Start the measurement engine:
   ```bash
   python -m measure_engine
   ```

### Controls

- `s`: Save measurement snapshot (when calibration and guide-box checks pass)
- `n`: Switch to the next camera
- `r`: Reset tracker and smoothing state
- `m`: Toggle the binary tracking mask window
- `q` / `Esc`: Quit

### Tests

```bash
pytest -v
```

## Directory Layout

```text
mdp-project/
├── docs/adr/         # Architecture decision records
├── measure_engine/   # Core vision, calibration, tracking, HUD, and recorder modules
├── tests/            # Automated pytest suite
└── requirements.txt
```
