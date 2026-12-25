# PoseWatch — Character Pose Viewer

PoseWatch is a real-time 3D character pose, skeleton, and procedural mesh viewer built with Python, Pygame, and PyOpenGL.

It displays a procedural humanoid character with idle, walk, run, and sprint movement modes. You can orbit the camera, inspect the skeleton, move individual joints, and load numeric overrides from C++ source. Walk, run, and sprint are built from reusable, data-driven gait profiles so their timing and motion can be tuned without duplicating the pose solver.

## Requirements

- Python 3.9 or newer
- A desktop environment with a working OpenGL-compatible graphics driver
- Pygame, PyOpenGL, and NumPy (installed from `requirements.txt`)

The optional C++ file picker uses Python's Tk interface. The viewer itself can start without Tk, but the file-picker workflow will not be available.

## Install

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

From the repository directory:

```bash
python pose_viewer_3.py
```

To start with a C++ source file containing controller / pose assignments:

```bash
python pose_viewer_3.py --file path/to/CharacterController.cpp
```

The application opens a resizable 3D window. It needs a local desktop session and an OpenGL-capable display; it is not a headless command-line renderer.

## Controls

| Input | Action |
| --- | --- |
| Right- or middle-mouse drag | Orbit camera |
| Mouse wheel | Zoom camera |
| Shift + left-click and drag | Select and move a joint |
| Shift + mouse wheel | Move the selected joint along the character's forward axis |
| Backspace | Clear the selected joint offset |
| Shift + Backspace | Clear all manual joint offsets |
| T | Freeze / unfreeze gait phase |
| [ / ] | Scrub gait phase backward / forward |
| 1 / 2 / 3 / 4 | Idle / Walk / Run / Sprint |
| Space | Jump |
| G | Toggle stumble impulse |
| Q / E | Turn left / right |
| P | Pause / resume |
| M | Toggle mesh |
| W | Toggle wireframe |
| S | Toggle skeleton |
| C | Toggle capsule and grid |
| H | Toggle on-screen controls |
| R | Reset character state |
| L | Open the C++ paste / load dialog |
| F9 | Export pose preset and last loaded C++ overrides |

## Animation tuning

Edit `pose_preset.json` to tune the movement without editing Python:

- `controller` contains movement speeds, acceleration, gravity, and jump settings.
- `pose` contains shared character proportions and base gait values.
- `animations.transitions` controls the speed thresholds for blending between walk, run, and sprint.
- `animations.gaits.walk`, `.run`, and `.sprint` contain independent gait profiles. These tune stride length, stance/swing balance, foot height, knee lift, arm swing, elbow flex, torso lean/twist, pelvis bob, and curve shapes.

The viewer blends gait profiles continuously as speed changes. See [`docs/ANIMATION_PROFILES.md`](docs/ANIMATION_PROFILES.md) for a field-by-field guide and the steps for registering another gait.

Preset settings load automatically at startup. Press **F9** to export the current controller, pose, animation profiles, and manual joint offsets back to `pose_preset.json`. A C++ file supplied with `--file` is applied after the preset, so explicit C++ assignments take precedence over JSON values. Existing schema version 1 presets remain supported; missing values use built-in defaults.

## Project files

- `pose_viewer_3.py` — application, procedural pose generation, rendering, input handling, and C++ override parsing.
- `pose_preset.json` — controller, pose, and animation profile configuration.
- `docs/ANIMATION_PROFILES.md` — guide to tuning and extending gait profiles.
- `tests/test_animation_profiles.py` — tests for preset loading, profile blending, and pose generation.
- `requirements.txt` — Python package dependencies.

Run the tests after installing requirements:

```bash
python -m unittest discover -s tests -v
```

The viewer stores exports beside `pose_viewer_3.py`, so it works from a normal repository clone without a developer-specific Windows path.

## License

No license has been specified yet. Unless a license is added, standard copyright applies and others should not assume they have permission to redistribute or modify this project.
