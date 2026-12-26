# PoseWatch — Character Pose Viewer

PoseWatch is a real-time 3D character pose, skeleton, and procedural mesh viewer built with Python, Pygame, and PyOpenGL.

It displays an Android Maxim-inspired procedural humanoid with idle, walk, run, and sprint gait modes. You can orbit the camera, inspect the skeleton, move individual joints, and load numeric overrides from C++ source.

## Requirements

- Python 3.9 or newer
- A desktop environment with a working OpenGL-compatible graphics driver
- Pygame and PyOpenGL (installed from `requirements.txt`)
- NumPy

On Windows, keep your graphics drivers up to date. On Linux, make sure the system OpenGL libraries and a desktop display session are available. The optional C++ file picker uses Python's Tk interface; the viewer itself can still start without Tk, but the file-picker workflow will not be available.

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

Walk, run, and sprint share data-driven gait profiles. Per-foot world-space stance anchors, predicted Hermite swing trajectories, and a shared two-bone IK solver keep the same character mesh usable across movement modes.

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
| Hold Q / E | Turn left / right with momentum-aware body banking |
| Hold A / D | Strafe left / right while walking, running, or sprinting |
| P | Pause / resume |
| M | Toggle mesh |
| W | Toggle wireframe |
| S | Toggle skeleton |
| C | Toggle capsule and grid |
| H | Toggle on-screen controls |
| R | Reset character state |
| L | Open the C++ paste / load dialog |
| F9 | Export pose preset and last loaded C++ overrides |

## Project files

- `pose_viewer_3.py` — application, procedural character pose generation, rendering, input handling, and C++ override parsing.
- `pose_preset.json` — example preset data supplied with the project.
- `requirements.txt` — Python package dependencies.

The viewer stores its preset and exported override file alongside `pose_viewer_3.py`, so the project can be run from a clone without the original developer's machine-specific path.

## Preset note

The application currently restores `manualJointOffsets` from `pose_preset.json` at startup. The controller and pose values in the JSON are included in exported preset data, but the current startup path does not apply those JSON values back to the controller configuration; controller and pose values are initialized from the embedded defaults or the C++ file supplied with `--file`.

## License

No license has been specified yet. Unless a license is added, standard copyright applies and others should not assume they have permission to redistribute or modify this project.

## Animation implementation

Editable idle/walk/run/sprint profiles are stored in pose_preset.json. The application loads the complete preset on startup and layers a supplied C++ file over it. Press F9 to export the current controller, pose, animation profiles, and manual joint offsets.

See docs/ANIMATION_PROFILES.md for profile tuning, docs/ANDROID_MAXIM_REFERENCE.md for the mesh direction, and docs/LOCOMOTION_RESEARCH.md for the implemented locomotion methods.

Run regression tests with:

    python -m unittest discover -s tests -v
