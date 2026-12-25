# PoseWatch captures

These animated comparisons are generated from the same `step_controller`,
`build_pose`, `build_bone_transforms`, and procedural loft meshes used by the
interactive PoseWatch viewer. The capture renderer is headless; it does not
launch or emulate the interactive OpenGL window.

## Capture versioning

Every generated GIF displays its capture version in the top-right corner.
The renderer writes both a stable latest filename and a versioned filename,
so older iterations remain directly comparable.

- Current capture version: **v0.4**
- To create a new iteration, increment `CAPTURE_VERSION` in
  `tools/render_locomotion_capture.py` (for example, v0.4 → v0.5) whenever
  animation, mesh/rig, camera, or capture layout changes.
- The GitHub Actions workflow runs the gait checks, renders the GIF, and
  commits both the latest links and versioned files.

## Four-gait comparison

![Idle, walk, run and sprint character mesh comparison](four-gait-comparison.gif)

- [Latest GIF](four-gait-comparison.gif)
- [Versioned v0.4 GIF](four-gait-comparison-v0.4.gif)
- [Latest preview](four-gait-comparison-preview.png)
- [Versioned v0.4 preview](four-gait-comparison-v0.4-preview.png)

## Earlier skeleton diagnostic

[Idle versus running skeleton GIF](idle-vs-running.gif)
