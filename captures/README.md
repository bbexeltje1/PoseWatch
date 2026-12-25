# PoseWatch captures

These animated comparisons are generated from the same `step_controller`,
`build_pose`, `build_bone_transforms`, and procedural loft meshes used by the
interactive PoseWatch viewer. The capture renderer is headless; it does not
launch or emulate the interactive OpenGL window.

## Improved running mechanics

The current procedural run tune increases late-stance toe-off, swing-phase heel recovery,
knee flexion and sprint arm drive. The head now counter-rotates against torso twist
for better visual stabilization. A deterministic gait sanity check runs before capture generation.

## Four-gait comparison

![Idle, walk, run and sprint character mesh comparison](four-gait-comparison.gif)

Open [four-gait-comparison.gif](four-gait-comparison.gif) for the looping
comparison, or [four-gait-comparison-preview.png](four-gait-comparison-preview.png)
for a still frame.

## Earlier skeleton diagnostic

[Idle versus running skeleton GIF](idle-vs-running.gif)
