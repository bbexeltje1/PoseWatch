# PoseWatch locomotion research

## Concepts adapted

### Rhoban IKWalk

Adapted concepts: distinct stance and swing support, left/right half-cycle phase offsets, and spline-defined Cartesian foot trajectories. PoseWatch retains its own Python two-bone IK, procedural character rig, and mesh; no robot model, Eigen types, motor control, or actuator code is imported.

### HumanoidProceduralAnimation

Adapted concepts: velocity-conditioned gait motion, smoothed transitions, and motion parameters that scale with actual movement. The Unity project scripts are not copied.

### EXELT locomotion cross-check

The ExelT research pass developed per-foot contact state, stance latching, predicted touchdown, Hermite swing interpolation, and jump contact reset. Those methods are now implemented in PoseWatch's Python runtime using NumPy and its existing skeleton/mesh skinning path.

## Scope and limits

- Ground contact currently targets the flat plane y = 0. Sloped terrain sampling and normal alignment remain future work.
- The Android Maxim-inspired body is generated from Python geometry and vertex colours; there is no runtime dependency on the marketplace model.
- The existing two-bone IK and weighted procedural mesh remain the pose and rendering path.
- Running motion is the target. No football, ball, or sport-specific animation is included.

## Visual acceptance criteria

1. Feet remain stable throughout stance, including speed and profile blending.
2. Swing has visible floor clearance and lands at the captured touchdown target.
3. Foot heading remains latched while planted; turning is reflected in the next predicted step.
4. Arms oppose the legs, elbow flex increases with speed, and shoulders do not flare into an exaggerated T-pose.
5. Android Maxim-inspired proportions and colour regions remain coherent during idle, walk, run, sprint, turns, and jump.
