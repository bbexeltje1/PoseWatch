# PoseWatch visual and locomotion reference index

This folder stores visual references and their implementation requirements for the PoseWatch procedural humanoid. The canonical character target is [Android Maxim-01](Character/README.md), accompanied by the user-supplied image `Character/android-maxim-01-user-reference.jpg`.

PoseWatch is the implementation target. The ExelT C++ work is a research source only; adapt useful ideas to PoseWatch's Python/Pygame/OpenGL architecture and its current weighted skeletal mesh.

## Locomotion ideas to adapt from the EXELT research

- World-space stance anchors should hold each planted foot still through acceleration, yaw and gait-profile changes.
- Latch support/stance timing at lift-off so changing walk/run/sprint blends cannot move the active support foot.
- Progress swing from integrated travelled distance or a latched duration budget, rather than recalculating it from a changing blend.
- Use cubic Hermite foot paths with controlled endpoint tangents and a smooth clearance arc; avoid a vertical-velocity discontinuity at take-off or landing.
- When stopping during swing, blend into a short settling motion instead of snapping the foot to the ground.
- After jumping, reinitialise stance anchors on landing and do not trigger an immediate catch-up step.
- Record foot-contact error and phase diagnostics in deterministic tests/captures.

Useful research source: Rhoban IKWalk uses cubic foot trajectories, half-cycle phase offsets and explicit support intervals. EXELT's implementation uses a 120 Hz C++ controller and is not copied directly; PoseWatch retains its own Python controller, skinning and capture tooling.

PoseWatch currently uses a flat floor. A general terrain height/normal query is a future extension, not an implemented feature.

## Required verification

Every change to controller, pose generation, rig, mesh, or renderer must run `python tools/test_locomotion_gait.py` and regenerate both four-gait and jump captures. Inspect the resulting visuals before calling the change complete.
