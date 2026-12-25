# PoseWatch animation profiles

PoseWatch uses **data-driven procedural gait profiles**. The controller still decides how the character moves through the world; the pose builder turns travel distance into a gait phase, samples the selected profile, and solves the leg and arm joints with inverse kinematics.

This separates three jobs:

1. **Controller tuning** — movement speeds, acceleration, gravity, and jump response.
2. **Gait tuning** — stride length, stance/swing balance, foot lift, arm swing, and body motion.
3. **Pose solving** — joint placement and mesh transforms. This remains shared by every gait.

The settings are stored in `pose_preset.json`, so most walking and running improvements do not require editing Python code.

## Where to tune

Open `pose_preset.json` and edit the `animations.gaits` object. The shipped profiles are `idle`, `walk`, `run`, and `sprint`.

| Setting | Effect |
| --- | --- |
| `strideScale` | Scales stride length for this gait. Increase it for a longer step. |
| `stanceScale` | Scales the base stance fraction. Lower values spend less of the cycle on the ground and more in swing. |
| `stepHeightScale` | Scales the foot's vertical path during the gait. |
| `kneeLiftScale` | Scales knee tuck, heel raise, and flight lift. |
| `armSwingScale` | Scales arm swing relative to the global `pose.armSwingScale`. |
| `elbowFlexRadians` | Target elbow bend angle for this gait; it blends from the shared idle elbow value. |
| `torsoLeanScale` | Scales forward running / acceleration lean. |
| `torsoTwistScale` | Scales the torso's counter-rotation during the gait cycle. |
| `pelvisBobScale` | Scales the pelvis bob produced by the gait. |
| `swingLiftExponent` | Shapes how quickly the foot/knee lift develops during swing. |
| `heelLiftExponent` | Shapes the heel-rise curve during swing. |

The global `pose` section still provides shared character proportions and base controls such as `strideLengthMeters`, `stepHeightMeters`, `stanceFraction`, `doubleSupportFraction`, `kneeFlexScale`, and `armSwingScale`. A gait profile multiplies or shapes those shared values.

The `idle` profile is the baseline. Its elbow bend is taken from `pose.idleElbowFlex`; the remaining profile values blend toward `walk` as movement becomes active. This gives the pose a clean starting point before the locomotion cycles take over.

## Blend thresholds

The `animations.transitions` section controls when the viewer blends from walking to running and from running to sprinting:

- `walkToRunStartScale` multiplies the configured walk speed to determine where the walk-to-run blend begins.
- `runToSprintStartOffsetMetersPerSecond` adds a small speed offset to the run speed to determine where the run-to-sprint blend begins.

The blend endpoints are the controller's configured run and sprint speeds. Profiles are interpolated continuously; the application does not snap between three unrelated pose implementations.

## Adding another gait

1. Add a new named object under `animations.gaits` using the same profile fields.
2. Add a movement mode / selection rule for it in `main()` and `build_pose()` (or map it into an existing transition).
3. Reuse the same `GaitProfile` blend and pose solver rather than duplicating the skeleton or mesh code.

This keeps a new gait focused on motion parameters. For a genuinely different action such as a wave, stumble recovery, or jump take-off, add it as a separate additive animation layer over the solved base pose; do not make it a special case in the renderer.

## Exporting and loading

- Presets load automatically on startup.
- `F9` writes the current controller, pose, animation profiles, and manual joint offsets to `pose_preset.json`.
- A C++ file supplied with `--file` is applied after the preset, so explicit C++ assignments take precedence over JSON values.
- `L` loads C++ text on top of the current settings; `F9` saves the resulting configuration.
- Schema version 1 presets remain accepted. Missing fields use built-in defaults.

Keep changes incremental: adjust one or two values, run walk (`2`), run (`3`), and sprint (`4`), then compare the motion before changing additional curves.
