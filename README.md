# G1 EDU Dual-Dex1 VLA Control

This repository has a single objective:

```text
Unitree G1 Education + left and right Dex1-1 grippers
Stationary, dual-arm vision-language manipulation
Transfer to the same G1 EDU after MuJoCo validation
```

Robot actions incompatible with the G1 16-D contract, transitional models, and transport mocks are not part of the primary simulation.

## Single Sim-to-Real Pipeline

```text
cam_left_high + cam_left_wrist + cam_right_wrist
                    +
pelvis-frame 16-D EEF/Dex1 state + canonical prompt
                    ↓
LGG100/stack-cube-eef-24k · pinned revision cced7a…
                    ↓
pelvis-frame 16-D absolute EEF/Dex1 action chunk
                    ↓
contract validator → stale/IK/collision preflight → EEF limits
                    ↓
G1 dual-arm IK → ordered 14-joint limits + Dex1 mapping
                    ↓
MuJoCo boundary / Unitree G1 EDU hardware boundary
```

The initial VLA does not control the legs, locomotion, torso, or balance. These remain under the official Unitree controller.

## Installation

```bash
git clone --recurse-submodules https://github.com/youseihuayu-wonderful/g1-vla-control.git
cd g1-vla-control
conda create -n mujoco python=3.12 -y
conda activate mujoco
python -m pip install -r requirements.txt
```

For an existing clone, initialize the official model submodules:

```bash
git submodule update --init --recursive
```

## Frozen G1 Policy Contract

Single source of truth: [`g1_policy_contract.yaml`](g1_policy_contract.yaml)

```text
contract_id: g1_edu_dual_dex1_eef_v1
camera preprocessing: 640×480 RGB → center crop 480×480 → bilinear 224×224
policy rate: 30 Hz
action horizon: 50
action semantics: absolute target
action frame: pelvis
action dimension: 16
quaternion: xyzw
EEF: wrist_yaw_link local +X 50 mm
Dex1: 0 rad closed / 5.5 rad open
```

Action ordering:

```text
0:3    left EEF XYZ, m, pelvis
3:7    left quaternion xyzw
7:10   right EEF XYZ, m, pelvis
10:14  right quaternion xyzw
14:16  left/right Dex1 motor, rad
```

Downstream of the policy, the pipeline outputs only 14 absolute joint-position targets for the two arms, in the order frozen in the contract. The hardware adapter must not reorder, zero-pad, mirror, or infer the coordinate frame.

## Modules Transferable to G1 Hardware

| File | Responsibility | Hardware transfer |
|---|---|---|
| `g1_policy_contract.yaml` | Single observation/action/timing definition | Reuse unchanged |
| `g1_policy_contract.py` | Schema, finite-value, quaternion, Dex1, and metadata validation | Reuse unchanged |
| `action_schema.py` | 16-D chunks, pelvis/world transforms, xyzw/wxyz conversion, SLERP | Reuse unchanged |
| `safety_governor.py` | IK/collision preflight and EEF/joint command filters | Reuse after calibration against official limits |
| `g1_dual_arm_ik.py` | G1 dual-arm 14-joint IK | Reuse after checking against the hardware model and feedback |
| `dex1_gripper.py` | Dex1 0–5.5 rad mapping | Connect to the Unitree Dex1 interface |
| `g1_mujoco_bridge.py` | MuJoCo image/state and pelvis/world boundaries | Replace with a G1 hardware bridge |
| `run_simulation.py` | Full production-path regression | Continue running before every hardware release |

## Running the G1 Contract Simulation

```bash
conda activate mujoco
cd ~/g1_vla_control
python run_validation.py
open validation_report.html#simulation
```

Run components separately:

```bash
python run_simulation.py --baseline --output results/baseline.json
python run_simulation.py --output results/adaptive.json
python render_camera_observations.py
```

The input to `run_simulation.py` is a deterministic **G1 contract trajectory fixture**, not a VLA. It validates only the downstream pipeline intended for reuse with a future policy:

```text
16-D pelvis action validation
→ phase-aware preflight
→ EEF command filter
→ pelvis-to-world boundary
→ G1 dual-arm IK
→ 14-joint command filter
→ Dex1 mapping
→ G1/Dex1 MuJoCo dynamics
```

Current baseline:

- 50/50 targets in the exact 50-step horizon pass grasp-phase preflight;
- EEF and joint command limits pass;
- endpoint error is approximately 1.3 mm;
- forbidden manipulation contact rate is 0;
- the pelvis remains stable.

These results establish only the interface and command pipeline. They do not demonstrate VLA cube stacking or safe hardware dynamics. Actual jerk under MuJoCo position actuators still exhibits substantial transients.

## Adaptive Speed

Adaptive speed remains optional and is not the default production path. The evidence has two levels:

- The 8 cm precision fixture never entered the 16 cm far zone; its scale was only `0.5–1.0×`, and overall execution was approximately 29.3% slower. It did not test acceleration where appropriate.
- Added 17 cm G1 lift coverage: 50/50 preflight, with a median far-zone scale of `1.30×`, a maximum of `1.60×`, and a near-zone scale of `0.50×`. This demonstrates local acceleration and deceleration where appropriate on a deterministic G1 path, but overall execution remained approximately 0.422 s slower than baseline.

Neither test used a real LGG100 chunk, so production adaptive speed remains disabled. Deployment on G1 requires the following paired-comparison conditions:

- use the same G1 neural chunk;
- no reduction in task success;
- no increase in forbidden collisions or drops;
- no deterioration in actual joint dynamics;
- a demonstrated improvement in the completion-time distribution;
- integration of official G1 limits, low-level feedback, and a watchdog.

## Production VLA: LGG100

The selected production model is:

```text
repo: LGG100/stack-cube-eef-24k
revision: cced7a7ff7b454fdcac555457a1a2a3dc262ac77
```

No further switch to another VLA is planned. The next step is to strictly restore the actual LGG100 Orbax weights on Ubuntu with an NVIDIA GPU and perform output-only inference using the three G1 observation streams.

Entry into MuJoCo dynamics requires metadata matching the contract ID, version, and SHA, together with an audited training transform and golden sample. LGG100 provides 16-D normalization statistics and actual Orbax weights, but does not provide the author's configuration, joint↔EEF transform, or a golden sample. Its current status is therefore explicitly:

```text
g1_contract_verified=false
g1_action_compatible=false
g1_sim_eligible=false
```

This does not abandon LGG100; it defines the first integration gate: restore the actual weights in output-only mode, validate their semantics, and only then enter MuJoCo. A 16-D output shape alone does not authorize execution.

- GPU installation and real-weight commands: [`LGG100_REAL_VLA.md`](LGG100_REAL_VLA.md)
- Complete gates for the real VLA + Adaptive Module: [`REAL_LGG100_ADAPTIVE_WORKFLOW.md`](REAL_LGG100_ADAPTIVE_WORKFLOW.md)

## MuJoCo → G1 EDU Gates

1. **D0 Contract**: Freeze the YAML, validators, and round-trip fixtures.
2. **D1 Hardware parity**: Confirm G1 EDU firmware/SDK/control mode, camera calibration, EEF sites, joint IDs, and official limits.
3. **D2 Dataset**: Convert 100 episodes to the frozen 16-D contract, with episode-level splits and no frame leakage.
4. **D3 LGG100 Restore**: Perform strict Orbax restoration on Ubuntu NVIDIA, pin HF/OpenPI revisions, and recover and validate the configuration/transform/golden sample.
5. **D4 Offline**: Save real LGG100 chunks without executing them; pass all schema/timing/IK/collision checks.
6. **D5 MuJoCo closed loop**: Evaluate multi-chunk execution, task success rate, randomization, network jitter, stale data, and disconnection.
7. **D6 Shadow/HIL**: Feed hardware observations to the policy while the robot holds position; log proposed actions only.
8. **D7 Staged hardware**: With an E-stop and physical support, progressively execute single-arm, dual-arm, tabletop, lightweight-object, and trained-task trials.

If a gate fails, the next gate must not receive action-execution permission.

## Current Hardware Blockers

- Exact G1 EDU firmware, Unitree SDK, and control mode;
- three-camera models, mounting poses, intrinsics/extrinsics, and hardware time synchronization;
- calibration of the physical pelvis and left/right 50 mm EEF sites;
- official per-joint position/velocity/torque/current limits;
- low-level feedback, watchdog, hold, communication-loss handling, and E-stop;
- G1 hardware adapter and Shadow/HIL logs;
- an actual neural policy trained and validated against the frozen contract.

Until these items are complete:

```text
g1_hardware_execution_enabled=false
```

## Deep Validation

```bash
python run_deep_validation.py
```

Existing evidence includes a data audit of 100 episodes / 95,966 frames, episode-0 replay, 250/250 in-distribution IK cases, 1000 OOD workspace cases, Dex1 grasping boundaries, 30-second stability, 20 randomization sets, disturbances, and visual domain differences. These remain useful for validating the G1 environment and safety pipeline, but are not presented as neural VLA or hardware success.

## Third-Party Resources

- `third_party/mujoco_menagerie/`: Google DeepMind MuJoCo Menagerie
- `third_party/dex1_1_service/`: Unitree Dex1-1 URDF/STL, BSD-3-Clause

This repository does not include a VLA checkpoint. Third-party resources remain subject to their upstream licenses.
