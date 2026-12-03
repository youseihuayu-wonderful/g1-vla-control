# Execution Plan for Real LGG100 + G1 Adaptive Module

This plan applies exclusively to:

```text
LGG100/stack-cube-eef-24k
revision cced7a7ff7b454fdcac555457a1a2a3dc262ac77
→ G1 Education + dual Dex1 MuJoCo
→ Adaptive Retimer
→ subsequent transfer to the same G1 EDU
```

The current number of actual LGG100 neural inference calls is **0**. The existing
17 cm test demonstrates only that the deterministic G1 contract pipeline can
accelerate at a distance and decelerate near the target; it does not demonstrate faster LGG100 task execution.

---

## 0. Final Objective and Prohibited Actions

The final objective is to compare real LGG100 execution on the same set of G1 cube-stacking scenarios:

```text
A: LGG100 + Baseline 1.0×
B: LGG100 + Adaptive Module
```

Adaptive execution may be enabled only if success rate and safety do not decline and completion time improves.

Until Gates R0–R8 are complete, the following are prohibited:

- sending real LGG100 actions to G1 hardware;
- declaring compatibility solely because the output is 16-D;
- manually editing JSON/NPZ to set `g1_contract_verified` to true;
- enabling `remove_extra_params=True` to make restoration succeed;
- comparing single-chunk Baseline/Adaptive runs using two different random chunks;
- presenting deterministic fixture results as LGG100 results;
- publicly exposing the policy server on port 8000.

---

## 1. Existing Code and Remaining Work

### Existing Components

| File | Purpose | Current status |
|---|---|---|
| `g1_policy_contract.yaml` | G1 three-camera setup, 16-D state/action, 30 Hz, 50-step horizon | Frozen at v1.1 |
| `lgg100_candidate_server.py` | Strict loading of actual Orbax weights on CUDA | Code complete; not yet run on a GPU |
| `lgg100_sim_smoke.py` | G1 MuJoCo observation → real VLA output-only inference | Code complete; 0 actual calls |
| `lgg100_adaptive_ab.py` | Paired Baseline/Adaptive comparison using the same real chunk | Code complete; blocked by the semantic gate |
| `g1_adaptive_phase_validation.py` | Far-zone acceleration/near-zone deceleration coverage using a 17 cm fixture | Passed; not LGG100 |
| `safety_governor.py` | IK, collision, and EEF/joint command limits | Simulation gate available |

### Required New Components

| Planned file | Purpose | Completion criterion |
|---|---|---|
| `lgg100_semantic_validation.py` | Validate each action dimension, frame, unit, and horizon using multiple public episode frames | Produce a hash-bound semantic attestation |
| `lgg100_semantic_attestation.json` | Bind the HF revision, contract SHA, normalization SHA, transform, and metrics | Human review required before unlocking MuJoCo |
| `adaptive_speed_context.py` | Add phase/clearance/tracking/contact/stale-data inputs to the retimer | Pass fail-closed tests |
| `lgg100_closed_loop_eval.py` | Real LGG100 multi-chunk MuJoCo closed-loop evaluation | Baseline must pass first with adaptive OFF |
| `lgg100_adaptive_batch_ab.py` | Batched paired task A/B comparisons and randomization statistics | Produce a task-level verdict |

---

# Phase A — Obtain Real LGG100 Outputs

## R0 · Provide an Ubuntu NVIDIA Host

### Required Access Information

```text
SSH alias, or GPU_USER@GPU_HOST
SSH port (if not 22)
```

Do not send passwords. Use an SSH key.

### Read-Only Checks

```bash
cat /etc/os-release
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
df -h ~
```

### Pass Criteria

- Ubuntu with an NVIDIA GPU;
- JAX detects the GPU;
- at least 30 GB of free disk space;
- actual strict restoration and one inference call complete without OOM;
- at least 16 GB VRAM recommended; 24 GB provides more headroom.

### Stop Conditions

- JAX backend is CPU;
- checkpoint restoration or inference runs out of memory;
- access requires publicly exposing port 8000;
- the host is not an authorized machine.

### Artifact

```text
results/lgg100_gpu_preflight.json       # Not yet implemented/generated
```

---

## R1 · Pin Code and Weights

### Pinned Versions

```text
OpenPI: 15a9616a00943ada6c20a0f158e3adb39df2ccac
LGG100: cced7a7ff7b454fdcac555457a1a2a3dc262ac77
G1 contract: g1_edu_dual_dex1_eef_v1 + current SHA
```

### Procedure

Follow the L1/L2 installation and download instructions in `LGG100_REAL_VLA.md` exactly.

### Pass Criteria

- all 17 HF files are complete;
- `_CHECKPOINT_METADATA`, `params/_METADATA`, and `norm_stats.json` exist;
- checkpoint metadata and normalization statistics SHA-256 hashes are recorded;
- the Git working tree and revision are reproducible.

### Stop Conditions

Revision drift, missing files, or hashes inconsistent with this audit.

### Artifacts

```text
checkpoint snapshot
results/checkpoint_metadata_audit.json
```

---

## R2 · Strictly Restore the Actual Neural Weights

### GPU Command

```bash
cd ~/robot-vla/openpi
CHECKPOINT="$HOME/robot-vla/checkpoints/stack-cube-eef-24k"
uv run python ~/g1_vla_control/lgg100_candidate_server.py \
  --checkpoint-dir "$CHECKPOINT" \
  --action-horizon 50 \
  --port 8000 \
  --allow-candidate-restore
```

### Required Output

```text
Strict LGG100 candidate restore succeeded
```

### Pass Criteria

- `jax.default_backend() == "gpu"`;
- strict parameter-tree restoration succeeds with `remove_extra_params=False`;
- metadata contains the correct revision, normalization hash, and checkpoint hash;
- no GPU OOM.

### Stop Conditions

Any missing/extra leaf, shape mismatch, CPU fallback, or OOM.

### Scope of Evidence

Passing R2 establishes only that **the actual weights were loaded**, not that the G1 action semantics are correct. The following must therefore remain:

```text
g1_contract_verified=false
g1_sim_eligible=false
g1_execution_enabled=false
```

---

## R3 · Establish an SSH Tunnel

On the Mac:

```bash
ssh -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -N \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  GPU_USER@GPU_HOST
```

Bind only to `127.0.0.1`. Do not open a public port.

---

## R4 · Real Output-Only Smoke Test

### Input

```text
3× MuJoCo 640×480 RGB
→ center crop 480×480
→ bilinear 224×224
pelvis-frame state[16]
canonical stack-cube prompt
```

### Commands

First, run a 3-call probe:

```bash
python lgg100_sim_smoke.py \
  --host 127.0.0.1 --port 8000 \
  --calls 3 --warmup-calls 1
```

After it passes, run the formal 30-call test:

```bash
python lgg100_sim_smoke.py \
  --host 127.0.0.1 --port 8000 \
  --calls 30 --warmup-calls 2
```

### Pass Criteria

- `neural_vla_claimed=true`;
- 30/30 outputs contain only finite values;
- all outputs consistently have shape `[50,16]`;
- no NaN/Inf;
- P50/P95/P99 latency is recorded;
- each chunk has a SHA-256 hash;
- execution remains output-only.

### Stop Conditions

Shape drift, non-16-D output, a horizon other than 50, invalid quaternions, timeout, OOM, or mismatched server metadata.

### Artifacts

```text
results/lgg100_vla_smoke_real.json
results/lgg100_action_chunk_real.npz
```

Note: The current script repeats the same MuJoCo observation. It validates actual neural inference, transport, and output structure only—not task capability.

---

# Phase B — Establish That LGG100 Outputs Represent the G1 16-D Contract

## R5 · Multi-Frame Semantic Validation (Critical Gate)

This is currently the largest gap. `lgg100_semantic_validation.py` must be implemented.

### Input

Sample at least 30 time points from multiple public episodes. Each time point must include:

```text
three synchronized RGB streams
raw 14-joint + 2-Dex1 state/action
timestamps
16-D pelvis-frame EEF representation after candidate FK
reference actions for the following 50 frames
```

### Hypotheses That Must Be Compared

- pelvis frame vs. world/base frame;
- EEF site: `wrist_yaw_link + [0.050,0,0] m`;
- quaternion `xyzw` vs. `wxyz`;
- absolute target vs. delta;
- left-/right-multiplied deltas and their coordinate frame;
- 30 Hz and horizon 50;
- q01/q99 normalization;
- left/right ordering and Dex1 direction;
- temporal lag between actions and future states.

### Validation Method

1. Perform output-only inference for each observation.
2. For each semantic hypothesis, compute:
   - EEF position error;
   - quaternion geodesic error;
   - Dex1 error;
   - IK reachability rate;
   - joint/collision rejection rate;
   - agreement with public action statistics and normalization statistics.
3. Visualize every chunk; do not mask errors through silent normalization or clamping.
4. Require one hypothesis to consistently outperform the alternatives across all samples, rather than changing the interpretation frame by frame.

### Pass Criteria

Generate and manually review:

```text
results/lgg100_semantic_validation.json
results/lgg100_semantic_attestation.json
results/lgg100_semantic_trajectory_view.*
```

The attestation must bind:

```text
HF revision
OpenPI commit
G1 contract ID + SHA
checkpoint metadata SHA
norm stats SHA
transform version
horizon/rate
sample manifest and metrics
reviewer/time
```

Only after the attestation passes may server/client code produce:

```text
g1_contract_verified=true
g1_sim_eligible=true
```

### Stop Conditions

- multiple semantic hypotheses remain indistinguishable;
- the shape is correct but the physical trajectory is implausible;
- widespread quaternion/IK/collision failures;
- zero-padding, left/right swapping, or frame-by-frame manual correction is required;
- no hash-bound attestation.

Manually editing the smoke-test JSON to unlock execution is prohibited.

---

# Phase C — Connect the Adaptive Module to Real Chunks

## R6 · Complete the Module Inputs

The current module uses only:

```text
EEF distance to the final target in the chunk
robot stability
```

It does not yet account for objects or task phases. Before actual cube-stacking use, add:

```text
task_phase: free_space / approach / grasp / lift / place / retreat
minimum_object_and_robot_clearance_m
EEF_tracking_error_m
Dex1 command + measured state
contact state
chunk age / observation age / network stale
IK margin / joint-limit margin
pelvis stability
```

### Fail-Closed Rules

- Stale data, unknown phase, low clearance, large tracking error, or small IK margin: prohibit acceleration.
- approach/grasp/place/contact: enforce ≤1.0×; conservative phases may require ≤0.5×.
- Allow >1.0× only in free space with sufficient clearance, stability, and normal tracking.
- Any safety-gate failure: hold/reject, rather than merely slowing down and continuing into a collision.

### Required New Tests

- No acceleration when far from the target but close to the table/cubes.
- Acceleration is allowed in free space with sufficient clearance.
- Deceleration during grasp/place/contact.
- Immediate hold for a stale chunk.
- Continuous scale rate, with no velocity discontinuity at chunk boundaries.
- Byte-identical action samples for Baseline/Adaptive.

### Artifacts

```text
adaptive_speed_context.py
results/adaptive_context_validation.json
```

---

## R7 · Fully Offline Preflight for Real LGG100 Chunks

Run before any MuJoCo dynamics:

```text
fingerprint
→ [50,16]
→ finite
→ quaternion norm
→ Dex1 range
→ pelvis-frame workspace
→ 50/50 IK
→ joint limits
→ phase-aware collision
→ EEF/Joint command envelope
```

### Pass Criteria

Every target to be executed passes. Each rejection must include an explicit logged reason.

### Stop Conditions

Any unreachable target, collision, limit violation, or fingerprint/contract mismatch.

### Artifact

```text
results/lgg100_real_chunk_preflight.json
```

---

## R8 · Single-Chunk A/B Comparison Using the Same Real Chunk

Permitted only after semantic validation and R7 both pass:

```bash
python lgg100_adaptive_ab.py \
  --smoke-report results/lgg100_vla_smoke_real.json \
  --chunk results/lgg100_action_chunk_real.npz \
  --phase grasp \
  --allow-sim-execution
```

### Fairness

```text
LGG100 inference performed only once
same chunk SHA
same action samples
same initial MuJoCo state
same IK/controller/safety filters
only timestamps differ
```

### Required Reporting

- whether the chunk actually covers far/near zones;
- far/near scale distributions;
- duration;
- endpoint/tracking error;
- commanded and actual v/a/jerk;
- collision/contact;
- whether path geometry is exactly identical.

### Pass Criteria

- `scale > 1` actually occurs when the far zone is covered;
- `scale < 1` actually occurs when near/approach/grasp/place is covered;
- command limits pass 100%;
- actual jerk, endpoint performance, and forbidden contact do not worsen;
- if the chunk does not cover far or near conditions, the conclusion must be “insufficient coverage,” not module success.

### Artifact

```text
results/lgg100_adaptive_ab.json
```

A single-chunk test establishes retiming mechanics only, not cube-stacking success rate.

---

# Phase D — Real VLA Closed-Loop Execution and Task-Level Assessment

## R9 · Run LGG100 Closed Loop with Adaptive OFF First

`lgg100_closed_loop_eval.py` must be implemented.

Loop:

```text
render current 3 RGB + read state
→ LGG100 inference
→ semantic/age/preflight gate
→ execute conservative stride
→ new observation
→ replan
```

Initial stage:

```text
adaptive_enabled=false
scale=1.0 or a conservative fixed low speed
```

### Pass Criteria

- continuous multi-chunk execution without frame/quaternion/normalization discontinuities;
- hold on stale data or timeout;
- complete at least the non-randomized development trials;
- timestamp/hash records for every inference, chunk, execution stride, and state;
- no forbidden collisions; failures can be replayed.

If the Baseline LGG100 closed loop cannot stack cubes, Adaptive must not be used to conceal the policy problem.

### Artifacts

```text
results/lgg100_closed_loop_baseline.json
results/lgg100_closed_loop_replays/
```

---

## R10 · Task-Level Paired A/B Comparison of Real LGG100 + Module

### Two Test Levels

```text
Development: at least 30 paired trials
Formal: at least 100 paired randomized trials recommended
```

Each pair uses the same:

- initial cube positions/masses/friction;
- lighting/camera perturbations;
- network latency/jitter profile;
- initial MuJoCo state;
- prompt;
- model sampling seed (if exposed by OpenPI);
- software revision and contract SHA.

Note: The two branches diverge in state during multi-chunk closed-loop execution, so subsequent chunks must not be forcibly reused. The fair comparison uses paired trials with identical initial conditions and random seeds, recording each independent inference. Only single-chunk A/B comparisons reuse an exactly identical chunk.

### Preregistered Metrics

- full-stack success;
- red/blue/yellow stage completion rates;
- completion time P50/P95/P99;
- collision/drop rate;
- preflight rejection/hold rate;
- far/near/phase scale coverage;
- EEF tracking error;
- commanded and actual joint v/a/jerk;
- inference latency, observation age, and stale-data rate.

### Initial Engineering Acceptance Thresholds

These are initial project acceptance thresholds, not official Unitree limits:

- Adaptive success rate ≥ Baseline success rate − 5 percentage points;
- median completion time improves by at least 10%;
- P95 completion time worsens by no more than 5%;
- no increase in forbidden collisions/drops;
- P95 actual joint jerk worsens by no more than 5%;
- command hard limits pass 100%;
- all timeout/stale-data cases fail closed.

If any criterion fails:

```text
production_adaptive_enabled=false
```

### Artifacts

```text
results/lgg100_adaptive_task_ab.json
results/lgg100_adaptive_task_replays/
```

---

## R11 · Randomization, Latency, and Fault Injection

After R10 passes, test:

- cube positions, masses, and friction;
- small camera-pose changes, exposure, lighting, and background;
- inference latency, jitter, packet loss, and disconnection;
- stale chunks;
- near-limit IK;
- tracking error;
- contact and cube slippage/drops.

Verify that the Module prioritizes slowing down/holding under uncertainty rather than continuing to accelerate.

---

## R12 · Release Decision

Enabling the MuJoCo production profile requires all of the following to be true:

```text
real_lgg100_checkpoint_loaded=true
g1_contract_verified=true
g1_sim_eligible=true
baseline_closed_loop_passed=true
adaptive_local_phase_behavior_passed=true
adaptive_task_noninferior=true
adaptive_time_improvement_passed=true
safety_metrics_noninferior=true
production_adaptive_enabled=true
```

This still authorizes MuJoCo only. G1 EDU hardware continues to require:

```text
camera calibration
Unitree official limits
low-level feedback adapter
watchdog/hold/communication-loss tests
hardware E-stop
Shadow/HIL
operator sign-off
```

---

# 2. Order of Operations for the Next Execution Session

Once an Ubuntu NVIDIA SSH host is available, follow this sequence strictly:

```text
1. R0 read-only GPU checks
2. R1 pin OpenPI/HF/G1 contract
3. R2 strict real-weight restore
4. R3 SSH tunnel
5. R4 3-call probe
6. R4 30-call output-only
7. Audit real JSON/NPZ
8. Implement and run R5 semantic validation
9. Implement R6 phase/clearance-aware module context
10. R7 real-chunk offline preflight
11. R8 same-real-chunk A/B
12. R9 LGG100 multi-chunk closed loop with Adaptive OFF
13. R10 30-trial development A/B
14. R10/R11 100-trial randomized formal A/B
15. R12 decide whether to enable the module
```

The only remote resource currently required from the user is:

```text
Ubuntu NVIDIA SSH alias or GPU_USER@GPU_HOST (and a non-default port, if applicable)
```

Do not send passwords.
