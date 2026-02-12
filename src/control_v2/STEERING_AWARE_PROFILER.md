# Steering-Aware Velocity Profiler — Design Documentation

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Architecture Overview](#2-architecture-overview)
3. [Component A — Steering Actuator Model](#3-component-a--steering-actuator-model)
4. [Component B — Multi-Step Bicycle Prediction](#4-component-b--multi-step-bicycle-prediction)
5. [Component C — Windowed Velocity Profiler](#5-component-c--windowed-velocity-profiler)
6. [Component D — Anticipatory Steering](#6-component-d--anticipatory-steering)
7. [Control Loop Integration](#7-control-loop-integration)
8. [Constants & Calibration](#8-constants--calibration)
9. [Steering Delay Test Tool](#9-steering-delay-test-tool)
10. [Files Changed](#10-files-changed)

---

## 1. Problem Statement

The original control loop had three fundamental issues:

### 1.1 — Reactive Speed Control (No Lookahead)

The old speed controller was a simple formula:

```python
# OLD — reactive, no path awareness
target_speed = MAX_VELOCITY * (1.0 - VEL_LIMIT_FACTOR * abs(steering_norm))
```

This only slows down *after* the steering angle is already large — meaning the car
enters corners at full speed and only brakes once it's already turning. By that point
it's too late: the lateral forces overshoot the tyre grip and the car deviates from the
path.

A **velocity profiler** that reads the path geometry *ahead* of the car can see corners
coming and decelerate *before* the turn begins — the same way a human driver brakes
before the apex, not during it.

### 1.2 — Steering Lag Causes Overshoot

The EUFS simulator models a **rate-limited steering rack**. When the controller commands
a step from 0 → 0.5 rad, the simulator doesn't apply it instantly. Instead, the actual
steering angle ramps linearly at some fixed rate (measured at ~0.14 rad/s in sim-time via
`steering_delay_test.py`).

The old predictor assumed instantaneous steering:

```python
# OLD — assumes wheels are already at valid_steer
px, py, pyaw = predict_bicycle_state(cx, cy, yaw, pred_v, valid_steer, ...)
```

This means the cost function thinks the car *can* reach a tight-turn candidate point in
0.4 seconds — but in reality the wheels are still slewing toward the required angle during
that prediction horizon. The car overshoots because the controller plans with a model that
doesn't match the physical system.

### 1.3 — Speed–Steering Coupling Was Missing

Even if the speed controller slowed the car in corners, it had no concept that speed
and steering lag interact. A corner with gradually increasing curvature might be fine at
6 m/s — each frame only needs a small steering change. But an **S-curve** where curvature
*reverses* rapidly requires the steering to swing from +0.3 to −0.3 rad. If the actuator
can only move at 0.14 rad/s, that takes ~4.3 seconds. At 6 m/s the car covers 25 m in
that time — far past the apex.

No existing profiler (including the `generate_velocity_profile()` already in
`control_utils.py`) accounts for this. They all compute $v_{corner} = \sqrt{a_y / |\kappa|}$
which only looks at curvature *magnitude*, not curvature *rate of change*.

---

## 2. Architecture Overview

The solution has four interlocking components:

```
 Path Window (8 pts from pp_publisher)
         │
         ▼
 ┌───────────────────────┐
 │  Windowed Velocity    │ ← curvature ceiling + steering-rate ceiling
 │  Profiler             │ ← forward/backward accel/decel ramp
 │  (control_utils.py)   │
 └──────────┬────────────┘
            │  v_profile[i]
            ▼
 ┌───────────────────────┐     ┌─────────────────────────┐
 │  Control Loop         │ ──► │  Steering Actuator Model │
 │  (control_loop.py)    │ ◄── │  (software first-order   │
 │                       │     │   lag estimator)          │
 │  • Multi-step predict │     └─────────────────────────┘
 │  • Optimization       │            │
 │  • Anticipatory steer │            │ actuator.actual
 │  • PIDRange speed     │            │ (estimated real angle)
 └──────────┬────────────┘            │
            │                         │
            ▼                         ▼
       /cmd topic              Cost function uses
   (AckermannDriveStamped)     real angle in prediction
```

**Key insight**: the actuator model, the multi-step predictor, and the velocity profiler's
steering-rate ceiling all share the same `STEER_RATE_MAX` parameter. This makes the entire
pipeline consistent: the profiler limits speed based on the same rate the predictor and
actuator use. Calibrating that one number (via `steering_delay_test.py`) tunes the whole
system.

---

## 3. Component A — Steering Actuator Model

**File**: `control_utils.py` → class `SteeringActuatorModel`

### What It Does

Maintains an internal estimate of where the simulator's steering wheels *actually are*
right now. Each control loop tick it advances the estimate toward the latest commanded
angle at a clamped slew rate:

```python
def update(self, commanded, dt):
    error = commanded - self.actual
    max_delta = self.rate_max * dt
    self.actual += clamp(error, -max_delta, +max_delta)
```

### Why It's Needed

Without this, the controller has no way to know the state of the actuator. The
`/ground_truth/steering_angle` topic exists but isn't subscribed in the `control_v2`
ROS interface. Even if it were, there would be a transport delay. A software model with
the calibrated rate gives a real-time estimate without extra latency.

### How It's Used

1. **In the prediction loop** — `actuator.actual` is passed as the `current_steer`
   argument to `predict_bicycle_multistep()`. This tells the predictor: "the wheels
   are HERE right now, not where I last told them to go."

2. **Steering-rate feasibility penalty** — the optimiser penalises candidate points
   whose required steering angle is far from `actuator.actual`, because the actuator
   can't reach it in time.

3. **Visualization arc** — the turning arc drawn on the telemetry plot uses
   `actuator.actual` (what the car is doing) instead of `filtered_steer` (what we
   asked for), giving a more honest visualisation.

### Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `rate_max` | `STEER_RATE_MAX` (0.14 rad/s) | Maximum steering slew rate |
| `steer_limit` | `MAX_STEER_RAD` (0.52 rad) | Hard angle clamp |

---

## 4. Component B — Multi-Step Bicycle Prediction

**File**: `control_utils.py` → function `predict_bicycle_multistep()`

### What It Does

Replaces the old single-shot `predict_bicycle_state()` in the optimisation loop.
Instead of one big time step with instant steering, it divides the prediction horizon
(`PREDICTION_DT = 0.4 s`) into `PREDICTION_SUBSTEPS = 4` sub-steps of 0.1 s each.

At each sub-step:
1. The steering angle ramps from `current_steer` toward `target_steer` at
   `STEER_RATE_MAX` — the same clamped-slew logic as the actuator model.
2. The kinematic bicycle model is integrated for that sub-step with the current
   (partially-ramped) steering angle.

```
Time:    0.0s      0.1s      0.2s      0.3s      0.4s
Steer:   0.00 ──► 0.014 ──► 0.028 ──► 0.042 ──► 0.056
         └─ ramps at 0.14 rad/s toward target of 0.3 rad ─┘
```

### Why Multi-Step Matters

Consider a candidate target point requiring δ = 0.3 rad, but the wheels are currently
at 0.0 rad with `STEER_RATE_MAX = 0.14 rad/s`:

| Method | Predicted arc | Reality |
|--------|--------------|---------|
| **Old (instant)** | Immediately curves at 0.3 rad → predicts tight turn → low cost | Wheels ramp slowly → car goes nearly straight for 2 seconds → overshoot |
| **New (multi-step)** | Wheels only reach ~0.056 rad in 0.4 s → predicts gentle curve → higher cost for far targets | Matches actual behaviour — optimizer naturally prefers closer, achievable targets |

This is the core mechanism that prevents overshoot: the cost function itself becomes
aware of the physical limitation. It will never pick a far-away candidate that requires
a huge steering jump, because the prediction honestly shows the car won't curve enough
to reach it.

### Steering-Rate Feasibility Penalty

In addition to the realistic prediction, a direct penalty is added:

```python
time_needed = steering_time_needed(actuator.actual, valid_steer, STEER_RATE_MAX)
if time_needed > PREDICTION_DT:
    cost += (time_needed - PREDICTION_DT) * SATURATION_WEIGHT * 0.5
```

If the actuator physically cannot reach the required angle within the prediction horizon,
the cost is inflated proportionally. This gives a smooth gradient away from infeasible
candidates rather than a hard cutoff.

---

## 5. Component C — Windowed Velocity Profiler

**File**: `control_utils.py` → function `windowed_velocity_profile()`

This is the most complex component. It replaces the old reactive speed formula with a
physics-based velocity plan computed over the short path window from `pp_publisher`
(~8 waypoints).

### Pipeline (9 steps)

#### Step 1 — Resample

The `pp_publisher` provides ~8 sparse waypoints. Computing curvature from 8 points
gives very noisy results. So we first upsample to 50 dense points using the existing
`resample_track()` function (parametric spline + arc-length uniform resampling).

#### Step 2 — Curvature Computation

`compute_signed_curvature()` computes curvature $\kappa$ at each dense point using the
gradient-based formula:

$$\kappa = \frac{x' y'' - y' x''}{(x'^2 + y'^2)^{3/2}}$$

#### Step 3 — Arc-Length Grid

Compute cumulative arc-length $s$ for the dense grid. This is needed for:
- Converting between spatial and temporal rates
- The forward/backward pass distance steps

#### Step 4 — Curvature-Based Corner Speed Ceiling

The classic formula:

$$v_{corner} = \sqrt{\frac{a_{y,max}}{|\kappa|}}$$

where $a_{y,max} = 4.0 \, \text{m/s}^2$ is the lateral acceleration limit.
This says: at a corner with curvature $\kappa$, the maximum speed that keeps the
centripetal acceleration within the tyre grip limit is $v_{corner}$.

Clamped to $[v_{min}, v_{max}]$ = $[3.5, 6.0]$ m/s.

#### Step 5 — Steering-Rate Speed Ceiling *(Novel)*

This is the unique contribution. We compute how fast the curvature changes
*per meter of travel*:

$$\frac{d|\kappa|}{ds}$$

At speed $v$, the *temporal* rate of curvature change is:

$$\frac{d|\kappa|}{dt} = \frac{d|\kappa|}{ds} \cdot v$$

The steering angle is related to curvature by (Ackermann):

$$\delta = \arctan(\kappa \cdot L) \approx \kappa \cdot L \quad \text{(small angle)}$$

So the required steering rate is:

$$\dot{\delta}_{required} \approx \frac{d|\kappa|}{ds} \cdot v \cdot L$$

If this exceeds the actuator's `STEER_RATE_MAX`, the car is going too fast for
the steering to keep up. Solving for the maximum safe speed:

$$v_{steer} = \frac{\dot{\delta}_{max}}{|d\kappa/ds| \cdot L}$$

**What this captures that classical profilers don't:**

| Scenario | $|\kappa|$ | $|d\kappa/ds|$ | Classical limit | Steering-rate limit |
|----------|-----------|----------------|-----------------|---------------------|
| Constant-radius circle | 0.1 | **0** | 6.3 m/s | **∞** (no change needed) |
| S-curve transition | 0.05 | **0.5** | 8.9 m/s | **0.18 m/s** ← much lower |
| Chicane entry | 0.02 | **0.3** | 14.1 m/s | **0.30 m/s** |

In the S-curve case, the curvature itself is moderate, so the classical profiler allows
high speed. But the curvature is *changing rapidly*, which means the steering rack must
swing fast — and at 0.14 rad/s, it simply can't. The steering-rate ceiling catches this
and forces the car to slow down.

#### Step 6 — Combined Ceiling

$$v_{limit}[i] = \min(v_{corner}[i],\; v_{steer}[i],\; v_{max})$$

#### Step 7 — Forward Pass (Acceleration Limited)

Starting from the car's current speed, propagate forward:

$$v[i] = \min\left(v_{limit}[i],\; \sqrt{v[i-1]^2 + 2 \cdot a_{max} \cdot ds_i}\right)$$

This ensures we don't accelerate faster than the engine/tyres allow ($a_{max} = 3.0 \, \text{m/s}^2$).

#### Step 8 — Backward Pass (Deceleration Limited)

Starting from the end of the window (set to $v_{min}$ conservatively, since we can't see
what's beyond), propagate backward:

$$v[i] = \min\left(v[i],\; \sqrt{v[i+1]^2 + 2 \cdot d_{max} \cdot ds_{i+1}}\right)$$

This creates **braking zones**: if there's a sharp corner (low $v_{limit}$) ahead, the
backward pass reduces the speed of points *before* it. The deceleration limit is
$d_{max} = 5.0 \, \text{m/s}^2$.

```
Speed
  │  v_max ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
  │          ╱ forward pass
  │        ╱       ╲ ← backward pass creates braking zone
  │      ╱           ╲
  │    ╱               ╲      ╱  
  │  ╱                   ╲  ╱    
  │╱                      ╲╱ ← corner apex
  └──────────────────────────── Distance
```

#### Step 9 — Map Back to Original Waypoints

The dense profile is interpolated back to the original waypoint positions using
arc-length normalisation, so the control loop can index it directly by `cur_idx`.

### Conservative End Speed

Since the `pp_publisher` only provides a short window (~8 points, ~4m), we have no
information about what comes after. The profiler assumes $v_f = v_{min}$ at the end.
This is safe but conservative — the car will slow toward the end of visible path and
only accelerate once new path points reveal clear road ahead.

---

## 6. Component D — Anticipatory Steering

**File**: `control_utils.py` → function `anticipatory_steering()`

### What It Does

After the optimiser selects the best target index, this function blends the winning
steering command with the *next* one (2 indices ahead by default):

```python
target_steer = (1 - LEAD_ALPHA) * steer[best_idx] + LEAD_ALPHA * steer[best_idx + 2]
```

With `LEAD_ALPHA = 0.3`, the output is 70% current + 30% future.

### Why It Helps

Because the actuator is slow (0.14 rad/s), by the time the wheels reach the angle for
the *current* best target, the car has already moved past it. The anticipatory blend
starts moving the wheels toward the *next* required angle slightly early, so the physical
steering arrives closer to the right angle at the right time.

Think of it like a race driver who begins turning the wheel *before* the corner apex,
not at it, because they know the steering has mechanical play and response time.

### Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `LEAD_ALPHA` | 0.3 | Blend weight (0 = no anticipation, 1 = fully predictive) |
| `LEAD_OFFSET` | 2 | How many path indices ahead to peek |

---

## 7. Control Loop Integration

**File**: `control_loop.py`

### Per-Frame Pipeline

```
1. Time Management (sim time via /clock)
       │
2. Get Path (from pp_publisher via /path_points)
       │
3. Localization (closest index on path)
       │
3b. Velocity Profile (recompute only when path changes) ─── NEW
       │
4. Optimization Loop (for each candidate point):
   ├─ Inverse kinematics → steering required
   ├─ Multi-step prediction (rate-limited) ─────────────── CHANGED
   ├─ Trajectory cost (CTE + heading)
   ├─ Saturation penalty  
   ├─ Steering-rate feasibility penalty ─────────────────── NEW
   └─ Continuity penalty
       │
5. Steering Output:
   ├─ Anticipatory blend ────────────────────────────────── NEW
   ├─ Low-pass filter
   └─ Actuator model update ─────────────────────────────── NEW
       │
6. Speed Control:
   ├─ Index into v_profile (with 2-idx lookahead) ──────── CHANGED
   └─ PIDRange(-5.0, +3.0) instead of P-only ──────────── CHANGED
       │
7. Visualization (profiled heatmap + CTE + heading error) ─ CHANGED
       │
8. Actuation → /cmd
```

### PID Upgrade

The old longitudinal controller was P-only with clamping:

```python
# OLD
th_pid = PID(3.2, 0, 0)          # only proportional
accel_cmd = max(-3.0, min(3.0, accel_cmd))
```

The new one uses `PIDRange` with integral+derivative terms and physics-matched output
bounds:

```python
# NEW
th_pid = PIDRange(kp=2.0, ki=0.5, kd=0.1, out_min=-5.0, out_max=3.0)
```

- **`ki = 0.5`**: eliminates steady-state speed error (car used to cruise below target)
- **`kd = 0.1`**: dampens speed oscillations from repeated profiler updates
- **`out_min = -5.0`**: allows harder braking (within vehicle's −10 m/s² hardware limit)
- **`out_max = 3.0`**: matches the engine's 3.0 m/s² acceleration limit from the YAML

### Path Change Detection

The velocity profile is expensive to compute (~50 point resample + curvature + two
passes). To avoid recomputing every frame, a hash of the path endpoints and length is
compared:

```python
path_hash = (len(route_x), round(route_x[0], 3), round(route_y[0], 3),
             round(route_x[-1], 3), round(route_y[-1], 3))
if path_hash != prev_path_hash:
    v_profile, _ = windowed_velocity_profile(...)
```

This recomputes only when `pp_publisher` sends a different set of waypoints (which
happens as the car moves along the track and the perception window slides forward).

### Speed Lookahead

```python
lookahead_speed_idx = min(safe_idx + 2, len(v_profile) - 1)
target_speed = float(min(v_profile[safe_idx], v_profile[lookahead_speed_idx]))
```

Instead of just reading the profile at the current position, we also peek 2 indices
ahead and take the *minimum*. This ensures we begin braking slightly *before* we reach
the point where the profiler says to slow down — compensating for the PID's response lag.

### Telemetry Improvements

1. **Velocity heatmap**: `viz.update_path_data()` now receives `v_profile` instead of
   a flat `MAX_VELOCITY` array. The track visualisation shows colour-coded speed targets:
   green = fast, yellow = medium, red = slow. You can see braking zones and steering-rate
   bottlenecks on the map.

2. **Turning arc**: Uses `actuator.actual` (estimated real steering) instead of the
   commanded angle, so the drawn arc reflects what the car is actually doing.

3. **CTE and heading error**: Now computed via `cross_track_error()` and passed to the
   telemetry logger, populating the previously-empty error plots.

---

## 8. Constants & Calibration

### Constants Alignment

The old code had several inconsistencies with the vehicle YAML:

| Constant | Old Value | New Value | Source |
|----------|-----------|-----------|--------|
| `WHEELBASE_M` | 1.5 | **1.58** | `EufsVehicalParams_Dry.yaml` |
| `MAX_STEER_RAD` | 0.7 | **0.52** | YAML (±30°) |
| `MAX_VELOCITY` | 1.5 | **6.0** | User target |
| `STOP_SPEED_THRESHOLD` | −10.1 | **0.3** | Physically meaningful |

### Tunable Parameters

| Parameter | Value | Where | How to Tune |
|-----------|-------|-------|-------------|
| `STEER_RATE_MAX` | 0.14 rad/s | `control_loop.py` | Run `steering_delay_test.py`, read "Min rate" |
| `STEER_ALPHA` | 0.35 | `control_loop.py` | Increase for faster response, decrease to smooth jitter |
| `LEAD_ALPHA` | 0.3 | `control_loop.py` | Increase if car still overshoots into corners |
| `LEAD_OFFSET` | 2 | `control_loop.py` | Increase for earlier anticipation |
| `AY_MAX` | 4.0 m/s² | `control_loop.py` | Controls corner speed ceiling |
| `V_MIN_PROFILE` | 3.5 m/s | `control_loop.py` | Minimum speed even in tight corners |
| `PREDICTION_DT` | 0.4 s | `control_loop.py` | Longer = smoother but slower reaction |
| `PREDICTION_SUBSTEPS` | 4 | `control_loop.py` | More = more accurate rate-limited prediction |

### Calibration Procedure

1. Launch the simulator
2. Run `ros2 run ctrl_test steering_delay_test`
3. Wait for the test sequence to complete (~22 seconds wall time)
4. Read the printed output:
   ```
   ╔══════════════════════════════════════╗
   ║  ESTIMATED STEER RATE (SIM TIME)    ║
   ║  Mean: 0.156 rad/s                  ║
   ║  Min:  0.140 rad/s (conservative)   ║
   ║  Use STEER_RATE_MAX = 0.14          ║
   ╚══════════════════════════════════════╝
   ```
5. Set `STEER_RATE_MAX` in `control_loop.py` to the "Min" value
6. Check the instantaneous steering rate plot to verify the rate is roughly constant
   (confirming the sim uses a linear/constant-rate model)

---

## 9. Steering Delay Test Tool

**File**: `ctrl_test/steering_delay_test.py`

### Changes Made

The original tool used wall-clock `time.time()` for all timestamps. Since the simulator
runs in its own time domain (published on `/clock`), a step that takes 4 seconds of
wall time might only be 0.6 seconds of sim time (at ~0.15x RTF). This meant the
measured steering rate was wrong by a factor of the Real-Time Factor.

**Changes:**
- Subscribes to `/clock` topic and tracks sim time
- Enables `use_sim_time` ROS parameter
- Records *dual* time series: `times_sim[]` and `times_wall[]`
- Analyses step responses in **both** time domains
- Computes and prints the effective steering rate in rad/s
- Adds a **third plot panel**: instantaneous steering rate (sim time) with moving average
- Reports the Real-Time Factor (`sim_time / wall_time`) so you know how fast the sim runs

---

## 10. Files Changed

### `control_v2/control_v2/control_utils.py`

| Addition | Lines | Purpose |
|----------|-------|---------|
| `SteeringActuatorModel` class | 454–481 | First-order lag model of steering rack |
| `predict_bicycle_multistep()` | 484–510 | Rate-limited bicycle prediction |
| `steering_time_needed()` | 513–515 | Helper for feasibility penalty |
| `windowed_velocity_profile()` | 520–629 | Curvature + steering-rate velocity profiler |
| `anticipatory_steering()` | 632–646 | Steering pre-load blending |
| Constants block | 447–451 | `STEER_RATE_MAX`, `PREDICTION_SUBSTEPS`, `LEAD_ALPHA`, `LEAD_OFFSET` |

### `control_v2/control_v2/control_loop.py`

| Change | What |
|--------|------|
| Constants block (lines 14–49) | Fixed `WHEELBASE_M`, `MAX_STEER_RAD`, `MAX_VELOCITY`; added all new tunables |
| PID (line 65) | `PID(3.2,0,0)` → `PIDRange(2.0, 0.5, 0.1, -5.0, 3.0)` |
| Actuator model (line 68) | New `SteeringActuatorModel` instantiation |
| State init (line 95) | Added `v_profile`, `prev_path_hash` bookkeeping |
| Section 3b (line 136) | Velocity profile computation with path-change detection |
| Optimization loop (lines 155–204) | Multi-step predictor + steering-rate penalty + candidate dict |
| Section 5 (lines 211–225) | Anticipatory blend + actuator update |
| Section 6 (lines 228–236) | Profile-indexed speed control replacing reactive formula |
| Section 7 (lines 251–278) | Profiled heatmap + CTE/heading error telemetry |

### `ctrl_test/steering_delay_test.py`

| Change | What |
|--------|------|
| `/clock` subscription | Sim-time tracking |
| Dual time series | `times_sim[]` + `times_wall[]` |
| `analyze_steps()` | Computes steering rate (rad/s) and recommends `STEER_RATE_MAX` |
| `plot_results()` | 3 panels (sim response, wall response, instantaneous rate) + RTF |
