#!/usr/bin/env python3
import rclpy
from rclpy.time import Time
import threading, time, math
import numpy as np
import matplotlib.pyplot as plt

# Import your custom modules
from control_v2.ros_connect import ROSInterface
from control_v2.control_utils import *
from control_v2.telemetryplot import TelemetryVisualizer, generate_turning_arc

# ================================
# Control Constants  (aligned to EufsVehicalParams_Dry.yaml)
# ================================
MAX_VELOCITY = 10.0        # m/s target cruise
ROUTE_IS_LOOP = False
STOP_SPEED_THRESHOLD = 0.3
WHEELBASE_M = 1.58        # from YAML
MAX_STEER_RAD = 0.52      # ±30 deg from YAML

# Steering actuator model  (calibrate via steering_delay_test.py)
STEER_RATE_MAX = 0.14      # rad/s – conservative default

# Optimization Constants
PREDICTION_DT = 0.4
SEARCH_START_IDX = 2
SEARCH_END_IDX = 12
STEP_SIZE = 1
PREDICTION_SUBSTEPS = 4    # sub-steps for rate-limited prediction

# Stability Constants
STEER_ALPHA = 0.35         # LPF on steering command
CONTINUITY_WEIGHT = 0.5
SATURATION_WEIGHT = 15.0

# Anticipatory steering
LEAD_ALPHA = 0.3           # blend weight toward future steering
LEAD_OFFSET = 2            # indices ahead

# Velocity profiler limits
AY_MAX = 4.0               # lateral accel limit for corner speed
AX_MAX = 3.0               # longitudinal accel
DX_MAX = 5.0               # braking decel
V_MIN_PROFILE = 4.0        # minimum profiler output speed

# ================================
# Visualization Constants
# ================================
VIZ_UPDATE_HZ = 20

def main():
    rclpy.init()
    node = ROSInterface()
    
    # CRITICAL: Sync with Simulator Clock
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    # Longitudinal PID  (output = accel in m/s²)
    th_pid = PIDRange(kp=2.0, ki=0.5, kd=0.1, out_min=-5.0, out_max=3.0)

    # Steering actuator model — tracks estimated real steering angle
    actuator = SteeringActuatorModel(rate_max=STEER_RATE_MAX,
                                     steer_limit=MAX_STEER_RAD)
    
    print("⏳ Waiting for first odometry message...")
    while True:
        cx, cy, yaw, speed, have_odom = node.get_state()
        if have_odom:
            print(f"✅ First position received.")
            break
        time.sleep(0.1)

    input("Press Enter to start control loop...")

    # ---------------------------------------------------------
    # STATE INITIALIZATION
    # ---------------------------------------------------------
    # Time Tracking
    last_ros_time = node.get_clock().now()
    last_viz_update_real = time.perf_counter() 
    
    # "Memory" variables for stability (The Hysteresis)
    prev_best_idx = 0       
    filtered_steer = 0.0    
    
    cur_idx = 0
    viz = None
    path_yaws = []
    v_profile = None        # cached velocity profile for current path window
    prev_path_hash = None   # detect path changes to avoid re-profiling every frame

    plt.ion()

    while rclpy.ok():
        # 1. Time Management (Simulator Clock)
        current_ros_time = node.get_clock().now()
        dt_nano = (current_ros_time - last_ros_time).nanoseconds
        dt = dt_nano / 1e9 
        last_ros_time = current_ros_time
        
        # Skip small steps to protect PID/save CPU
        if dt < 0.001: 
            time.sleep(0.001)
            continue

        # 2. Perception & Path
        new_path = node.get_path()
        if not new_path:
            time.sleep(0.05)
            continue
            
        path_points = np.array(new_path)
        route_x, route_y = path_points[:, 0], path_points[:, 1]
        
        # Calculate Path Headings (Cache)
        if len(path_yaws) != len(route_x):
            if len(route_x) > 1:
                dx = np.gradient(route_x)
                dy = np.gradient(route_y)
                path_yaws = np.arctan2(dy, dx)
            else:
                path_yaws = np.zeros(len(route_x))

        if viz is None:
            viz = TelemetryVisualizer(route_x, route_y, np.full_like(route_x, MAX_VELOCITY))
            plt.show()

        # 3. Localization
        curve = compute_signed_curvature(route_x, route_y)
        cx, cy, yaw, speed, have_odom = node.get_state()
        cur_idx = local_closest_index((cx, cy), route_x, route_y, cur_idx, loop=ROUTE_IS_LOOP)

        # 3b. Velocity Profile  (recompute only when path changes)
        path_hash = (len(route_x), round(route_x[0], 3), round(route_y[0], 3),
                     round(route_x[-1], 3), round(route_y[-1], 3))
        if path_hash != prev_path_hash:
            v_profile, _ = windowed_velocity_profile(
                route_x, route_y, v_current=speed,
                v_max=MAX_VELOCITY, v_min=V_MIN_PROFILE,
                ay_max=AY_MAX, a_max=AX_MAX, d_max=DX_MAX,
                steer_rate_max=STEER_RATE_MAX,
                wheelbase=WHEELBASE_M,
                resample_n=max(50, len(route_x) * 5)
            )
            prev_path_hash = path_hash
        
        # ---------------------------------------------------------
        # 4. OPTIMIZATION LOOP (Run EVERY Frame)
        # ---------------------------------------------------------
        best_cost = float('inf')
        
        # Default fallback: stick to previous plan or look slightly ahead
        best_idx = max(cur_idx, prev_best_idx)
        best_steer_req = filtered_steer # Default to keeping wheel steady
        best_pred_xy = (cx, cy)
        
        # DYNAMIC SEARCH WINDOW:
        # Prevent looking backwards. Search starts from where we were last time, 
        # or the car's current position, whichever is further along.
        start_search = max(cur_idx + SEARCH_START_IDX, prev_best_idx)
        end_search = min(len(route_x)-1, cur_idx + SEARCH_END_IDX)
        
        # Reset previous index if the car has looped or we reset the path
        if start_search >= end_search:
            start_search = cur_idx + SEARCH_START_IDX
            prev_best_idx = cur_idx # Reset memory
        
        steer_candidates = {}   # {index: steer_angle} for anticipatory blending

        for i in range(start_search, end_search, STEP_SIZE):
            tx, ty = route_x[i], route_y[i]
            
            # A. Inverse Kinematics (Geometric Steering)
            steer_req = get_steering_to_point(cx, cy, yaw, tx, ty, WHEELBASE_M)
            steer_candidates[i] = steer_req
            
            # Clamp for physics prediction
            valid_steer = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, steer_req))

            # B. Forward Prediction — rate-limited multi-step
            pred_v = min(max(speed, 1.0), MAX_VELOCITY)
            px, py, pyaw = predict_bicycle_multistep(
                cx, cy, yaw, pred_v,
                actuator.actual,       # where the wheels ARE now
                valid_steer,           # where we want them
                STEER_RATE_MAX, WHEELBASE_M, PREDICTION_DT,
                n_steps=PREDICTION_SUBSTEPS
            )
            
            # C. Trajectory Cost
            cost, _ = calculate_trajectory_cost(px, py, pyaw, route_x, route_y, path_yaws, i)
            
            # --- STABILITY TERM 1: Saturation Penalty ---
            if abs(steer_req) > MAX_STEER_RAD:
                cost += (abs(steer_req) - MAX_STEER_RAD) * SATURATION_WEIGHT

            # --- STABILITY TERM 1b: Steering-rate feasibility penalty ---
            time_needed = steering_time_needed(actuator.actual, valid_steer, STEER_RATE_MAX)
            if time_needed > PREDICTION_DT:
                cost += (time_needed - PREDICTION_DT) * SATURATION_WEIGHT * 0.5

            # --- STABILITY TERM 2: Continuity (Hysteresis) ---
            dist_from_prev = abs(i - prev_best_idx)
            cost += dist_from_prev * CONTINUITY_WEIGHT

            if cost < best_cost:
                best_cost = cost
                best_idx = i
                best_steer_req = steer_req
                best_pred_xy = (px, py)

        # Update Memory
        prev_best_idx = best_idx 

        # ---------------------------------------------------------
        # 5. CONTROL OUTPUT & SMOOTHING
        # ---------------------------------------------------------
        
        # Anticipatory steering: blend with the next candidate to pre-load the actuator
        blended_steer = anticipatory_steering(
            steer_candidates, best_idx, len(route_x),
            lead_alpha=LEAD_ALPHA, lead_offset=LEAD_OFFSET
        )
        raw_target_steer = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, blended_steer))
        
        # --- STABILITY TERM 3: Low Pass Filter ---
        filtered_steer = (STEER_ALPHA * raw_target_steer) + ((1.0 - STEER_ALPHA) * filtered_steer)
        
        # Update the actuator model so predictions next frame know where wheels are
        actuator.update(filtered_steer, dt)
        
        steering_norm = filtered_steer / MAX_STEER_RAD

        # 6. Speed Control  — Velocity Profiler
        safe_idx = min(cur_idx, len(v_profile) - 1) if v_profile is not None else 0
        if v_profile is not None and len(v_profile) > 0:
            # Look 1-2 indices ahead so we brake *before* the corner, not in it
            lookahead_speed_idx = min(safe_idx + 2, len(v_profile) - 1)
            target_speed = float(min(v_profile[safe_idx], v_profile[lookahead_speed_idx]))
        else:
            target_speed = MAX_VELOCITY
        target_speed = max(V_MIN_PROFILE, min(MAX_VELOCITY, target_speed))

        accel_cmd = th_pid.update(target_speed - speed, dt=dt)

        # 7. Visualization (Wall Time)
        if viz is not None:
            # Show profiled velocity heatmap instead of flat MAX_VELOCITY
            if v_profile is not None and len(v_profile) == len(route_x):
                viz.update_path_data(route_x, route_y, v_profile)
            else:
                viz.update_path_data(route_x, route_y, np.full_like(route_x, MAX_VELOCITY))
            arc_pts = generate_turning_arc(cx, cy, yaw, actuator.actual, WHEELBASE_M)
            
            # CTE and heading error at current index
            e_lat, theta_ref = cross_track_error(cx, cy, route_x, route_y, cur_idx, loop=ROUTE_IS_LOOP)
            h_err = yaw - theta_ref
            h_err = math.atan2(math.sin(h_err), math.cos(h_err))  # normalise

            viz.log_state(
                x=cx, y=cy, yaw=yaw, speed=speed,
                steering_cmd=steering_norm,
                lookahead_pt=(route_x[best_idx], route_y[best_idx]),
                future_pts=[best_pred_xy], 
                arc_pts=arc_pts,
                target_speed=target_speed,
                cross_track_error=e_lat,
                heading_error=h_err
            )

            if time.perf_counter() - last_viz_update_real >= (1.0 / VIZ_UPDATE_HZ):
                viz.update_plot_manual()
                plt.pause(0.001)
                last_viz_update_real = time.perf_counter()

        # 8. Actuation
        node.send_command(steering=filtered_steer, speed=target_speed, accel=accel_cmd)

        # 9. Stop Condition
        if (not ROUTE_IS_LOOP) and cur_idx >= len(route_x) - 5 and speed < STOP_SPEED_THRESHOLD:
            print("✅ End of route.")
            break
        
        time.sleep(0.05) 

    rclpy.shutdown()
    plt.ioff()
    plt.show()

if __name__ == '__main__':
    main()