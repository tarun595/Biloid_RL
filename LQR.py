import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# PART 1: System Parameters & Reference Generation
print("=== Humanoid Controller Design (Kajita Preview Control) ===")

# Parameters
T = 0.005  # sampling time [s]
zc = 0.18  # height of center of mass [m]
g = 9.81   # gravity [m/s^2]

# System matrices for jerk input (position, velocity, acceleration)
A = np.array([
    [1, T, T ** 2 / 2],
    [0, 1, T],
    [0, 0, 1]
])

B = np.array([T ** 3 / 6, T ** 2 / 2, T])

# ZMP output equation: ZMP = x - (zc/g)*x_ddot
C_zmp = np.array([1, 0, -zc / g])

# Footstep plan starting from origin (0, 0)
STEP_TIME = 0.8       # seconds per step
DS_RATIO = 0.15        # fraction of each step spent in double support
LATERAL_OFFSET = 0.035  # half stance width in meters

footsteps = [(0.0, 0.0, 0.0)]  # Initial standing stance at origin
for i in range(1, 10):
    x_lat = LATERAL_OFFSET if i % 2 == 1 else -LATERAL_OFFSET
    y_fwd = (i - 1) * 0.12  # 12cm forward per step
    footsteps.append((x_lat, y_fwd, i * STEP_TIME))

def zmp_ref(t_now, steps_list, step_time, ds_ratio):
    ds_duration = step_time * ds_ratio
    for i in range(len(steps_list) - 1):
        t0 = steps_list[i][2]
        t1 = steps_list[i + 1][2]
        if t0 <= t_now < t1:
            t_into = t_now - t0
            if t_into < (step_time - ds_duration):
                return steps_list[i][0], steps_list[i][1]
            else:
                alpha = (t_into - (step_time - ds_duration)) / ds_duration
                alpha = 0.5 - 0.5 * np.cos(np.pi * alpha)
                x = steps_list[i][0] + alpha * (steps_list[i + 1][0] - steps_list[i][0])
                y = steps_list[i][1] + alpha * (steps_list[i + 1][1] - steps_list[i][1])
                return x, y
    return steps_list[-1][0], steps_list[-1][1]

FOOT_HALF_WIDTH = 0.018   # half foot width [m]
FOOT_HALF_LENGTH = 0.030  # half foot length [m]

def support_bounds(t_now, steps_list, step_time, ds_ratio, half_w, half_l):
    ds_duration = step_time * ds_ratio
    for i in range(len(steps_list) - 1):
        t0 = steps_list[i][2]
        t1 = steps_list[i + 1][2]
        if t0 <= t_now < t1:
            t_into = t_now - t0
            if t_into < (step_time - ds_duration):
                cx, cy = steps_list[i][0], steps_list[i][1]
                return (cx - half_w, cx + half_w), (cy - half_l, cy + half_l)
            else:
                x0, y0 = steps_list[i][0], steps_list[i][1]
                x1, y1 = steps_list[i + 1][0], steps_list[i + 1][1]
                x_lo, x_hi = min(x0, x1) - half_w, max(x0, x1) + half_w
                y_lo, y_hi = min(y0, y1) - half_l, max(y0, y1) + half_l
                return (x_lo, x_hi), (y_lo, y_hi)
    cx, cy = steps_list[-1][0], steps_list[-1][1]
    return (cx - half_w, cx + half_w), (cy - half_l, cy + half_l)

# PART 2: Kajita 2003 Preview Controller Design
print("\n=== Designing Kajita Preview Controller ===")

A_tilde = np.block([
    [np.ones((1, 1)), C_zmp @ A],
    [np.zeros((3, 1)), A]
])
B_tilde = np.vstack([C_zmp @ B.reshape(-1, 1), B.reshape(-1, 1)])
E_tilde = np.vstack([-1.0, np.zeros((3, 1))])

Q_e = 1.0        # Penalty on ZMP tracking error
R_preview = 2e-3 # Penalty on jerk input rate
Q_tilde = np.diag([Q_e, 0.0, 0.0, 0.0])

def solve_dare(A_m, B_m, Q_m, R_m, max_iter=1000, tol=1e-12):
    P_m = Q_m.copy()
    for _ in range(max_iter):
        P_new = Q_m + A_m.T @ P_m @ A_m - A_m.T @ P_m @ B_m @ np.linalg.inv(R_m + B_m.T @ P_m @ B_m) @ B_m.T @ P_m @ A_m
        if np.max(np.abs(P_new - P_m)) < tol:
            break
        P_m = P_new
    return P_m

try:
    R_mat = np.array([[R_preview]])
    P_prev = solve_dare(A_tilde, B_tilde, Q_tilde, R_mat)
    K_prev = np.linalg.inv(R_mat + B_tilde.T @ P_prev @ B_tilde) @ B_tilde.T @ P_prev @ A_tilde
    
    K_I = K_prev[0, 0]
    K_x = K_prev[0, 1:]
    
    A_c = A_tilde - B_tilde @ K_prev
    
    PREVIEW_TIME = 1.2  # seconds
    N_p = int(PREVIEW_TIME / T)
    f_gains = np.zeros(N_p)
    
    X_tmp = P_prev @ E_tilde
    for j in range(N_p):
        f_gains[j] = (np.linalg.inv(R_mat + B_tilde.T @ P_prev @ B_tilde) @ B_tilde.T @ X_tmp).item()
        X_tmp = A_c.T @ X_tmp
        
    print(f"Kajita gains computed successfully!")
    print(f"K_I: {K_I:.4f}, K_x: {np.round(K_x, 4)}")
    print(f"Preview horizon: {N_p} steps ({PREVIEW_TIME}s)")
    use_lqr = True
except Exception as e:
    print(f"Preview Control computation failed: {e}")
    use_lqr = False

# PART 3: Simulation with Preview Control
print("\n=== Running Simulation ===")

steps = int((len(footsteps) - 1) * STEP_TIME / T)
t = np.linspace(0, steps * T, steps)

# Precompute reference ZMP trajectory for preview horizon lookahead
total_future_steps = steps + N_p + 100
t_extended = np.linspace(0, total_future_steps * T, total_future_steps)
zmp_ref_x_all = np.zeros(total_future_steps)
zmp_ref_y_all = np.zeros(total_future_steps)
for step_i in range(total_future_steps):
    rx, ry = zmp_ref(t_extended[step_i], footsteps, STEP_TIME, DS_RATIO)
    zmp_ref_x_all[step_i] = rx
    zmp_ref_y_all[step_i] = ry

sum_e_x = 0.0
sum_e_y = 0.0

x_state = np.array([0.0, 0.0, 0.0])  # [pos, vel, acc]
y_state = np.array([0.0, 0.0, 0.0])

x_list, y_list = [], []
x_ref_list, y_ref_list = [], []
zmp_x_list, zmp_y_list = [], []
u_x_list, u_y_list = [], []
zmp_violations = []
zmp_x_lo_list, zmp_x_hi_list = [], []
zmp_y_lo_list, zmp_y_hi_list = [], []

print("Starting simulation...")

for k in range(steps):
    x_ref_k = zmp_ref_x_all[k]
    y_ref_k = zmp_ref_y_all[k]
    zmp_x_bounds, zmp_y_bounds = support_bounds(t[k], footsteps, STEP_TIME, DS_RATIO, FOOT_HALF_WIDTH, FOOT_HALF_LENGTH)
    zmp_x_lo_list.append(zmp_x_bounds[0])
    zmp_x_hi_list.append(zmp_x_bounds[1])
    zmp_y_lo_list.append(zmp_y_bounds[0])
    zmp_y_hi_list.append(zmp_y_bounds[1])

    if use_lqr:
        zmp_actual_x = (C_zmp @ x_state).item()
        zmp_actual_y = (C_zmp @ y_state).item()

        sum_e_x += (zmp_actual_x - x_ref_k)
        sum_e_y += (zmp_actual_y - y_ref_k)

        future_ref_x = zmp_ref_x_all[k + 1 : k + 1 + N_p]
        future_ref_y = zmp_ref_y_all[k + 1 : k + 1 + N_p]

        u_x = -K_I * sum_e_x - (K_x @ x_state).item() - np.dot(f_gains, future_ref_x)
        u_y = -K_I * sum_e_y - (K_x @ y_state).item() - np.dot(f_gains, future_ref_y)
    else:
        u_x, u_y = 0.0, 0.0

    # Physical jerk bounds (100 m/s^3 is generous for preview dynamics)
    u_max = 100.0
    u_x = float(np.clip(u_x, -u_max, u_max))
    u_y = float(np.clip(u_y, -u_max, u_max))

    x_state = A @ x_state + B * u_x
    y_state = A @ y_state + B * u_y

    zmp_x = (C_zmp @ x_state).item()
    zmp_y = (C_zmp @ y_state).item()

    if zmp_x < zmp_x_bounds[0] or zmp_x > zmp_x_bounds[1]:
        zmp_violations.append((k * T, 'X', zmp_x))
    if zmp_y < zmp_y_bounds[0] or zmp_y > zmp_y_bounds[1]:
        zmp_violations.append((k * T, 'Y', zmp_y))

    x_list.append(x_state[0])
    y_list.append(y_state[0])
    x_ref_list.append(x_ref_k)
    y_ref_list.append(y_ref_k)
    zmp_x_list.append(zmp_x)
    zmp_y_list.append(zmp_y)
    u_x_list.append(u_x)
    u_y_list.append(u_y)

x_rmse = np.sqrt(np.mean((np.array(zmp_x_list) - np.array(x_ref_list)) ** 2))
y_rmse = np.sqrt(np.mean((np.array(zmp_y_list) - np.array(y_ref_list)) ** 2))
x_max_error = np.max(np.abs(np.array(zmp_x_list) - np.array(x_ref_list)))
y_max_error = np.max(np.abs(np.array(zmp_y_list) - np.array(y_ref_list)))

print(f"\n=== Performance Analysis ===")
print(f"Controller type: Kajita Preview Control")
print(f"X-direction ZMP RMSE: {x_rmse * 1000:.2f} mm")
print(f"Y-direction ZMP RMSE: {y_rmse * 1000:.2f} mm")
print(f"X-direction Max ZMP Error: {x_max_error * 1000:.2f} mm")
print(f"Y-direction Max ZMP Error: {y_max_error * 1000:.2f} mm")
print(f"ZMP violations: {len(zmp_violations)}")

import os
os.makedirs("graphs", exist_ok=True)

plt.figure(figsize=(16, 12))

plt.subplot(4, 2, 1)
plt.plot(t, np.array(x_list) * 1000, 'b-', linewidth=2, label='CoM X')
plt.title('X Center of Mass (CoM X)')
plt.xlabel('Time [s]')
plt.ylabel('Position [mm]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 2)
plt.plot(t, np.array(y_list) * 1000, 'b-', linewidth=2, label='CoM Y')
plt.title('Y Center of Mass (CoM Y)')
plt.xlabel('Time [s]')
plt.ylabel('Position [mm]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 3)
plt.plot(t, np.array(x_ref_list) * 1000, 'r--', linewidth=2, label='ZMP Ref X')
plt.plot(t, np.array(zmp_x_list) * 1000, 'g-', linewidth=2, label='ZMP Actual X')
plt.plot(t, np.array(zmp_x_lo_list) * 1000, 'r:', linewidth=2, alpha=0.7, label='Bounds')
plt.plot(t, np.array(zmp_x_hi_list) * 1000, 'r:', linewidth=2, alpha=0.7)
plt.title('ZMP X Tracking')
plt.xlabel('Time [s]')
plt.ylabel('ZMP [mm]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 4)
plt.plot(t, np.array(y_ref_list) * 1000, 'r--', linewidth=2, label='ZMP Ref Y')
plt.plot(t, np.array(zmp_y_list) * 1000, 'g-', linewidth=2, label='ZMP Actual Y')
plt.plot(t, np.array(zmp_y_lo_list) * 1000, 'r:', linewidth=2, alpha=0.7, label='Bounds')
plt.plot(t, np.array(zmp_y_hi_list) * 1000, 'r:', linewidth=2, alpha=0.7)
plt.title('ZMP Y Tracking')
plt.xlabel('Time [s]')
plt.ylabel('ZMP [mm]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 5)
plt.plot(t, u_x_list, 'm-', linewidth=1.5)
plt.title('Control Input X (Jerk)')
plt.xlabel('Time [s]')
plt.ylabel('Jerk [m/s³]')
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 6)
plt.plot(t, u_y_list, 'm-', linewidth=1.5)
plt.title('Control Input Y (Jerk)')
plt.xlabel('Time [s]')
plt.ylabel('Jerk [m/s³]')
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 7)
error_x = (np.array(zmp_x_list) - np.array(x_ref_list)) * 1000
plt.plot(t, error_x, 'r-', linewidth=1.5)
plt.title('X ZMP Tracking Error')
plt.xlabel('Time [s]')
plt.ylabel('Error [mm]')
plt.grid(True, alpha=0.3)

plt.subplot(4, 2, 8)
error_y = (np.array(zmp_y_list) - np.array(y_ref_list)) * 1000
plt.plot(t, error_y, 'r-', linewidth=1.5)
plt.title('Y ZMP Tracking Error')
plt.xlabel('Time [s]')
plt.ylabel('Error [mm]')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graphs/lqr_plot.png")
plt.show()

print("\nSimulation completed successfully!")