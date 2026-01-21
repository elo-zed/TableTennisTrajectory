import numpy as np

# 叉乘矩阵
def skew(w):
    """ [w]_x such that [w]_x v = w × v """
    wx, wy, wz = w
    return np.array([
        [0,   -wz,  wy],
        [wz,   0,  -wx],
        [-wy, wx,   0]
    ])

# 相机投影（针孔模型）
def project_point(K, R, t, p_world):
    """
    p_world: (3,)
    return: (2,) pixel
    """
    X = R @ p_world + t          # camera coordinates
    x, y, z = X

    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    return np.array([u, v]), X

# 投影 Jacobian ∂π/∂X
def projection_jacobian(K, X):
    fx, fy = K[0, 0], K[1, 1]
    x, y, z = X

    J = np.array([
        [fx / z,       0, -fx * x / (z * z)],
        [0,       fy / z, -fy * y / (z * z)]
    ])
    return J


### 状态转移（Prediction）
# 加速度模型
def acceleration(v, omega, g, k_d, k_m, eps=1e-6):
    """
    v, omega: (3,)
    """
    speed = max(np.linalg.norm(v), eps)

    a_drag = -k_d * speed * v
    a_magnus = k_m * np.cross(omega, v)

    return g + a_drag + a_magnus

# 状态转移函数 f(x)
def state_transition(x, dt, params):
    """
    x: (9,) = [p, v, omega]
    """
    p = x[0:3]
    v = x[3:6]
    omega = x[6:9]

    g     = params["g"]
    k_d   = params["k_d"]
    k_m   = params["k_m"]
    k_w   = params["k_w"]

    a = acceleration(v, omega, g, k_d, k_m)

    p_next = p + v * dt
    v_next = v + a * dt
    omega_next = (1.0 - k_w * dt) * omega

    return np.hstack([p_next, v_next, omega_next])

# 状态转移 Jacobian F
def state_transition_jacobian(x, dt, params, eps=1e-6):
    p = x[0:3]
    v = x[3:6]
    omega = x[6:9]

    k_d = params["k_d"]
    k_m = params["k_m"]
    k_w = params["k_w"]

    speed = max(np.linalg.norm(v), eps)
    I3 = np.eye(3)

    # ∂a/∂v
    Av = -k_d * (
        np.outer(v, v) / speed +
        speed * I3
    ) + k_m * skew(omega)

    # ∂a/∂omega
    Aomega = -k_m * skew(v)

    F = np.zeros((9, 9))

    # position
    F[0:3, 0:3] = I3
    F[0:3, 3:6] = I3 * dt

    # velocity
    F[3:6, 3:6] = I3 + Av * dt
    F[3:6, 6:9] = Aomega * dt

    # omega
    F[6:9, 6:9] = (1.0 - k_w * dt) * I3

    return F

## 观测模型（Update）
# 观测函数 h(x)
def observation_model(x, cam):
    """
    cam: dict with K, R, t
    """
    p = x[0:3]
    z, X_cam = project_point(cam["K"], cam["R"], cam["t"], p)
    return z, X_cam

# 观测 Jacobian H
def observation_jacobian(x, cam):
    p = x[0:3]

    K = cam["K"]
    R = cam["R"]
    t = cam["t"]

    _, X_cam = project_point(K, R, t, p)
    J_proj = projection_jacobian(K, X_cam)

    H = np.zeros((2, 9))
    H[:, 0:3] = J_proj @ R   # only position affects observation

    return H
# EKF 单步（Prediction + Update）

def ekf_step(x, P, z, dt, params, cam, Q, R):
    """
    One EKF step with one observation (from cam A or B)
    """

    # ---- prediction ----
    x_pred = state_transition(x, dt, params)
    F = state_transition_jacobian(x, dt, params)
    P_pred = F @ P @ F.T + Q

    # ---- update ----
    z_pred, _ = observation_model(x_pred, cam)
    H = observation_jacobian(x_pred, cam)

    y = z - z_pred
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)

    x_new = x_pred + K @ y
    P_new = (np.eye(9) - K @ H) @ P_pred

    return x_new, P_new

## 初始值
import numpy as np

# 假设初始位置、速度和角速度为零
x_init = np.zeros(9)

# 协方差矩阵 P: 位置 (p), 速度 (v), 角速度 (omega)
# 假设位置的初始不确定性较小，速度和角速度的不确定性稍大
P_init = np.zeros((9, 9))
P_init[0:3, 0:3] = np.eye(3) * 1e-2  # 位置的不确定性较小
P_init[3:6, 3:6] = np.eye(3) * 1e-1  # 速度的不确定性稍大
P_init[6:9, 6:9] = np.eye(3) * 1e-1  # 角速度的不确定性稍大

# 过程噪声协方差 Q
Q_init = np.eye(9) * 1e-5  # 小的过程噪声

# 观测噪声协方差 R
R_init = np.eye(2) * 1e-2  # 假设观测噪声较小

# 物理参数 (假设值，根据实际情况调整)
params = {
    "g": np.array([0, 0, -9.81]),  # 重力加速度
    "k_d": 0.5,  # 空气阻尼系数
    "k_m": 0.1,  # 马格努斯效应系数
    "k_w": 0.05  # 角速度衰减系数
}

# 相机参数 (假设值，根据实际情况调整)
cam = {
    "K": np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]]),  # 内参矩阵
    "R": np.eye(3),  # 相机旋转矩阵 (单位矩阵)
    "t": np.zeros(3)  # 相机平移向量
}


# RTS 能用“未来弯曲”反推过去的旋转
def rts_smoother(xs, Ps, x_preds, P_preds, Fs):
    """
    RTS smoother

    xs, Ps: filtered results from EKF (length N)
    x_preds, P_preds: predicted states (length N)
    Fs: state transition Jacobians (length N-1)
    """
    N = len(xs)

    xs_s = [None] * N
    Ps_s = [None] * N

    xs_s[-1] = xs[-1]
    Ps_s[-1] = Ps[-1]

    for k in range(N - 2, -1, -1):
        Pk = Ps[k]
        Pk_pred = P_preds[k + 1]
        Fk = Fs[k]

        Gk = Pk @ Fk.T @ np.linalg.inv(Pk_pred)

        xs_s[k] = xs[k] + Gk @ (xs_s[k + 1] - x_preds[k + 1])
        Ps_s[k] = Pk + Gk @ (Ps_s[k + 1] - Pk_pred) @ Gk.T

    return xs_s, Ps_s
