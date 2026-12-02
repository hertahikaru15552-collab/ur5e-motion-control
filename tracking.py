"""UR5e 笛卡尔速度控制和仿真。位姿与速度在步首采样，驱动力矩在该步推进后采样。"""
import csv
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "straight"
DT, LEG_TIME, HOLD_TIME = 0.002, 0.8, 0.4
TRAVEL_M, LENGTH_SCALE = 0.05, 0.30
KP_POSITION, KP_ORIENTATION, SPEED_LIMIT = 8.0, 8.0, 1.5
ELBOW_ANGLES = {"normal": 1.20, "near": 0.06}
TRACK_AXIS = {"normal": 0, "near": 0, "wrist": 1}
SIGMA_THRESHOLD, MAX_DAMPING = 0.10, 0.08
DAMPING = {"pinv": 0.0, "dls010": 0.010, "dls030": 0.030, "dls080": 0.080, "adls": MAX_DAMPING}
NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def load_model():
    spec = mj.MjSpec.from_file(str(ROOT / "mjctrl/universal_robots_ur5e/scene.xml"))
    for body in ("shoulder_link", "upper_arm_link", "forearm_link",
                 "wrist_1_link", "wrist_2_link", "wrist_3_link"):
        spec.body(body).gravcomp = 1.
    model = spec.compile()
    assert model.ngravcomp == 6
    model.opt.timestep = DT
    # 该 MJCF 的关节、自由度与位置执行器按相同顺序排列。
    for i, name in enumerate(NAMES):
        assert model.joint(name).qposadr[0] == model.joint(name).dofadr[0] == model.actuator(name).id == i
    return model


def initial_angles(posture):
    if posture == "wrist":
        return np.array([-np.pi/2, -1., 1.2, -np.pi/2+1.-1.2, -.08, 0.])
    elbow = ELBOW_ANGLES[posture]
    shoulder = -0.40 - elbow / 2
    return np.array([-np.pi/2, shoulder, elbow, -np.pi/2-shoulder-elbow, -np.pi/2, 0.])


def prepare(model, posture):
    data = mj.MjData(model)
    data.qpos[:] = data.ctrl[:] = initial_angles(posture)
    mj.mj_forward(model, data)
    return data


def line_reference(t):
    """沿指定世界坐标轴的负方向前进，再原路返回，返回后静止。两端速度和加速度均为零。"""
    if t >= 2 * LEG_TIME:
        return 0., 0.
    outbound = t < LEG_TIME
    u = t / LEG_TIME if outbound else (2 * LEG_TIME - t) / LEG_TIME
    s = u**3 * (10 - 15*u + 6*u*u)
    ds = 30*u*u*(1-u)**2 / LEG_TIME
    return -TRAVEL_M*s, -TRAVEL_M*ds if outbound else TRAVEL_M*ds


def site_jacobian(model, data, site):
    jac = np.empty((6, model.nv))
    mj.mj_jacSite(model, data, jac[:3], jac[3:], site)
    return jac


def world_rotation_error(target_quat, rotation_matrix):
    actual, inverse, delta = np.empty((3, 4))
    error = np.empty(3)
    mj.mju_mat2Quat(actual, rotation_matrix)
    mj.mju_negQuat(inverse, actual)
    mj.mju_mulQuat(delta, target_quat, inverse)
    mj.mju_quat2Vel(error, delta, 1.)
    return error


def write_records(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def inverse_gains(sv, method):
    if method in ("pinv", "adls"):
        gains = np.divide(1., sv, out=np.zeros_like(sv), where=sv > 1e-12*sv[0])
        if method == "adls":
            weak = sv < SIGMA_THRESHOLD
            s = sv[weak]
            lambda_sq = MAX_DAMPING**2 * (1 - (s/SIGMA_THRESHOLD)**2)
            gains[weak] = s / (s**2 + lambda_sq)
        return gains
    return sv / (sv**2 + DAMPING[method]**2)


def run_case(model, posture, method):
    data = prepare(model, posture)
    tip = model.site("attachment_site").id
    origin = data.site(tip).xpos.copy()
    target_quat = np.empty(4)
    mj.mju_mat2Quat(target_quat, data.site(tip).xmat)
    q_reference = data.qpos.copy()
    damping = DAMPING[method]
    duration = 2 * LEG_TIME + HOLD_TIME
    groups = {"target_m": 3, "actual_m": 3, "q_rad": 6, "raw_rad_s": 6,
              "limited_rad_s": 6, "actual_rad_s": 6}
    names = ["time_s", "error_mm", "orientation_deg", "sigma_min", "speed_limited",
             "joint_clipped", "contacts"]
    names += [f"{key}_{i+1}" for key, size in groups.items() for i in range(size)]
    names.extend([f"tau_nm_{i+1}" for i in range(6)] + ["tau_ratio_max"])
    torque_limits = model.actuator_forcerange[:, 1]
    axis = TRACK_AXIS[posture]
    trace = []
    for step in range(round(duration / DT)):
        t = step * DT
        mj.mj_forward(model, data)
        target = origin.copy()
        offset, velocity = line_reference(t)
        target[axis] += offset
        actual = data.site(tip).xpos
        error = target - actual
        angle_error = world_rotation_error(target_quat, data.site(tip).xmat)
        twist = np.r_[KP_POSITION * error, KP_ORIENTATION * angle_error]
        twist[axis] += velocity
        jac = site_jacobian(model, data, tip)
        # 令角速度对应等效线速度，对雅可比和任务指令施加相同的量纲缩放。
        jac[3:] *= LENGTH_SCALE
        twist[3:] *= LENGTH_SCALE
        u, sv, vt = np.linalg.svd(jac, full_matrices=False)
        gains = inverse_gains(sv, method)
        raw = vt.T @ (gains * (u.T @ twist))
        scale = max(1., np.abs(raw).max() / SPEED_LIMIT)
        limited = raw / scale
        candidate = q_reference + DT * limited
        q_reference = np.clip(candidate, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        sample = np.r_[t, 1000*np.linalg.norm(error), np.rad2deg(np.linalg.norm(angle_error)),
                           sv[-1], scale > 1., np.any(candidate != q_reference), data.ncon,
                           target, actual, data.qpos, raw, limited, data.qvel]
        data.ctrl[:] = q_reference
        mj.mj_step(model, data)
        torque = data.qfrc_actuator
        trace.append(np.r_[sample, torque, np.max(np.abs(torque) / torque_limits)])

    trace = np.array(trace)
    assert np.isfinite(trace).all()
    rows = {name: trace[:, i] for i, name in enumerate(names)}
    np.savetxt(OUT / f"{posture}_{method}.csv", trace, delimiter=",",
               header=",".join(names), comments="", fmt="%.12g")
    peak = lambda prefix: max(np.max(np.abs(rows[f"{prefix}_{i+1}"])) for i in range(6))
    return dict(posture=posture, method=method, damping=damping,
                rmse_mm=np.sqrt(np.mean(rows["error_mm"]**2)), max_error_mm=max(rows["error_mm"]),
                max_orientation_deg=max(rows["orientation_deg"]), min_sigma=min(rows["sigma_min"]),
                peak_raw_rad_s=peak("raw_rad_s"), peak_limited_rad_s=peak("limited_rad_s"),
                peak_actual_rad_s=peak("actual_rad_s"),
                limited_samples=int(sum(rows["speed_limited"])),
                clipped_samples=int(sum(rows["joint_clipped"])), max_contacts=int(max(rows["contacts"])),
                max_tau_ratio=max(rows["tau_ratio_max"]))

