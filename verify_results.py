"""独立复算导出的实验数据：不调用控制器求解或实验生成函数。"""
from pathlib import Path

import mujoco as mj
import numpy as np

from tracking import load_model, prepare

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "straight"
AXES = {"normal": 0, "near": 0, "wrist": 1}
LAMBDAS = {"pinv": 0., "dls010": .01, "dls030": .03, "dls080": .08, "adls": .08}
ALL_CASES = {(p, m) for p in AXES for m in LAMBDAS}
close = np.testing.assert_allclose


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def vector(log, prefix, count):
    return np.stack([log[f"{prefix}_{i+1}"] for i in range(count)], axis=-1)


def rotation_vector(target, actual):
    """世界系 R_target R_actual^T 的旋转向量。"""
    quat, vec = np.empty(4), np.empty(3)
    mj.mju_mat2Quat(quat, (target @ actual.T).ravel())
    mj.mju_quat2Vel(vec, quat, 1.)
    return vec


def reference(t):
    u = np.clip(1 - abs(t/.8 - 1), 0, 1)
    x = -.05 * (6*u**5 - 15*u**4 + 10*u**3)
    v = -.05/.8 * 30*u**2*(1-u)**2 * np.sign(.8-t)
    return x, v


def check_circle():
    log = read(ROOT / "circle.csv")
    close(log["time_s"], np.arange(3000)*.002, atol=2e-12)
    delta = np.column_stack([log[f"target_{axis}_m"]-log[f"actual_{axis}_m"] for axis in "xyz"])
    close(log["error_mm"], 1000*np.linalg.norm(delta, axis=1))
    close(1000*delta[-1000:, 2].mean(), 8.3412, atol=.001)


def check_summary(model):
    summary = read(OUT / "summary.csv")
    assert len(summary) == 15 and set(zip(summary["posture"], summary["method"])) == ALL_CASES
    logs = {}
    tip = model.site("attachment_site").id
    for r in summary:
        p, method = r["posture"], r["method"]
        a = read(OUT / f"{p}_{method}.csv")
        logs[p, method] = a
        assert all(np.isfinite(a[k]).all() for k in a.dtype.names)
        close(a["time_s"], np.arange(1000)*.002, atol=1e-12)
        state = prepare(model, p)
        close(state.qacc, 0, atol=1e-9)
        origin = state.site(tip).xpos.copy()
        goal_rotation = state.site(tip).xmat.copy().reshape(3, 3)
        target = np.tile(origin, (len(a), 1))
        target[:, AXES[p]] += reference(a["time_s"])[0]
        close(vector(a, "target_m", 3), target, atol=2e-12, rtol=0)
        error = 1000*np.linalg.norm(target-vector(a, "actual_m", 3), axis=1)
        close(a["error_mm"], error, atol=2e-9)
        raw = vector(a, "raw_rad_s", 6)
        limited = vector(a, "limited_rad_s", 6)
        speed = np.max(abs(raw), axis=1)
        close(limited, raw/np.maximum(1, speed/1.5)[:, None], atol=2e-11)
        close(a["speed_limited"], speed > 1.5)
        # 用步首状态和当步积分后的位置参考重建执行器的当步输出。
        q = vector(a, "q_rad", 6)
        v = vector(a, "actual_rad_s", 6)
        qref = state.qpos.copy()
        torque = vector(a, "tau_nm", 6)
        replay_tau = np.empty_like(torque)
        replay_xyz = np.empty((len(a), 3))
        replay_angle = np.empty(len(a))
        replay_sigma = np.empty(len(a))
        jac = np.empty((6, 6))
        for i in range(len(a)):
            candidate = qref + .002*limited[i]
            qref = np.clip(candidate, *model.actuator_ctrlrange.T)
            assert bool(a["joint_clipped"][i]) == np.any(candidate != qref)
            state.qpos[:], state.qvel[:], state.ctrl[:] = q[i], v[i], qref
            mj.mj_forward(model, state)
            replay_tau[i] = state.qfrc_actuator
            replay_xyz[i] = state.site(tip).xpos
            actual_rotation = state.site(tip).xmat.reshape(3, 3)
            replay_angle[i] = np.rad2deg(np.linalg.norm(rotation_vector(goal_rotation, actual_rotation)))
            mj.mj_jacSite(model, state, jac[:3], jac[3:], tip)
            jac[3:] *= .30
            replay_sigma[i] = np.linalg.svd(jac, compute_uv=False)[-1]
            assert state.ncon == a["contacts"][i]
        close(torque, replay_tau, atol=8e-8)
        close(vector(a, "actual_m", 3), replay_xyz, atol=2e-11)
        close(a["orientation_deg"], replay_angle, atol=3e-9)
        close(a["sigma_min"], replay_sigma, atol=2e-11)
        ratio = np.max(abs(torque)/model.actuator_forcerange[:, 1], axis=1)
        close(a["tau_ratio_max"], ratio, atol=2e-12)
        checks = dict(damping=LAMBDAS[method], rmse_mm=np.sqrt(np.mean(error**2)),
                      max_error_mm=max(error), peak_raw_rad_s=max(speed),
                      peak_limited_rad_s=abs(limited).max(), peak_actual_rad_s=abs(v).max(),
                      limited_samples=np.count_nonzero(speed > 1.5),
                      clipped_samples=sum(a["joint_clipped"]), max_contacts=max(a["contacts"]),
                      min_sigma=min(a["sigma_min"]), max_orientation_deg=max(a["orientation_deg"]),
                      max_tau_ratio=max(ratio))
        assert set(checks) == set(summary.dtype.names)-{"posture", "method"}
        for k, val in checks.items():
            close(r[k], val, atol=2e-9)
        assert r["clipped_samples"] == r["max_contacts"] == 0 and r["max_tau_ratio"] < .2
    for k in logs["normal", "adls"].dtype.names:
        np.testing.assert_array_equal(logs["normal", "adls"][k], logs["normal", "pinv"][k])
    for p in ("near", "wrist"):
        assert not logs[p, "adls"]["speed_limited"].any()
    lookup = {(r["posture"], r["method"]): r for r in summary}
    assert lookup["near", "adls"]["rmse_mm"] < lookup["near", "dls080"]["rmse_mm"]
    assert lookup["wrist", "adls"]["rmse_mm"] < .6*lookup["wrist", "pinv"]["rmse_mm"]
    assert lookup["wrist", "pinv"]["limited_samples"] >= 200 and lookup["wrist", "pinv"]["peak_raw_rad_s"] > 3
    return logs


def check_reachability(model):
    rows = read(OUT / "reachability.csv")
    assert len(rows) == 303
    tip = model.site("attachment_site").id
    for p, axis in AXES.items():
        data = prepare(model, p)
        start = data.site(tip).xpos.copy()
        orientation = data.site(tip).xmat.copy().reshape(3, 3)
        group = rows[rows["posture"] == p]
        offsets = np.zeros((101, 3))
        offsets[:, axis] = np.linspace(0, -.05, 101)
        close(group["offset_x_m"], offsets[:, 0])
        close(group["offset_y_m"], offsets[:, 1])
        for r, offset in zip(group, offsets, strict=True):
            data.qpos[:] = vector(r, "q_rad", 6)
            mj.mj_forward(model, data)
            pos = np.linalg.norm(data.site(tip).xpos-start-offset)
            rot = np.linalg.norm(rotation_vector(orientation, data.site(tip).xmat.reshape(3, 3)))
            margin = np.minimum(data.qpos-model.jnt_range[:, 0], model.jnt_range[:, 1]-data.qpos).min()
            close([r["fk_error_m"], r["orientation_error_rad"], r["joint_margin_rad"]],
                  [pos, rot, margin], atol=2e-14)
            assert max(pos, rot) < 1e-8 and margin > 0 and r["contacts"] == data.ncon == 0


def check_jacobian(model):
    # 两个模型的首关节均绕原点处的世界 Z 轴旋转，可用刚体旋转直接给出真值。
    data = prepare(model, "normal")
    starts = {"two_link": np.array([.3, .2, 0.]), "ur5e": data.site("attachment_site").xpos.copy()}
    rows = read(OUT / "jacobian_check.csv")
    assert len(rows) == 8
    for robot, (x, y, _) in starts.items():
        group = rows[rows["robot"] == robot]
        close(group["delta_q_rad"], [.02, .01, .005, .0025])
        for r in group:
            h = r["delta_q_rad"]
            jac = 1000*h*np.array([-y, x, 0.])
            fk = 1000*np.array([x*(np.cos(h)-1)-y*np.sin(h), x*np.sin(h)+y*(np.cos(h)-1), 0.])
            for key, value in (("jac", jac), ("fk", fk)):
                close([r[f"{key}_{a}_mm"] for a in "xyz"], value, atol=1e-11)
            close(r["difference_mm"], np.linalg.norm(fk-jac), atol=1e-11)
        close(group["difference_mm"][:-1]/group["difference_mm"][1:], 4, rtol=.002)


def check_same_state(model, logs):
    rows = read(OUT / "same_state.csv")
    assert len(rows) == 10
    assert set(zip(rows["posture"], rows["method"])) == {(p,m) for p in ("near","wrist") for m in LAMBDAS}
    tip = model.site("attachment_site").id
    for row in rows:
        p, method = row["posture"], row["method"]
        log = logs[p, "pinv"]
        peak = abs(vector(log, "raw_rad_s", 6)).max(axis=1).argmax()
        r = log[peak]
        close(row["time_s"], r["time_s"], atol=1e-12)
        data = prepare(model, p)
        ori = data.site(tip).xmat.copy().reshape(3, 3)
        data.qpos[:] = vector(r, "q_rad", 6)
        mj.mj_forward(model, data)
        jac = np.empty((6, 6))
        mj.mj_jacSite(model, data, jac[:3], jac[3:], tip)
        jac[3:] *= .30
        e = vector(r, "target_m", 3)-data.site(tip).xpos
        v = np.r_[8*e, 2.4*rotation_vector(ori, data.site(tip).xmat.reshape(3,3))]
        v[AXES[p]] += reference(r["time_s"])[1]
        # 独立于生成端 SVD，按任务空间正规方程求解。
        gram = jac@jac.T
        s2, basis = np.linalg.eigh(gram)
        if method == "adls":
            penalty = (basis * (.08**2*np.maximum(0., 1.-s2/.10**2))) @ basis.T
        else:
            penalty = LAMBDAS[method]**2*np.eye(6)
        speed = jac.T @ np.linalg.solve(gram+penalty, v)
        close([row["sigma_min"], row["peak_raw_rad_s"], row["joint_speed_l2"], row["task_residual_scaled"]],
              [np.sqrt(s2[0]), abs(speed).max(), np.linalg.norm(speed), np.linalg.norm(jac@speed-v)], atol=1e-9)
        if method == "pinv":
            close(speed, vector(r, "raw_rad_s", 6), atol=1e-8)


if __name__ == "__main__":
    model = load_model()
    check_circle()
    logs = check_summary(model)
    check_reachability(model)
    check_jacobian(model)
    check_same_state(model, logs)
    print("PASS: circle (3000 samples), 15 runs (15000 steps), torques and summary, "
          "303 IK poses, 8 Jacobian checks, 10 fixed-state comparisons.")

