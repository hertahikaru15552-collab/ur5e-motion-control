"""独立的运动学检查：局部位移预测与整条目标线段的可达性。"""
import mujoco as mj
import numpy as np

from tracking import (TRACK_AXIS, OUT, TRAVEL_M, initial_angles, prepare,
                      site_jacobian, write_records, world_rotation_error)


def two_link_fk(q):
    a, b = q
    return np.array([0.3*np.cos(a) + 0.2*np.cos(a+b), 0.3*np.sin(a) + 0.2*np.sin(a+b)])


def displacement_checks(model):
    q = np.array([0., np.pi/2])
    x, y = two_link_fk(q)
    # 与本地 C++ 的 jacobian(q) 第一列相同：肩轴转动，整条机械臂绕原点旋转。
    column = np.array([-y, x])
    data = prepare(model, "normal")
    tip = model.site("attachment_site").id
    start = data.site(tip).xpos.copy()
    ur_column = site_jacobian(model, data, tip)[:3, 0]
    initial = data.qpos.copy()
    records = []
    for h in (0.02, 0.01, 0.005, 0.0025):
        data.qpos[:] = initial
        data.qpos[0] += h
        mj.mj_forward(model, data)
        cases = [("two_link", np.r_[h*column, 0.], np.r_[two_link_fk(q+[h, 0])-two_link_fk(q), 0.]),
                 ("ur5e", h*ur_column, data.site(tip).xpos-start)]
        for robot, pred, exact in cases:
            row = dict(robot=robot, delta_q_rad=h)
            for label, displacement in (("jac", pred), ("fk", exact)):
                row.update({f"{label}_{axis}_mm": 1000*value for axis, value in zip("xyz", displacement)})
            row["difference_mm"] = 1000*np.linalg.norm(pred-exact)
            records.append(row)
    write_records(OUT / "jacobian_check.csv", records)
    for robot in ("two_link", "ur5e"):
        errors = np.array([r["difference_mm"] for r in records if r["robot"] == robot])
        assert np.allclose(errors[:-1]/errors[1:], 4., rtol=.002)


def move_wrist_to(model, data, tip, target, quat):
    """以前一采样点为初值，用六维位姿残差做高斯–牛顿迭代。"""
    for _ in range(60):
        mj.mj_forward(model, data)
        error = np.r_[target-data.site(tip).xpos,
                      world_rotation_error(quat, data.site(tip).xmat)]
        if np.linalg.norm(error) < 1e-12:
            return
        jac = site_jacobian(model, data, tip)
        delta = np.linalg.lstsq(jac, error, rcond=1e-12)[0]
        data.qpos[:] += delta / max(1., abs(delta).max() / .15)
    raise RuntimeError(f"Wrist IK did not converge at {target}")


def reachability(model):
    """肘部工况用平面解析逆解，腕部工况用六维数值逆解，再逐点核验。"""
    tip = model.site("attachment_site").id
    results = []
    a, b = .425, .392  # UR5e 上臂和前臂在运动平面内的有效长度，取自 MJCF。
    for posture, axis in TRACK_AXIS.items():
        q0 = initial_angles(posture)
        data = prepare(model, posture)
        origin = data.site(tip).xpos.copy()
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, data.site(tip).xmat)
        theta, elbow = q0[1:3]
        start_x = a*np.cos(theta) + b*np.cos(theta+elbow)
        planar_y = a*np.sin(theta) + b*np.sin(theta+elbow)
        for travel in np.linspace(0, -TRAVEL_M, 101):
            offset = np.zeros(3)
            offset[axis] = travel
            if posture == "wrist":
                move_wrist_to(model, data, tip, origin + offset, quat)
            else:
                planar_x = start_x + travel
                c = (planar_x**2+planar_y**2-a*a-b*b)/(2*a*b)
                assert -1 <= c <= 1
                elbow = np.arccos(c)
                shoulder = np.arctan2(planar_y, planar_x) - np.arctan2(b*np.sin(elbow), a+b*c)
                data.qpos[:] = q0
                data.qpos[1:4] = shoulder, elbow, sum(q0[1:4])-shoulder-elbow
                mj.mj_forward(model, data)
            position_error = np.linalg.norm(data.site(tip).xpos-origin-offset)
            rotation_error = np.linalg.norm(world_rotation_error(quat, data.site(tip).xmat))
            joint_margin = np.minimum(data.qpos-model.jnt_range[:, 0], model.jnt_range[:, 1]-data.qpos).min()
            assert position_error < 1e-8 and rotation_error < 1e-8 and joint_margin > 0 and data.ncon == 0
            results.append(dict(posture=posture, offset_x_m=offset[0], offset_y_m=offset[1], fk_error_m=position_error,
                                orientation_error_rad=rotation_error, joint_margin_rad=joint_margin,
                                contacts=data.ncon, **{f"q_rad_{i+1}": q for i, q in enumerate(data.qpos)}))
    write_records(OUT / "reachability.csv", results)

