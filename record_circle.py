"""基于 kevinzakka/mjctrl 的 diffik.py，记录 UR5e 的三圈仿真数据。"""

import csv
from pathlib import Path

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
SCENE = HERE / "mjctrl" / "universal_robots_ur5e" / "scene.xml"
CSV_PATH = HERE / "results" / "circle.csv"
STEP_S = 0.002
FREQUENCY_HZ = 0.5
RADIUS_M = 0.1
TURNS = 3


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = STEP_S
    for name in ("shoulder_link", "upper_arm_link", "forearm_link",
                 "wrist_1_link", "wrist_2_link", "wrist_3_link"):
        model.body_gravcomp[model.body(name).id] = 1.0

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    target_id = model.body("target").mocapid[0]
    tip_id = model.site("attachment_site").id
    joint_names = ("shoulder_pan", "shoulder_lift", "elbow",
                   "wrist_1", "wrist_2", "wrist_3")
    actuators = [model.actuator(name).id for name in joint_names]
    qpos_indices = [model.joint(name).qposadr[0] for name in joint_names]
    jac = np.zeros((6, model.nv))
    regularizer = 1e-4 * np.eye(6)
    tip_quat, inverse_quat, error_quat = np.zeros((3, 4))
    pose_error = np.zeros(6)
    steps = round(TURNS / FREQUENCY_HZ / STEP_S)

    CSV_PATH.parent.mkdir(exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "target_x_m", "target_y_m", "target_z_m",
                         "actual_x_m", "actual_y_m", "actual_z_m", "error_mm"])
        for _ in range(steps):
            # 1. 设置当前目标。Z 坐标和姿态沿用场景的初始设置。
            t = data.time
            phase = 2 * np.pi * FREQUENCY_HZ * t
            data.mocap_pos[target_id, :2] = (
                0.5 + RADIUS_M * np.cos(phase), RADIUS_M * np.sin(phase)
            )

            # 2. 用当前关节状态刷新末端位姿，再对同一时刻的目标与实际位置采样。
            # mj_forward 不推进时间。mj_step 放在记录和下发指令之后。
            mujoco.mj_forward(model, data)
            target = data.mocap_pos[target_id]
            actual = data.site(tip_id).xpos
            pose_error[:3] = target - actual
            error_mm = 1000 * np.linalg.norm(pose_error[:3])
            writer.writerow([t, *target, *actual, error_mm])

            # 3. 沿用原例的姿态误差和阻尼逆解，生成六个关节的位置指令。
            mujoco.mju_mat2Quat(tip_quat, data.site(tip_id).xmat)
            mujoco.mju_negQuat(inverse_quat, tip_quat)
            mujoco.mju_mulQuat(error_quat, data.mocap_quat[target_id], inverse_quat)
            mujoco.mju_quat2Vel(pose_error[3:], error_quat, 1.0)
            mujoco.mj_jacSite(model, data, jac[:3], jac[3:], tip_id)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + regularizer, pose_error)
            q_command = data.qpos.copy()
            # 1.0 是原例的逆解积分参数，物理仿真每步仍为 0.002 s。
            mujoco.mj_integratePos(model, q_command, dq, 1.0)
            np.clip(q_command, *model.jnt_range.T, out=q_command)
            data.ctrl[actuators] = q_command[qpos_indices]
            mujoco.mj_step(model, data)

    print(f"{CSV_PATH}\n{steps} samples, {TURNS} turns, dt = {STEP_S} s")


if __name__ == "__main__":
    main()
