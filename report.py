"""从逐步记录生成对照图和 MP4。图与视频均使用同一份轨迹 CSV。"""
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from tracking import (DAMPING, DT, TRACK_AXIS, inverse_gains, KP_ORIENTATION, KP_POSITION, LENGTH_SCALE,
                      OUT, SPEED_LIMIT, line_reference, prepare, site_jacobian,
                      world_rotation_error, write_records)

COLORS = {"pinv": "#172f40", "dls010": "#188477", "dls030": "#c87a0d", "dls080": "#8f6ba8", "adls": "#d62732"}


def trace(posture, method):
    return np.genfromtxt(OUT / f"{posture}_{method}.csv", delimiter=",", names=True)


def columns(data, prefix, count):
    return np.stack([data[f"{prefix}_{i+1}"] for i in range(count)], axis=-1)


def compare_at_same_state(model):
    """取近奇异伪逆运行的峰值指令时刻，锁定同一 J 和末端速度指令。"""
    results = []
    for posture in ("near", "wrist"):
        log = trace(posture, "pinv")
        idx = np.abs(columns(log, "raw_rad_s", 6)).max(axis=1).argmax()
        row = log[idx]
        data = prepare(model, posture)
        tip = model.site("attachment_site").id
        target_quat = np.empty(4)
        mj.mju_mat2Quat(target_quat, data.site(tip).xmat)
        data.qpos[:] = columns(row, "q_rad", 6)
        mj.mj_forward(model, data)
        jac = site_jacobian(model, data, tip)
        jac[3:] *= LENGTH_SCALE
        pos_error = columns(row, "target_m", 3) - data.site(tip).xpos
        rot_error = world_rotation_error(target_quat, data.site(tip).xmat)
        twist = np.r_[KP_POSITION*pos_error, LENGTH_SCALE*KP_ORIENTATION*rot_error]
        twist[TRACK_AXIS[posture]] += line_reference(float(row["time_s"]))[1]
        u, sv, vt = np.linalg.svd(jac, full_matrices=False)
        for method in DAMPING:
            speed = vt.T @ (inverse_gains(sv, method) * (u.T @ twist))
            if method == "pinv":
                np.testing.assert_allclose(speed, columns(row, "raw_rad_s", 6), atol=1e-8)
            results.append(dict(posture=posture, method=method, time_s=row["time_s"], sigma_min=sv[-1],
                                peak_raw_rad_s=abs(speed).max(), joint_speed_l2=np.linalg.norm(speed),
                                task_residual_scaled=np.linalg.norm(jac@speed-twist)))
    write_records(OUT / "same_state.csv", results)


def save_plots():
    fig, axes = plt.subplots(3, 3, figsize=(15, 8.3), sharex=True, layout="constrained")
    for col, posture in enumerate(TRACK_AXIS):
        for method in DAMPING:
            data = trace(posture, method)
            raw_peak = abs(columns(data, "raw_rad_s", 6)).max(axis=1)
            for ax, y in zip(axes[:, col], (data["error_mm"], raw_peak, data["sigma_min"])):
                ax.plot(data["time_s"], y, label=method, color=COLORS[method], lw=2 if method in ("pinv", "adls") else 1.3,
                        ls="--" if method == "adls" else "-")
                ax.grid(alpha=.16)
            if posture != "normal" and method == "pinv":
                idx = np.argmin(data["sigma_min"])
                for ax in axes[:, col]:
                    ax.axvline(data["time_s"][idx], color="#777777", ls=":", lw=1)
                axes[2, col].scatter(data["time_s"][idx], data["sigma_min"][idx], s=23, color=COLORS[method])
        axes[0, col].set_title({"normal": "Bent elbow (normal)", "near": "Near elbow extension (near)",
                                "wrist": "Near wrist singularity (wrist)"}[posture])
        axes[1, col].axhline(SPEED_LIMIT, color="#888888", ls="--", lw=1)
        axes[2, col].set_xlabel("Simulation time (s)")
    for r, label in enumerate(("3D position error (mm)", "Peak raw joint command (rad/s)", "Minimum singular value (scaled J)")):
        axes[r, 0].set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle("UR5e straight-line tracking | independent y-axes by column")
    fig.savefig(OUT / "solver_comparison.png", dpi=160)
    plt.close(fig)

    data = trace("near", "pinv")
    t = data["time_s"]
    target, actual = columns(data, "target_m", 3), columns(data, "actual_m", 3)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True, layout="constrained")
    axes[0].plot(t, 1000*(target[:, 0]-target[0, 0]), "--", color="#bf6925", label="Target")
    axes[0].plot(t, 1000*(actual[:, 0]-target[0, 0]), color="#126d81", label="Actual")
    axes[0].set_ylabel("X displacement (mm)")
    axes[0].legend()
    for i, axis in enumerate("XYZ"):
        axes[1].plot(t, 1000*(target[:, i]-actual[:, i]), label=axis)
    axes[1].set_ylabel("Axis error (mm)")
    axes[1].legend(ncol=3)
    for i in range(6):
        axes[2].plot(t, data[f"actual_rad_s_{i+1}"], label=f"J{i+1}")
    axes[2].set(xlabel="Simulation time (s)", ylabel="Actual joint speed (rad/s)")
    axes[2].legend(ncol=6, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle("Near extension | pseudoinverse | motion along world X")
    fig.savefig(OUT / "straight_tracking.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7), sharex=True, layout="constrained")
    for method in ("pinv", "adls"):
        log = trace("wrist", method)
        t = log["time_s"]
        y0 = log["target_m_2"][0]
        if method == "pinv":
            axes[0].plot(t, 1000*(log["target_m_2"]-y0), ":", color="#438c7c", label="Target")
        axes[0].plot(t, 1000*(log["actual_m_2"]-y0), color=COLORS[method], label=method)
        axes[1].plot(t, log["orientation_deg"], color=COLORS[method], label=method)
        for joint, style in ((4, "-"), (6, "--")):
            axes[2].plot(t, log[f"actual_rad_s_{joint}"], style, color=COLORS[method],
                         label=f"{method} J{joint}")
    fig.suptitle("Near wrist singularity | motion along world Y")
    for ax, label in zip(axes, ("Y displacement (mm)", "Rotation error (deg)", "Actual joint speed (rad/s)")):
        ax.set_ylabel(label)
        ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=.18)
    axes[2].set_xlabel("Simulation time (s)")
    fig.savefig(OUT / "wrist_tracking.png", dpi=160)
    plt.close(fig)


def save_video(model):
    """以日志中的关节角回放，三栏同步；50 帧、25 fps、2 秒仿真。"""
    poses = list(TRACK_AXIS)
    logs = [trace(p, "pinv") for p in poses]
    states = [prepare(model, p) for p in poses]
    target_id = model.body("target").mocapid[0]
    tip = model.site("attachment_site").id
    cam = mj.MjvCamera()
    cam.lookat[:] = [.43, .08, .24]
    cam.distance, cam.azimuth, cam.elevation = 1.52, 104, -16
    width, height = 448, 304
    fps = 25
    video = imageio_ffmpeg.write_frames(str(OUT / "ur5e_demo.mp4"), (len(poses)*width, height+48),
                                         fps=fps, codec="libx264", output_params=["-crf", "20"])
    video.send(None)
    try:
        with mj.Renderer(model, height=height, width=width) as renderer:
            for idx in range(0, len(logs[0]), round(1/(fps*DT))):
                frame = Image.new("RGB", (len(poses)*width, height+48), "#142533")
                draw = ImageDraw.Draw(frame)
                for i, (data, log) in enumerate(zip(states, logs)):
                    row = log[idx]
                    data.qpos[:] = columns(row, "q_rad", 6)
                    data.mocap_pos[target_id] = columns(row, "target_m", 3)
                    # 目标姿态始终为初始末端姿态。
                    if idx == 0:
                        mj.mju_mat2Quat(data.mocap_quat[target_id], data.site(tip).xmat)
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    frame.paste(Image.fromarray(renderer.render()), (i*width, 0))
                    draw.text((i*width+12, height+5),
                              f"{poses[i].upper()}   |   pseudoinverse   |   t = {row['time_s']:.2f} s",
                              fill="white")
                    draw.text((i*width+12, height+25),
                              f"3D error: {row['error_mm']:.2f} mm    sigma_min: {row['sigma_min']:.4f}",
                              fill="#ace2de")
                video.send(frame.tobytes())
    finally:
        video.close()

