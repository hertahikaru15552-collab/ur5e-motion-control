"""根据 Stage 2 逐步 CSV 绘图。视频用关节角回放，HUD 使用该步接触力和位置误差。"""
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from osc import CONTROLLERS, OUT, TABLES, build_model, case_name, initial_data

COLORS = {"stiff_osc": "#b54a28", "impedance": "#816690", "hybrid_force": "#007d78"}
SCENE_LABELS = {"flat_nom": "Nominal surface", "flat_high5mm": "Surface +5 mm", "tilt_3deg": "Surface tilted 3°"}
LABELS = {"stiff_osc": "Stiff position", "impedance": "Compliant impedance", "hybrid_force": "Hybrid force"}


def load(scene, controller):
    return np.genfromtxt(OUT / (case_name(scene, controller)+".csv"), names=True, delimiter=",")


def vector(a, key, n):
    return np.stack([a[f"{key}_{i+1}"] for i in range(n)], axis=-1)


def finish(fig, filename):
    for ax in fig.axes:
        ax.grid(alpha=.16)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def save_plots():
    a = load("free_space", "osc")
    t = a["time_s"]
    ref, act = vector(a, "target_m", 3), vector(a, "actual_m", 3)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    axes[0].plot(act[:, 0], act[:, 1], color="#067374", lw=2.8, label="Measured")
    axes[0].plot(ref[:, 0], ref[:, 1], "--", color="#eb9144", label="Reference")
    axes[0].set(aspect="equal", xlabel="World X (m)", ylabel="World Y (m)", title="XY trajectory")
    axes[0].legend(fontsize=8)
    axes[1].plot(t, 1000*(ref-act))
    axes[1].set(xlabel="Simulation time (s)", ylabel="Reference − measured (mm)", title="Cartesian tracking error")
    axes[1].legend(list("XYZ"), ncol=3, fontsize=8)
    axes[2].plot(t, vector(a, "tau_cmd_nm", 6))
    axes[2].set(xlabel="Simulation time (s)", ylabel="Joint torque (N·m)", title="Six torque commands")
    axes[2].legend([f"J{k+1}" for k in range(6)], ncol=3, fontsize=8)
    fig.suptitle("Free-space operational space control   |   One revolution in 3 s")
    finish(fig, "osc_free_space.png")

    fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True, sharey="row", layout="constrained")
    for col, scene in enumerate(TABLES):
        for controller in CONTROLLERS:
            a = load(scene, controller)
            t = a["time_s"]
            z_mm = 1000*(a["actual_m_3"]-a["target_m_3"][0])
            for ax, y in zip(axes[:, col], (a["fz_n"], a["xy_error_mm"], z_mm)):
                ax.plot(t, y, color=COLORS[controller], lw=1.5, label=LABELS[controller])
        axes[0, col].axhline(10., ls="--", color="#40515e", lw=1, label="10 N reference")
        axes[0, col].set_title(SCENE_LABELS[scene])
        axes[2, col].set_xlabel("Simulation time (s)")
        for ax in axes[:, col]:
            ax.axvspan(0, 1, color="#637685", alpha=.09)
            ax.set_xlim(0, 4)
    for ax, title in zip(axes[:, 0], ("World Z force (N)", "XY error (mm)", "Height relative to start (mm)")):
        ax.set_ylabel(title)
    fig.suptitle("Contact wiping   |   Shading marks preload; metrics use 1–4 s")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    finish(fig, "osc_contact_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6), layout="constrained")
    for scene, name, color in (("fric_no_comp", "No compensation", "#af552d"),
                               ("fric_comp", "Tangential feedforward", "#057678")):
        a = load(scene, "hybrid_force")
        axes[0].plot(a["time_s"], a["xy_error_mm"], label=name, lw=1.5, color=color)
        # 把高速接触微跳动放大到一段可读的时间窗口。
        sl = (a["time_s"] >= 2.4) & (a["time_s"] <= 2.56)
        axes[1].plot(a["time_s"][sl], a["fz_n"][sl], ".-", markersize=3, lw=1, color=color)
    axes[0].axvspan(0, 1, alpha=.09, color="#637685")
    axes[0].set(ylabel="XY error (mm)", xlabel="Simulation time (s)", title="Full run")
    axes[0].legend()
    axes[1].axhline(10., color="#666666", ls="--", lw=1)
    axes[1].set(ylabel="World Z force (N)", xlabel="Simulation time (s)", title="Force detail   |   2.40–2.56 s")
    fig.suptitle("Dry sliding friction   |   μ = 0.15")
    finish(fig, "osc_friction_ablation.png")


def save_video():
    scene = "tilt_3deg"
    methods = ("stiff_osc", "hybrid_force")
    logs = [load(scene, c) for c in methods]
    model = build_model(scene)
    data = initial_data(model)
    cam = mj.MjvCamera()
    cam.lookat[:] = [.37, .11, .38]
    cam.distance, cam.azimuth, cam.elevation = 1.42, 103, -20
    width, height, footer = 512, 320, 96
    font = ImageFont.truetype(findfont("DejaVu Sans"), 16)
    small = ImageFont.truetype(findfont("DejaVu Sans"), 14)
    video = imageio_ffmpeg.write_frames(str(OUT/"ur5e_osc_demo.mp4"), (2*width, height+footer),
                                         fps=25, codec="libx264", output_params=["-crf", "20"])
    video.send(None)
    try:
        with mj.Renderer(model, height=height, width=width) as renderer:
            for i in range(0, len(logs[0]), 20):
                frame = Image.new("RGB", (2*width, height+footer), "#172631")
                draw = ImageDraw.Draw(frame)
                for j, (controller, log) in enumerate(zip(methods, logs)):
                    r = log[i]
                    data.qpos[:] = vector(r, "q_rad", 6)
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    left = j*width
                    frame.paste(Image.fromarray(renderer.render()), (left, 0))
                    draw.text((left+13, height+6), LABELS[controller] + "   |   3° tilted surface",
                              fill="white", font=font)
                    status = "contact" if r["fz_n"]>.5 else "below contact threshold"
                    draw.text((left+13, height+32), f"t {r['time_s']:.2f} s     XY error {r['xy_error_mm']:.2f} mm",
                              fill="#d5e6ec", font=small)
                    draw.text((left+13, height+57), f"Fz {r['fz_n']:5.1f} N   /   target 10 N     {status}",
                              fill="#ffd39f" if j==0 else "#a1dfcd", font=small)
                video.send(frame.tobytes())
    finally:
        video.close()

