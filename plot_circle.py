"""只读取 CSV，随时可以单独重新画图。"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"


def main():
    rows = np.genfromtxt(RESULTS / "circle.csv", delimiter=",", names=True)
    t = rows["time_s"]
    target = np.column_stack([rows[f"target_{axis}_m"] for axis in "xyz"])
    actual = np.column_stack([rows[f"actual_{axis}_m"] for axis in "xyz"])
    err_mm = 1000 * np.linalg.norm(target - actual, axis=1)
    np.testing.assert_allclose(err_mm, rows["error_mm"])

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "font.size": 11})
    blue, orange = "#126B89", "#B05117"
    fig, ax = plt.subplots(figsize=(7.0, 5.4), layout="constrained")
    ax.plot(target[:, 0], target[:, 1], "--", color=orange, lw=2, label="目标轨迹")
    ax.plot(actual[:, 0], actual[:, 1], color=blue, lw=1.6, label="实际轨迹")
    ax.scatter(*target[0, :2], marker="x", s=64, color=orange, label="目标起点", zorder=4)
    ax.scatter(*actual[0, :2], facecolors="white", edgecolors=blue, s=52,
               label="末端起点", zorder=4)
    # 用线段连接同一时刻的两个点，便于看出沿圆周方向的跟踪偏差。
    i = 3 * len(t) // 4
    pair = np.vstack([target[i, :2], actual[i, :2]])
    ax.plot(pair[:, 0], pair[:, 1], "o-", color="#403A50", lw=1.3, ms=4,
            label=f"{t[i]:.2f} s 的两点", zorder=3)
    ax.set(xlabel="世界坐标 X（m）", ylabel="世界坐标 Y（m）",
           title="UR5e 末端画圆  |  XY 平面")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(RESULTS / "trajectory_xy.png", dpi=155)
    plt.close(fig)

    # 同一份数据，全程图保留起步误差，局部图放大后段的波动。
    tail = slice(2 * len(t) // 3, None)
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.2), layout="constrained")
    for ax, window, title in zip(axes, (slice(None), tail),
                                 ("全程", "末段放大（最后三分之一）")):
        ax.plot(t[window], err_mm[window], color=blue, lw=1.7)
        ax.set(ylabel="位置误差（mm）", title=title)
        ax.grid(alpha=0.22)
    axes[1].set_xlabel("仿真时间（s）")
    fig.suptitle("目标点与实际末端的三维距离")
    fig.savefig(RESULTS / "position_error.png", dpi=155)
    plt.close(fig)
    print(f"3D position RMSE: {np.sqrt(np.mean(err_mm**2)):.3f} mm")
    print(f"Last third RMSE: {np.sqrt(np.mean(err_mm[tail]**2)):.3f} mm")
    print(f"Maximum 3D error: {err_mm.max():.3f} mm")


if __name__ == "__main__":
    main()
