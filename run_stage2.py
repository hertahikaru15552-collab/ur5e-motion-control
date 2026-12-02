"""一键生成 Stage 2 的动力学验证、12 组仿真、图表和同步回放。"""
import argparse

from osc import CASES, OUT, build_model, dynamics_checks, simulate, write_records
from report_osc import save_plots, save_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-video", action="store_true", help="跳过 OpenGL 离屏视频渲染")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    scene_loaded = None
    for scene, controller in CASES:
        if scene != scene_loaded:
            model = build_model(scene)
            scene_loaded = scene
        if scene == "free_space":
            dynamics_checks(model)
        r = simulate(model, scene, controller)
        summary.append(r)
        print(f"{scene:14} {controller:13}  XY RMSE {r['xy_rmse_mm']:.3f} mm, "
              f"mean Fz {r['fz_mean_n']:.3f} N")
    write_records(OUT / "summary_osc.csv", summary)
    save_plots()
    if not args.skip_video:
        save_video()


if __name__ == "__main__":
    main()

