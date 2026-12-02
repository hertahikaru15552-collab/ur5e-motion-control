"""整套实验的入口。--skip-circle 可保留交付包内的第一步快照。"""
import argparse

import numpy as np

import kinematics
import plot_circle
import record_circle
import report
import tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-circle", action="store_true", help="跳过画圆基线，只更新直线实验")
    parser.add_argument("--skip-video", action="store_true", help="跳过需要 OpenGL 的视频渲染")
    options = parser.parse_args()
    if not options.skip_circle:
        record_circle.main()
        plot_circle.main()
    tracking.OUT.mkdir(parents=True, exist_ok=True)
    model = tracking.load_model()
    for posture in tracking.TRACK_AXIS:
        np.testing.assert_allclose(tracking.prepare(model, posture).qacc, 0, atol=1e-9)
    kinematics.displacement_checks(model)
    kinematics.reachability(model)
    summary = []
    for posture in tracking.TRACK_AXIS:
        for method in tracking.DAMPING:
            row = tracking.run_case(model, posture, method)
            summary.append(row)
            print(f"{posture:6} {method:7} RMSE={row['rmse_mm']:.3f} mm; "
                  f"peak raw={row['peak_raw_rad_s']:.3f} rad/s")
    tracking.write_records(tracking.OUT / "summary.csv", summary)
    report.compare_at_same_state(model)
    report.save_plots()
    if not options.skip_video:
        report.save_video(model)
    print(f"Results: {tracking.OUT}")


if __name__ == "__main__":
    main()

