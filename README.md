# UR5e 机械臂轨迹跟踪与运动控制验证

在 MuJoCo 中记录六自由度机械臂的目标轨迹和末端实际位置，检验雅可比位移预测，并比较接近奇异位形时不同求逆方法的表现。本人完成画圆入门步骤，提出单轴扰动对照，并确认 Python 与 C++ 控制器按平台分别验收。

[![普通、近肘奇异和近腕奇异三工况同步仿真](results/straight/poster.jpg)](results/straight/ur5e_demo.mp4)

[三工况同步演示 MP4](results/straight/ur5e_demo.mp4) · [任务空间控制与接触仿真 MP4](results/osc/ur5e_osc_demo.mp4)

## 实验记录

- **轨迹跟踪。** 半径 0.1 m，目标频率 0.5 Hz，仿真步长 2 ms。三圈 3,000 个样本的三维位置 RMSE 为 22.521 mm，末圈为 18.384 mm。[逐点记录](results/circle.csv) · [位置误差](results/position_error.png)
- **局部线性近似。** UR5e 首轴转动 0.01 rad 时，雅可比预测与正运动学位移相差 0.03631 mm，转动 0.005 rad 时为 0.00908 mm。[两连杆与 UR5e 对照](results/straight/jacobian_check.csv)
- **奇异位形与控制器回归。** 普通、近肘奇异、近腕奇异三种姿态各比较五种求逆配置。Windows 和 Linux 各通过 12 组、23,500 步同平台回归。跨平台同状态力矩对照通过 12/12 组，连续开环重放通过 1/12 组。[求逆对照图](results/straight/solver_comparison.png) · [Windows](results/cpp/regression_stage3.csv) · [Linux](results/cpp/linux_matched/regression_stage3.csv) · [跨平台](results/cpp/linux_native/regression_stage3.csv)

![画圆目标与实际 XY 轨迹](results/trajectory_xy.png)

## 复现

原始实验使用 Python 3.12、MuJoCo 4.0.1。建议在独立虚拟环境中运行。以下命令会在本仓库的 results 目录重新生成阶段一实验结果。

~~~sh
python -m pip install -r requirements.txt
python run_project.py --skip-video
~~~

单独运行画圆基线可执行 python record_circle.py 和 python plot_circle.py。运行 python run_stage2.py --skip-video 可生成任务空间控制与接触实验。生成视频时去掉 --skip-video，并准备支持 MuJoCo 的 OpenGL 环境。C++17 实现位于 [cpp](cpp)，编译需要 Eigen3 与 MuJoCo C/C++ SDK。

模型及差分逆运动学示例来自 [kevinzakka/mjctrl 固定提交](https://github.com/kevinzakka/mjctrl/tree/f1c82c257248e2e52b0e6c1beaf23c6a2026e4f2)。保留[示例许可证](mjctrl/LICENSE)、[模型说明](mjctrl/universal_robots_ur5e/README.md)与[模型许可证](mjctrl/universal_robots_ur5e/LICENSE)。
