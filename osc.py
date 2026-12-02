"""UR5e 力矩级操作空间控制。世界坐标系，SI 单位，接触力正向为桌面对探头的作用力。"""
from pathlib import Path

import mujoco as mj
import numpy as np

from tracking import site_jacobian, world_rotation_error, write_records

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "osc"
DT = .002
RADIUS = .08
PROBE_RADIUS = .015
HOME = np.array([-np.pi/2, -1.5708, 1.5708, -1.5708, -1.5708, 0.])
TABLES = {"flat_nom": (0., 0.), "flat_high5mm": (.005, 0.), "tilt_3deg": (0., 3.)}
CONTROLLERS = ("stiff_osc", "impedance", "hybrid_force")
CASES = [("free_space", "osc")] + [
    (scene, controller) for scene in TABLES for controller in CONTROLLERS
] + [("fric_no_comp", "hybrid_force"), ("fric_comp", "hybrid_force")]


def case_name(scene, controller):
    return f"{scene}_{controller}" if scene in TABLES else scene


def initial_data(model):
    data = mj.MjData(model)
    data.qpos[:] = HOME
    mj.mj_forward(model, data)
    return data


def build_model(scene):
    spec = mj.MjSpec.from_file(str(ROOT / "mjctrl/universal_robots_ur5e/scene.xml"))
    spec.option.timestep = DT
    for actuator in spec.actuators:
        actuator.gaintype = mj.mjtGain.mjGAIN_FIXED
        actuator.gainprm[0] = 1.
        actuator.biastype = mj.mjtBias.mjBIAS_NONE
        actuator.biasprm[:] = 0.
        actuator.ctrlrange = actuator.forcerange.copy()
        actuator.ctrllimited = True
    wrist = spec.body("wrist_3_link")
    for geom in wrist.geoms:
        geom.contype = geom.conaffinity = 0
    # 原腕部具有显式惯量。用无关节的固定子体安装球头，使新增的 50 g 纳入质量阵。
    mount = wrist.add_body(name="probe_mount")
    dry = scene in ("fric_comp", "fric_no_comp")
    surface = dict(contype=1, conaffinity=1, condim=3 if dry else 1,
                   solref=[.02, 1.], friction=[.15, .001, .0001])
    mount.add_geom(name="ee_probe", type=mj.mjtGeom.mjGEOM_SPHERE, pos=[0., .10, 0.],
                   size=[PROBE_RADIUS, 0., 0.], mass=.05, rgba=[.97, .40, .08, 1.], **surface)
    if dry:
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    # 原场景中的可拖动目标框只用于 Stage 1 的交互示例。
    for geom in spec.body("target").geoms:
        geom.rgba[3] = 0.
    for site in spec.body("target").sites:
        site.rgba[3] = 0.
    model = spec.compile()
    if scene != "free_space":
        p0 = initial_data(model).site("attachment_site").xpos.copy()
        dz, tilt = TABLES["flat_nom" if dry else scene]
        half_angle = np.deg2rad(tilt)/2
        table = spec.worldbody.add_body(name="work_table",
                                        pos=p0 + [-RADIUS, 0., dz-PROBE_RADIUS-.02],
                                        quat=[np.cos(half_angle), 0., np.sin(half_angle), 0.])
        table.add_geom(name="table_top", type=mj.mjtGeom.mjGEOM_BOX, size=[.20, .20, .02],
                       rgba=[.36, .57, .58, 1.], **surface)
        model = spec.compile()
    assert model.ngravcomp == 0 and model.nq == model.nv == model.nu == 6
    np.testing.assert_allclose(model.body("probe_mount").mass, .05)
    np.testing.assert_array_equal(model.actuator_ctrlrange, model.actuator_forcerange)
    return model


def jacobian_rate(model, data, tip):
    derivative = np.empty((6, 6))
    mj.mj_jacDot(model, data, derivative[:3], derivative[3:], data.site(tip).xpos, model.site_bodyid[tip])
    return derivative @ data.qvel


def dynamics_checks(model):
    data = initial_data(model)
    data.ctrl[:] = data.qfrc_bias
    mj.mj_forward(model, data)
    balance = np.max(abs(data.qacc))
    mass = np.empty((6, 6))
    mj.mj_fullM(model, data, mass)
    symmetry = np.max(abs(mass-mass.T))
    min_eigenvalue = np.linalg.eigvalsh(mass)[0]
    assert balance < 1e-9 and symmetry < 1e-10 and min_eigenvalue > 0
    velocity = np.array([.2, -.3, .25, -.15, .1, -.2])
    data.qvel[:] = velocity
    mj.mj_forward(model, data)
    tip = model.site("attachment_site").id
    expected = jacobian_rate(model, data, tip)
    rows = []
    for h in (.001, .0005, .00025, .000125):
        data.qpos[:] = HOME + h*velocity
        mj.mj_forward(model, data)
        plus = site_jacobian(model, data, tip)
        data.qpos[:] = HOME - h*velocity
        mj.mj_forward(model, data)
        minus = site_jacobian(model, data, tip)
        numeric = ((plus-minus)/(2*h)) @ velocity
        row = dict(h=h, gravity_qacc_max=balance, mass_asymmetry=symmetry,
                   mass_min_eigenvalue=min_eigenvalue, jdot_error_l2=np.linalg.norm(numeric-expected))
        for i in range(6):
            row[f"analytic_{i+1}"] = expected[i]
            row[f"numeric_{i+1}"] = numeric[i]
        rows.append(row)
    errors = np.array([r["jdot_error_l2"] for r in rows])
    np.testing.assert_allclose(errors[:-1]/errors[1:], 4, rtol=.10)
    write_records(OUT / "dynamics_check.csv", rows)


def circle_reference(p0, elapsed):
    u = np.clip(elapsed/3., 0., 1.)
    theta = 2*np.pi * u**3 * (10 - 15*u + 6*u**2)
    speed = 2*np.pi/3 * 30*u**2*(1-u)**2
    accel = 2*np.pi/9 * 60*u*(1-u)*(1-2*u)
    radial = np.array([np.cos(theta), np.sin(theta), 0.])
    tangent = np.array([-np.sin(theta), np.cos(theta), 0.])
    return (p0 + RADIUS*(radial-[1., 0., 0.]), RADIUS*speed*tangent,
            RADIUS*(accel*tangent-speed**2*radial))


def contact_force(model, data, probe, table):
    force = np.zeros(3)
    other = 0
    wrench = np.empty(6)
    for i, contact in enumerate(data.contact):
        if {contact.geom1, contact.geom2} != {probe, table}:
            other += 1
            continue
        mj.mj_contactForce(model, data, i, wrench)
        world = contact.frame.reshape(3, 3).T @ wrench[:3]
        force += world if contact.geom2 == probe else -world
    return force, other


def simulate(model, scene, controller):
    free = scene == "free_space"
    start = 0. if free else 1.
    data = initial_data(model)
    tip = model.site("attachment_site").id
    probe = model.geom("ee_probe").id
    table = -1 if free else model.geom("table_top").id
    p0 = data.site(tip).xpos.copy()
    target_quat = np.empty(4)
    mj.mju_mat2Quat(target_quat, data.site(tip).xmat)
    mass = np.empty((6, 6))
    regularizer = 1e-6*np.eye(6)
    filtered_force = np.zeros(3)
    last_force = np.zeros(3)
    integral = 0.
    lo, hi = model.actuator_forcerange.T
    fields = ["time_s", "xy_error_mm", "pos_error_mm", "orientation_deg", "fz_n", "fx_n",
              "fy_n", "tau_ratio_max", "other_contacts"]
    for key, n in (("target_m", 3), ("actual_m", 3), ("q_rad", 6), ("qvel_rad_s", 6), ("tau_cmd_nm", 6)):
        fields.extend(f"{key}_{i+1}" for i in range(n))
    log = np.empty((round((start+3.)/DT), len(fields)))
    for i, row in enumerate(log):
        t = DT*i
        mj.mj_forward(model, data)
        target, velocity, acceleration = circle_reference(p0, t-start)
        actual = data.site(tip).xpos
        error = target-actual
        rotation = world_rotation_error(target_quat, data.site(tip).xmat)
        jac = site_jacobian(model, data, tip)
        twist = jac @ data.qvel
        command = np.r_[acceleration+400*error+40*(velocity-twist[:3]), 400*rotation-40*twist[3:]]
        if not free:
            command[2] = 0.
        mj.mj_fullM(model, data, mass)
        inverse_inertia = jac @ np.linalg.solve(mass, jac.T)
        wrench = np.linalg.solve(inverse_inertia + regularizer, command-jacobian_rate(model, data, tip))
        if not free:
            ramp = min(1., t/.4)
            filtered_force += .15*(last_force-filtered_force)
            if controller == "hybrid_force":
                desired = 10*ramp
                ef = desired-filtered_force[2]
                integral = np.clip(integral+ef*DT, -10., 10.)
                wrench[2] = -(desired+.5*ef+12*integral)-50*twist[2]
            else:
                stiffness, damping = (5000., 150.) if controller == "stiff_osc" else (1000., 80.)
                z_reference = p0[2] - (10./stiffness)*ramp
                wrench[2] = stiffness*(z_reference-actual[2])-damping*twist[2]
            if scene == "fric_comp":
                wrench[:2] -= filtered_force[:2]

        data.ctrl[:] = np.clip(jac.T @ wrench + data.qfrc_bias, lo, hi)
        row[:4] = t, 1000*np.linalg.norm(error[:2]), 1000*np.linalg.norm(error), np.rad2deg(np.linalg.norm(rotation))
        row[9:] = np.r_[target, actual, data.qpos, data.qvel, data.ctrl]
        mj.mj_step(model, data)
        last_force, other = contact_force(model, data, probe, table)
        row[4:9] = last_force[2], last_force[0], last_force[1], np.max(abs(data.qfrc_actuator)/hi), other

    assert np.isfinite(log).all()
    path = OUT / (case_name(scene, controller)+".csv")
    np.savetxt(path, log, delimiter=",", header=",".join(fields), comments="", fmt="%.17g")
    a = dict(zip(fields, log[round(start/DT):].T))
    fz = a["fz_n"]
    return dict(scenario=scene, controller=controller, eval_start_s=start,
                pos_rmse_mm=np.sqrt(np.mean(a["pos_error_mm"]**2)), xy_rmse_mm=np.sqrt(np.mean(a["xy_error_mm"]**2)),
                max_xy_error_mm=max(a["xy_error_mm"]), max_orientation_deg=max(a["orientation_deg"]),
                fz_mean_n=fz.mean(), fz_max_n=max(fz), fz_rmse_10n=np.sqrt(np.mean((fz-10.)**2)),
                contact_ratio_pct=100*np.mean(fz>.5), max_tau_ratio=max(a["tau_ratio_max"]),
                max_other_contacts=int(max(a["other_contacts"])))

