#include "ur5e_osc/osc_controller.hpp"
#include <algorithm>
#include <cmath>

namespace ur {
OscController::OscController(const mjModel* m,const mjData* d,const Case& test)
    : tip_(Ids(m).tip), law_(test.law), compensate_(test.scene=="fric_comp"),
      origin_(Read3(d->site_xpos+3*tip_)) {
    mju_mat2Quat(target_quat_.data(),d->site_xmat+9*tip_);
}
V6 OscController::compute(const mjModel* m,const mjData* d,double t,const V3& previous_force) {
    const double u=std::clamp((t-(law_==Law::Free ? 0. : 1.))/3.,0.,1.);
    const double phase=2*pi*u*u*u*(10-15*u+6*u*u);
    const double speed=(2*pi/3)*30*u*u*(1-u)*(1-u);
    const double accel=(2*pi/9)*60*u*(1-u)*(1-2*u);
    const V3 radial(std::cos(phase),std::sin(phase),0.);
    const V3 tangent(-radial.y(),radial.x(),0.);
    target=origin_+.08*(radial-V3::UnitX());
    error=target-Read3(d->site_xpos+3*tip_);
    double actual[4], inverse[4], delta[4];
    mju_mat2Quat(actual,d->site_xmat+9*tip_);
    mju_negQuat(inverse,actual); mju_mulQuat(delta,target_quat_.data(),inverse);
    mju_quat2Vel(rotation_error.data(),delta,1.);
    const M6 j=jacobian(m,d,tip_);
    const V6 twist=j*Read6(d->qvel);
    V6 command;
    command.head<3>()=.08*(accel*tangent-speed*speed*radial)+400*error+40*(.08*speed*tangent-twist.head<3>());
    command.tail<3>()=400*rotation_error-40*twist.tail<3>();
    if (law_!=Law::Free) command[2]=0.;
    M6 mass; mj_fullM(m,d,mass.data());
    M6 inverse_inertia=j*mass.ldlt().solve(j.transpose());
    inverse_inertia.diagonal().array()+=1e-6;
    V6 wrench=inverse_inertia.ldlt().solve(command-jacobian_rate(m,d,tip_));
    if (law_!=Law::Free) {
        filtered_+=.15*(previous_force-filtered_);
        const double ramp=std::min(1.,t/.4);
        if (law_==Law::Hybrid) {
            const double desired=10*ramp;
            const double ef=desired-filtered_.z();
            integral_=std::clamp(integral_+ef*dt,-10.,10.);
            wrench[2]=-(desired+.5*ef+12*integral_)-50*twist[2];
        } else {
            const bool stiff=law_==Law::Stiff;
            const double kp=stiff ? 5000. : 1000.;
            const double z=origin_.z()-(10./kp)*ramp;
            wrench[2]=kp*(z-d->site_xpos[3*tip_+2])-(stiff ? 150. : 80.)*twist[2];
        }
        if (compensate_) wrench.head<2>()-=filtered_.head<2>();
    }
    V6 tau=j.transpose()*wrench+Read6(d->qfrc_bias);
    for (int i=0;i<6;++i) tau[i]=std::clamp(tau[i],m->actuator_forcerange[2*i],m->actuator_forcerange[2*i+1]);
    return tau;
}
}
