#include "ur5e_osc/osc_controller.hpp"
#include "ur5e_osc/csv_io.hpp"
#include <algorithm>
#include <iostream>

namespace ur {
void benchmark(const fs::path&,const fs::path&);

void replay(const mjModel* m,const Case& c,const std::vector<Frame>& gold,
            std::ostream& audit,Regression& r) {
    auto d=home_data(m); Ids ids(m);
    for (const auto& g:gold) {
        mj_forward(m,d.get());
        const V6 q=Read6(d->qpos);
        const V3 pos=Read3(d->site_xpos+3*ids.tip);
        Write6(d->ctrl)=g.tau;
        mj_step(m,d.get());
        int other; const V3 force=contact_force(m,d.get(),ids,other);
        r.replay_q=std::max(r.replay_q,(q-g.q).cwiseAbs().maxCoeff());
        r.replay_pos=std::max(r.replay_pos,(pos-g.pos).norm());
        r.replay_fz=std::max(r.replay_fz,std::abs(force.z()-g.force.z()));
        audit<<c.name<<','<<g.time; write_vector(audit,q); write_vector(audit,pos); audit<<','<<force.z()<<'\n';
    }
}
void parity(const mjModel* m,const Case& c,const std::vector<Frame>& gold,
            std::ostream& audit,Regression& r) {
    auto d=home_data(m); OscController ctrl(m,d.get(),c);
    V3 previous=V3::Zero();
    for (const auto& g:gold) {
        Write6(d->qpos)=g.q; Write6(d->qvel)=g.vel;
        mj_forward(m,d.get());
        V6 tau=ctrl.compute(m,d.get(),g.time,previous);
        previous=g.force;
        r.step_tau=std::max(r.step_tau,(tau-g.tau).cwiseAbs().maxCoeff());
        audit<<c.name<<','<<g.time; write_vector(audit,tau); audit<<'\n';
    }
}
std::vector<Frame> closed_loop(const mjModel* m,const Case& c) {
    auto d=home_data(m); Ids ids(m); OscController ctrl(m,d.get(),c);
    std::vector<Frame> log(c.steps());
    V3 previous=V3::Zero();
    for (int i=0;i<c.steps();++i) {
        auto& f=log[i]; f.time=dt*i;
        mj_forward(m,d.get());
        f.tau=ctrl.compute(m,d.get(),f.time,previous);
        f.target=ctrl.target; f.pos=Read3(d->site_xpos+3*ids.tip);
        f.xy_error=1000*ctrl.error.head<2>().norm(); f.pos_error=1000*ctrl.error.norm();
        f.angle_deg=ctrl.rotation_error.norm()*(180/pi);
        f.q=Read6(d->qpos); f.vel=Read6(d->qvel); Write6(d->ctrl)=f.tau;
        mj_step(m,d.get()); f.force=contact_force(m,d.get(),ids,f.other); previous=f.force;
        for(int j=0;j<6;++j) f.tau_ratio=std::max(f.tau_ratio,std::abs(d->qfrc_actuator[j])/m->actuator_forcerange[2*j+1]);
    }
    return log;
}

void regress(const fs::path& root,const fs::path& out,const fs::path& reference,const std::string& mode) {
    const bool all=mode=="all";
    std::ofstream l1,l2,summary,reg;
    if (all || mode=="replay") l1=csv(out/"replay_trace.csv","case,time_s,q1,q2,q3,q4,q5,q6,x,y,z,fz_n");
    if (all || mode=="step_parity") l2=csv(out/"step_parity_trace.csv","case,time_s,tau1,tau2,tau3,tau4,tau5,tau6");
    if (all || mode=="closed_loop") summary=csv(out/"summary_cpp.csv",summary_header);
    if (all) reg=csv(out/"regression_stage3.csv","case,steps,replay_max_q_err_rad,replay_max_pos_err_m,"
        "replay_max_fz_err_n,step_parity_max_tau_err_nm,closed_max_pos_err_mm,closed_max_tau_err_nm,"
        "closed_max_fz_err_n,delta_xy_rmse_mm,delta_fz_mean_n,delta_fz_rmse_10n,delta_contact_ratio_pct");
    for (const auto& c:cases()) {
        auto m=build_model(root,c);
        const auto gold=read_frames(reference/(c.name+".csv"),c.steps());
        Regression r;
        if (l1.is_open()) replay(m.get(),c,gold,l1,r);
        if (l2.is_open()) parity(m.get(),c,gold,l2,r);
        if (summary.is_open()) {
            const auto log=closed_loop(m.get(),c);
            r.cpp=summarize(log,c.law==Law::Free);
            r.python=summarize(gold,c.law==Law::Free);
            write_frames(out/(c.name+".csv"),log);
            write_summary(summary,c,r.cpp);
            for(int i=0;i<c.steps();++i) {
                r.closed_pos=std::max(r.closed_pos,1000*(log[i].pos-gold[i].pos).norm());
                r.closed_tau=std::max(r.closed_tau,(log[i].tau-gold[i].tau).cwiseAbs().maxCoeff());
                r.closed_fz=std::max(r.closed_fz,std::abs(log[i].force.z()-gold[i].force.z()));
            }
        }
        if (all) {
            reg<<c.name<<','<<c.steps()<<','<<r.replay_q<<','<<r.replay_pos<<','<<r.replay_fz
               <<','<<r.step_tau<<','<<r.closed_pos<<','<<r.closed_tau<<','<<r.closed_fz
               <<','<<r.cpp.xy_rmse-r.python.xy_rmse<<','<<r.cpp.mean_fz-r.python.mean_fz
               <<','<<r.cpp.force_rmse-r.python.force_rmse<<','<<r.cpp.contact_pct-r.python.contact_pct<<'\n';
        }
    }
}
}
int main(int argc,char** argv) {
    using namespace ur;
    try {
        require(argc>=2 && argc<=5,"Usage: ur5e_osc {dynamics|replay|step_parity|closed_loop|benchmark|all} [project_root [output_dir [reference_dir]]]");
        const std::string mode=argv[1];
        const fs::path root=argc>=3 ? fs::absolute(fs::u8path(argv[2])) : fs::current_path();
        const auto out=argc>=4 ? fs::u8path(argv[3]) : root/"results/cpp";
        const auto reference=argc==5 ? fs::u8path(argv[4]) : root/"results/osc";
        fs::create_directories(out);
        if (mode=="all") {
            auto info=csv(out/"build_info.csv","target_os,mujoco,eigen,build");
#ifdef _WIN32
            info<<"Windows";
#else
            info<<"Linux";
#endif
            info<<','<<mj_versionString()<<','<<EIGEN_WORLD_VERSION<<'.'
                <<EIGEN_MAJOR_VERSION<<'.'<<EIGEN_MINOR_VERSION;
#ifdef NDEBUG
            info<<",Release\n";
#else
            info<<",Debug\n";
#endif
        }
        if (mode=="dynamics" || mode=="all") check_dynamics(build_model(root,cases().front()).get(),out);
        if (mode=="all" || mode=="replay" || mode=="step_parity" || mode=="closed_loop") regress(root,out,reference,mode);
        else require(mode=="benchmark" || mode=="dynamics","Unknown subcommand: "+mode);
        if (mode=="benchmark" || mode=="all") benchmark(root,out);
        std::cout<<"Completed "<<mode<<" with MuJoCo "<<mj_versionString()<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n'; return 1;
    }
}
