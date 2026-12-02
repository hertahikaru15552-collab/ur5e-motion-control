#include "ur5e_osc/model_builder.hpp"
#include "ur5e_osc/csv_io.hpp"
#include <algorithm>
#include <cmath>

namespace ur {
Data home_data(const mjModel* m) {
    Data d(mj_makeData(m),mj_deleteData);
    require(bool(d),"mj_makeData failed");
    Write6(d->qpos) << -pi/2,-1.5708,1.5708,-1.5708,-1.5708,0.;
    mj_forward(m,d.get());
    return d;
}
Ids::Ids(const mjModel* m) : tip(mj_name2id(m,mjOBJ_SITE,"attachment_site")),
    probe(mj_name2id(m,mjOBJ_GEOM,"ee_probe")), table(mj_name2id(m,mjOBJ_GEOM,"table_top")) {
    require(tip>=0 && probe>=0,"Missing tool site or probe");
}
static Model compile(mjSpec* spec) {
    Model m(mj_compile(spec,nullptr),mj_deleteModel);
    if (!m) throw std::runtime_error(mjs_getError(spec));
    return m;
}
static void surface(mjsGeom* g,bool dry) {
    g->contype=g->conaffinity=1;
    g->condim=dry ? 3 : 1;
    g->solref[0]=.02; g->solref[1]=1.;
    g->friction[0]=.15; g->friction[1]=.001; g->friction[2]=.0001;
}
Model build_model(const fs::path& root,const Case& test) {
    require(std::string(mj_versionString())=="4.0.1","MuJoCo runtime must be 4.0.1");
    static_assert(mjVERSION_HEADER==4000001,
                  "Check the MuJoCo 4.0.1 development headers");
    char error[2048]{};
    const auto xml=(root/"mjctrl/universal_robots_ur5e/scene.xml").u8string();
    std::unique_ptr<mjSpec,decltype(&mj_deleteSpec)> spec(mj_parseXML(xml.c_str(),nullptr,error,sizeof(error)),mj_deleteSpec);
    require(bool(spec),error);
    spec->option.timestep=dt;
    if (test.dry()) spec->option.cone=mjCONE_ELLIPTIC;
    for (auto el=mjs_firstElement(spec.get(),mjOBJ_ACTUATOR);el;el=mjs_nextElement(spec.get(),el)) {
        auto act=mjs_asActuator(el);
        act->gaintype=mjGAIN_FIXED; act->gainprm[0]=1.; act->biastype=mjBIAS_NONE;
        std::fill_n(act->biasprm,mjNBIAS,0.);
        std::copy_n(act->forcerange,2,act->ctrlrange); act->ctrllimited=mjLIMITED_TRUE;
    }
    auto wrist=mjs_findBody(spec.get(),"wrist_3_link");
    require(wrist!=nullptr,"Missing wrist");
    for (auto el=mjs_firstChild(wrist,mjOBJ_GEOM,0);el;el=mjs_nextChild(wrist,el,0)) {
        auto g=mjs_asGeom(el); g->contype=g->conaffinity=0;
    }
    auto mount=mjs_addBody(wrist,nullptr);
    mjs_setName(mount->element,"probe_mount");
    auto probe=mjs_addGeom(mount,nullptr);
    mjs_setName(probe->element,"ee_probe");
    probe->type=mjGEOM_SPHERE; probe->pos[1]=.10; probe->size[0]=.015; probe->mass=.05;
    probe->rgba[0]=.97f; probe->rgba[1]=.40f; probe->rgba[2]=.08f;
    surface(probe,test.dry());
    auto target=mjs_findBody(spec.get(),"target");
    for (auto e=mjs_firstChild(target,mjOBJ_GEOM,0);e;e=mjs_nextChild(target,e,0)) mjs_asGeom(e)->rgba[3]=0;
    for (auto e=mjs_firstChild(target,mjOBJ_SITE,0);e;e=mjs_nextChild(target,e,0)) mjs_asSite(e)->rgba[3]=0;
    auto m=compile(spec.get());
    if (test.law!=Law::Free) {
        V3 origin;
        {
            auto d=home_data(m.get());
            origin=Read3(d->site_xpos+3*Ids(m.get()).tip);
        }
        auto table=mjs_addBody(mjs_findBody(spec.get(),"world"),nullptr);
        mjs_setName(table->element,"work_table");
        const double dz=test.scene=="flat_high5mm" ? .005 : 0.;
        // Match deg2rad's conversion factor before multiplication; one ULP matters in open loop.
        const double angle=test.scene=="tilt_3deg" ? 3*(pi/180)/2 : 0.;
        Eigen::Map<V3>(table->pos)=origin+V3(-.08,0.,dz-.015-.02);
        table->quat[0]=std::cos(angle); table->quat[2]=std::sin(angle);
        auto g=mjs_addGeom(table,nullptr); mjs_setName(g->element,"table_top");
        g->type=mjGEOM_BOX; Eigen::Map<V3>(g->size)=V3(.2,.2,.02);
        g->rgba[0]=.36f; g->rgba[1]=.57f; g->rgba[2]=.58f;
        surface(g,test.dry()); m=compile(spec.get());
    }
    require(m->nq==6 && m->nv==6 && m->nu==6 && !m->ngravcomp,"Invalid torque model");
    return m;
}

V3 contact_force(const mjModel* m,const mjData* d,const Ids& ids,int& other) {
    V3 f=V3::Zero(); other=0;
    for (int i=0;i<d->ncon;++i) {
        const auto& c=d->contact[i];
        if (!((c.geom[0]==ids.probe && c.geom[1]==ids.table) ||
              (c.geom[1]==ids.probe && c.geom[0]==ids.table))) { ++other; continue; }
        double local[6];
        mj_contactForce(m,d,i,local);
        const V3 world=Eigen::Map<const M3>(c.frame).transpose()*Read3(local);
        f+=c.geom[1]==ids.probe ? world : -world;
    }
    return f;
}
M6 jacobian(const mjModel* m,const mjData* d,int tip) {
    M6 j; mj_jacSite(m,d,j.data(),j.data()+18,tip); return j;
}
V6 jacobian_rate(const mjModel* m,const mjData* d,int tip) {
    M6 j;
    mj_jacDot(m,d,j.data(),j.data()+18,d->site_xpos+3*tip,m->site_bodyid[tip]);
    return j*Read6(d->qvel);
}
void check_dynamics(const mjModel* m,const fs::path& output) {
    auto d=home_data(m);
    Write6(d->ctrl)=Read6(d->qfrc_bias); mj_forward(m,d.get());
    const double balance=Read6(d->qacc).cwiseAbs().maxCoeff();
    M6 mass; mj_fullM(m,d.get(),mass.data());
    const double symmetry=(mass-mass.transpose()).cwiseAbs().maxCoeff();
    const double eig=mass.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff();
    require(balance<1e-9 && symmetry<1e-10 && eig>0,"Dynamics balance/SPD check failed");
    V6 v; v<<.2,-.3,.25,-.15,.1,-.2;
    const V6 origin=Read6(d->qpos);
    Write6(d->qvel)=v; mj_forward(m,d.get());
    const int tip=Ids(m).tip;
    const V6 exact=jacobian_rate(m,d.get(),tip);
    std::string header="h,gravity_qacc_max,mass_asymmetry,mass_min_eigenvalue,jdot_error_l2";
    for (int i=1;i<=6;++i) header+=",analytic_"+std::to_string(i)+",numeric_"+std::to_string(i);
    auto file=csv(output/"dynamics_check_cpp.csv",header);
    double previous=0.;
    for (double h : {.001,.0005,.00025,.000125}) {
        Write6(d->qpos)=origin+h*v; mj_forward(m,d.get()); const M6 plus=jacobian(m,d.get(),tip);
        Write6(d->qpos)=origin-h*v; mj_forward(m,d.get()); const M6 minus=jacobian(m,d.get(),tip);
        const V6 numeric=((plus-minus)/(2*h))*v;
        const double err=(numeric-exact).norm();
        require(!previous || std::abs(previous/err-4)<.4,"Jacobian derivative convergence failed");
        previous=err;
        file<<h<<','<<balance<<','<<symmetry<<','<<eig<<','<<err;
        for (int i=0;i<6;++i) file<<','<<exact[i]<<','<<numeric[i];
        file<<'\n';
    }
}
}
