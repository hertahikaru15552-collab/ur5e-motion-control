#include "ur5e_osc/csv_io.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace ur {
static std::string frame_header() {
    std::string h="time_s,xy_error_mm,pos_error_mm,orientation_deg,fz_n,fx_n,fy_n,tau_ratio_max,other_contacts";
    for (auto [name,count]:{std::pair{"target_m",3},{"actual_m",3},{"q_rad",6},{"qvel_rad_s",6},{"tau_cmd_nm",6}})
        for (int i=1;i<=count;++i) h+=","+std::string(name)+"_"+std::to_string(i);
    return h;
}
std::ofstream csv(const fs::path& path,const std::string& header) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(17)<<header<<'\n';
    return out;
}
std::vector<Frame> read_frames(const fs::path& path,int expected) {
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in,line)),"Cannot open "+path.u8string());
    if (!line.empty() && line.back()=='\r') line.pop_back();
    require(line==frame_header(),"Unexpected CSV schema: "+path.u8string());
    std::vector<Frame> frames;
    frames.reserve(expected);
    while (std::getline(in,line)) {
        if (line.empty()) continue;
        std::array<double,33> values{};
        const char* p=line.c_str();
        for (size_t i=0;i<values.size();++i) {
            char* end=nullptr;
            values[i]=std::strtod(p,&end);
            require(end!=p && std::isfinite(values[i]),"Invalid CSV number");
            if (i+1<values.size()) require(*end==',',"Truncated CSV row");
            else require(*end=='\r' || *end=='\0',"Extra CSV column");
            p=end+1;
        }
        const auto* v=values.data();
        Frame f;
        f.time=v[0]; f.xy_error=v[1]; f.pos_error=v[2]; f.angle_deg=v[3]; f.force=V3(v[5],v[6],v[4]);
        f.tau_ratio=v[7]; f.other=int(v[8]); f.target=Read3(v+9); f.pos=Read3(v+12);
        f.q=Read6(v+15); f.vel=Read6(v+21); f.tau=Read6(v+27); frames.push_back(f);
    }
    require(int(frames.size())==expected,"Wrong CSV row count");
    return frames;
}
void write_frames(const fs::path& path,const std::vector<Frame>& frames) {
    auto out=csv(path,frame_header());
    for (const auto& f:frames) {
        out<<f.time<<','<<f.xy_error<<','<<f.pos_error<<','<<f.angle_deg<<','<<f.force.z()<<','<<f.force.x()
           <<','<<f.force.y()<<','<<f.tau_ratio<<','<<f.other;
        write_vector(out,f.target); write_vector(out,f.pos); write_vector(out,f.q);
        write_vector(out,f.vel); write_vector(out,f.tau); out<<'\n';
    }
}
Summary summarize(const std::vector<Frame>& frames,bool free) {
    Summary s;
    int n=0;
    for (const auto& f:frames) {
        if (!free && f.time<1.) continue;
        ++n;
        s.pos_rmse+=f.pos_error*f.pos_error; s.xy_rmse+=f.xy_error*f.xy_error;
        s.max_xy=std::max(s.max_xy,f.xy_error); s.max_angle=std::max(s.max_angle,f.angle_deg);
        s.mean_fz+=f.force.z(); s.max_fz=std::max(s.max_fz,f.force.z());
        s.force_rmse+=std::pow(f.force.z()-10,2); s.contact_pct+=(f.force.z()>.5);
        s.max_ratio=std::max(s.max_ratio,f.tau_ratio); s.max_other=std::max(s.max_other,f.other);
    }
    require(n==1500,"Invalid evaluation window");
    s.pos_rmse=std::sqrt(s.pos_rmse/n); s.xy_rmse=std::sqrt(s.xy_rmse/n);
    s.mean_fz/=n; s.force_rmse=std::sqrt(s.force_rmse/n); s.contact_pct*=100./n;
    return s;
}
void write_summary(std::ostream& out,const Case& c,const Summary& s) {
    out<<c.scene<<','<<c.controller<<','<<(c.law==Law::Free ? 0 : 1)<<','<<s.pos_rmse<<','<<s.xy_rmse
       <<','<<s.max_xy<<','<<s.max_angle<<','<<s.mean_fz<<','<<s.max_fz<<','<<s.force_rmse
       <<','<<s.contact_pct<<','<<s.max_ratio<<','<<s.max_other<<'\n';
}
}
