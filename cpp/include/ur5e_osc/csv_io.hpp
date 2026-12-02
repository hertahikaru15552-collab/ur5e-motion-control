#pragma once
#include "types.hpp"
#include <fstream>
namespace ur {
std::ofstream csv(const fs::path& path, const std::string& header);
std::vector<Frame> read_frames(const fs::path& path, int expected);
void write_frames(const fs::path& path, const std::vector<Frame>& frames);
Summary summarize(const std::vector<Frame>& frames, bool free);
void write_summary(std::ostream& out, const Case& test, const Summary& s);
inline constexpr char summary_header[] =
    "scenario,controller,eval_start_s,pos_rmse_mm,xy_rmse_mm,max_xy_error_mm,max_orientation_deg,"
    "fz_mean_n,fz_max_n,fz_rmse_10n,contact_ratio_pct,max_tau_ratio,max_other_contacts";
template<typename V> void write_vector(std::ostream& out,const V& v) {
    for (int i=0;i<v.size();++i) out << ',' << v[i];
}
}
