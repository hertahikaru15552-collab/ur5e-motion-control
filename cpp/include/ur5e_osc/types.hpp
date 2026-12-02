#pragma once
#include <cstdlib>
// Keep Eigen's runtime malloc guard effective even in Release (-DNDEBUG).
#define eigen_assert(condition) do { if (!(condition)) std::abort(); } while (false)
#include <Eigen/Dense>
#include <mujoco/mujoco.h>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ur {
namespace fs = std::filesystem;
using V3 = Eigen::Vector3d;
using V6 = Eigen::Matrix<double,6,1>;
using M3 = Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using M6 = Eigen::Matrix<double,6,6,Eigen::RowMajor>;
using Read3 = Eigen::Map<const V3>;
using Read6 = Eigen::Map<const V6>;
using Write6 = Eigen::Map<V6>;
constexpr double pi = 3.14159265358979323846;
constexpr double dt = .002;
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
enum class Law { Free, Stiff, Impedance, Hybrid };
struct Case {
    std::string scene, controller, name;
    Law law;
    bool dry() const { return scene=="fric_comp" || scene=="fric_no_comp"; }
    int steps() const { return law==Law::Free ? 1500 : 2000; }
};
inline std::vector<Case> cases() {
    std::vector<Case> list{{"free_space", "osc", "free_space", Law::Free}};
    for (std::string scene : {"flat_nom","flat_high5mm","tilt_3deg"}) {
        for (auto [name,law] : {std::pair{"stiff_osc",Law::Stiff}, {"impedance",Law::Impedance},
                                {"hybrid_force",Law::Hybrid}})
            list.push_back({scene,name,scene+"_"+name,law});
    }
    for (std::string scene : {"fric_no_comp","fric_comp"})
        list.push_back({scene,"hybrid_force",scene,Law::Hybrid});
    return list;
}
struct Frame {
    double time{}, xy_error{}, pos_error{}, angle_deg{}, tau_ratio{};
    int other{};
    V3 force=V3::Zero(), target=V3::Zero(), pos=V3::Zero();
    V6 q=V6::Zero(), vel=V6::Zero(), tau=V6::Zero();
};
struct Summary {
    double pos_rmse{}, xy_rmse{}, max_xy{}, max_angle{}, mean_fz{}, max_fz{}, force_rmse{},
           contact_pct{}, max_ratio{};
    int max_other{};
};
struct Regression {
    double replay_q{}, replay_pos{}, replay_fz{}, step_tau{}, closed_pos{}, closed_tau{}, closed_fz{};
    Summary cpp, python;
};
} // namespace ur
