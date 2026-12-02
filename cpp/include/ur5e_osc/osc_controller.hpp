#pragma once
#include "model_builder.hpp"

namespace ur {
class OscController {
public:
    OscController(const mjModel* m, const mjData* d, const Case& test);
    // Caller updates kinematics with mj_forward. No allocation or I/O in this call.
    V6 compute(const mjModel* m, const mjData* d, double time, const V3& previous_force);
    V3 target, error, rotation_error;
private:
    int tip_;
    Law law_;
    bool compensate_;
    V3 origin_, filtered_=V3::Zero();
    std::array<double,4> target_quat_{};
    double integral_=0.;
};
}
