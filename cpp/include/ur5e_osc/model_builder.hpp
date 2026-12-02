#pragma once
#include "types.hpp"
#include <memory>

namespace ur {
using Model = std::unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using Data = std::unique_ptr<mjData, decltype(&mj_deleteData)>;
Model build_model(const fs::path& root, const Case& test);
Data home_data(const mjModel* m);
struct Ids {
    int tip, probe, table;
    explicit Ids(const mjModel* m);
};
V3 contact_force(const mjModel* m, const mjData* d, const Ids& ids, int& other);
M6 jacobian(const mjModel* m, const mjData* d, int tip);
V6 jacobian_rate(const mjModel* m, const mjData* d, int tip);
void check_dynamics(const mjModel* m, const fs::path& output);
}
