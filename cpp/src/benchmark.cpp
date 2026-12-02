#include "ur5e_osc/osc_controller.hpp"
#include "ur5e_osc/csv_io.hpp"
#include <algorithm>
#include <chrono>
#include <new>
#include <numeric>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
thread_local bool auditing=false;
thread_local size_t allocations=0;
void* allocate(size_t n,size_t align=0) {
    if(auditing) ++allocations;
    if(!n) n=1;
    void* p=nullptr;
    if(!align) p=std::malloc(n);
#ifdef _WIN32
    else p=_aligned_malloc(n,align);
#else
    else if(posix_memalign(&p,align,n)!=0) p=nullptr;
#endif
    if(!p) throw std::bad_alloc();
    return p;
}
void aligned_free(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
struct Guard {
    Guard() { Eigen::internal::set_is_malloc_allowed(false); auditing=true; }
    ~Guard() { auditing=false; Eigen::internal::set_is_malloc_allowed(true); }
};
}
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n,std::align_val_t a) { return allocate(n,size_t(a)); }
void* operator new[](size_t n,std::align_val_t a) { return allocate(n,size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,size_t) noexcept { std::free(p); }
void operator delete[](void* p,size_t) noexcept { std::free(p); }
void operator delete(void* p,std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p,std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p,size_t,std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p,size_t,std::align_val_t) noexcept { aligned_free(p); }

namespace ur {
using Clock=std::chrono::steady_clock;
static double micros(Clock::duration t) { return std::chrono::duration<double,std::micro>(t).count(); }

static void measure(const fs::path& root,const Case& c,int measured,std::vector<double>& core,
                    std::vector<double>& total,std::ostream& audit) {
    auto m=build_model(root,c); Ids ids(m.get());
    allocations=0;
    // Warm-up and measurement traverse full motions, resetting outside the timed region.
    int done=0;
    while(done<measured+500) {
        auto d=home_data(m.get()); OscController ctrl(m.get(),d.get(),c);
        V3 previous=V3::Zero();
        for(int k=0;k<c.steps() && done<measured+500;++k,++done) {
            mj_forward(m.get(),d.get());
            V6 tau;
            auto t0=Clock::now();
            {
                Guard guard;
                tau=ctrl.compute(m.get(),d.get(),dt*k,previous);
            }
            auto t1=Clock::now();
            Write6(d->ctrl)=tau;
            mj_step(m.get(),d.get());
            auto t2=Clock::now();
            int other; previous=contact_force(m.get(),d.get(),ids,other);
            if(done>=500) { core.push_back(micros(t1-t0)); total.push_back(micros(t2-t0)); }
        }
    }
    audit<<c.name<<','<<done<<','<<allocations<<'\n';
    require(allocations==0,"Heap allocation detected inside compute");
}
static void stats(std::ostream& out,const char* target,std::vector<double> times) {
    std::sort(times.begin(),times.end());
    auto quantile=[&](double p) {
        double idx=p*(times.size()-1);
        auto lo=size_t(idx),hi=std::min(lo+1,times.size()-1);
        return times[lo]+(idx-lo)*(times[hi]-times[lo]);
    };
    double p99=quantile(.99);
    out<<target<<','<<times.size()<<','<<std::accumulate(times.begin(),times.end(),0.)/times.size()
       <<','<<quantile(.5)<<','<<quantile(.95)<<','<<p99<<','<<quantile(.999)<<','<<times.back()
       <<','<<p99/20<<",0\n";
}
void benchmark(const fs::path& root,const fs::path& out) {
    std::vector<double> core,total;
    auto audit=csv(out/"allocation_audit.csv","case,audited_calls,heap_alloc_count");
    measure(root,{"tilt_3deg","hybrid_force","tilt_3deg_hybrid_force",Law::Hybrid},10000,core,total,audit);
    auto raw=csv(out/"timing_cpp_samples.csv","cpp_control_us,cpp_step_total_us");
    for(size_t i=0;i<core.size();++i) raw<<core[i]<<','<<total[i]<<'\n';
    auto summary=csv(out/"timing_stage3.csv","target,samples,mean_us,p50_us,p95_us,p99_us,p999_us,max_us,budget_2000us_util_pct,heap_alloc_count");
    stats(summary,"cpp_control_us",core); stats(summary,"cpp_step_total_us",total);
    core.clear(); total.clear();
    measure(root,{"fric_comp","hybrid_force","fric_comp",Law::Hybrid},2000,core,total,audit);
}
}
