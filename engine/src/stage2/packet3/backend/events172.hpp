#pragma once
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>
// Host-side, one producer per rank. No new device work or host waits in
// the measured visit. Read timestamps only after the existing TP8 join.
namespace flow172 {
struct Sample {
    const char *tag;
    int layer;
    int part;
    long long submit;
    sycl::event event;
};
struct alignas(64) Tape {
    std::vector<Sample> samples;
    int layer=-1, part=0;
};
inline thread_local Tape *recording=nullptr;
inline long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Capture {
    explicit Capture(Tape *p) {
        if(recording || (p && !p->samples.empty()))
            throw std::runtime_error("172 stale event buffer");
        recording=p;
    }
    ~Capture(){recording=nullptr;}
    Capture(const Capture &)=delete;
};
inline void layer(int l) {
    if(recording) {recording->layer=l;recording->part=0;}
}
inline void part(int p) {
    if(recording)recording->part=p;
}
inline void note(const char *tag,const sycl::event &e) {
    if(auto *p=recording){
        if(p->samples.size()>=4096)throw std::runtime_error("172 event capacity");
        p->samples.push_back({tag,p->layer,p->part,now(),e});
    }
}
}
namespace flow172 {
inline const char *outtag(){
    return recording && recording->part==6?"@X2":"@X4";
}
}
