#include "scheduler.hpp"
#include <cassert>
#include <iostream>
using namespace slots74;
const Fence done{true,true,true,true};
template<class F> void rejected(F fn) {
    try { fn(); } catch(const std::logic_error&) { return; }
    assert(false);
}
int main() {
    Scheduler s;
    assert(!s.submit(0,{1,0,1}) && !s.submit(4,{1,2048,1}) && !s.submit(0,{1,133120,1}));
    for(unsigned u=0;u<4;++u) {
        assert(s.submit(u,{1,2048,20}));
        assert(!s.submit(u,{1,2048,20}));
        assert(s.submit(u,{2,2048,1}));
    }
    auto w=s.pick().value();
    assert(w.h.owner==0);
    rejected([&]{s.pick();});
    assert(s.cancel(w.h));
    auto e=s.finish(w,1,false,done);
    assert(e.cancelled && !e.emitted && e.terminal);
    auto a=s.pick().value();
    assert(!s.cancel(w.h));
    rejected([&]{s.finish(w,1,false,done);});
    assert(s.finish(a,1,false,done).emitted==1);
    assert(s.cancel(a.h) && s.retire()->cancelled);
    unsigned terminals=2;
    while(auto b=s.pick()) {
        auto n=b->phase==Phase::prefill?1u:b->count;
        if(s.finish(*b,n,false,done).terminal) ++terminals;
    }
    assert(terminals==8);
    Scheduler t;
    assert(t.submit(0,{11,2048,8}));
    auto q=t.pick().value();
    bool blocked=false;
    try{t.finish(q,1,false,{true,false,true,true});}catch(const std::runtime_error&){blocked=true;}
    assert(blocked);
    rejected([&]{t.pick();});
    std::cout<<"PASS isolation, cancellation, stale results, rejection, FIFO and pending commit fence\n";
}
