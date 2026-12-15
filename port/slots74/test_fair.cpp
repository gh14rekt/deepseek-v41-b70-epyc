#include "scheduler.hpp"
#include <cassert>
#include <iostream>
using namespace slots74;
const Fence done{true,true,true,true};
int main(){
    for(unsigned quantum:{2048u,1024u,512u,256u,64u}){
        Scheduler s(quantum);
        assert(s.submit(0,{1,2048,4096}));
        for(unsigned j=0;j<2048/quantum;++j){
            auto w=s.pick().value();
            assert(w.phase==Phase::prefill && w.count==quantum);
            s.finish(w,j+1==2048/quantum,false,done);
        }
        for(unsigned u=1;u<4;++u)assert(s.submit(u,{1,131072,2}));
        for(unsigned j=0;j<100;++j) {
            auto a=s.pick().value();
            assert(a.phase==Phase::decode && !a.h.owner);
            s.finish(a,1,false,done);
            auto b=s.pick().value();
            assert(b.phase==Phase::prefill && b.h.owner==1+j%3);
            s.finish(b,0,false,done);
        }
    }
    Scheduler s;
    for(unsigned j=1;j<=8;++j)assert(s.submit(0,{j,4096,2}));
    assert(!s.submit(0,{9,4096,2}));
    auto a=s.pick().value();
    assert(s.finish(a,0,false,done).emitted==0);
    assert(s.cancel(a.h));
    auto b=s.pick().value();
    assert(b.id==2 && !s.cancel(a.h));
    auto ev=s.retire().value();
    assert(ev.cancelled && ev.h==a.h && !s.retire());
    bool stale=false;
    try{s.finish(a,0,false,done);}catch(const std::logic_error&){stale=true;}
    assert(stale);
    s.finish(b,0,false,done);
    auto c=s.pick().value();
    assert(s.cancel(c.h));
    auto end=s.finish(c,1,false,done);
    assert(end.terminal && end.cancelled && !end.emitted);
    for(unsigned j=3;j<=8;++j){
        auto first=s.pick().value();
        assert(first.id==j);
        s.finish(first,0,false,done);
        auto last=s.pick().value();
        assert(last.id==j);
        auto eos=s.finish(last,1,true,done);
        assert(eos.terminal && !eos.cancelled && eos.emitted==1);
    }
    assert(!s.pick());
    std::cout<<"PASS 5 quanta, 3 large prompts + 1 decoder, EOS, cancellation, queue cap, slot reuse\n";
}
