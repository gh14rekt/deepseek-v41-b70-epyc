#include <cassert>
#include <cstdio>
#include <initializer_list>
#define OWN_LAB_MATRIX165 1
#define OWN_LAB_SKIP161 1
#define OWN_LAB_CONE164 1
#define OWN_LAB_DRAFT128 1
#define OWN_LAB_SHORT138 1
#define OWN_LAB_PROFILE141 1
#define OWN_LAB_INDEX147 1
#define OWN_LAB_OWNER146 1
#define OWN_LAB_RESIDENT153 1
#define OWN_LAB_FLOOR141 45
#include "gate88.hpp"
#include "cone164_plan.inc"
#include "mhc162_plan.inc"
#include "token159_plan.inc"
int main() {
    int index=0, measured=0, old=0;
    for(const auto &trial:matrix165::table) {
        const auto rid=trial.request;
        auto sp=unsigned(trial.spans);
        assert(matrix165::next(old,rid) && !matrix165::next(rid,rid));
        for(auto &k:matrix165::table)
            assert(matrix165::next(k.request,rid)==(k.request==old));
        assert(sp<=32 && sp*4096+(sp==32?1024:4096)<=132096);
        assert(floor138(rid)==(index?45:-1));
        assert(Token159::selected(rid) && Token159::proof(rid)==(index<3));
        assert(Mhc162::proof(rid)==(index==1));
        assert(Mhc162::enabled(rid)==(trial.short_prompt||trial.verify));
        assert(Plan164::old(rid,sp)==(trial.short_prompt?sp-1:0));
        if(index>=3) {
            assert(!trial.verify && sp==(4u<<(measured/2)));
            assert(trial.short_prompt==bool((measured/2+measured)%2));
            ++measured;
        }
        old=int(rid);
        ++index;
    }
    assert(index==11 && measured==8);
    for(long r:{0,1020,1081,1130}) {
        assert(!matrix165::next(0,r));
        bool caught=false;
        try{matrix165::get(r);}catch(const std::runtime_error &){caught=true;}
        assert(caught);
    }
    puts("PASS 165 admission, order, budget, roles and guard profiles");
}
