#define OWN_LAB_UNION177 1
#define OWN_LAB_CONFIRM169 1
#define OWN_LAB_BAND166 1
#define OWN_LAB_RETAINED168 1
#define OWN_LAB_X1173 1
#include "order165.hpp"
#include "retained168_plan.hpp"
#include "x1_plan173.hpp"
#include "owner176.hpp"
#include <cassert>
#include <cstdio>
int main() {
    constexpr int n[]={1,8,8,4,4,8,8,16,16,32,32};
    constexpr long r[]={1010,1070,1080,1030,1040,1050,1060,1090,1100,1110,1120};
    static_assert(sizeof(matrix165::table)/sizeof(*matrix165::table)==11);
    unsigned copies=0,gates=0;
    for(int i=0;i<11;++i){
        auto v=matrix165::get(r[i]);
        auto on=matrix165::candidate177(r[i]);
        assert(matrix165::next(i?r[i-1]:0,r[i]));
        assert(v.spans==n[i] && v.verify==(i==1 || i==2) && v.short_prompt==(i>=2));
        assert(on==(i==2 || i==4 || i==5 || i==8 || i==9));
        assert(retained168::first(r[i])==(i>=2?2:15));
        unsigned s=v.spans;
        if(!on)continue;
        assert(2*(38*s-20*(s-1))*15-376+s*225<=31200);
        for(unsigned b=0;b<s;++b)for(int l=2;l<=20;++l)if(x1_173::selected(l)){
            assert(l!=14 && l!=8 && l!=2 && l!=20);
            copies+=15;
        }
        gates+=16*s;
    }
    assert(copies==68*225 && gates==68*16);
    std::printf("177 coverage %u copies %u gated blocks\n",copies,gates);
}
