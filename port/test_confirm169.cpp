#define OWN_LAB_CONFIRM169 1
#define OWN_LAB_BAND166 1
#define OWN_LAB_RETAINED168 1
#include "order165.hpp"
#include "retained168_plan.hpp"
#include <cassert>
#include <cstdio>
int main(){
    using namespace retained168;
    constexpr int n[]={1,8,8,4,4,8,8,16,16,32,32};
    constexpr long r[]={1010,1070,1080,1030,1040,1050,1060,1090,1100,1110,1120};
    static_assert(sizeof(matrix165::table)/sizeof(*matrix165::table)==11);
    static_assert(chosen169==2 || chosen169==9 || chosen169==14 || chosen169==15);
    for(int i=0;i<11;i++) {
        const auto &v=matrix165::get(r[i]);
        const bool alt=i==2 || i==4 || i==5 || i==8 || i==9;
        assert(v.spans==n[i] && v.verify==(i==1 || i==2) && v.short_prompt==(i>=2));
        assert(matrix165::accelerated(r[i])==(i>0));
        assert(selected169(r[i])==alt && first(r[i])==(alt?chosen169:15));
        assert(matrix165::next(i?r[i-1]:0,r[i]));
        for(int j=0;j<11;j++)assert(matrix165::next(r[j],r[i])==(j==i-1));
        const int copies=30*((40-first(r[i]))*n[i]-(v.short_prompt?18*(n[i]-1):0)-
                        (alt?2*(n[i]-1):0))-(alt?2*188:0);
        assert(copies>0 && copies<=24000);
        for(int l=2;l<40;l++)assert(source(first(r[i]),l)==(l<8?0:l<14?1:l<20?2:3));
    }
    for(long k:{1000L,1020L,1130L,1200L}){
        bool failed=false;
        try{(void)first(k);}catch(const std::runtime_error&){failed=true;}
        assert(failed);
    }
    std::puts("169 selector, capacities and plan PASS");
}
