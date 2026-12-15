#include <cassert>
#include <limits>
#define OWN_LAB_DRAFT128 1
#include "../engine/src/stage2/packet3/backend/gate88.hpp"
int main(){
    float s[7]={1,1,1,1,1,1,1};
    assert(narrow128(8,s,10)==4);
    for(int mask=0;mask<128;mask++){
        for(int i=0;i<7;i++)s[i]=(mask&(1<<i))?.49f:1.f;
        int w=solo_width88(s,100);
        assert(narrow128(w,s,20)==w);
        assert(narrow128(w,s,30)==((mask&15)?4:w));
        assert(narrow128(w,s,0)==w);
    }
    s[0]=std::numeric_limits<float>::quiet_NaN();
    assert(narrow128(6,s,30)==6);
    for(auto &x:s)x=.5f;
    assert(narrow128(6,s,30)==6);
}
