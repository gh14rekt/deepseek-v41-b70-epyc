#pragma once
#ifdef OWN_LAB_COPY277
#include "copy277.hpp"
#endif
#ifdef OWN_LAB_MATRIX165
#include "order165.hpp"
#ifdef OWN_LAB_X1173
#include "x1_plan173.hpp"
#ifdef OWN_LAB_X2178
#include "plan178.hpp"
#ifdef OWN_LAB_FF179
#include "plan179.hpp"
#include "wave275.hpp"
#ifdef OWN_LAB_POST181
#include "plan181.hpp"
#endif
#endif
#endif
#endif
#ifdef OWN_LAB_TAIL170
#include "tail170_plan.hpp"
#ifdef OWN_LAB_SUFFIX195
#include "suffix195.hpp"
#endif
#endif
#ifdef OWN_LAB_RETAINED168
#include "retained168_plan.hpp"
#endif
#endif
// DSpark scores are zero based. Width includes the target anchor.
// Six guesses are never used. Missing or invalid scores fail closed.
inline int solo_width88(const float *score, int left) {
    if (left < 7) return 6;
    for (int j=0; j<6; ++j) {
        const float minimum = j<5 ? 0.80f : 0.70f;
        if (!(score[j]>=minimum && score[j]<=1.0f)) return 6;
    }
    return 8;
}

#ifdef OWN_LAB_DRAFT128
// Only the isolated BCS worker can request narrowing. Draft cost stays fixed.
inline int narrow128(int width, const float *score, long rid) {
    if(rid==10)return 4;
    if(rid!=30 || width!=6)return width;
    for(int j=0;j<4;++j)if(!(score[j]>=0.f && score[j]<=1.f))return width;
    for(int j=0;j<4;++j)if(score[j]<0.5f)return 4;
    return width;
}
#endif

#ifdef OWN_LAB_SHORT138
// Only narrow rounds already selected for 3 proposals. Never shorten on
// invalid confidence. The draft itself is identical for all policies.
inline int floor138(long rid) {
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_INDEX147
#ifdef OWN_LAB_RESIDENT153
#ifdef OWN_LAB_MATRIX165
    if(rid==1110 || rid==1120)return 45;
#endif
    if(rid>=1010 && rid<=1100 && rid%10==0)return rid<=1020?-1:45;
#endif
#ifdef OWN_LAB_CARRY148
    if(rid>=810 && rid<=860 && rid%10==0)return rid==810?-1:45;
#endif
    if(rid>=710 && rid<=760 && rid%10==0)return rid<=730?-1:45;
#endif
    if(rid>=610 && rid<=670 && rid%10==0)return rid<=630?-1:45;
#endif
#ifdef OWN_LAB_PROFILE141
    static_assert(OWN_LAB_FLOOR141==0 || OWN_LAB_FLOOR141==35 ||
                  OWN_LAB_FLOOR141==45 || OWN_LAB_FLOOR141==50);
#ifdef OWN_LAB_EARLY143
    static_assert(OWN_LAB_FLOOR141==45);
    if(rid==510 || rid==520)return -1;
    if(rid>=530 && rid<=560 && rid%10==0)return OWN_LAB_FLOOR141;
    return -2;
#endif
    if(rid==310 || rid==410)return -1;
    if((rid>=320 && rid<=340 && rid%10==0) || rid==430 || rid==440 || rid==470 || rid==480)return OWN_LAB_FLOOR141;
    if(rid==420 || rid==450 || rid==460 || rid==490)return 0;
#endif
    switch (rid) {
    case 10: case 110: return -1; // M2 prime
    case 20: case 50: case 140: case 210: return 0;
    case 120: case 150: case 200: return 35;
    case 130: case 160: case 190: return 45;
    case 30: case 40: case 170: case 180: return 50;
    default: return -2;
    }
}
inline int narrow138(int width, const float *score, long rid) {
    const int floor=floor138(rid);
    if(floor==-1) return 2;
    const int baseline=narrow128(width,score,30);
    if(floor<=0 || baseline!=4) return baseline;
    const float cutoff=floor/100.f;
    return score[0]<cutoff || score[1]<cutoff ? 2 : 4;
}
#endif
