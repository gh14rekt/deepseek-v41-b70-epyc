#pragma once
#include <stdexcept>
namespace matrix165 {
struct Case {
    long request;
    int spans;
    bool short_prompt;
    bool verify;
};
#ifdef OWN_LAB_UNION177
// Alternate the order across lengths. The 1080 poisoned-history proof
// exercises all prompt changes, never the alternative cache policy.
#ifdef OWN_LAB_JOINT182
constexpr bool joint182(long rid){
    return rid==1080 || rid==1040 || rid==1050 || rid==1100 || rid==1110;
}
#endif
constexpr bool candidate177(long rid) {
#ifdef OWN_LAB_JOINT182
    return joint182(rid) || rid==1030 || rid==1060 || rid==1090 || rid==1120;
#elif defined(OWN_LAB_X2178)
    return rid==1080 || rid==1030 || rid==1040 || rid==1050;
#else
    return rid==1080 || rid==1040 || rid==1050 || rid==1100 || rid==1110;
#endif
}
#endif
inline constexpr Case table[]={
    {1010,1,false,false},
    {1070,8,false,true},{1080,8,true,true},
#ifdef OWN_LAB_TAIL170
    {1030,4,false,true},{1040,4,true,true},
    {1050,4,true,true},{1060,4,false,true},
    {1090,4,false,true},{1100,4,true,true},
    {1110,4,true,true},{1120,4,false,true}
#elif defined(OWN_LAB_X2178) && !defined(OWN_LAB_JOINT182)
    {1030,4,true,false},{1040,4,true,false},{1050,4,true,false}
#elif defined(OWN_LAB_UNION177)
    {1030,4,true,false},{1040,4,true,false},
    {1050,8,true,false},{1060,8,true,false},
    {1090,16,true,false},{1100,16,true,false},
    {1110,32,true,false},{1120,32,true,false}
#elif defined(OWN_LAB_OWNERS176)
    {1030,4,true,false},{1040,4,true,false},
    {1110,32,true,false},{1120,32,true,false}
#elif defined(OWN_LAB_X1173)
    {1030,4,true,false},{1040,4,true,false}
#elif defined(OWN_LAB_RETENTION174)
    {1030,4,true,false},{1040,4,true,false},
    {1050,4,true,false},{1060,4,true,false},
    {1090,8,true,false},{1100,8,true,false},
    {1110,32,true,false},{1120,32,true,false}
#elif defined(OWN_LAB_FLOW172)
    {1040,4,true,false},{1110,32,true,false}
#elif defined(OWN_LAB_CONFIRM169)
    {1030,4,true,false},{1040,4,true,false},
    {1050,8,true,false},{1060,8,true,false},
    {1090,16,true,false},{1100,16,true,false},
    {1110,32,true,false},{1120,32,true,false}
#elif defined(OWN_LAB_BAND166)
    {1030,4,true,false},{1040,4,true,false}
#ifdef OWN_LAB_RETAINED168
    ,{1050,4,true,false},{1060,4,true,false}
#endif
#else
    {1030,4,false,false},{1040,4,true,false},
    {1050,8,true,false},{1060,8,false,false},
    {1090,16,false,false},{1100,16,true,false},
    {1110,32,true,false},{1120,32,false,false}
#endif
};
inline const Case &get(long request) {
    for(auto &t:table)if(t.request==request)return t;
    throw std::runtime_error("165 unknown arm");
}
inline bool next(long before,long after) {
    long old=0;
    for(auto &t:table) {
        if(t.request==after)return before==old;
        old=t.request;
    }
    return false;
}
inline bool accelerated(long rid) {
    const auto &v=get(rid);
    return v.short_prompt || v.verify;
}
}
