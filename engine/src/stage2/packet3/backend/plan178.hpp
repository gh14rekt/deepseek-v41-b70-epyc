#pragma once
#include <stdexcept>
#include <cstddef>
#include <cstdint>
namespace x2_178 {
// A visit is named by its newly produced row group. It first transmits
// the previous OA, optionally carrying the OB from two slots ago.
// The final visit (16) retires the outstanding OA using the direct path.
constexpr int none=-1, final=16;
constexpr int mix(int slot,bool dual){
    if(slot<0 || slot>=16)throw std::runtime_error("178 mix slot");
    return dual?(slot%3==0?0:slot%3==1?17:16):((slot&1)?17:0);
}
struct Plan {
    int a,send1,send2,c,b;
    bool direct1,direct2;
};
constexpr Plan at(int i,bool dual){
    if(i<0 || i>16)throw std::runtime_error("178 visit index");
    if(i==16)return {none,none,none,none,15,true,true};
    if(i==0)return {0,none,none,none,none,false,false};
    const int c=dual && i>=2?i-2:none;
    return {i,i-1,c,c,i-1,false,!dual || i==15};
}
// owner -> destination geometry, applied identically inside each copy.
constexpr unsigned ob(unsigned col,unsigned row,unsigned me){
    if(me>=8 || row>=256 || col>=640)throw std::runtime_error("178 OB index");
    return row*5120+me*640+col;
}
// A joined X1 or X3 may carry a second, disjoint range. xp8 only
// remembers the primary range. Hold the extra range until the end of
// the visit (the gang drains all queues between visits), or a ready
// rendezvous ordered after the local reader and before a peer rewrite.
// Only one extra OB can be live per phase. Reject unexpected writers.
struct ExtraOB {
    unsigned reads=0,waits=0;
    uint32_t seq=0,first=0;
    int slot=none;
    bool waited=false;
    void receive(unsigned off,uint32_t id,int old){
        if(!off || !id || seq || waited || slot!=none || old<0 || old>=14)
            throw std::runtime_error("joined OB lifetime");
        first=off;seq=id;slot=old;++reads;
    }
    bool conflicts(unsigned off,std::size_t words,uint32_t id)const{
        constexpr std::size_t size=256u*5120;
        if(!seq || off>=std::size_t(first)+size || std::size_t(off)+words<=first)return false;
        if(waited || off!=first || words!=size || slot!=13 || !id || id!=seq+1)
            throw std::runtime_error("unexpected joined OB writer");
        return true;
    }
    void ready(){
        if(!seq || waited || slot!=13)throw std::runtime_error("unmatched joined OB ready");
        waited=true;++waits;
    }
    void end(int old){
        if(!seq || old!=slot || waited!=(slot==13))
            throw std::runtime_error("missing joined OB fence");
        seq=first=0;slot=none;waited=false;
    }
    void verify(unsigned groups)const{
        if(seq || waited || slot!=none || reads!=groups*14 || waits!=groups)
            throw std::runtime_error("joined OB coverage");
    }
};
struct Track {
    int next=0,pending=none;
    unsigned submitted=0,joined=0,b=0,c=0,fused=0;
    void start(int visit,bool dual,int unext) {
        auto z=at(visit,dual);
        if(next!=visit || b!=unsigned(visit>0?visit-1:0) || unext!=int(c) ||
           pending!=z.send2 || submitted!=joined || (z.a!=none && z.send2!=none && mix(z.a,dual)==mix(z.send2,dual)))
            throw std::runtime_error("178 live range");
        ++next;
    }
    void push(int slot) {
        if(slot<0 || slot>=14 || submitted!=joined || slot!=int(submitted) || slot!=pending ||
           next!=slot+3)throw std::runtime_error("178 OB push");
        ++submitted;
    }
    void join(int slot) {
        if(slot<0 || slot!=pending || slot!=int(joined) || submitted!=joined+1)
            throw std::runtime_error("178 OB join");
        pending=none;
        ++joined;
    }
    void beforeB(int slot,bool direct) {
        if(slot!=int(b) || slot>=16 || pending!=none || int(c)!=slot || submitted!=joined ||
           (!direct && slot>=14) || (slot==15 && (c!=15 || mix(slot,true)==16)))
            throw std::runtime_error("178 OB producer");
        ++b;
        if(!direct)pending=slot;
        else ++fused;
    }
    void afterC(int slot,int unext) {
        if(slot!=int(c) || b!=c+1 || pending!=none || submitted!=joined || unext!=slot+1)
            throw std::runtime_error("178 OB consumer");
        ++c;
    }
    void close(bool dual)const{
        if(next!=17 || pending!=none || submitted!=joined || joined!=(dual?14u:0u) ||
           b!=16 || c!=16 || c!=fused+joined)
            throw std::runtime_error("178 incomplete layer");
    }
};
}
