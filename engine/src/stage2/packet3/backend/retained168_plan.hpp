#pragma once
#include <cstddef>
#include <stdexcept>
namespace retained168 {
constexpr unsigned cols=5*5120, slots=16, width=256, guard=4096, row=783360;
constexpr size_t bytes=size_t(width)*cols*4, stride=bytes+2*guard;
struct Block {unsigned pool;size_t lo,end;};
constexpr Block region(unsigned slot) {
    if(slot>=slots) throw std::runtime_error("168 slot");
    const unsigned pool=slot<7?1u:slot<14?2u:0u;
    const auto offset=(pool?0u:168*row)+(slot%7)*stride;
    return {pool,offset,offset+stride};
}
static_assert(region(6).end<=240u*row && region(13).end<=240u*row && region(15).end<=240u*row);
static_assert(region(14).lo>=48u*row && stride%guard==0 && region(14).lo%guard==0);
#ifdef OWN_LAB_CONFIRM169
constexpr int chosen169=2;
constexpr bool selected169(long rid) {
#ifdef OWN_LAB_CAP183
    if(rid==1090)return false; // reference retains the entire S15 prefix
#endif
#ifdef OWN_LAB_UNION177
    if(rid==1030 || rid==1060 || rid==1090 || rid==1120)return true;
#endif
#ifdef OWN_LAB_OWNERS176
    if(rid==1030 || rid==1120)return true;
#endif
#ifdef OWN_LAB_RETENTION174
    if(rid==1030 || rid==1060 || rid==1090 || rid==1120)return true;
#endif
#ifdef OWN_LAB_X1173
    if(rid==1030)return true;
#endif
    switch(rid){
      case 1010:case 1070:case 1030:case 1060:case 1090:case 1120:return false;
      case 1080:case 1040:case 1050:case 1100:case 1110:return true;
      default:throw std::runtime_error("169 unknown case");
    }
}
constexpr int first(long rid) {return selected169(rid)?chosen169:15;}
#else
constexpr int first(long rid) {
    switch(rid){
      case 1010:case 1070:case 1030:return 15;
      case 1040:return 14;
      case 1050:return 9;
      case 1060:case 1080:return 2;
      default:throw std::runtime_error("168 schedule");
    }
}
#endif
constexpr int source(int split,int layer) {
    if((split!=15 && split!=14 && split!=9 && split!=2) || layer<0 || layer>=40)
        throw std::runtime_error("168 source");
    int L=layer?layer:split-1;
    return L>=20?3:L>=14?2:L>=8?1:0;
}
// L1 packs before producer binding. L14 reads just before produce37
// advances a resident cursor. No cold bank or completed group may be live.
inline void cursor(bool prefix,bool bound,bool live,int next,size_t groups,
                   int slot,long position,int layer,long base) {
    if(slot<0 || slot>=16 || position<256L*slot || position%256 ||
       bound==prefix || live || groups || next!=(prefix?0:slot) ||
       (!prefix && slot && (layer!=14 || base!=position-256L*slot)))
        throw std::runtime_error("168 invalid retained cursor");
}
struct Track {
    unsigned sent=0,used=0,guards=0;
#ifdef OWN_LAB_SPAN171
    void put171(unsigned slot,long pos,unsigned prior,unsigned live) {
        if(live<1 || live>16 || slot>=live || pos!=long(sent)*256 ||
           sent!=prior+slot || used!=prior || guards!=2*prior)
            throw std::runtime_error("171 pack order");
        ++sent;
    }
    void get171(unsigned slot,long pos,unsigned prior,unsigned live) {
        if(live<1 || live>16 || slot>=live || pos!=long(used)*256 ||
           used!=prior+slot || sent!=prior+live || guards!=2*prior)
            throw std::runtime_error("171 consume order");
        ++used;
    }
    void fence171(unsigned prior,unsigned live) {
        if(live<1 || live>16 || used!=sent || used!=prior+live || guards!=2*prior)
            throw std::runtime_error("171 premature retirement");
        guards+=2*live;
    }
    void check171(unsigned total) const {
        if(used!=sent || used!=total || guards!=2*total)
            throw std::runtime_error("171 live history");
    }
#endif
    void put(unsigned slot,long pos) {
        if(slot>=16 || sent!=unsigned(pos/256) || pos!=long(sent)*256 ||
           sent%16!=slot || used!=sent-slot || guards!=2*used)
            throw std::runtime_error("168 pack order");
        ++sent;
    }
    void get(unsigned slot,long pos) {
        if(slot>=16 || pos!=long(used)*256 || used%16!=slot || sent!=used-slot+16 ||
           guards!=2*(used-slot))
            throw std::runtime_error("168 consume order");
        ++used;
    }
    void fence(unsigned span) {
        if(used!=sent || used!=16*(span+1) || guards!=32*span)
            throw std::runtime_error("168 premature retirement");
        guards+=32;
    }
    void check(unsigned span) const {
        if(used!=sent || used!=span*16 || guards!=span*32)
            throw std::runtime_error("168 live history");
    }
};
}
