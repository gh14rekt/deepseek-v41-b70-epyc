#include "band166_plan.inc"
#ifdef OWN_LAB_PUBLISH167
#include "publish167.inc"
#else
unsigned layers167(unsigned) const {return 0;}
unsigned early167(unsigned) const {return 0;}
#endif
struct alignas(64) Edges166 {
    unsigned consumed=0,map=0,ready=0,reset=0,retired=0;
} edges166[TILES]{};
unsigned removed166=0;
bool band166() const {
#ifdef OWN_LAB_CONFIRM169
    return retained168::selected169(request115);
#else
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_RETAINED168
    if(request115==1050 || request115==1060)return true;
#endif
    if(request115==1030)return true;
#endif
    return request115==1080 || request115==1040;
#endif
}
unsigned offset166(int L) const {
    return L>=22 && band166() ? Band166::start(L) : 0u;
}
unsigned lost166(int after) const {
    return band166()?Band166::prior(after):0u;
}
unsigned first166(int L) const {
    return L>=22 && band166() && span120+1==spans120() ? Band166::start(L) : 0u;
}
bool omit166() {
    const auto &r=range36;
    const unsigned start=first166(r.begin);
    if(!start)return false;
    if(r.begin>=40 || r.end!=r.begin+1 || r.slot<0 || r.slot>=16 ||
       (r.pass!=1 && r.pass!=2) || !Plan164::enabled(request115))
        throw std::runtime_error("166 unsupported visit");
    Band166::validate(r.begin,start,o.q4_batch44);
    if(unsigned(r.slot)>=start)return false;
    if(!skip_head || pos+256>dr_keep_from)throw std::runtime_error("166 live head or draft");
#ifdef OWN_LAB_SPAN171
    Band166::omit(removed166,r.begin,r.pass,r.slot,pos,grid171().end());
#else
    Band166::omit(removed166,r.begin,r.pass,r.slot,pos,long(spans120())*4096);
#endif
    ++removed166;
    return true;
}
void finish166(long rid) {
#ifdef OWN_LAB_PUBLISH167
    finish167(rid);
#endif
    if(request115!=rid || removed166!=2*lost166(40))
        throw std::runtime_error("166 missed slot");
    const unsigned groups=18*spans120()-dropped161();
    for(int c=0;c<8;c++) {
        auto &v=edges166[c];
        if(v.reset!=groups || v.consumed!=3*groups || v.map!=groups ||
           v.ready!=3*groups || v.retired!=groups)
            throw std::runtime_error("166 first slot copy edge");
        std::fprintf(stderr,"band166 rid=%ld card=%d omitted=%u resets=%u first=%u maps=%u ready=%u retired=%u\n",
            rid,c,removed166,v.reset,v.consumed,v.map,v.ready,v.retired);
        v=Edges166{};
    }
    removed166=0;
}
