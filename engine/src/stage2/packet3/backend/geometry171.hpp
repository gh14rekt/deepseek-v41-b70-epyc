#pragma once
#ifdef OWN_LAB_CAP183
#include "shape184.hpp"
#include "limits183.hpp"
#endif
#include <stdexcept>
#ifdef OWN_LAB_EDGE175
#include "edge175.hpp"
#endif
namespace span171 {
// Full 256-row blocks, grouped backwards from the last complete span.
// For a paired proof split one aligned first span into two live groups.
// Position arithmetic in the model always uses absolute token indices.
struct Geometry {
    int blocks,spans,k;
    bool divided;
    // First position of the spans. Zero for a fresh prompt. An append starts
    // behind a committed history: counts stay relative, positions absolute.
    int base;
    // A short append is one incomplete span that is also the last one. Its
    // slots stand for the newest columns of a complete one.
    static constexpr int short262=4;
#ifdef OWN_LAB_SHORT276
    static constexpr int least=int(serve184::Shape::least276);
#else
    static constexpr int least=16;
#endif
    explicit constexpr Geometry(int b,int split=0,int from=0):blocks(b),spans(0),k(0),divided(split!=0),base(from) {
#ifdef OWN_LAB_CAP183
        constexpr int most=int(cap183::prompt/256);
#else
        constexpr int most=512;
#endif
        if(b<(from?short262:least) || b>most || (divided && (b%16 || b<32 || b>496 || split<1 || split>15)))
            throw std::runtime_error("171 block count");
        if(from<0 || from%256 || from>256*(most-b) || (from && (divided || from<4096)))
            throw std::runtime_error("262 span base");
        spans=(b+15)/16+int(divided);
        k=divided ? split:1+(b-1)%16;
    }
    constexpr int before(int span) const {
        if(span<0 || span>spans)throw std::runtime_error("171 span cursor");
        if(span==0)return 0;
        if(span==1)return k;
        return divided ? 16*(span-1):k+16*(span-1);
    }
    constexpr int live(int span) const {return before(span+1)-before(span);}
    constexpr int at(int span,int slot) const {
        if(slot<0 || slot>=live(span))throw std::runtime_error("171 inactive slot");
        return base+256*(before(span)+slot);
    }
    constexpr int cursor(long pos) const {
        if(pos<base || pos%256 || pos>end())throw std::runtime_error("171 position");
        pos-=base;
        if(!pos)return 0;
        if(pos==256*k)return 1;
        const int q=int(pos/256)-(divided?0:k);
        if(q<=0 || q%16)throw std::runtime_error("171 interior block");
        return 1+q/16;
    }
    constexpr int end() const {return base+256*blocks;}
    constexpr int start(int span) const {return base+256*before(span);}
    // Blocks whose first row lies at or beyond an absolute position.
    constexpr int from(int pos) const {
        if(pos<0 || pos%256)throw std::runtime_error("262 threshold");
        return pos<=base ? blocks : pos>=end() ? 0 : (end()-pos)/256;
    }
    constexpr int late() const {return end()-4096;}
    constexpr int last() const {return blocks<16?blocks:16;}
    // First live slot of an upper layer in the last span. The rows that later
    // layers, windows, the draft and the head need lie at or behind it, or the
    // layer runs every slot and continues the windows of the history.
    constexpr int band(int layer) const {
        if(layer<22)return 0;
        if(layer>=40)throw std::runtime_error("262 band layer");
        const int need=128+(39-layer)*127, first=(4096-need)/256/2*2-(16-last());
        return first>0 ? first/2*2 : 0;
    }
    // Slots of the reused selections above L20 whose lists are still short.
    // Only a fresh prompt below a complete span runs any of them.
    constexpr int fills() const {
        int n=0;
        if(!base && blocks<16)for(int l=24;l<40;l+=4)n+=band(l)<2?2-band(l):0;
        return n;
    }
    constexpr int lost(int layer=40) const {
        int n=0;
        for(int l=22;l<layer;++l)n+=band(l);
        return n;
    }
    constexpr int links(int span) const {return before(span)-span;}
    constexpr int shifted(int span,long pos) const {
        if(pos<start(span) || pos>=base+256*before(span+1) || pos%256)
            throw std::runtime_error("171 absolute position");
        return int(pos)-base+256*(16*span-before(span));
    }
    constexpr int totalLinks(int span,int start,bool fast) const {
        const int n=fast && span==spans ? spans-1:span;
#ifdef OWN_LAB_EDGE175
        return links(n)*((fast?20:40)-start)+(span-n)*(15*(40-start)-172);
#else
        return links(n)*((fast?20:40)-start)+(span-n)*((last()-1)*(40-start)-lost());
#endif
    }
};
static_assert(Geometry(16).lost()==188 && Geometry(16).band(39)==14 && Geometry(16).band(22)==6);
#ifdef OWN_LAB_CAP183
inline Geometry fixture(long request){
    const auto &s=serve184::active(request);
    return Geometry(int(s.aligned-s.base)/256,0,int(s.base));
#else
constexpr Geometry fixture(long request){
#ifdef OWN_LAB_EDGE175
    return Geometry(edge175::fixture(request).physical/256);
#endif
    switch(request) {
      case 1010:return Geometry(16);
      case 1070:return Geometry(128);
      case 1080:return Geometry(128,1);
      case 1030:return Geometry(64);
      case 1040:return Geometry(64,8);
      case 1050:case 1060:return Geometry(64+15);
      case 1090:case 1100:return Geometry(64+1);
      case 1110:case 1120:return Geometry(64+7);
      default:throw std::runtime_error("171 fixture");
    }
#endif
}
}
