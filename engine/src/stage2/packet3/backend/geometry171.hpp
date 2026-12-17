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
    explicit constexpr Geometry(int b,int split=0):blocks(b),spans(0),k(0),divided(split!=0) {
#ifdef OWN_LAB_CAP183
        if(b<16 || b>int(cap183::prompt/256) || (divided && (b%16 || b<32 || b>496 || split<1 || split>15)))
#else
        if(b<16 || b>512 || (divided && (b%16 || b<32 || b>496 || split<1 || split>15)))
#endif
            throw std::runtime_error("171 block count");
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
        return 256*(before(span)+slot);
    }
    constexpr int cursor(long pos) const {
        if(pos<0 || pos%256 || pos>blocks*256)throw std::runtime_error("171 position");
        if(!pos)return 0;
        if(pos==256*k)return 1;
        const int q=int(pos/256)-(divided?0:k);
        if(q<=0 || q%16)throw std::runtime_error("171 interior block");
        return 1+q/16;
    }
    constexpr int end() const {return 256*blocks;}
    constexpr int late() const {return end()-4096;}
    constexpr int links(int span) const {return before(span)-span;}
    constexpr int shifted(int span,long pos) const {
        if(pos<256*before(span) || pos>=256*before(span+1) || pos%256)
            throw std::runtime_error("171 absolute position");
        return int(pos)+256*(16*span-before(span));
    }
    constexpr int totalLinks(int span,int start,bool fast) const {
        const int n=fast && span==spans ? spans-1:span;
#ifdef OWN_LAB_EDGE175
        return links(n)*((fast?20:40)-start)+(span-n)*(15*(40-start)-172);
#else
        return links(n)*((fast?20:40)-start)+(span-n)*(15*(40-start)-188);
#endif
    }
};
#ifdef OWN_LAB_CAP183
inline Geometry fixture(long request){
    return Geometry(serve184::active(request).aligned/256);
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
