#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
namespace owner176 {
constexpr unsigned cards=8,pieces=2,m=256,h=5120,w=5*h,k=w/cards,r=m/cards;
constexpr unsigned packet=h+4,panel=packet*r,slab=pieces*m*w;
constexpr unsigned routebytes=(cards-1)*r*pieces*k*4, gatebytes=(cards-1)*panel*4;
constexpr unsigned oldbytes=cards*routebytes;
static_assert(k==3200 && panel%16==0 && panel*8<=7u*m*2304 && (slab%32)==0);
static_assert(routebytes==5734400 && gatebytes==4591104 && oldbytes==45875200);
constexpr unsigned routed(unsigned me,unsigned step,unsigned cell) {
    return (((me+step)&7u)*r*pieces+cell/k)*w+me*k+cell%k;
}
constexpr unsigned row(unsigned rank,unsigned inner,unsigned li) {
    return ((rank*r+inner)*pieces+li)*w;
}
constexpr unsigned out(unsigned rank,unsigned inner) {return (rank*r+inner)*packet;}
inline void geometry(unsigned me,unsigned off,unsigned stride,unsigned n,unsigned lo,unsigned hi,
                     unsigned seq,bool protect,unsigned region,size_t maxwords) {
    if(me>=cards || stride!=w || n!=pieces*m || lo!=me*k || hi!=lo+k || !seq ||
       protect || off!=region || !off || off%16 || size_t(off)+slab>maxwords)
        throw std::invalid_argument("176 route geometry");
}
struct Counts {
    unsigned route=0,left=0,right=0,compared[2]{},before[2]{};
#ifdef OWN_LAB_CAP183
    void visit(int p,int l,unsigned spanEnd=0) {
#else
    void visit(int p,int l) {
#endif
        if(p<0 || p%int(m) || (l!=-1 && l!=1 && l!=14))
            throw std::logic_error("176 wrong phase");
        auto &count=l==-1?route:(l==1?left:right);
        if(unsigned(p)/m!=count || (l<0 && (left!=route || right>left || left-right>=16)) ||
#ifdef OWN_LAB_CAP183
           (l==1 && route!=left+1) || (l==14 && (route!=left || left<=right || (spanEnd ? left!=spanEnd : left%16))))
#else
           (l==1 && route!=left+1) || (l==14 && (route!=left || left<=right || left%16)))
#endif
            throw std::logic_error("176 schedule");
        ++count;
    }
#ifdef OWN_LAB_CAP183
    void end(unsigned blocks,unsigned proof,unsigned expected=0,unsigned proofBlocks=128)const {
        if((expected ? blocks!=expected : blocks%16) || (proof && (proofBlocks<16 || proofBlocks>128 || proof!=proofBlocks)) || route!=blocks || left!=blocks || right!=blocks ||
#else
    void end(unsigned blocks,unsigned proof)const {
        if(blocks%16 || (proof && proof!=128) || route!=blocks || left!=blocks || right!=blocks ||
#endif
           compared[0]!=proof || compared[1]!=proof || before[0]!=proof || before[1]!=proof)
            throw std::logic_error("176 proof coverage");
    }
};
}
