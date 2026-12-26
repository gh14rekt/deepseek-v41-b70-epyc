#pragma once
// The expert half of one resident layer over a span of n slots, with the next
// slot's exchange already under way while this slot is finished.
//
// X3 carries a slot's activations to the other cards. X3(s+1) used to leave
// after down(s). Here its payload is ready before X3(s) has arrived, so it
// leaves right after it, and down(s) runs beside it. Two buffers in turn hold
// the activations, two more the outputs. The output of slot s rides on X3(s+2).
#include <stdexcept>
namespace wave275 {
constexpr int most=16;
constexpr int none=-1;
// One visit of slot s. Ops: gate, swiglu, down, post, direct, push(slot, output carried), join.
template<class Ops> void visit(int s,int n,Ops &&o) {
    if(n<2 || n>most || s<0 || s>=n)throw std::runtime_error("275 slot");
    const bool last=s==n-1;
    if(!s){
        o.gate(0);
        o.swiglu(0);
        o.push(0,none);
    }
    if(!last){
        o.gate(s+1);
        o.swiglu(s+1);
    }
    o.join(s);
    if(!last)o.push(s+1,s?s-1:none);
    if(s>=2)o.post(s-2);
    if(last){                    // no later exchange is left to carry the last two outputs
        o.direct(s-1);
        o.post(s-1);
    }
    o.down(s);
    if(last){
        o.direct(s);
        o.post(s);
    }
}
// Which of the two buffers. The last output lies where the last output always
// lay (0), so the next layer's first exchange still meets another region.
constexpr unsigned act(int s){ return unsigned(s)&1u; }
constexpr unsigned out(int s,int n){ return unsigned(n-1-s)&1u; }
constexpr unsigned act_words=1792u*2304, out_words=256u*5120;
// Exchanges of the old order that no longer exist: two per slot but the last,
// now one per slot. The two last outputs travel on the compute queue.
constexpr unsigned saved(int n){ return unsigned(2*(n-1)-n); }
// The collapse behind a post is never computed: every visit starts without one
// (tpm_card clears mx_ready) and the next layer's phase 0 makes its own. The
// ledger of post181.inc still counts the slots it covers. It stops at layer 18.
template<class E,class X> void no_collapse(E &e,int c,int l,int s,X *x){
    if(!e.trial181(l))return;
    bool pp=true;
    e.send181(c,l,s,pp,x);
    if(pp)throw std::runtime_error("275 unexpected collapse");
}
// What one card has done in a layer. Refuses every other order.
struct Count {
    int next=0,layer=none,span=none,n=0,sent=none,arrived=none,downs=0,posts=0,outs=0;
    unsigned groups=0;
    static void need(bool ok){ if(!ok)throw std::runtime_error("275 order"); }
    void enter(int block,int l,int s,int width){
        need(block>=0 && l>=0 && width>=2 && width<=most && s==next && s<width);
        if(!s){
            need(layer==none && sent==none && arrived==none && !downs && !posts && !outs);
            layer=l;span=block;n=width;
        }
        need(layer==l && span==block && n==width && downs==s && sent==(s?s:none) && arrived==s-1);
    }
    void push(int s,int carried){
        need(s<n && s==sent+1 && arrived==sent && carried==(s>=2?s-2:none) && (carried==none || (carried<downs && carried==outs)));
        sent=s;
    }
    void join(int s){
        need(s==sent && s==arrived+1);
        arrived=s;
        if(s>=2)++outs;
    }
    void direct(int s){ need(s==outs && s>=n-2 && s<downs && arrived==n-1); ++outs; }
    void down(int s){ need(s==downs && s==arrived); ++downs; }
    void post(int s){ need(s==posts && s<outs); ++posts; }
    void leave(int s){
        const bool last=s==n-1;
        need(s==next && downs==s+1 && arrived==s && sent==(last?s:s+1) && posts==(last?n:s>=2?s-1:0) && outs==posts);
        if(++next==n){ const unsigned g=groups+1; *this=Count{}; groups=g; }
    }
    void done(unsigned expect)const{ need(!next && layer==none && groups==expect); }
};
}
