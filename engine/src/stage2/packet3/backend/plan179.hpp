#pragma once
#include "limits183.hpp"
#include <stdexcept>
#include <cstdint>

namespace ff179 {
inline bool resident(int layer){
    return layer>=3 && layer<=19 && layer!=8 && layer!=14;
}
// A span has sixteen fully initialized slots. Store a complete local FFN
// slice until its successor issues the next X3. Keep the final BCS X4 and
// the last direct exchange unchanged. Never reuse OB before the post.
constexpr bool leave(int slot){return slot>=0 && slot<14;}
constexpr bool bring(int slot){return slot>=1 && slot<=14;}
struct Plan {
    int l=-1,span=-1,next=0,pending=-1;
    unsigned groups=0,holds=0,copies=0,posts=0,peers=0;
    uint32_t seq=0,mask=0;
    bool inside=false,joined=false;
    static void need(bool ok){ if(!ok)throw std::runtime_error("179 slot order"); }
    void enter(int block,int layer,int slot){
        need(block>=0 && block<int(cap183::spans) && resident(layer) && !inside && slot==next && slot>=0 && slot<16);
        need(!mask && !seq && !joined && holds==posts+unsigned(bring(slot)) && copies==posts);
        if(!slot){
            need(pending==-1 && l==-1 && span==-1);
            span=block;l=layer;
        }
        need(span==block && l==layer && pending==(bring(slot)?slot-1:-1));
        inside=true;
    }
    void push(int c,int dst,int s,unsigned id){
        need(inside && s==next && bring(s) && pending==s-1 && !joined && id>0 && (!seq || id==seq));
        need(c>=0 && c<8 && dst>=0 && dst<8 && dst!=c && !(mask&(1u<<dst)));
        seq=id;
        mask|=1u<<dst;
        ++peers;
    }
    void receive(int c,int s,unsigned id){
        need(inside && s==next && bring(s) && c>=0 && c<8 && pending==s-1 && seq && seq==id);
        need(mask==(255u^(1u<<c)) && peers==(copies+1u)*7 && !joined);
        joined=true;
        ++copies;
    }
    void post(int s){
        need(inside && s==next && bring(s) && pending==s-1 && joined && copies==posts+1);
        pending=-1;
        joined=false;
        seq=mask=0;
        ++posts;
    }
    void finish(int s){
        need(inside && s==next && !joined && !seq && !mask && pending==-1 && copies==posts && holds==posts);
        if(leave(s)){
            pending=s;
            ++holds;
        }
        if(++next==16){
            next=0;
            l=span=-1;
            ++groups;
        }
        inside=false;
    }
    void done(unsigned expect)const{
        need(!inside && !joined && !seq && !mask && !next && l==-1 && span==-1 && pending==-1 &&
             groups==expect && holds==14*expect && copies==holds && posts==copies && peers==7*copies);
    }
};
}
