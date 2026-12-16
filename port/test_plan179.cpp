#include "plan179.hpp"
#include <cassert>
#include <cstdio>
static unsigned bad=0;
template<class F> void reject(ff179::Plan p,F f){
    try{ f(p); }catch(const std::runtime_error &){++bad;return;}
    throw std::runtime_error("179 test accepted invalid plan");
}
int main(){
    using namespace ff179;
    unsigned order=0;
    for(int c=0;c<8;++c){
        Plan a{};
        a.done(0);
        reject(a,[](auto &s){s.enter(-1,3,0);});
        reject(a,[](auto &s){s.enter(32,3,0);});
        reject(a,[](auto &s){s.enter(0,8,0);});
        reject(a,[](auto &s){s.enter(0,14,0);});
        reject(a,[](auto &s){s.enter(0,3,-1);});
        reject(a,[](auto &s){s.enter(0,3,2);});
        for(int p=0;p<32;++p)for(int l=2;l<=21;++l)if(resident(l)){
            for(int i=0;i<16;++i){
                const bool proof=p==2 && l==4;
                auto id=++order;
                if(proof && i){
                    reject(a,[&](auto &s){s.enter(p+1,l,i);});
                    reject(a,[&](auto &s){s.enter(p,l+1,i);});
                }
                a.enter(p,l,i);
                if(proof){
                    reject(a,[&](auto &s){s.enter(p,l,i);});
                    reject(a,[&](auto &s){s.receive(c,i,id);});
                    reject(a,[&](auto &s){s.post(i);});
                    reject(a,[&](auto &s){s.done(s.groups);});
                    reject(a,[&](auto &s){s.push(c,c,i,id);});
                    reject(a,[&](auto &s){s.push(c,-1,i,id);});
                    reject(a,[&](auto &s){s.push(c,8,i,id);});
                    reject(a,[&](auto &s){s.push(c,(c+1)%8,i,0);});
                    reject(a,[&](auto &s){s.finish(i+1);});
                }
                if(bring(i)){
                    if(proof)reject(a,[&](auto &s){s.finish(i);});
                    for(int k=1;k<8;++k){
                        const int d=(c+k)%8;
                        a.push(c,d,i,id);
                        if(proof){
                            reject(a,[&](auto &s){s.push(c,d,i,id);});
                            reject(a,[&](auto &s){s.push(c,(d+1)%8,i,id+1);});
                            if(k<7)reject(a,[&](auto &s){s.receive(c,i,id);});
                        }
                    }
                    if(proof){
                        reject(a,[&](auto &s){s.receive(c,i,id+1);});
                        reject(a,[&](auto &s){s.receive((c+1)%8,i,id);});
                    }
                    a.receive(c,i,id);
                    if(proof)reject(a,[&](auto &s){s.finish(i);});
                    a.post(i);
                    if(proof)reject(a,[&](auto &s){s.post(i);});
                }else if(proof)reject(a,[&](auto &s){s.push(c,(c+1)%8,i,id);});
                a.finish(i);
            }
        }
        a.done(32*15);
        assert(a.holds==6720 && a.peers==47040);
        reject(a,[](auto &s){s.done(479);});
    }
    assert(order==61440);
    std::printf("179 CPU visits=%u bad=%u\n",order,bad);
}
