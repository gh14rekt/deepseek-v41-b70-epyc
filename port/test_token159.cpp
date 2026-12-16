#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include "token159_plan.inc"

template<typename F>
static void reject(F f) {
    try { f(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("invalid token owner schedule accepted");
}
static constexpr int layers[]={2,8,14,20,24,28,32,36};
int main(){
    using T=Token159;
    assert(T::selected(1010) && T::proof(1010) && T::proof(1070) && T::selected(1070));
    assert(T::selected(1040) && T::selected(1090));
    assert(!T::selected(1030) && !T::selected(1100) && !T::proof(1040) && !T::proof(1090));
    T rank[8]{};
    unsigned attn=0;
    for(long pos:{4096,4097,16381,16383,16384,16385,32768,65536,131072,132060}) {
        for(unsigned m:{2u,4u,6u,8u}) {
            const long p=pos;
            T saved[8];
            std::copy(rank,rank+8,saved);
            for(unsigned s=0;s<8;s++){
                ++attn;
                int L=layers[s];
                bool ccm=L>20 && p>=16384;
                int lens[8]{};
                for(unsigned t=0;t<m;t++)lens[t]=(p+t+1)/(L<20?2:1);
                unsigned owners=0;
                for(int c=0;c<8;c++) {
                    T prev=rank[c];
                    auto step=[&](T v,int c1,int layer,int slot,unsigned w,long q,int hi,bool limited,unsigned num){
                        v.visit(c1,layer,slot,w,q,lens,hi,limited,num);
                    };
                    auto bad=[&](int c1,int layer,int slot,unsigned w,long q,int hi,bool limited,unsigned num){
                        reject([&]{step(prev,c1,layer,slot,w,q,hi,limited,num);});
                    };
                    int hi=lens[m-1];
                    bad(-1,L,s,m,p,hi,ccm,attn); bad(8,L,s,m,p,hi,ccm,attn);
                    bad(c,L+1,s,m,p,hi,ccm,attn); bad(c,L,s+1,m,p,hi,ccm,attn);
                    bad(c,L,s,1,p,hi,ccm,attn); bad(c,L,s,10,p,hi,ccm,attn);
                    bad(c,L,s,m,-1,hi,ccm,attn); bad(c,L,s,m,132095,hi,ccm,attn);
                    bad(c,L,s,m,p,hi-1,ccm,attn); bad(c,L,s,m,p,hi,!ccm,attn);
                    bad(c,L,s,m,p,hi,ccm,prev.attn);
                    lens[0]++; bad(c,L,s,m,p,hi,ccm,attn); lens[0]--;
                    if(s) bad(c,L,s,m,p+1,hi,ccm,attn);
                    if(L>20) {
                        auto stale=prev;--stale.rows[m-1];
                        reject([&]{step(stale,c,L,s,m,p,hi,ccm,attn);});
                    }
                    rank[c].visit(c,L,s,m,p,lens,hi,ccm,attn);
                    assert(rank[c].lists==prev.lists+1);
                    assert(rank[c].owned==prev.owned+(unsigned(c)<m));
                    owners+=rank[c].owned-prev.owned;
                }
                assert(owners==m);
            }
            for(int c=0;c<8;c++) {
                auto &v=rank[c];
                assert(!v.next && v.owned==8*v.writes && v.reads==4*v.writes);
                assert(v.rounds[m/2-1]==saved[c].rounds[m/2-1]+1);
                assert(v.limited-saved[c].limited==4*(pos>=16384 && unsigned(c)<m));
            }
            if(m<8)std::copy(saved,saved+8,rank);
        }
    }
    puts("PASS token159 all widths, length boundaries, order, owner and stale-state guards");
}
