#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <tuple>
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
    // A conversation that starts below 4096 and grows past it: ordinary lists first, owners after that.
    T v;long p=18;
    auto below=[&](T &x,int s,unsigned m,long q){x.below(0,layers[s],s,m,q);};
    auto owned=[&](T &x,int s,unsigned m,long q){
        int L=layers[s],lens[8]{};
        for(unsigned t=0;t<m;t++)lens[t]=(q+t+1)/(L<20?2:1);
        x.visit(0,L,s,m,q,lens,lens[m-1],false,++attn);
    };
    unsigned want[4]{},w=0;
    for(;p<4096;p+=1+w%7,++w){
        const unsigned m=2*(w%4+1);
        for(int s=0;s<8;s++){
            for(auto [t,n,q]:{std::tuple(s+1,m,p),std::tuple(s,m+1,p),std::tuple(s,10u,p),std::tuple(s,m,4096l),std::tuple(s,m,p-1)})
                if(t<8)reject([&]{auto x=v;x.pos=std::max(x.pos,p-1);below(x,t,n,q);});
            if(s){reject([&]{auto x=v;owned(x,0,m,4096);});reject([&]{auto x=v;below(x,s,m==8?2:m+2,p);});}
            below(v,s,m,p);
        }
        ++want[m/2-1];
        for(unsigned j=0;j<4;j++)assert(v.total(j)==want[j] && !v.rounds[j]);
        assert(!v.step && !v.lists && !v.owned);
    }
    for(int s=0;s<8;s++)owned(v,s,4,p);
    ++want[1];
    for(unsigned j=0;j<4;j++)assert(v.total(j)==want[j] && v.rounds[j]==(j==1));
    reject([&]{auto x=v;below(x,0,4,4095);});       // never back to the short form
    puts("PASS token159 all widths, length boundaries, order, owner and stale-state guards");
}
