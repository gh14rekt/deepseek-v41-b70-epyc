// Span plans behind a committed history: exact cover, absolute positions.
#include "geometry171.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>
template<class F> static bool throws(F f){try{f();}catch(const std::exception &){return true;}return false;}
int main() {
    using serve184::Shape;using span171::Geometry;
    unsigned long plans=0,none=0;
    for(unsigned held:{1u,4095u,4096u,4097u,4351u,4352u,8191u,16129u,16384u,29047u,97000u,262143u,262144u,309685u,400001u,519000u})
    for(unsigned add=1;add<=43000;add+=(add<4700?1:97)) {
        const unsigned n=held+add;
        if(n+128>524288)continue;
        const auto s=Shape::extend(held,n,128,524288,true);
        const unsigned from=(held+255)/256*256,all=(n-1)/256*256;
        const unsigned to=all>=from+80*256?from+64*256:all;
        const bool want=held>=4096 && to>=from+1024;
        assert(bool(s.spans)==want);
        if(!want){++none;assert(!s.base && !s.aligned);continue;}
        const Geometry g(int(s.blocks()),0,int(s.base));
        assert(g.spans==int(s.spans) && g.end()==int(to) && g.live(g.spans-1)==g.last() && g.last()==std::min(16,int(s.blocks())) && s.block(0)==0);
        // Upper layers: even pairs, at least two live slots, all needed rows.
        int gone=0;
        for(int l=22;l<40;++l) {
            const int b=g.band(l),need=128+(39-l)*127;
            assert(b%2==0 && b==g.band(l^1) && b+2<=g.last() && (!b || 256*(g.last()-b)>=need) && g.lost(l)==gone);
            if(g.last()==16)assert(b==(4096-need)/256/2*2);
            gone+=b;
        }
        for(int first:{2,15})assert(g.totalLinks(g.spans,first,true)==
            (int(s.blocks())-g.last()-(g.spans-1))*(20-first)+(g.last()-1)*(40-first)-gone);
        int at=int(from);
        for(int i=0;i<g.spans;i++) {
            assert(g.start(i)==at && g.cursor(at)==i && int(s.block(unsigned(i)))==g.before(i));
            for(int k=0;k<g.live(i);k++) {
                assert(g.at(i,k)==at && g.shifted(i,at)==256*(16*i+k));
                at+=256;
            }
        }
        assert(at==int(to) && g.cursor(at)==g.spans && to<n && g.spans<=5);
        assert(n-to<=256 || (all-to)>=4096);
        for(int p:{0,512,16384,262144}) {
            int seen=0;
            for(int x=int(from);x<int(to);x+=256)seen+=x>=p;
            assert(g.from(p)==seen);
        }
        ++plans;
    }
    // Fresh prompts keep every number they had.
    for(int b=16;b<=2048;b++) {
        const Geometry g(b);
        assert(!g.base && g.end()==256*b && g.start(g.spans)==256*b && g.at(0,0)==0);
        if(256*b+1>524288)continue;
        const Shape s(unsigned(256*b),1,524288,true,true);
        assert(!s.base && int(s.blocks())==b && int(s.spans)==g.spans);
    }
    // A fresh prompt below one span: all whole blocks before the last row.
    unsigned opened=0;
    for(unsigned n=1;n<=5000;++n) {
        const auto s=Shape::opening(n,128,262144,true);
        assert(bool(s.spans)==(n>=1281 && n<4096) && !Shape::opening(n,128,262144,false).spans);
        if(!s.spans)continue;
        const Geometry g(int(s.blocks()));
        assert(!s.base && s.joined && s.spans==1 && g.spans==1 && g.end()==int(s.aligned) && s.aligned<n && n-s.aligned<=256);
        assert(g.last()==g.blocks && g.live(0)==g.blocks && g.cursor(0)==0 && g.cursor(g.end())==1);
        assert(serve184::fills186(s.blocks())==2);
        int shorts=0,gone=0;
        for(int l=22;l<40;++l) {
            const int b=g.band(l),need=128+(39-l)*127;
            assert(b%2==0 && b==g.band(l^1) && b+2<=g.last() && (!b || 256*(g.last()-b)>=need));
            gone+=b;
            if(l%4==0)for(int k=b;k<g.last();++k)shorts+=256*(k+1)<=512;
        }
        assert(shorts==g.fills() && gone==g.lost());
        assert(g.totalLinks(1,2,true)==(g.last()-1)*38-gone);
        ++opened;
    }
    assert(opened==2815 && Geometry(16).fills()==0 && Geometry(15).fills()==0 && Geometry(5).fills()==6);
    assert(!Shape::extend(8192,20000,128,524288,false).spans);
    // The edge depends on where the held prefix ends, not only on the new rows.
    const auto routed=[](unsigned held,unsigned rows){return Shape::extend(held,held+rows,128,524288,true);};
    assert(!routed(309760,1024).spans && routed(309760,1025).spans==1 && !routed(309761,1025).spans);
    assert(!routed(315456,306).spans);
    const auto turn=routed(309748,3888); // 12 rows to the grid, 15 blocks, 36 rows for the tail
    assert(turn.spans==1 && turn.base==309760 && turn.aligned==313600 && turn.blocks()==15);
    assert(throws([]{Geometry(16,0,4095);}) && throws([]{Geometry(3,0,8192);}) && throws([]{Geometry(4);}) && throws([]{Geometry(16,0,2048);}) && throws([]{Geometry(16,0,-256);}));
    assert(throws([]{Geometry(17,0,int(cap183::prompt)-4096);}) && throws([]{Geometry(32,3,4096);}));
    assert(throws([]{Shape::extend(8192,524288,1,524288,true);}));
    std::printf("wide262 PASS plans=%lu declined=%lu\n",plans,none);
}
