#define OWN_LAB_TAIL170 1
#define OWN_LAB_CONFIRM169 1
#define OWN_LAB_SPAN171 1
#include "split36.hpp"
#include "retained168_plan.hpp"
#include "tail170_plan.hpp"
#include <cassert>
#include <initializer_list>
static void schedule171(long request){
    auto g=span171::fixture(request);
    const int first=retained168::first(request);
    const bool fast=matrix165::get(request).short_prompt;
    const auto len=256*g.blocks+tail170::rows(request);
    assert(tail170::valid(request,len,96));
    assert(!tail170::valid(request,len+1,96) && !tail170::valid(request,len,97));
    retained168::Track t;
    int next=0,produced=0,edges=0,total=0;
    bool live=false;
    for(int s=0;s<g.spans;s++){
        const int base=256*g.before(s),m=g.live(s);
        const bool early=fast && s+1<g.spans;
        const int prior=g.before(s);
        int prefix=0,visits=0,gates=0;
        split36::schedule(base,[&](split36::Range r){
            const auto at=r.position(base);
            assert(at==g.at(s,r.slot));
            if(r.prefix()) {
                assert(next==0 && !live && r.slot==prefix++);
                if(first!=15){
                    retained168::cursor(true,false,live,next,produced,r.slot,at,19,-1);
                    t.put171(r.slot,at,prior,m);
                } else ++gates;
            }else{
                int l=r.begin;
                if(early && l>=20){
                    if(l==20 && r.pass==1)++visits;
                    return;
                }
                int left=fast && !early && l>=22?(4096-(128+(39-l)*127))/512*2:0;
                if(r.slot<left)return;
                if(r.pass==1){
                    assert(r.slot==left+next && !live);
                    if(l==14){
                        retained168::cursor(false,true,live,next,produced,r.slot,at,l,base);
                        t.get171(r.slot,at,prior,m);
                        ++gates;
                        if(r.slot+1==m)t.fence171(prior,m);
                    }
                    if(l>=22 && first!=15)t.check171(prior+m);
                    if(++next==m-left){
                        live=true;
                        if(l>=22)++produced;
                    }
                } else {
                    assert(r.pass==2 && live && next==m+r.slot-2*left);
                    if(r.slot+1<m)++edges;
                    if(++next==2*(m-left)){next=0;live=false;}
                }
            }
            ++visits;
        },false,true,16,true,true,true,false,first,m);
        assert(next==0 && !live && prefix==m && gates==m);
        assert(visits==m*(81-2*first)-(fast?(early?39*m:376):0));
        assert(edges==g.totalLinks(s+1,first,fast));
        total+=prefix;
    }
    t.check171(first==15?0:g.blocks);
    assert(total==g.blocks && produced==18*(fast?1:g.spans));
}
#include "geometry171.hpp"
#include <cassert>
#include <climits>
#include <cstdio>
template<class T> void reject171(T f) {
    try{f();assert(false);}catch(const std::runtime_error &){}
}
int main() {
    using span171::Geometry;
    for(auto &item:matrix165::table)schedule171(item.request);
    retained168::Track v;
    reject171([&]{v.put171(1,256,0,1);});
    v.put171(0,0,0,1);
    reject171([&]{v.fence171(0,1);});
    reject171([&]{v.get171(0,0,0,16);});
    v.get171(0,0,0,1);
    reject171([&]{v.fence171(0,16);});
    v.fence171(0,1);
    reject171([&]{v.check171(16);});
    v.check171(1);
    int checked=0;
    for(int count=16;count<=512;++count){
      for(int k=0;k<=(count%16 || count<32 || count>496?0:15);++k){
        Geometry g(count,k);
        int p=0,links=0;
        for(int s=0;s<g.spans;++s) {
            assert(g.cursor(p)==s && g.before(s)*256==p && g.links(s)==links);
            assert(0<g.live(s)&&g.live(s)<=16);
            reject171([&]{(void)g.at(s,g.live(s));});
            for(int j=0;j<g.live(s);++j) {
                assert(g.at(s,j)==p && g.shifted(s,p)==4096*s+256*j);
                if(j)reject171([&]{(void)g.cursor(p);});
                if(p<g.late())assert(p+256<=g.end()-2668);
                ++checked;
                p+=256;
                links+=j>0;
            }
        }
        assert(g.live(g.spans-1)==16 && g.cursor(p)==g.spans);
        assert(g.links(g.spans)==links && g.end()==p && p==count*256);
        assert(g.before(g.spans-1)==count-16);
        reject171([&]{(void)g.cursor(p+256);});
        for(int start:{2,9,14,15}) for(bool fast:{false,true}){
            int edges=0;
            if(fast && count==16)continue;
            for(int s=0;s<g.spans;s++){
                assert(g.totalLinks(s,start,fast)==edges);
                const bool final=s+1==g.spans;
                for(int l=start;l<(fast&&!final?20:40);l++) {
                    const int first=fast && final && l>=22?(4096-(128+(39-l)*127))/512*2:0;
                    for(int slot=first;slot+1<g.live(s);++slot)++edges;
                }
            }
            assert(g.totalLinks(g.spans,start,fast)==edges);
        }
      }
    }
    for(int b:{INT_MIN,-1,0,1,15,513,INT_MAX})reject171([&]{(void)Geometry(b);});
    std::printf("PASS 171 admission, links and %d absolute slot positions\n",checked);
}
