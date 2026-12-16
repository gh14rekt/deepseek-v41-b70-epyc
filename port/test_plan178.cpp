#include "plan178.hpp"
#include <cassert>
#include <cstdio>
int main(){
    // Both phases have 14 carriers but exactly one same-visit peer
    // rewrite. Missing ready must fail even without timing noise.
    for(unsigned rank=0;rank<8;++rank){
        x2_178::ExtraOB ob;
        constexpr unsigned span=256*5120,base=4096;
        auto reject=[](auto f){bool bad=false;try{f();}catch(const std::runtime_error&){bad=true;}assert(bad);};
        for(int old=0;old<14;++old){
            ob.receive(base,42,old);
            assert(!ob.conflicts(base+span,16,43));
            reject([&]{ob.receive(base,42,old);});
            reject([&]{ob.conflicts(base+rank*640,640,43);});
            if(old==13){
                reject([&]{ob.end(old);});
                reject([&]{ob.conflicts(base,span,44);});
                assert(ob.conflicts(base,span,43));ob.ready();
                reject([&]{ob.conflicts(base,span,43);});
                reject([&]{ob.ready();});
            }else reject([&]{ob.conflicts(base,span,43);});
            ob.end(old);
        }
        ob.verify(1);
    }
    using namespace x2_178;
    unsigned bad=0;
    auto reject=[&](auto f){try{f();assert(false);}catch(const std::runtime_error&){++bad;}};
    for(bool dual:{false,true}){
        Track t;
        int oa[2]={-1,-1},planes[18]{},ob_live=none;
        for(int i=0;i<17;i++){
            Plan p=at(i,dual);
            reject([&]{auto v=t;v.start(i,dual,t.c+1);});
            t.start(i,dual,t.c);
            if(p.send1>=0)assert(oa[p.send1%2]==p.send1);
            if(p.send2>=0){
                assert(ob_live==p.send2);
                t.push(p.send2);
                reject([&]{auto v=t;v.push(p.send2);});
            }
            if(p.a>=0){
                assert(!planes[mix(p.a,dual)] && oa[p.a%2]==none);
                planes[mix(p.a,dual)]=1+p.a;
                oa[p.a%2]=p.a;
            }
            auto consume=[&](int j){
                assert(planes[mix(j,dual)]==1+j && ob_live==j);
                planes[mix(j,dual)]=0;
                if(j==15)assert(!planes[16]);
                ob_live=none;
                t.afterC(j,j+1);
            };
            if(p.c>=0){t.join(p.send2);consume(p.c);}
            if(p.b>=0){
                assert(ob_live==none && oa[p.b%2]==p.b);
                t.beforeB(p.b,p.direct2);
                oa[p.b%2]=none;
                ob_live=p.b;
                if(p.direct2)consume(p.b);
            }
        }
        t.close(dual);
        for(int j:planes)assert(!j);
        assert(ob_live==none);
        reject([&]{t.close(!dual);});
    }
    for(unsigned d=0;d<8;++d)for(unsigned row=0;row<256;++row)for(unsigned q=0;q<640;++q)
        assert(ob(q,row,d)==row*5120+640*d+q);
    reject([]{ob(640,0,0);});reject([]{ob(0,256,0);});reject([]{ob(0,0,8);});
    reject([]{Track{}.close(false);});reject([]{Track{}.join(0);});reject([]{at(-1,true);});
    reject([]{at(17,true);});reject([]{mix(-1,true);});reject([]{mix(16,true);});
    assert(bad==59);
    std::printf("178 mixed plane and OB schedule validated, rejected %u corruptions\n",bad);
}
