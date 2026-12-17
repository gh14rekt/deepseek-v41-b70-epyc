#pragma once
#include <cerrno>
#include <chrono>
#include <algorithm>
#include <sstream>
#include <poll.h>
#include <unistd.h>
namespace native76 {
// Lab protocol v1. One owner thread serializes GPU calls. On any backend
// exception exit the process. A partially advanced slot is never rebound.
struct Live86 {
    int limit;
    struct Slot {
        long rid=0;
        int left=0, anchor=-1, cap=0, client185=0;
        bool fixed88=false,tail95=false,wide98=false;
        unsigned five=0,seven=0,multi=0;
        size_t used=0;
#ifdef OWN_LAB_SUFFIX195
        suffix195::Plan window195{};
        unsigned visits195=0,steps195=0,last195=0;
        uint64_t native_ns195=0;
#endif
        std::vector<int> input,stops,held,aligned;
#ifdef OWN_LAB_PARK198
        typename Model::Store198 host198;
        uint64_t stamp198=0;
        bool progress207=false;
        std::chrono::steady_clock::time_point next207{};
#endif
    } slots[4];
    Model &be;
    const std::vector<int32_t>& map;
    int eos;
    int pcur=0,dcur=0;
    Adaptive86 policy;
    std::string buf;
    bool solo57=false,lab93=false;
#ifdef OWN_LAB_FFN103
    std::string traceWidths;
#endif
    uint64_t bytes93=0,bypass93=0;
    int lane184[4]={0,1,2,3};
    std::vector<std::pair<long,std::string>> deferred184;
#ifdef OWN_LAB_PARK198
    // A cold fast prompt must start with an exclusive arena. Do not feed
    // its entire history through the eight-row verifier under contention.
    // Once queued, an admission keeps its place across scheduler rounds.
    bool wait203=false;
    std::chrono::steady_clock::time_point since203{};
    void release203(bool cancelled) {
        if(!wait203)return;
        wait203=false;
        if(!checking195)
            std::fprintf(stderr,"admit203 wait_ms=%lld cancelled=%d queued=%zu\n",
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now()-since203).count(),
                int(cancelled),deferred184.size());
    }
    void queue203(long rid,const std::string &line) {
        // One active or pending call per adapter owner, four owners.
        if(deferred184.size()>=4) {
            if(!checking195)std::fprintf(stderr,"admit203 overflow\n");
            send("@@END "+std::to_string(rid)+" error busy");
            return;
        }
        deferred184.emplace_back(rid,line);
    }
    bool ready203() const {
        if(!wait203)return true;
        for(const auto &s:slots)if(s.rid)return false;
        return true;
    }
#include "admit198.inc"
#endif
    void interrupt184(Slot &s){
        check(s.wide98 && s.tail95 && &s==&slots[0] && s.anchor<0,"184 invalid interruption");
        be.cancel184();
        s.tail95=s.wide98=false;
        s.held.clear();
    }
    void release184(Slot &s) {
        if(!s.tail95)return;
        check(&s==&slots[0] && s.wide98 && s.used==s.input.size(),"184 premature release");
        be.retire95(serve184::fast);
        be.snapshot93(serve184::fast,"end");
        be.clean184();
        s.tail95=s.wide98=false;
    }
#ifdef OWN_LAB_SUFFIX195
    bool enabled195=false,checking195=false;
    void send(const std::string &line) {
        if(checking195)return;
#else
    static void send(const std::string &line) {
#endif
        if(std::puts(line.c_str())<0 || std::fflush(stdout)!=0)
            throw std::runtime_error("worker stream closed");
    }
    void end(Slot &s,const char *reason) {
        release184(s);
        send("@@END "+std::to_string(s.rid)+" "+reason);
        s.rid=0;
        if(s.anchor<0)s.held.clear(); // interrupted prefill may lack draft features
        s.input.clear();s.aligned.clear();
    }
    void request(const std::string &line) {
        std::istringstream in(line);
        std::string op,extra;
        long rid=0;
        if(!(in>>op>>rid) || rid<=0)throw std::runtime_error("invalid worker framing");
        if(op=="C") {
            for(auto it=deferred184.begin();it!=deferred184.end();++it)if(it->first==rid){
#ifdef OWN_LAB_PARK198
                if(it==deferred184.begin())release203(true);
#endif
                deferred184.erase(it);
                send("@@END "+std::to_string(rid)+" cancelled");
                return;
            }
            for(auto &s:slots)if(s.rid==rid){
                if(s.wide98 && s.anchor<0)interrupt184(s);
                end(s,"cancelled");
            }
            return;
        }
        auto error=[&](const std::string &why){send("@@END "+std::to_string(rid)+" error "+why);};
        int u,count,n;
        Slot q;
        q.cap=limit;
        // The API only accepts ordinary work, never benchmark commands.
#ifdef OWN_LAB_PARK198
        // Explicit per-request opt-in. The original D/G response stream is unchanged.
        if(op=="D+" && limit==524288){q.progress207=true;op="D";}
#endif
        if(op!="D" && op!="G")return error("badreq");
#ifdef OWN_LAB_PARK198
        // Cancellations above always bypass the queue. A stream of later
        // arrivals cannot keep an older cold request waiting indefinitely.
        if(!deferred184.empty() || (slots[0].tail95 && slots[0].anchor<0))
            return queue203(rid,line);
#else
        if(slots[0].tail95 && slots[0].anchor<0){
            if(deferred184.size()>=4)return error("busy");
            deferred184.emplace_back(rid,line);
            return;
        }
#endif
        if(limit==524288) {
            if(op=="G")q.cap=131072;
            else if(op=="D" && (in>>q.cap) && (q.cap==65536 || q.cap==131072 ||
                    q.cap==262144 || q.cap==524288))op="G";
            else return error("badreq");
        }
        if(op!="G" || !(in>>u>>q.left>>count) || u<0 || u>=4 || count<0 || count>128 || q.left<1)
            return error("badreq");
        const int ext=u;
        u=lane184[ext];
        if(slots[u].rid)return error("busy");
        for(int i=0;i<count;++i) {
            int v;
            if(!(in>>v) || unsigned(v)>=map.size())return error("badreq");
            q.stops.push_back(v);
        }
        if(!(in>>n) || n<1)return error("badreq");
        if(n>q.cap || q.left>q.cap-n)return error("toolong");
        q.input.resize(n);
        for(int &v:q.input)if(!(in>>v) || unsigned(v)>=map.size())return error("badreq");
        if(in>>extra)return error("badreq");
        q.rid=rid;
        q.client185=q.cap;
        unsigned busy=0;
        for(unsigned i=0;i<4;++i)if(slots[i].rid){
            if(slots[i].rid==rid)return error("badreq");
            // Keep the 512K owner exclusive even when its physical lease is smaller.
            if(slots[i].client185==524288 || q.client185==524288)return error("context_busy");
            busy|=1u<<i;
        }
        // Exact extension only. Re-evaluate the pending last token, never
        // truncate compressed KV or trust a client-provided prefix length.
        auto &old=slots[u].held;
        const bool extending=!lab93 && slots[u].client185==q.client185 &&
            serve184::fits185(slots[u].cap,n,q.left) && !old.empty() &&
            old.size()<q.input.size() && std::equal(old.begin(),old.end(),q.input.begin());
#ifdef OWN_LAB_PARK198
        if(busy && !extending && !lab93) {
            const unsigned cap=serve184::physical185(q.client185,n,q.left,true);
            if(serve184::Shape(n,q.left,cap,true,true).spans) {
                // No changes to the prefix, lease or borrowed cache until
                // admission. Revalidate the external lane on dequeue.
                if(!checking195)
                    std::fprintf(stderr,"admit203 defer cold=%d active=%u\n",n,unsigned(__builtin_popcount(busy)));
                since203=std::chrono::steady_clock::now();
                wait203=true;
                return queue203(rid,line);
            }
        }
#endif
        // On contention, drain and discard the borrowed cache before
        // rebinding any tail. The committed KV lease stays in the pool.
        if(slots[0].tail95)release184(slots[0]);
        if(extending) {
            q.cap=slots[u].cap;
            q.used=old.size();
#ifdef OWN_LAB_PARK198
            if(slots[u].host198){
                if(admit198(u,q.cap,busy,true)<0)return error("context_busy");
                check(owner198(u)==unsigned(ext),"198 restore owner");
                check(be.transfer198(slots[u].host198,ext,u,q.cap,old,map,true) &&
                      !slots[u].host198,"198 restore failed");
            }
#endif
            q.held=std::move(old);
        } else {
            q.cap=serve184::physical185(q.client185,n,q.left,!busy);
        }
        check(serve184::fits185(q.cap,n,q.left),"185 physical allocation exceeded");
        if(q.cap!=q.client185)
            std::fprintf(stderr,"lease185 client=%d physical=%d reuse=%d\n",q.client185,q.cap,int(q.used!=0));
#ifdef OWN_LAB_SUFFIX195
        // Only a server-verified exact extension has a nonzero used count.
        q.window195=suffix195::plan(q.used,n,q.cap,enabled195 && !busy &&
                                    !lab93 && deferred184.empty());
#endif
        const serve184::Shape plan(n,q.left,q.cap,!busy,!q.used);
        if(plan.spans){
            check(!q.used && !busy && q.held.empty(),"184 solo state");
#ifdef OWN_LAB_PARK198
            // Park once, even across consecutive exclusive prompts. A fresh
            // request supersedes only its own previous prefix. Swap host
            // records with logical owners and leave device pointers in place.
            slots[u]=Slot{};
            for(int i=0;i<4;i++)if(i!=u)save198(i,u);
            be.discard184();
            if(u){
                std::swap(slots[0],slots[u]);
                std::swap(policy.rate[0],policy.rate[u]);
            }
#else
            be.discard184();
            for(auto &s:slots)s=Slot{};
#endif
            for(int i=0;i<4;i++)if(lane184[i]==0){
                std::swap(lane184[ext],lane184[i]); break;
            }
            u=lane184[ext];
            check(!u,"184 owner remap");
            serve184::select(plan);
            q.tail95=q.wide98=true;
            q.aligned.assign(q.input.begin(),q.input.begin()+plan.aligned);
        }
        if(!q.used){
#ifdef OWN_LAB_PARK198
            if(admit198(u,q.cap,busy,false)<0)return error("context_busy");
#else
            int mask=be.book87(u,q.cap,busy);
            if(mask<0)return error("context_busy");
            for(int i=0;i<4;++i)if(mask & (1<<i))slots[i]=Slot{};
#endif
        }
        if(plan.spans){
            // Drain the native layout including any mixed cache, bind slot
            // zero and validate the same lease again before scratch use.
            be.bind76(0,true,true,2048,q.cap-1,1);
            be.drain76();
            be.arm101(serve184::fast,true);
            be.arm106(serve184::fast,true);
            be.snapshot93(serve184::fast,"start");
        }
        send("@@P "+std::to_string(rid)+" reused="+std::to_string(q.used)+" prefill="+std::to_string(n-q.used));
#ifdef OWN_LAB_PARK198
        if(!checking195 && n>=8192)
            std::fprintf(stderr,"admit203 input=%d reused=%zu fast=%zu\n",
                         n,size_t(q.used),q.aligned.size());
        q.stamp198=++clock198;
        if(q.progress207)q.next207=std::chrono::steady_clock::now()+std::chrono::milliseconds(250);
#endif
        slots[u]=std::move(q);
        policy.rate[u]=.84;
    }
    bool admit_queued() {
        if(deferred184.empty() || (slots[0].tail95 && slots[0].anchor<0))return false;
#ifdef OWN_LAB_PARK198
        if(!ready203())return false;
        release203(false);
#endif
        // Replay in order. A new exclusive prefill or a cold prompt behind
        // a running decoder sends the remaining entries back to the queue.
        std::vector<std::pair<long,std::string>> work;
        work.swap(deferred184);
        for(const auto &entry:work)request(entry.second);
        return true;
    }
    bool receive(bool idle) {
        if(admit_queued())idle=false;
        for(int k=0;k<32;++k) {
            auto pos=buf.find('\n');
            // Decimal token IDs use up to 7 bytes each, plus stops and framing.
            if(std::min(pos,buf.size())>4u*1024u*1024u)throw std::runtime_error("overlong worker frame");
            if(pos!=std::string::npos) {
                request(buf.substr(0,pos));
                buf.erase(0,pos+1);
                idle=false;
                continue;
            }
            pollfd p{STDIN_FILENO,POLLIN,0};
            int rc=poll(&p,1,idle?-1:0);
            if(rc<0 && errno==EINTR)continue;
            if(rc<0)throw std::runtime_error("worker poll");
            if(rc==0)break;
            char tmp[8192];
            auto n=read(STDIN_FILENO,tmp,sizeof tmp);
            if(n<0 && errno==EINTR)continue;
            if(n<=0)return false;
            buf.append(tmp,size_t(n));
        }
        return true;
    }
    void emit(Slot &s,const int32_t *ids,int count) {
        std::string line="@@T "+std::to_string(s.rid);
        const char *why=nullptr;
        for(int j=0;j<count;++j) {
            int token=ids[j];
            check(unsigned(token)<map.size(),"invalid output token");
            if(s.anchor>=0)s.held.push_back(s.anchor);
            s.anchor=token;
            line+=' '+std::to_string(token);
            --s.left;
            if(token==eos || std::find(s.stops.begin(),s.stops.end(),token)!=s.stops.end())why="stop";
            else if(!s.left)why="length";
            if(why) {
                if(j+1<count)s.held.clear(); // target committed beyond a custom stop
                break;
            }
        }
        send(line);
        if(why)end(s,why);
    }
    void prefill(int u,bool solo) {
        auto &s=slots[u];
        int32_t next=-1;
        const bool block=s.used%256==0 && s.used<s.aligned.size();
        const int quantum=s.wide98 ? 4096 : block && solo && s.used%2048==0 && s.aligned.size()-s.used>=2048?2048:256;
#ifdef OWN_LAB_SPAN171
        unsigned actual171=quantum;
#endif
        if(s.wide98){
#ifdef OWN_LAB_SPAN171
            const auto sg=span171::fixture(serve184::fast);
            actual171=256*sg.live(sg.cursor(s.used));
            check(solo && block && s.aligned.size()==size_t(sg.end()) &&
                  s.used+actual171<=s.aligned.size(),"171 schedule");
#else
            check(solo && block && s.used%4096==0 && s.aligned.size()-s.used>=4096,"span98 schedule");
#endif
            if(!s.used)be.begin98(serve184::fast);
        }
        if(!s.used || block) {
            be.bind76(u,!s.used,true,quantum,s.cap-1,1);
            if(block) {
                be.dr_keep_from=long(s.aligned.size())-128;
                next=be.chunk36(s.aligned,map,256,true);
#ifdef OWN_LAB_SPAN171
                s.used+=actual171;
#else
                s.used+=quantum;
#endif
            }
            be.drain76();
#ifdef OWN_LAB_TAIL170
            if(s.wide98 && block && s.used==s.aligned.size()) {
#ifdef OWN_LAB_EDGE175
                next=be.retire175(s.rid,s.input,map,next);
                s.aligned.clear();
#else
                next=be.native170(serve184::fast,s.input,map,next);
#endif
                s.used=s.input.size();
            }
#endif
        }
#ifdef OWN_LAB_SUFFIX195
        // One quantum per scheduler iteration. Once contended, finish
        // through the existing verifier even if the second client exits.
        if(!solo || !deferred184.empty())s.window195={};
        if(s.window195.contains(s.used)) {
            check(!block && !s.wide98 && !s.tail95 && s.anchor<0 && s.aligned.empty() &&
                  s.held.size()==s.used && s.used+suffix195::block<s.input.size(),
                  "195 invalid extension");
            const auto t=std::chrono::steady_clock::now();
            be.extend195(unsigned(u),unsigned(s.cap),unsigned(s.used),s.input,map);
            s.native_ns195+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-t).count();
            ++s.visits195;
            s.used+=suffix195::block;
        }else
#endif
        if(!block) {
            // Teacher force arbitrary tails with the same target path used
            // by the verifier. Never pad with a synthetic token.
            be.bind76(u,false,false,2048);
            int k=std::min<size_t>({8,s.input.size()-s.used,256-s.used%256});
            for(int j=0;j<k;++j)be.comp_ids.push_back(map.at(s.input[s.used+j]));
            int32_t pred[8];
            be.decode_verify_tp(s.input.data()+s.used,k,pred);
            be.commit_block(k);
            be.drain76();
            s.used+=k;
            next=pred[k-1];
#ifdef OWN_LAB_SUFFIX195
            ++s.steps195;
            s.last195=unsigned(k);
#endif
        }
        check(s.held.size()<s.used && s.used<=s.input.size(),"184 prefix extent");
#ifdef OWN_LAB_PARK198
        if(s.progress207){
            const auto time=std::chrono::steady_clock::now();
            if(s.used==s.input.size() || time>=s.next207){
                // Only after the backend has joined and committed this slice.
                // Includes the exact reused prefix from the admission frame.
                send("@@J "+std::to_string(s.rid)+" "+std::to_string(s.used));
                s.next207=time+std::chrono::milliseconds(250);
            }
        }
        if(!checking195 && s.input.size()>=8192 &&
           (s.held.size()/16384!=s.used/16384 || s.used==s.input.size()))
            std::fprintf(stderr,"prefill203 done=%zu input=%zu\n",size_t(s.used),s.input.size());
#endif
        s.held.insert(s.held.end(),s.input.begin()+s.held.size(),s.input.begin()+s.used);
        if(s.used==s.input.size()){
            if(s.wide98){
                be.end98(serve184::fast);
                be.borrow95(serve184::fast);
                be.check184();
                be.snapshot93(serve184::fast,"prompt");
            }
#ifdef OWN_LAB_SUFFIX195
            if(s.visits195 && !checking195)
                std::fprintf(stderr,"suffix195 tiles=%u verify=%u native_ns=%llu\n",
                       s.visits195,s.steps195,(unsigned long long)s.native_ns195);
#endif
            emit(s,&next,1);
        }
    }
    // No API request can select these modes. Keep all diagnostic state
    // in memory and release every proof bank before the next admission.
    void proof186(unsigned n){
        check(!serve184::booted && serve184::proof186(n),"186 proof shape");
        std::vector<int> input(n);
        check(map.size()==129280,"184 1214 vocabulary");
        unsigned seed=135;
        for(auto &id:input){
            seed=seed*1664525u+1013904223u;
            id=256+int((seed>>8)%32000);
        }
        const serve184::Shape plan(n,1,131072,true,true);
        const std::vector<int> aligned(input.begin(),input.begin()+plan.aligned);
        serve184::select(plan);
        std::vector<float> gold;
        int32_t first=-1;
        for(long cfg:{1070L,1080L}){
            be.discard184();
            check(!be.book87(0,plan.capacity,0),"184 preflight admission");
            be.bind76(0,true,true,2048,plan.capacity-1,1);
            be.drain76();
            be.arm101(cfg,true);
            be.arm106(cfg,true);
            be.snapshot93(cfg,"start");
            be.begin98(cfg);
            int32_t next=-1;
            for(unsigned i=0;i<plan.spans;i++){
                be.bind76(0,!i,true,4096,plan.capacity-1,1);
                be.dr_keep_from=long(aligned.size())-128;
                next=be.chunk36(aligned,map,256,true);
                be.drain76();
            }
            next=be.native170(cfg,input,map,next);
            be.end98(cfg);
            auto v=be.logits76();
            check(v.size()==129280 && next>=0 && unsigned(next)<map.size(),"184 proof output");
            for(float x:v)check(std::isfinite(x),"184 non-finite result");
            if(cfg==1070){gold=std::move(v);first=next;}
            else check(first==next && !std::memcmp(v.data(),gold.data(),v.size()*sizeof(float)),"184 preflight mismatch");
            be.snapshot93(cfg,"end");
        }
        be.discard184();
        be.clean184();
        std::fprintf(stderr,"186 proof rows=%u aligned=%u spans=%u tail=%u full and poisoned equal\n",
                     n,plan.aligned,plan.spans,n-plan.aligned);
    }
#ifdef OWN_LAB_SUFFIX195
#include "proof195.inc"
#ifdef OWN_LAB_PARK198
#include "proof198.inc"
#endif
#endif
    void boot184(){
        check(!serve184::booted,"186 duplicate boot");
        for(unsigned n:serve184::proofs186)proof186(n);
        serve184::booted=true;
        std::fprintf(stderr,"184 preflight full and poisoned 32K logits equal across all eight ranks\n");
    }
    int run(const std::string &mode) {
        solo57=mode=="solo57";
        check(solo57 && limit==524288 && std::getenv("OWN_SPAN98") && be.lab108(),"184 deployment profile");
        be.cache93=true;be.select94(true);
        be.trace_on=false;
        be.ck1=false; // use the multi-token target even for a one-row tail
        be.init76(4,true);
        be.grouped86=mode!="base";
        be.partial86=solo57 || mode=="partial" || mode=="auto";
        boot184();
#ifdef OWN_LAB_SUFFIX195
        proof195();
#ifdef OWN_LAB_PARK198
        proof198();
#endif
#endif
        std::string ready="@@READY proto=1 slots=4 maxctx="+std::to_string(limit)+" eos="+std::to_string(eos);
#ifdef OWN_LAB_PARK198
        if(limit==524288)ready+=" progress=1";
#endif
        send(ready);
        for(;;) {
            unsigned active=0;
            for(auto &s:slots)active+=s.rid!=0;
            if(!receive(!active))break;
            active=0;
            for(auto &s:slots)active+=s.rid!=0;
            for(int j=0;j<4;++j) {
                int u=(pcur+j)%4;
                if(slots[u].rid && slots[u].anchor<0) {
                    prefill(u,active==1);
                    pcur=(u+1)%4;
                    break;
                }
            }
            if(!receive(false))break;
            unsigned owners[4]{};
            int n=0,anchors[4]{},limits[4]{};
            for(int j=0;j<4;++j) {
                int u=(dcur+j)%4;
                auto &s=slots[u];
                if(!s.rid || s.anchor<0)continue;
                anchors[n]=s.anchor;
                limits[n]=s.left;
                owners[n++]=u;
            }
            if(!n)continue;
            int w=mode=="auto"?policy.width(n,owners):n==1?6:n==2?4:2;
            const bool gated=solo57 && n==1 && !slots[owners[0]].fixed88;
            if(gated)w=8;
            n=std::min(n,8/w);
            dcur=(owners[n-1]+1)%4;
            auto r=be.spec79(n,w,anchors,map,eos,owners,limits,gated);
            if(lab93){bytes93+=r.bytes;bypass93+=r.bypass;}
            check(r.verified_width==w || (gated && r.verified_width==6)
#ifdef OWN_LAB_DRAFT128
                  || (gated && r.verified_width==4)
#ifdef OWN_LAB_SHORT138
                  || (gated && r.verified_width==2)
#endif
#endif
                  ,"bad verified width");
            w=r.verified_width;
#ifdef OWN_LAB_FFN103
            if (lab93 && gated)traceWidths.push_back(w==8 ? '7' : w==4 ? '3' : w==2 ? '1' : '5');
#endif
            for(int j=0;j<n;++j) {
                auto &slot=slots[owners[j]];
                if(n>1)++slot.multi;
                else if(w==8)++slot.seven;
                else if(w==6)++slot.five;
                policy.update(owners[j],r.keep[j],w,limits[j]);
                emit(slots[owners[j]],r.predictions+w*j,r.keep[j]);
            }
        }
        if(slots[0].wide98){
            // A closed pipe must not abandon an in-flight exchange.
            if(slots[0].anchor<0)interrupt184(slots[0]);
            else release184(slots[0]);
        }
        be.finish76();
        return 0;
    }
};
static int live86(Model &be,const std::vector<int32_t>& map,int eos,const char *mode,int ctx) {
    check(ctx==20736 || ctx==67584 || ctx==131584 || ctx==526336,"live KV pool size");
    Live86 worker{ctx==526336 ? 524288 : ctx==131584 ? 131072 : ctx==67584 ? 16384 : 4608,{},be,map,eos};
    return worker.run(mode);
}
}
