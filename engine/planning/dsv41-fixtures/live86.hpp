#pragma once
#include <cerrno>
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
        int left=0, anchor=-1, cap=0;
        bool fixed88=false,tail95=false,wide98=false;
        unsigned five=0,seven=0,multi=0;
        size_t used=0;
        std::vector<int> input,stops,held,aligned;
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
    static void send(const std::string &line) {
        if(std::puts(line.c_str())<0 || std::fflush(stdout)!=0)
            throw std::runtime_error("worker stream closed");
    }
    void end(Slot &s,const char *reason) {
        if(solo57)std::fprintf(stderr,"solo88 rid=%ld five=%u seven=%u multi=%u\n",
                               s.rid,s.five,s.seven,s.multi);
#ifdef OWN_LAB_FFN103
        if(lab93){
            std::fprintf(stderr,"width103 rid=%ld %s\n",s.rid,traceWidths.c_str());
            traceWidths.clear();
        }
#endif
        if(s.wide98)be.end98(s.rid);
        if(s.tail95)be.retire95(s.rid);
        send("@@END "+std::to_string(s.rid)+" "+reason);
        if(lab93){
#ifdef OWN_LAB_PAIR101
            be.report101(s.rid);
#endif
#ifdef OWN_LAB_TILE106
            be.report106(s.rid);
#endif
            be.snapshot93(s.rid,"end");
            std::fprintf(stderr,"cache93 rid=%ld bytes=%llu bypass=%llu\n",s.rid,
                         (unsigned long long)bytes93,(unsigned long long)bypass93);
        }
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
            for(auto &s:slots)if(s.rid==rid)end(s,"cancelled");
            return;
        }
        auto error=[&](const std::string &why){send("@@END "+std::to_string(rid)+" error "+why);};
        int u,count,n;
        Slot q;
        q.cap=limit;
        const bool wide93=lab93 && (op=="W" || op=="B");
        const bool lookup94=lab93 && (op=="L" || op=="B");
        q.wide98=lab93 && op=="S" && std::getenv("OWN_SPAN98");
        q.tail95=lab93 && (op=="K" || q.wide98);
        if(wide93 || lookup94 || q.tail95)op="D";
        // Private benchmark control only. No public model or HTTP override.
        if(solo57 && limit==524288 && op=="F"){q.fixed88=true;op="D";}
        if(limit==524288) {
            if(op=="G")q.cap=131072;
            else if(op=="D" && (in>>q.cap) && (q.cap==65536 || q.cap==131072 ||
                    q.cap==262144 || q.cap==524288
#ifdef OWN_LAB_PROFILE141
                    || (q.wide98 && q.cap==132096)
#endif
                    ))op="G";
            else return error("badreq");
        }
        if(op!="G" || !(in>>u>>q.left>>count) || u<0 || u>=4 || count<0 || count>128 || q.left<1)
            return error("badreq");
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
        if(lab93) {
            for(auto &s:slots)if(s.rid)return error("busy");
#ifdef OWN_LAB_PROFILE141
            if(q.tail95 && (u!=0 || q.cap!=132096 || n>131072 ||
                    (n==131072 && q.left>1024)))return error("badreq");
#else
            if(q.tail95 && (u!=0 || q.cap!=131072))return error("badreq");
#endif
            if(q.tail95 && be.parked98())return error("context_busy");
#ifdef OWN_LAB_TAIL170
            if(!q.wide98 || !q.tail95 || !tail170::valid(rid,n,q.left))return error("badreq");
#else
            if((q.wide98 && n%4096) || n<256 || n%256)return error("badreq");
#endif
        }
        // Exact extension only. Re-evaluate the pending last token, never
        // truncate compressed KV or trust a client-provided prefix length.
        auto &old=slots[u].held;
        if(!lab93 && slots[u].cap==q.cap && !old.empty() && old.size()<q.input.size() && std::equal(old.begin(),old.end(),q.input.begin())) {
            q.used=old.size();
            q.held=std::move(old);
        }
        if(limit==524288 && !q.used) {
            unsigned busy=0;
            for(unsigned i=0;i<4;++i)if(slots[i].rid)busy|=1u<<i;
            int mask=be.book87(u,q.cap,busy);
            if(mask<0)return error("context_busy");
            for(int i=0;i<4;++i)if(mask & (1<<i))slots[i]=Slot{};
        }
        // Lab requests are exclusive. The fresh aligned prompt forces
        // bind76 to invalidate the previous layout before the next decode.
        if(lab93){
            be.cache93=wide93 || q.tail95;
            be.select94(lookup94 || q.tail95);
            bytes93=bypass93=0;
#ifdef OWN_LAB_PAIR101
            be.arm101(rid,q.wide98);
#endif
#ifdef OWN_LAB_TILE106
            be.arm106(rid,q.wide98);
#endif
            be.snapshot93(rid,"start");
        }
#ifdef OWN_LAB_EDGE175
        if(!lab93 || !q.wide98 || !q.tail95 || q.used || !q.held.empty())
            return error("badreq");
        const auto tile=edge175::fixture(rid);
        check(q.input.size()==size_t(tile.size()),"175 logical length");
        q.aligned=q.input;
        // The private grouped work area is discarded before verification.
        // Leave the actual request and its token count untouched.
        for(unsigned j=0;j<tile.inactive();++j)
            q.aligned.push_back(q.input.at(tile.fill(j,edge175::alternate(rid))));
        check(q.aligned.size()==size_t(tile.physical),"175 tile width");
#else
        const size_t full=q.input.size()/256*256;
        if(full>q.used) q.aligned.assign(q.input.begin(),q.input.begin()+full);
#endif
        send("@@P "+std::to_string(rid)+" reused="+std::to_string(q.used)+" prefill="+std::to_string(n-q.used));
        slots[u]=std::move(q);
        policy.rate[u]=.84;
    }
    bool receive(bool idle) {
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
            const auto sg=span171::fixture(s.rid);
            actual171=256*sg.live(sg.cursor(s.used));
            check(solo && block && s.aligned.size()==size_t(sg.end()) &&
                  s.used+actual171<=s.aligned.size(),"171 schedule");
#else
            check(solo && block && s.used%4096==0 && s.aligned.size()-s.used>=4096,"span98 schedule");
#endif
            if(!s.used)be.begin98(s.rid);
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
                next=be.native170(s.rid,s.input,map,next);
#endif
                s.used=s.input.size();
            }
#endif
        }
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
        }
        s.held.assign(s.input.begin(),s.input.begin()+s.used);
        if(s.used==s.input.size()){
            if(s.wide98)be.end98(s.rid);
            if(s.tail95)be.borrow95(s.rid);
            if(lab93)be.snapshot93(s.rid,"prompt");
            emit(s,&next,1);
        }
    }
    int run(const std::string &mode) {
        solo57=mode=="solo57";
        if(const char *v=std::getenv("OWN_CACHE93")) {
            const std::string choice(v);
            check(solo57 && limit==524288 && (choice=="lab" || choice=="12" || choice=="lut" || choice=="both"),"cache93 profile");
            lab93=choice=="lab";
            be.cache93=choice=="12" || choice=="both";
            be.select94(choice=="lut" || choice=="both");
        }
        check(solo57 || mode=="base" || mode=="group" || mode=="partial" || mode=="auto","server strategy");
        be.trace_on=false;
        be.ck1=false; // use the multi-token target even for a one-row tail
        be.init76(4,true);
        be.grouped86=mode!="base";
        be.partial86=solo57 || mode=="partial" || mode=="auto";
        send("@@READY proto=1 slots=4 maxctx="+std::to_string(limit)+" eos="+std::to_string(eos));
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
                  || (lab93 && gated && r.verified_width==4)
#ifdef OWN_LAB_SHORT138
                  || (lab93 && gated && r.verified_width==2)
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
        if(lab93){be.end98(0);be.retire95(0);}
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
