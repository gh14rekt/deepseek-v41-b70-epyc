#pragma once
// Profile 262 starts with a short check. OWN_LAB_FULLBOOT runs every proof.
#if defined(OWN_LAB_WIDE262) && !defined(OWN_LAB_FULLBOOT)
#if !defined(OWN_LAB_SHARE261) || !defined(OWN_LAB_SHARE233) || !defined(OWN_LAB_CONE235) || !defined(OWN_LAB_RAGGED245)
#error The short boot check needs the complete profile
#endif
#define OWN_LAB_QUICK263 1
#endif
#include <cerrno>
#include <chrono>
#include <algorithm>
#include <cmath>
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
#ifdef OWN_LAB_SAMPLE231
        sample231::Stream sampling231;
#endif
        int left=0, anchor=-1, cap=0, client185=0;
        bool fixed88=false,tail95=false,wide98=false;
        unsigned five=0,seven=0,multi=0;
#ifdef OWN_LAB_BORROW217
        bool eligible217=false;
#ifdef OWN_LAB_COPY277
        bool short277=false;      // eligible with less than 4096 kept positions
#endif
        unsigned verifier217=0;
#ifdef OWN_LAB_PROBE217
        unsigned bins217[4]{},count217=0;
        uint64_t bytes217=0,skip217=0;
        bool measured217=false;
#endif
#endif
        size_t used=0;
#ifdef OWN_LAB_WIDE262
        bool wide262=false;       // admitted alone: long appends may run in spans
        unsigned spans262=0;
#endif
#ifdef OWN_LAB_SUFFIX195
        suffix195::Plan window195{};
        unsigned visits195=0,steps195=0,last195=0;
#ifdef OWN_LAB_SHARE233
        // The window was planned for an exact extension at or above the
        // 4096 floor and may keep its native tiles while other owners run.
        bool shared233=false;
#ifdef OWN_LAB_RAGGED245
        // This request may finish its prefill with one ragged native tile. Set at admission with the same
        // conditions as a native window; rshared245 says whether it survives contention.
        bool ragged245=false,rshared245=false;
        unsigned tails245=0;
#endif
#ifdef OWN_LAB_HEAD267
        // The rows before the first native tile may run as one tile of their
        // own. Admitted alone only, at most once per request.
        bool head267=false;
        unsigned heads267=0;
#endif
#endif
        uint64_t native_ns195=0;
#endif
        std::vector<int> input,stops,held,aligned;
#ifdef OWN_LAB_APPROX276
        std::string line276;      // the request as it came, kept while its prompt is read with FP16 exchanges
#endif
#ifdef OWN_LAB_PARK198
        typename Model::Store198 host198;
        uint64_t stamp198=0;
        bool progress207=false;
        std::chrono::steady_clock::time_point next207{};
#endif
#ifdef OWN_LAB_SHELF260
        uint64_t space260=0;      // workspace that produced this history, 0 when unknown
#endif
#ifdef OWN_LAB_SHARE261
        std::chrono::steady_clock::time_point last261{};      // end of its latest request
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
#ifdef OWN_LAB_APPROX276
    const char *file276="/src/build/mode276";
    long again276=0;              // request being admitted once more
    bool exact276=false;          // the running owners are on the exact kernels because of such a request
    unsigned repeats276=0;
#ifdef OWN_LAB_FORCE276
    const char *forced276="/src/build/force276";
    long force276=0;
#endif
#endif
#ifdef OWN_LAB_COPY277
    const char *file277="/src/build/copy277";
    copy277::State copier277;
#endif
    std::vector<std::pair<long,std::string>> deferred184;
#ifdef OWN_LAB_PARK198
    // A cold fast prompt must start with an exclusive arena. Do not feed
    // its entire history through the eight-row verifier under contention.
    // Once queued, an admission keeps its place across scheduler rounds.
    bool wait203=false;
#ifdef OWN_LAB_ELASTIC234
    // Zero denotes a cold span that needs all decoders to leave. Otherwise
    // retry the FIFO head as soon as the remaining active leases leave room.
    unsigned need234=0;
#endif
    std::chrono::steady_clock::time_point since203{};
    void release203(bool cancelled) {
        if(!wait203)return;
        wait203=false;
#ifdef OWN_LAB_ELASTIC234
        need234=0;
#endif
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
#ifdef OWN_LAB_ELASTIC234
        if(need234){
            unsigned total=need234;
            for(const auto &s:slots)if(s.rid)total+=serve184::booked234(s.cap);
            return total<=cap183::logical;
        }
#endif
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
#ifdef OWN_LAB_BORROW217
#ifdef OWN_LAB_PROBE217
    unsigned test217=0;
#endif
    void resume217(Slot &s) {
        if(!be.can217(s.cap) || !be.candidate198(0,s.cap,s.held,map))return;
#ifdef OWN_LAB_COPY277
        if(s.short277 && !be.sole262())return;      // parked neighbours keep their leases
#endif
#ifdef OWN_LAB_PROBE217
        // Isolated fixture driver only. A-B-C-C-B-A, no API knob.
        constexpr unsigned order[]={0,1,2,2,1,0};
        const unsigned mode=order[test217++%6];
        s.measured217=true;
        const auto start=std::chrono::steady_clock::now();
#else
        constexpr unsigned mode=2;
#endif
        if(mode) {
            be.resume217(s.cap,mode);
            s.verifier217=mode;
            s.tail95=true;
        }
#ifdef OWN_LAB_PROBE217
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr,"resume217 mode=%u cap=%d setup_us=%lld\n",mode,s.cap,(long long)us);
#endif
    }
#endif
    void release184(Slot &s) {
#ifdef OWN_LAB_BORROW217
#ifdef OWN_LAB_PROBE217
        if(s.measured217) {
            std::fprintf(stderr,"audit217 mode=%u rounds=%u,%u,%u,%u emitted=%u bytes=%llu bypass=%llu\n",
                         s.verifier217,s.bins217[0],s.bins217[1],s.bins217[2],s.bins217[3],
                         s.count217,(unsigned long long)s.bytes217,(unsigned long long)s.skip217);
            s.measured217=false;
        }
#endif
        if(s.verifier217){
            check(&s==&slots[0] && s.tail95 && !s.wide98 && s.used==s.input.size(),"217 early release");
            be.release217(s.verifier217);
            s.tail95=false;
            s.verifier217=0;
            return;
        }
#endif
        if(!s.tail95)return;
        check(&s==&slots[0] && s.wide98 && s.used==s.input.size(),"184 premature release");
        be.retire95(serve184::fast);
        be.snapshot93(serve184::fast,"end");
        be.clean184();
        s.tail95=s.wide98=false;
    }
#ifdef OWN_LAB_SUFFIX195
    bool enabled195=false,checking195=false;
#ifdef OWN_LAB_PROMOTE234
    unsigned promoted234=0;
    bool proofing239=false;
    long long promoted_us239=0;
#endif
#ifdef OWN_LAB_SHARE233
    // Native suffix tiles under contention. A tile takes far longer than a
    // verifier group, so decoding owners are repaid in wall time before the
    // next contended tile. Verifier groups keep the one-for-one alternation.
    struct Share233 {
        static constexpr long long limit_ns=2000000000ll; // never owe more than two seconds
        static constexpr unsigned repay_num=1,repay_den=1; // decode time owed per unit of tile time
        long long owed_ns=0;
        unsigned tiles=0,deferred=0;
        unsigned beneficiaries=0;
        uint64_t tile_ns=0,repaid_ns=0;
    } share233;
    // Contended suffixes stay disabled until all preflight comparisons pass.
#ifdef OWN_LAB_C16_236
    bool allow240=false;
#endif
    bool on233=false,tile233=false,proofing233=false;
#ifdef OWN_LAB_SHORT241
    // Only an explicit local test or a proved profile may opt in.
    bool on241=false;
#endif
#ifdef OWN_LAB_RAGGED245
#if !defined(OWN_LAB_SHARE233) || !defined(OWN_LAB_CONE235) || !defined(OWN_LAB_TILE220) || !defined(OWN_LAB_SAMPLE231)
#error 245 needs the grouped suffix contract and shared accounting
#endif
    // Only an explicit local test or a proved profile may opt in.
    bool on245=false,proofing245=false;
    static unsigned ready245(const Slot &s) {
        if(!s.ragged245 || s.wide98 || s.tail95 || s.anchor>=0 || !s.aligned.empty() ||
           s.held.size()!=s.used || s.window195.contains(s.used))return 0;
        return suffix195::ragged245(s.used,s.input.size(),unsigned(s.cap));
    }
#ifdef OWN_LAB_HEAD267
    bool on267=false,proofing267=false;
    // Rows of a head at this position, or zero.
    static unsigned ready267(const Slot &s,size_t at) {
        if(!s.head267 || s.wide98 || s.tail95 || s.anchor>=0 || !s.aligned.empty() ||
           s.held.size()!=s.used || !s.window195 || at>=s.window195.begin)return 0;
        const unsigned rows=suffix195::head267(at,s.input.size(),unsigned(s.cap));
        return rows && at+rows==s.window195.begin ? rows : 0u;
    }
#endif
#endif
#ifdef OWN_LAB_CONE235
    bool narrow235=false;
#ifdef OWN_LAB_BLEND242
    bool blend242=false;
#endif
#endif
#ifdef OWN_LAB_TUNE233
    int repay_quarters233=4;
    bool trace233=false;
    // Private read-only mount for lab arms. No control from an HTTP client.
    void mode233() {
        auto f=std::fopen("/lab233/mode","r");
        if(!f)throw std::runtime_error("233 missing private selector");
        int a=0,b=0;
        int n=std::fscanf(f,"%d %d",&a,&b);
#ifdef OWN_LAB_CONE235
        int use=0,narrow=0;
        int n235=std::fscanf(f,"%d %d",&use,&narrow);
#ifdef OWN_LAB_BLEND242
        check(n235==2 && (use==0 || use==1) && (narrow==0 || narrow==1 || (narrow==2 && use)),"242 selector");
        blend242=narrow==2;
#else
        check(n235==2 && (use==0 || use==1) && (narrow==0 || narrow==1),"235 selector");
#endif
        narrow235=narrow==1;
        be.rule235=use==1;
        be.log235=b==1;
        std::fprintf(stderr,"config235 enabled=%d narrow=%d\n",use,narrow);
#endif
#ifdef OWN_LAB_C16_236
        int extra=0;
        check(std::fscanf(f,"%d",&extra)==1 && (extra==0 || extra==1),"240 selector");
        allow240=extra;
        std::fprintf(stderr,"config240 allowed=%d guards=%llu\n",extra,(unsigned long long)be.cycles240());
#endif
#ifdef OWN_LAB_SHORT241
        int early241=0;
        check(std::fscanf(f,"%d",&early241)==1 && (early241==0 || early241==1),"241 selector");
        on241=early241;
        std::fprintf(stderr,"config241 short=%d\n",early241);
#endif
#ifdef OWN_LAB_RAGGED245
        int tail=0;
        check(std::fscanf(f,"%d",&tail)==1 && (tail==0 || tail==1),"245 selector");
        on245=tail;
        std::fprintf(stderr,"config245 enabled=%d\n",tail);
#endif
        std::fclose(f);
        check(n==2 && a>=0 && a<=12 && b>=0 && b<=1,"233 wrong private selector");
        repay_quarters233=a;
        on233=a>0;
        trace233=b!=0;
#ifdef OWN_LAB_HEAD236
        if(trace233)be.check236();
#endif
        std::fprintf(stderr,"config233 share=%d quarters=%d trace=%d\n",int(on233),a,b);
    }
#endif
    long long (*clock233)()=+[]()->long long {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    bool decoding233() const {
        for(const auto &s:slots)if(s.rid && s.anchor>=0)return true;
        return false;
    }
#endif
#ifdef OWN_LAB_SMALL228
    unsigned first228=0;
#endif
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
#ifdef OWN_LAB_COPY277
        if(copier277.rid==s.rid) {
            const auto &c=copier277;
            if(c.mode)std::fprintf(stderr,"copy277 mode=%d min=%d rounds=%llu copied=%llu skipped=%llu kept_copied=%llu kept_other=%llu\n",
                c.mode,c.least,(unsigned long long)c.rounds,(unsigned long long)c.copied,(unsigned long long)c.skipped,
                (unsigned long long)c.kept_copied,(unsigned long long)c.kept_other);
            copier277.rid=0;
        }
#endif
#ifdef OWN_LAB_SAMPLE231
        if(s.sampling231.enabled()) {
            const auto &c=s.sampling231.counts;
            std::fprintf(stderr,"sample231 certified=%u dense=%u uncertain=%u\n",
                         c.certified,c.dense,c.uncertain);
        }
#endif
#ifdef OWN_LAB_ROWS250
        if(!checking195)be.usage250();
#endif
#ifdef OWN_LAB_APPROX276
        s.line276.clear();
        if(reason)                // none: the same request starts again
#endif
        send("@@END "+std::to_string(s.rid)+" "+reason);
#ifdef OWN_LAB_SHARE233
        // Generation boundary. A replacement in this lane did not pay for the tile.
        if(share233.beneficiaries){
            share233.beneficiaries&=~(1u<<unsigned(&s-slots));
            if(!share233.beneficiaries)share233.owed_ns=0;
        }
#endif
        s.rid=0;
#ifdef OWN_LAB_SHARE261
        s.last261=std::chrono::steady_clock::now();
#endif
#ifdef OWN_LAB_C16_236
        unsigned alive240=0;
        for(auto &owner:slots)alive240+=unsigned(owner.rid!=0);
        if(alive240<2)be.policy240(false,!alive240);
#endif
        if(s.anchor<0){
#ifdef OWN_LAB_ELASTIC234
            if(!checking195 && !s.held.empty())
                std::fprintf(stderr,"elastic234 interrupted_prefill=1 discarded_prefix=1\n");
#endif
            s.held.clear(); // interrupted prefill may lack draft features
        }
        s.input.clear();s.aligned.clear();
    }
    void request(const std::string &line) {
        std::istringstream in(line);
        std::string op,extra;
        long rid=0;
        if(!(in>>op>>rid) || rid<=0)throw std::runtime_error("invalid worker framing");
#ifdef OWN_LAB_SHELF260
        // W <rid> <owner> <space>. Names the workspace of this owner's next
        // request. The adapter sends it while it holds the owner's lock, so a
        // queued request of the same owner always replays under its own name.
        if(op=="W") {
            unsigned owner=4;
            uint64_t space=0;
            if(!(in>>owner>>space) || owner>=4 || (in>>extra))throw std::runtime_error("invalid workspace frame");
            spaces260[owner]=space;
            return;
        }
#endif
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
        // An internal retry is useful only as a cheap continuation.
        // Take no lease, queue or parking action on a failed condition.
        int required223=0;
#ifdef OWN_LAB_SAMPLE231
        // S, S+ and S! carry two numbers on this private channel, N, N+ and N!
        // a third, min_p. The adapter never forwards a seed. D frames keep
        // their exact layout.
        float temperature231=0.f, top_p231=1.f, min_p266=0.f;
        const bool third266=op=="N" || op=="N+" || op=="N!";
        if(op=="S" || op=="S+" || op=="S!" || third266) {
            if(limit!=524288 || !(in>>temperature231>>top_p231) ||
               (third266 && (!(in>>min_p266) || !(min_p266>0.f))) ||
               !sample231::valid(temperature231,top_p231,min_p266) || !temperature231)
                return error("badreq");
            op[0]='D';
        }
#endif
        if(op=="D!" && limit==524288){
            if(!(in>>required223) || required223<1 || required223>=limit)return error("badreq");
#ifdef OWN_LAB_APPROX276
            // It was admitted as a cheap continuation. That prefix is gone, so the whole prompt is read.
            if(again276)required223=0;
            else
#endif
            if(!deferred184.empty() || slots[0].tail95)return error("continuation_unavailable");
            op="D";
        }
        if(op=="D+" && limit==524288){q.progress207=true;op="D";}
#endif
        if(op!="D" && op!="G")return error("badreq");
#ifdef OWN_LAB_PARK198
        // Cancellations above always bypass the queue. A stream of later
        // arrivals cannot keep an older cold request waiting indefinitely.
        if(
#ifdef OWN_LAB_APPROX276
           !again276 &&           // keeps its place before those that wait
#endif
           (!deferred184.empty() || (slots[0].tail95 && slots[0].anchor<0)))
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
#ifndef OWN_LAB_ELASTIC234
            // Keep the 512K owner exclusive even when its physical lease is smaller.
            if(slots[i].client185==524288 || q.client185==524288)return error("context_busy");
#endif
            busy|=1u<<i;
        }
#ifdef OWN_LAB_APPROX276
        // Lab: build/mode276 is read before anything moves. No file means exact kernels, as in the start proofs. The mode holds for all
        // owners, so it may not change beside a running one. Kept rows and snapshots do not know their mode: the test keeps modes in
        // separate spaces.
        {
            int m=0;
            if(FILE *f=std::fopen(file276,"r")){if(std::fscanf(f,"%d",&m)!=1)m=-1;std::fclose(f);}
            if(again276){check(!busy,"276 repeat beside another owner");m=0;}
            else if(busy && exact276)m=0;     // beside a repeated prompt until all of them are done
            if(m<0 || m>31 || (busy && m!=be.approx276()))return error("badreq");
            if(!busy)exact276=again276!=0;
            be.approx276(m);
            if(m&30)q.line276=line;
#ifdef OWN_LAB_FORCE276
            // Test builds only: "<number> <limit> <card>". A new number arms the limit for one admission.
            half276::force={};
            if(FILE *f=m&30?std::fopen(forced276,"r"):nullptr){
                long id=0;half276::Force x;
                if(std::fscanf(f,"%ld %f %d",&id,&x.most,&x.card)==3 && id!=force276 && x.most>0.f){
                    force276=id;half276::force=x;
                    std::fprintf(stderr,"force276 id=%ld most=%g card=%d\n",id,x.most,x.card);
                }
                std::fclose(f);
            }
#endif
            std::fprintf(stderr,"mode276 value=%d\n",m);
        }
#endif
#ifdef OWN_LAB_SAMPLE231
        // Entropy acquisition can throw. Leave existing KV and leases
        // untouched if a fresh request cannot obtain a private stream.
        if(temperature231>0.f) {
            try { q.sampling231.start(temperature231,top_p231,min_p266); }
            catch(const std::exception&) { return error("sampling_unavailable"); }
        }
#endif
#ifdef OWN_LAB_SHELF260
        q.space260=spaces260[ext];
        stale260=false;
        // Choose now, move after admission. A queued, refused or cancelled
        // request must leave the lane, the shelf and the borrowed cache alone.
        const bool shelf264=!required223 && !lab93 && (!checking195 || proofing260)
#ifdef OWN_LAB_APPROX276
            && !again276          // no older copy read with FP16 exchanges: every row on the exact kernels
#endif
            ;
        const size_t choice264=shelf264?pick264(unsigned(u),q):none264;
#endif
        // Exact extension only. Re-evaluate the pending last token, never
        // truncate compressed KV or trust a client-provided prefix length.
        auto &old=slots[u].held;
#ifdef OWN_LAB_TUNE233
        if(!busy && !checking195)mode233();
#endif
#ifdef OWN_LAB_SHELF260
        const bool taken264=choice264!=none264;
        const int kept264=taken264?shelf260[choice264].cap:slots[u].cap;
        // A pick is an exact prefix of the same client class and workspace.
        const bool same=taken264 || (!lab93 && slots[u].client185==q.client185 &&
            slots[u].space260==q.space260 &&
#else
        const int kept264=slots[u].cap;
        const bool same=(!lab93 && slots[u].client185==q.client185 &&
#endif
            !old.empty() &&
            old.size()<q.input.size() && std::equal(old.begin(),old.end(),q.input.begin()));
        bool extending=same && serve184::fits185(kept264,n,q.left);
#ifdef OWN_LAB_PARK198
        if(required223 && (busy || !extending || old.size()!=size_t(required223) ||
           slots[u].host198 || !be.candidate198(u,slots[u].cap,old,map)))
            return error("continuation_unavailable");
#ifdef OWN_LAB_ELASTIC234
        // No resident prefix, borrowed cache or active lease changes before
        // enqueue. Re-evaluate the exact input and physical cap on replay.
        bool full275=false;
        if(busy && !lab93) {
            static_assert(kv83::Pool::page==256);
            const unsigned candidate=extending?unsigned(kept264):
                serve184::physical234(q.client185,n,q.left,false);
            unsigned need=serve184::booked234(candidate);
            bool elastic=q.client185==524288;
            for(unsigned i=0;i<4;i++)if(busy&(1u<<i)){
                need+=serve184::booked234(slots[i].cap);
                elastic=elastic || slots[i].client185==524288;
            }
            if(elastic && need>cap183::logical){
                since203=std::chrono::steady_clock::now();
                wait203=true;
                need234=serve184::booked234(candidate);
                if(!checking195)std::fprintf(stderr,"elastic234 wait capacity=1\n");
                return queue203(rid,line);
            }
            full275=need>cap183::logical;
        }
#endif
        if(busy && !extending && !lab93) {
#ifdef OWN_LAB_ELASTIC234
            const unsigned cap=serve184::physical234(q.client185,n,q.left,true);
#else
            const unsigned cap=serve184::physical185(q.client185,n,q.left,true);
#endif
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
#ifdef OWN_LAB_ELASTIC234
        // The running leases leave no room, however they are packed. Refuse here,
        // before the borrowed cache, the lane or the shelf change.
        if(full275)return error("context_busy");
#endif
#endif
        // On contention, drain and discard the borrowed cache before
        // rebinding any tail. The committed KV lease stays in the pool.
        if(slots[0].tail95)release184(slots[0]);
#ifdef OWN_LAB_SHELF260
        if(shelf264)adopt260(unsigned(u),q,choice264);
#endif
#ifdef OWN_LAB_CARRY216
        // Grow only a sole, joined, resident 512K client at offset zero. An
        // exact short suffix can keep its committed rows, rings and anchors.
        // Large additions retain the much faster full cold span path.
        if(same && !extending && !busy && q.client185==int(cap183::whole) &&
           (slots[u].cap==int(cap183::lease)
#ifdef OWN_LAB_ELASTIC234
            || slots[u].cap==int(serve184::shared234)
#endif
           ) && !slots[u].host198 &&
           deferred184.empty() && near260(old.size(),size_t(n))){
            const auto prior=be.layout195();
            const auto lease=prior[u];
            if(!lease.begin && lease.limit==unsigned(slots[u].cap)+kv83::Pool::page &&
               be.candidate198(u,slots[u].cap,old,map) &&
               be.preview198(u,cap183::whole,0)==0){
                // book87 validates the old guard, bumps the generation and
                // installs a new guard. No other lease can fit next to whole.
                check(!be.book87(u,cap183::whole,0),"216 promotion changed");
                const auto grown=be.layout195()[u];
                check(grown.owner==unsigned(u) && !grown.begin &&
                      grown.limit==cap183::whole+kv83::Pool::page &&
                      grown.generation>lease.generation,"216 unsafe growth");
                slots[u].cap=cap183::whole;
                extending=true;
                if(!checking195)
                    std::fprintf(stderr,"carry216 held=%zu append=%zu\n",
                                 old.size(),size_t(n)-old.size());
            }
        }
#endif
#ifdef OWN_LAB_PROMOTE234
        std::chrono::steady_clock::time_point start239{};
        bool promotion239=false;
        // Promotion through the host. A 512K client on a short lease that is alone again and outgrows it keeps
        // its prefix at any offset and beside other warm leases: snapshot, then the ordinary restore below
        // reserves the whole pool (parking every other idle owner) and loads the snapshot into it.
        // carry216 above stays the cheaper path when the lease is at offset zero and alone.
        if(same && !extending && !busy && !lab93 && (!checking195 || proofing239) && q.client185==int(cap183::whole) &&
           slots[u].cap<int(cap183::whole) && deferred184.empty() && !old.empty() &&
           near260(old.size(),size_t(n)) && serve184::fits185(cap183::whole,n,q.left) &&
           be.preview198(u,cap183::whole,0)>=0){
            auto &s=slots[u];
            const bool parked239=bool(s.host198);
            start239=std::chrono::steady_clock::now();
            promoted_us239=0;
            // save198 drops the slot when a snapshot is missed, so only call it when it must succeed.
            if(!s.host198){
                const size_t need=be.candidate198(u,s.cap,old,map);
                if(need && room198(need,u))save198(u,u);
            }
            if(proofing239) {
                promoted_us239=std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now()-start239).count();
                auto &snap=s.host198;
                check(snap && !snap.data.empty(),"239 test snapshot");
#ifdef OWN_LAB_SHELF260
                snap.data.misreport(-1);
                check(!be.retarget198(snap,cap183::whole),"239 accepted incomplete record");
                snap.data.misreport(1);
#else
                const auto saved=snap.data.back();
                snap.data.pop_back();
                check(!be.retarget198(snap,cap183::whole),"239 accepted incomplete record");
                snap.data.push_back(saved);
#endif
                if(!parked239){
                    bool stale=false;
                    try { (void)be.transfer198(snap,ext,u,s.cap,s.held,map,true); }
                    catch(const std::runtime_error &ex){stale=std::string(ex.what())=="198 stale snapshot";}
                    check(stale && snap && s.cap==int(snap.cap),"239 stale generation accepted");
                    be.spoil239(u,unsigned(old.size()));
                }
                start239=std::chrono::steady_clock::now();
            }
            if(s.host198 && !s.rid && s.host198.owner==unsigned(ext) && int(s.host198.cap)==s.cap &&
               be.retarget198(s.host198,cap183::whole)){
                s.cap=cap183::whole;
                extending=true;
                ++promoted234;
                promotion239=true;
                if(!checking195)std::fprintf(stderr,"promote234 held=%zu append=%zu\n",old.size(),size_t(n)-old.size());
            }
        }
#endif
        if(extending) {
            q.cap=slots[u].cap;
            q.used=old.size();
#ifdef OWN_LAB_PARK198
            if(slots[u].host198){
                if(admit198(u,q.cap,busy,true)<0)return error("context_busy");
                check(owner198(u)==unsigned(ext),"198 restore owner");
                check(be.transfer198(slots[u].host198,ext,u,q.cap,old,map,true) &&
                      !slots[u].host198,"198 restore failed");
#ifdef OWN_LAB_PROMOTE234
                if(promotion239){
                    promoted_us239+=std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now()-start239).count();
                    if(!proofing239)std::fprintf(stderr,"promote239 io_us=%lld\n",promoted_us239);
                }
#endif
            }
#endif
            q.held=std::move(old);
#ifdef OWN_LAB_SHARE261
            if(!busy && !lab93 && (!checking195 || proofing260) && solo57 && q.left>=128 &&
               q.used>=floor260 && deferred184.empty())alone261(unsigned(u));
#endif
#ifdef OWN_LAB_SHELF260
            // A conversation restored into another lane, alone on the cards,
            // moves to lane zero and gets the larger verifier cache again.
            if(u && !busy && !lab93 && (!checking195 || proofing260) && solo57 && q.left>=128 &&
               q.used>=4096 && deferred184.empty() && be.relabel260(unsigned(u))) {
                std::swap(slots[0],slots[u]);
                std::swap(policy.rate[0],policy.rate[u]);
                for(int i=0;i<4;i++)if(lane184[i]==0){
                    std::swap(lane184[ext],lane184[i]);break;
                }
                u=lane184[ext];
                check(!u,"260 owner remap");
                if(!checking195)std::fprintf(stderr,"relabel260 held=%zu\n",size_t(q.used));
            }
#endif
#ifdef OWN_LAB_BORROW217
            q.eligible217=!u && !busy && !lab93 &&
#ifdef OWN_LAB_SHELF260
                (!checking195 || proofing260) &&
#else
                !checking195 &&
#endif
                solo57 &&
                q.left>=128 && q.used>=4096 && deferred184.empty();
#endif
        } else {
#ifdef OWN_LAB_ELASTIC234
            q.cap=serve184::physical234(q.client185,n,q.left,!busy);
#else
            q.cap=serve184::physical185(q.client185,n,q.left,!busy);
#endif
        }
        check(serve184::fits185(q.cap,n,q.left),"185 physical allocation exceeded");
        if(q.cap!=q.client185)
            std::fprintf(stderr,"lease185 client=%d physical=%d reuse=%d\n",q.client185,q.cap,int(q.used!=0));
#ifdef OWN_LAB_SUFFIX195
        // Only a server-verified exact extension has a nonzero used count.
        const bool exclusive195=enabled195 && !busy && !lab93 && deferred184.empty();
#ifdef OWN_LAB_SHARE233
        // The engine contract of extend195 is per owner at a drained
        // boundary. Only the scheduler restricted it to a sole client.
        const bool shared233=on233 && enabled195 && !lab93 && (!checking195 || proofing233) && q.used>=suffix195::floor;
        q.window195=suffix195::plan(q.used,n,q.cap,exclusive195 || shared233);
        q.shared233=shared233 && bool(q.window195);
#else
        q.window195=suffix195::plan(q.used,n,q.cap,exclusive195);
#endif
#ifdef OWN_LAB_RAGGED245
        // An exact extension at or above the floor, admitted under the conditions that allow native tiles.
        // The geometry itself is decided per step by suffix195::ragged245.
        q.ragged245=on245 && enabled195 && !lab93 && (!checking195 || proofing245) && q.used>=suffix195::floor &&
                    (exclusive195 || shared233);
        q.rshared245=q.ragged245 && shared233;
#ifdef OWN_LAB_SHORT276
        // Below the floor only for a client alone on the cards.
        if(q.used<suffix195::floor)
            q.ragged245=on245 && exclusive195 && solo57 && first228==suffix195::zero261 && (!checking195 || proofing245);
#endif
#endif
#ifdef OWN_LAB_HEAD267
        q.head267=on267 && exclusive195 && solo57 && bool(q.window195) && q.used>=suffix195::floor &&
                  (!checking195 || proofing267);
#endif
#ifdef OWN_LAB_SMALL228
#ifdef OWN_LAB_SHORT241
        // Short windows under contention: the same per-owner tile contract as SHARE233, on the grid proved by
        // the 228 gate. plan228 keeps every exclusion: first228 must come from that gate, a fresh prompt of
        // 4096 or more belongs to the span planner, and the tile at 1024 is never native.
        if(q.used<suffix195::floor){
            const bool short241=on241 && on233 && enabled195 && solo57 && !lab93 && first228 &&
                (!checking195 || proofing233);
            q.window195=suffix195::plan228(q.used,n,q.cap,(exclusive195 && solo57) || short241,first228);
            q.shared233=short241 && bool(q.window195);
        }
#else
        if(q.used<suffix195::floor)
            q.window195=suffix195::plan228(q.used,n,q.cap,exclusive195 && solo57,first228);
#endif
#endif
#endif
#ifdef OWN_LAB_WIDE262
        q.wide262=on262 && q.used && !u && exclusive195 && solo57 && (!checking195 || proofing262);
#endif
        const serve184::Shape plan(n,q.left,q.cap,!busy,!q.used);
#ifdef OWN_LAB_SHORT276
        // A fresh prompt below one complete span: one short span of the exact
        // kernels, then the ordinary tiles. It needs the cards alone as well.
        const bool short276=on262 && !q.used && exclusive195 && solo57 && (!checking195 || proofing262) &&
            serve184::Shape::opening(n,q.left,q.cap,true).spans;
        if(short276)q.wide262=true;
#else
        constexpr bool short276=false;
#endif
        if(plan.spans || short276){
            check(!q.used && !busy && q.held.empty(),"184 solo state");
#ifdef OWN_LAB_PARK198
            // Park once, even across consecutive exclusive prompts. A fresh
            // request supersedes only its own previous prefix. Swap host
            // records with logical owners and leave device pointers in place.
#ifdef OWN_LAB_SHELF260
            stash260(unsigned(u));
#else
            slots[u]=Slot{};
#endif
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
            if(plan.spans){
                serve184::select(plan);
                q.tail95=q.wide98=true;
                q.aligned.assign(q.input.begin(),q.input.begin()+plan.aligned);
            }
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
#ifdef OWN_LAB_ELASTIC234
        check(q.cap<=q.client185 && serve184::fits185(q.cap,n,q.left),"234 promise");
#ifdef OWN_LAB_APPROX276
        if(!again276)             // the adapter takes one such frame per request
#endif
        send("@@P "+std::to_string(rid)+" reused="+std::to_string(q.used)+" prefill="+std::to_string(n-q.used)
             +" physical="+std::to_string(q.cap));
        if(!checking195)std::fprintf(stderr,"elastic234 logical=%d physical=%d active=%u\n",
            q.client185,q.cap,unsigned(__builtin_popcount(busy))+1u);
#else
        send("@@P "+std::to_string(rid)+" reused="+std::to_string(q.used)+" prefill="+std::to_string(n-q.used));
#endif
#ifdef OWN_LAB_PARK198
        if(!checking195 && n>=8192)
            std::fprintf(stderr,"admit203 input=%d reused=%zu fast=%zu\n",
                         n,size_t(q.used),q.aligned.size());
        q.stamp198=++clock198;
        if(q.progress207)q.next207=std::chrono::steady_clock::now()+std::chrono::milliseconds(250);
#endif
#ifdef OWN_LAB_C16_236
        be.policy240(busy && (checking195 ? (proofing233 && on233) : allow240),false);
#endif
#ifdef OWN_LAB_COPY277
        // Alone on the cards in lane zero, below the span planner: the answer may use the verifier cache too.
        if(!q.eligible217 && !u && !busy && !lab93 && !checking195 && solo57 && !plan.spans && q.used<4096 &&
           q.left>=128 && deferred184.empty() && copy277::Settings::read(file277).cache)
            q.eligible217=q.short277=true;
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
#ifdef OWN_LAB_WIDE262
    bool on262=false,proofing262=false;
    // One pass of at most five spans over the committed history of the only
    // owner. It ends in the same joined state as native tiles, so a cancel or
    // a second client takes effect between passes, as between two tiles.
    bool append262(int u,Slot &s,bool solo) {
        if(!s.wide262)return false;
        if(u || !solo || !deferred184.empty()){s.wide262=false;return false;}
        if(s.used%256)return false;
#ifdef OWN_LAB_SHORT276
        const bool opening=!s.used;
        const auto plan=opening ? serve184::Shape::opening(unsigned(s.input.size()),unsigned(s.left),unsigned(s.cap),true) :
            serve184::Shape::extend(unsigned(s.used),unsigned(s.input.size()),unsigned(s.left),unsigned(s.cap),true);
        if(!plan.spans || !(opening ? be.alone276() : be.sole262())){s.wide262=false;return false;}
        if(opening){
            // Clears the windows and the cursors, as before a first tile.
            be.bind76(0,true,true,2048,s.cap-1,1);
            be.drain76();
            check(be.sole262(),"276 fresh owner");
        }
#else
        const auto plan=serve184::Shape::extend(unsigned(s.used),unsigned(s.input.size()),unsigned(s.left),unsigned(s.cap),true);
        if(!plan.spans || !be.sole262()){s.wide262=false;return false;}
#endif
        check(plan.base==s.used && plan.aligned<s.input.size() && !s.wide98 && !s.tail95 && s.anchor<0 &&
              s.aligned.empty() && s.held.size()==s.used,"262 append state");
        const auto t=std::chrono::steady_clock::now();
        const std::vector<int> core(s.input.begin(),s.input.begin()+plan.aligned);
        serve184::select(plan);
        be.bind76(0,false,true,2048);
        be.drain76();
        be.arm101(serve184::fast,true);
        be.arm106(serve184::fast,true);
        be.snapshot93(serve184::fast,"start");
        be.begin98(serve184::fast);
        const auto began=std::chrono::steady_clock::now();
        int32_t next=-1;
        for(unsigned i=0;i<plan.spans;++i){
            be.bind76(0,false,true,4096);
            be.dr_keep_from=long(core.size())-128;
            next=be.chunk36(core,map,256,true);
            be.drain76();
            check((next>=0)==(i+1==plan.spans),"262 span head");
        }
        const auto ended=std::chrono::steady_clock::now();
        be.close262();
#ifdef OWN_LAB_APPROX276
        if(be.take276()){redo276(s);return true;}
#endif
        s.used=plan.aligned;
        s.spans262+=plan.spans;
        auto us=[](auto a,auto b){return (long long)std::chrono::duration_cast<std::chrono::microseconds>(b-a).count();};
        std::fprintf(stderr,"wide262 base=%u rows=%u spans=%u us=%lld enter=%lld leave=%lld\n",plan.base,plan.aligned-plan.base,
            plan.spans,us(began,ended),us(t,began),us(ended,std::chrono::steady_clock::now()));
#ifdef OWN_LAB_PARK198
        if(s.progress207){
            send("@@J "+std::to_string(s.rid)+" "+std::to_string(s.used));
            s.next207=std::chrono::steady_clock::now()+std::chrono::milliseconds(250);
        }
#endif
        s.held.insert(s.held.end(),s.input.begin()+s.held.size(),s.input.begin()+s.used);
        return true;
    }
#endif
#ifdef OWN_LAB_APPROX276
    // A value of this prompt did not fit FP16 on its way between the cards. Nothing of the answer has been sent. End the request as after
    // its last token, but without a frame, forget its rows and admit the same line again on the exact kernels, from
    // the first token. Spans run
    // only for a sole owner, so nobody else is on the cards. Invalidates every reference to a slot.
    void redo276(Slot &s) {
        const std::string line=std::move(s.line276);
        const long rid=s.rid;
        const size_t rows=s.input.size();
        check(&s==slots && rid && !line.empty() && s.anchor<0 && be.approx276() && !again276,"276 repeat state");
        for(const auto &o:slots)check(&o==&s || !o.rid,"276 repeat beside another owner");
        end(s,nullptr);
        check(!s.rid && s.held.empty() && !s.tail95 && !s.wide98,"276 repeat release");
        be.clean276();
        ++repeats276;
        std::fprintf(stderr,"redo276 rid=%ld rows=%zu repeats=%u counters=0\n",rid,rows,repeats276);
        again276=rid;
        request(line);
        again276=0;
    }
#endif
    void prefill(int u,bool solo) {
        auto &s=slots[u];
#ifdef OWN_LAB_WIDE262
        if(append262(u,s,solo))return;
#endif
        int32_t next=-1;
#ifdef OWN_LAB_SAMPLE231
        int verifier231=0;
#endif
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
#ifdef OWN_LAB_BORROW217
        if(!solo || !deferred184.empty())s.eligible217=false;
#endif
#ifdef OWN_LAB_RAGGED245
        if((!solo || !deferred184.empty()) && !s.rshared245)s.ragged245=false;
#endif
#ifdef OWN_LAB_HEAD267
        if(!solo || !deferred184.empty())s.head267=false;
#endif
#ifdef OWN_LAB_SHARE233
        if((!solo || !deferred184.empty()) && !s.shared233)s.window195={};
#else
        if(!solo || !deferred184.empty())s.window195={};
#endif
#ifdef OWN_LAB_HEAD267
        if(const unsigned rows267=block?0u:ready267(s,s.used)) {
            const auto t=std::chrono::steady_clock::now();
            be.extend195(unsigned(u),unsigned(s.cap),unsigned(s.used),s.input,map,false,0,rows267);
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-t).count();
            s.native_ns195+=ns;
            ++s.heads267;
            s.used+=rows267;
            s.head267=false;
            check(s.window195.contains(s.used) && s.anchor<0 && next<0,"267 head end");
            if(!checking195)std::fprintf(stderr,"head267 rows=%u verify=%u us=%lld\n",rows267,s.steps195,(long long)ns/1000);
#ifdef OWN_LAB_SHARE233
            tile233=true;
#endif
        }else
#endif
        if(s.window195.contains(s.used)) {
#ifdef OWN_LAB_CONE235
#ifdef OWN_LAB_BLEND242
            const bool small235=cone235::split242(!solo && s.shared233,narrow235,blend242,
                suffix195::width(s.used,s.input.size()),s.used,s.input.size(),s.window195.end);
#else
            const bool small235=narrow235 && !solo && s.shared233;
#endif
            const unsigned rows195=small235?suffix195::block:suffix195::width(s.used,s.input.size());
#else
            const unsigned rows195=suffix195::width(s.used,s.input.size());
#endif
            check(!block && !s.wide98 && !s.tail95 && s.anchor<0 && s.aligned.empty() &&
                  s.held.size()==s.used && s.used+rows195<=s.window195.end && s.used+rows195<s.input.size(),
                  "195 invalid extension");
            const auto t=std::chrono::steady_clock::now();
            be.extend195(unsigned(u),unsigned(s.cap),unsigned(s.used),s.input,map
#ifdef OWN_LAB_CONE235
                        ,small235
#endif
                        );
            s.native_ns195+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-t).count();
            ++s.visits195;
            s.used+=rows195;
#ifdef OWN_LAB_CONE235
            // The intermediate head of a native tile is discarded. Only
            // the verifier committing the last prompt row may emit it.
            check(s.used<s.input.size() && s.anchor<0 && next<0,"235 nonfinal head");
#endif
#ifdef OWN_LAB_SHARE233
            tile233=true;
#endif
        }else
#ifdef OWN_LAB_RAGGED245
        if(const unsigned rows245=block?0u:ready245(s)) {
            // Leave the exact last verifier group of one to eight rows. It goes through
            // the verifier below in the next turn, which commits the last prompt row and emits the first token.
            check(s.used%suffix195::block==0 && rows245%8==0 && rows245<suffix195::block &&
                  s.used+rows245<s.input.size() && s.input.size()-(s.used+rows245)<=suffix195::keep245 &&
                  !s.window195.contains(s.used),"245 invalid ragged tile");
            const auto t=std::chrono::steady_clock::now();
            be.extend195(unsigned(u),unsigned(s.cap),unsigned(s.used),s.input,map,false,rows245);
            s.native_ns195+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-t).count();
            ++s.tails245;
            s.used+=rows245;
            s.ragged245=false;                       // at most one per request
            check(s.used<s.input.size() && s.anchor<0 && next<0,"245 nonfinal head");
#ifdef OWN_LAB_SHARE233
            tile233=true;
#endif
        }else
#endif
#endif
        if(!block) {
            // Teacher force arbitrary tails with the same target path used
            // by the verifier. Never pad with a synthetic token.
            be.bind76(u,false,false,2048);
            int k=std::min<size_t>({8,s.input.size()-s.used,256-s.used%256});
#ifdef OWN_LAB_TILE220
            if(s.window195 && s.used<s.window195.begin)
                k=std::min(k,int(s.window195.begin-s.used));
#endif
#ifdef OWN_LAB_HEAD267
            // Stop at a multiple of eight when a head can start there.
            if(const size_t next267=(s.used+7)/8*8; next267!=s.used && ready267(s,next267))
                k=std::min(k,int(next267-s.used));
#endif
            for(int j=0;j<k;++j)be.comp_ids.push_back(map.at(s.input[s.used+j]));
            int32_t pred[8];
            be.decode_verify_tp(s.input.data()+s.used,k,pred);
            be.commit_block(k);
            be.drain76();
            s.used+=k;
            next=pred[k-1];
#ifdef OWN_LAB_SAMPLE231
            verifier231=k;
#endif
#ifdef OWN_LAB_SUFFIX195
            ++s.steps195;
            s.last195=unsigned(k);
#endif
        }
        check(s.held.size()<s.used && s.used<=s.input.size(),"184 prefix extent");
#ifdef OWN_LAB_APPROX276
        const bool redo=be.pending276();      // this reading will be repeated: no progress frame for its end, no draw from its head
        check(!redo || (s.wide98 && s.used==s.input.size()),"276 late overflow");
#else
        [[maybe_unused]] constexpr bool redo=false;  // profiles without progress frames and sampling
#endif
#ifdef OWN_LAB_PARK198
        if(s.progress207 && !redo){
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
#ifdef OWN_LAB_SAMPLE231
            if(s.sampling231.enabled() && !redo)next=be.prompt231(s.sampling231,verifier231,next);
#endif
            if(s.wide98){
                be.end98(serve184::fast);
                be.borrow95(serve184::fast);
                be.check184();
                be.snapshot93(serve184::fast,"prompt");
#ifdef OWN_LAB_APPROX276
                if(be.take276())return redo276(s);
#endif
            }
#ifdef OWN_LAB_SUFFIX195
#ifdef OWN_LAB_RAGGED245
            if(s.tails245 && !checking195)
                std::fprintf(stderr,"tail245 visits=%u verify=%u last=%u ns=%lld\n",s.tails245,s.steps195,
                        s.last195,(long long)s.native_ns195);
#endif
            if(s.visits195 && !checking195)
                std::fprintf(stderr,"suffix195 tiles=%u verify=%u native_ns=%llu\n",
                       s.visits195,s.steps195,(unsigned long long)s.native_ns195);
#endif
#ifdef OWN_LAB_BORROW217
            if(s.eligible217 && !s.fixed88 && !s.wide98 && !s.tail95 && !u && solo &&
#ifdef OWN_LAB_SHELF260
               (!checking195 || proofing260) &&
#else
               !checking195 &&
#endif
               deferred184.empty())resume217(s);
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
#ifdef OWN_LAB_SHARE233
#include "proof233.inc"
#ifdef OWN_LAB_SHORT241
    // Short windows beside a live decoder, on every grid the 228 gate allows.
    void shorts241() {
#ifdef OWN_LAB_SHARE261
        if(first228==suffix195::zero261){
            proof233(0,641,{256,512,640},suffix195::zero261);
            narrow235=true;
            proof233(0,1281,{1024,1152,1280},suffix195::zero261);
            narrow235=false;
        }
#endif
        if(first228 && first228<=suffix195::block){
            proof233(0,385,{128,256,384},128);
            narrow235=true;
            proof233(0,1281,{1024,1152,1280},128);
            narrow235=false;
        }
        if(first228){
            proof233(0,1537,{1152,1280,1536},1152);
            proof233(3000,5377,{3072,4096,5376},first228);
        }
    }
#endif
#ifdef OWN_LAB_CONE235
#include "proof235.inc"
#include "proof250.inc"
#ifdef OWN_LAB_RAGGED245
#include "proof245.inc"
#endif
#ifdef OWN_LAB_HEAD267
#include "proof267.inc"
#endif
#include "proof239.inc"
#endif
#endif
    void boot184(){
        check(!serve184::booted,"186 duplicate boot");
#ifdef OWN_LAB_QUICK263
        // One complete span with the longest native tail.
        serve184::last186=4351;
        proof186(serve184::last186);
#else
        for(unsigned n:serve184::proofs186)proof186(n);
#endif
        serve184::booted=true;
        std::fprintf(stderr,"184 preflight full and poisoned logits equal across all eight ranks, last rows=%u\n",serve184::last186);
    }
    // One scheduler iteration is one prefill quantum followed by one decode
    // round. Both halves end at a drained boundary.
    void prefill_turn86(unsigned active) {
#ifdef OWN_LAB_SHARE233
        // A debt exists only while both sides are present.
        bool waiting=false;
        for(const auto &s:slots)waiting=waiting || (s.rid && s.anchor<0);
        if(!waiting || !decoding233()){
            share233.owed_ns=0;
            share233.beneficiaries=0;
        }
        bool counted233=false;
#endif
        for(int j=0;j<4;++j) {
            int u=(pcur+j)%4;
            if(slots[u].rid && slots[u].anchor<0) {
#ifdef OWN_LAB_SHARE233
                // Only meter a native tile. Keep normal verifier progress even
                // after a last tile or an unrelated owner cancellation.
                if(share233.owed_ns>0 && ((slots[u].shared233 && slots[u].window195.contains(slots[u].used))
#ifdef OWN_LAB_RAGGED245
                   || (slots[u].rshared245 && ready245(slots[u]))
#endif
                )){
                    if(!counted233)++share233.deferred;
                    counted233=true;
                    continue;
                }
                tile233=false;
                const long long start=clock233();
                unsigned decoding_mask233=0;
                if(active>1)for(unsigned k=0;k<4;++k)
                    if(slots[k].rid && slots[k].anchor>=0)decoding_mask233|=1u<<k;
#endif
#ifdef OWN_LAB_TUNE233
                const auto before233=slots[u].used;
#endif
                prefill(u,active==1);
#ifdef OWN_LAB_TUNE233
                if(trace233)std::fprintf(stderr,
                    "pref233 type=%c rows=%zu active=%u decoders=%d ns=%lld\n",
                    tile233?'T':'V',slots[u].used-before233,active,
                    __builtin_popcount(decoding_mask233),clock233()-start);
#endif
#ifdef OWN_LAB_SHARE233
                if(tile233){
                    const long long spent=std::max(0ll,clock233()-start);
                    ++share233.tiles;
                    share233.tile_ns+=uint64_t(spent);
                    if(decoding_mask233){
                        share233.beneficiaries=decoding_mask233;
                        share233.owed_ns=std::min(Share233::limit_ns,
                            #ifdef OWN_LAB_TUNE233
                            share233.owed_ns+spent*repay_quarters233/4);
#else
                            share233.owed_ns+spent*Share233::repay_num/Share233::repay_den);
#endif
                    }
                    tile233=false;
                }
#endif
                pcur=(u+1)%4;
                break;
            }
        }
    }
#ifdef OWN_LAB_COPY277
    static long long clock277() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    template<class R> void note277(const copy277::Draft &d,const R &r,long long find,long long ns) {
        copier277.done(d,r.keep[0]);
#ifdef OWN_LAB_TRACE277
        // Test builds with public text only: one line per round, with token numbers.
        std::string line="round277 rid="+std::to_string(copier277.rid)+" used="+std::to_string(int(d.used))+
            " asked="+std::to_string(int(d.asked))+" match="+std::to_string(d.match)+" need="+std::to_string(d.need)+
            " agree="+std::to_string(d.agree)+" dwidth="+std::to_string(d.dwidth)+" width="+std::to_string(r.verified_width)+
            " keep="+std::to_string(r.keep[0])+" find_ns="+std::to_string(find)+" ns="+std::to_string(ns)+
            " draft_ns="+std::to_string(r.draft_ns)+" bytes="+std::to_string(r.bytes)+" ids=";
        auto list=[&](const auto *p,int n){for(int j=0;j<n;++j)line+=(j?",":"")+std::to_string(p[j]);};
        list(r.predictions,r.keep[0]);line+=" copy=";list(d.copy,d.match?copy277::rows:0);
        line+=" guess=";list(d.guess,d.asked?copy277::rows:0);line+=" score=";list(d.score,d.asked?copy277::rows:0);
        std::fprintf(stderr,"%s\n",line.c_str());
#else
        (void)find;(void)ns;
#endif
    }
#endif
    void decode_turn86(const std::string &mode) {
#ifdef OWN_LAB_SHARE233
        const long long start233=clock233();
        struct Repay233 {
            Live86 &w; long long start;
            ~Repay233(){
                if(w.share233.owed_ns<=0)return;
                const long long spent=std::max(0ll,w.clock233()-start);
                w.share233.repaid_ns+=uint64_t(std::min(spent,w.share233.owed_ns));
                w.share233.owed_ns=std::max(0ll,w.share233.owed_ns-spent);
                if(!w.share233.owed_ns)w.share233.beneficiaries=0;
            }
        } repay233{*this,start233};
#endif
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
        if(!n)return;
        int w=mode=="auto"?policy.width(n,owners):n==1?6:n==2?4:2;
        const bool gated=solo57 && n==1 && !slots[owners[0]].fixed88;
        if(gated)w=8;
        n=std::min(n,8/w);
        dcur=(owners[n-1]+1)%4;
#ifdef OWN_LAB_SAMPLE231
        sample231::Stream *streams[4]{};
        for(int j=0;j<n;++j) {
            auto &sampling=slots[owners[j]].sampling231;
            if(sampling.enabled())streams[j]=&sampling;
        }
#ifdef OWN_LAB_COPY277
        copy277::Draft copy;
        const bool copies=gated && !checking195 && owners[0]==0 && !slots[0].held.empty();
        long long find277=0;
        if(copies) {
            auto &s=slots[0];
            if(copier277.rid!=s.rid)copier277.start(s.rid,file277);
            if(copier277.mode) {
                find277=clock277();
                copy=copier277.ask(s.held,s.anchor);
                find277=clock277()-find277;
            }
        }
        const long long start277=clock277();
        auto r=be.spec79(n,w,anchors,map,eos,owners,limits,gated,streams,copy.mode?&copy:nullptr);
        if(copy.mode)note277(copy,r,find277,clock277()-start277);
#else
        auto r=be.spec79(n,w,anchors,map,eos,owners,limits,gated,streams);
#endif
#else
        auto r=be.spec79(n,w,anchors,map,eos,owners,limits,gated);
#endif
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
#ifdef OWN_LAB_TUNE233
        if(trace233){
#ifdef OWN_LAB_C16_236
            std::fprintf(stderr,"dec240 capacity=%u guards=%llu\n",be.capacity240(),(unsigned long long)be.cycles240());
#endif
            unsigned committed=0;
            for(int j=0;j<n;++j)committed+=r.keep[j];
            std::fprintf(stderr,"dec233 owners=%d width=%d keep=%u ns=%lld bytes=%llu bypass=%llu\n",
                n,w,committed,clock233()-start233,(unsigned long long)r.bytes,(unsigned long long)r.bypass);
        }
#endif
#ifdef OWN_LAB_FFN103
        if (lab93 && gated)traceWidths.push_back(w==8 ? '7' : w==4 ? '3' : w==2 ? '1' : '5');
#endif
        for(int j=0;j<n;++j) {
            auto &slot=slots[owners[j]];
#ifdef OWN_LAB_PROBE217
            if(slot.measured217 && n==1){
                ++slot.bins217[w/2-1];
                slot.count217+=r.keep[j];
                slot.bytes217+=r.bytes;
                slot.skip217+=r.bypass;
            }
#endif
            if(n>1)++slot.multi;
            else if(w==8)++slot.seven;
            else if(w==6)++slot.five;
#ifdef OWN_LAB_COPY277
            if(!copy.used)        // the policy for several clients is about the draft
#endif
            policy.update(owners[j],r.keep[j],w,limits[j]);
            emit(slots[owners[j]],r.predictions+w*j,r.keep[j]);
        }
    }
#ifdef OWN_LAB_QUICK263
    // Every start: one comparison per important path. The settings below are
    // the results of the complete boot checks, which run once per release with
    // OWN_LAB_FULLBOOT on the same engine sources. A mismatch stops the start.
    void quick263() {
        check(serve184::booted && !enabled195 && !first228,"263 boot state");
        enabled195=true;
        first228=suffix195::zero261;
        proof262(true);             // native tiles against spans
        be.rule235=proofing233=proofing245=true;
        proof233(4096,4729,{4352,4608,4728},0,true);        // shared tiles beside a decoder
        be.rule235=proofing233=proofing245=false;
#ifdef OWN_LAB_HEAD267
        proof267(true);
#endif
    }
#endif
    int run(const std::string &mode) {
        solo57=mode=="solo57";
        check(solo57 && limit==524288 && std::getenv("OWN_SPAN98") && be.lab108(),"184 deployment profile");
        be.cache93=true;be.select94(true);
        be.trace_on=false;
        be.ck1=false; // use the multi-token target even for a one-row tail
        be.init76(4,true);
#ifdef OWN_LAB_SHELF260
        {
            const auto start=std::chrono::steady_clock::now();
            total198=be.init260(OWN_LAB_SHELF260*(size_t(1)<<30));
            std::fprintf(stderr,"shelf260 pool_gib=%.1f ms=%lld\n",double(total198)/(1<<30),
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now()-start).count());
        }
#endif
        be.grouped86=mode!="base";
        be.partial86=solo57 || mode=="partial" || mode=="auto";
        boot184();
#ifdef OWN_LAB_QUICK263
        quick263();
#else
#ifdef OWN_LAB_SUFFIX195
        proof195();
#ifdef OWN_LAB_WIDE262
        // Long appends are compared with those tiles, so this comes next.
        if(enabled195)proof262();
#endif
#ifdef OWN_LAB_PARK198
        proof198();
#ifdef OWN_LAB_SHARE233
        if(enabled195){
            proofing233=true;
            proof233();
            proofing233=false;
#ifdef OWN_LAB_CONE235
#ifdef OWN_LAB_PROMOTE234
            proof239();
#endif
            proof235();
#ifdef OWN_LAB_RAGGED245
            proof245();
#endif
#ifdef OWN_LAB_HEAD267
            proof267();
#endif
            be.rule235=true;
            proofing233=true;
            proof233();
            narrow235=true;
            proof233();
            narrow235=false;
#ifdef OWN_LAB_SHORT241
            shorts241();
#endif
#ifdef OWN_LAB_BLEND242
            blend242=true;
            proof233(4096,8193,{6400,6528,8192});
            blend242=false;
#endif
#ifdef OWN_LAB_RAGGED245
            proofing245=true;
            proof233(4096,4729,{4352,4608,4728},0,true);
            proofing245=false;
#endif
            proofing233=false;
            be.rule235=false;
            std::fprintf(stderr,"proof235 shared=1 parity=1\n");
#ifdef OWN_LAB_C16_236
            check(be.cycles240()>=3 && be.capacity240()==12,"240 no tail coverage");
            std::fprintf(stderr,"proof240 mixed=1 guards=%llu parity=1\n",(unsigned long long)be.cycles240());
#endif
#endif
#if !defined(OWN_LAB_TUNE233) && !defined(OWN_LAB_SERVICE238)
            on233=std::getenv("OWN_SHARE233") && std::string(std::getenv("OWN_SHARE233"))=="1";
#endif
        }
#endif
#endif
#endif
#endif
#ifdef OWN_LAB_HEAD236
#ifdef OWN_LAB_ROWS250
        proof250();
#endif
        be.check236();
#ifdef OWN_LAB_ATTN246
        be.check246();
#endif
#endif
#ifdef OWN_LAB_SERVICE238
#if defined(OWN_LAB_TUNE233) || defined(OWN_LAB_PROJ237) || !defined(OWN_LAB_SHARE233) || !defined(OWN_LAB_ELASTIC234) || !defined(OWN_LAB_HEAD236) || !defined(OWN_LAB_CONE235)
#error 238 requires tested scheduling, lease checks and fixed arguments
#endif
        check(enabled195 && first228 && !on233 && !proofing233 && !be.probe235 &&
              !be.log235 && !be.rule235 && !narrow235 && !share233.owed_ns,
              "238 incomplete preflight");
#if defined(OWN_LAB_DIRECT246) || !defined(OWN_LAB_PROMOTE234)
#error Service needs fixed dispatch and validated promotion
#endif
#ifdef OWN_LAB_C16_236
        check(!allow240 && be.capacity240()==12 && be.cycles240()>=
#ifdef OWN_LAB_QUICK263
              1
#else
              3
#endif
              ,"244 cache proof");
        allow240=true;
#endif
#ifdef OWN_LAB_SHORT241
#ifdef OWN_LAB_SHARE261
        check(!on241 && (first228==suffix195::zero261 || first228==128 || first228==1152),"244 short proof");
#else
        check(!on241 && (first228==128 || first228==1152),"244 short proof");
#endif
        on241=true;
#endif
#ifdef OWN_LAB_BLEND242
        check(!blend242,"244 width proof");
        blend242=true;
#endif
#ifdef OWN_LAB_RAGGED245
        check(!on245 && !proofing245,"244 tail proof");
        on245=true;
#endif
#ifdef OWN_LAB_HEAD267
        check(!on267 && !proofing267,"267 service state");
        on267=true;
#endif
        on233=true;
        be.rule235=true;
        narrow235=false;
        std::fprintf(stderr,"service238 shared=1 cone=1 narrow=%d elastic=1 head=1\n",int(narrow235));
        std::fprintf(stderr,"service244 cache=1 short=1 blend=0 tail=1 attention=1\n");
#endif
#ifdef OWN_LAB_SHELF260
#ifdef OWN_LAB_QUICK263
        proof260(true);
        std::fprintf(stderr,"quick263 boot checks passed\n");
#else
        proof260();
#endif
#endif
        std::string ready="@@READY proto=1 slots=4 maxctx="+std::to_string(limit)+" eos="+std::to_string(eos);
#ifdef OWN_LAB_PARK198
        if(limit==524288)ready+=" progress=1 conditional=1";
#ifdef OWN_LAB_SAMPLE231
        if(limit==524288)ready+=" minp=1";
#endif
#ifdef OWN_LAB_ELASTIC234
        if(limit==524288)ready+=" elastic234=1";
#ifdef OWN_LAB_SHELF260
        if(limit==524288)ready+=" spaces=1";
#endif
#endif
#endif
        send(ready);
        for(;;) {
            unsigned active=0;
            for(auto &s:slots)active+=s.rid!=0;
            if(!receive(!active))break;
            active=0;
            for(auto &s:slots)active+=s.rid!=0;
            prefill_turn86(active);
            if(!receive(false))break;
            decode_turn86(mode);
        }
        if(slots[0].tail95){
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
