    w.proof198();
    assert(be.saved198==2 && be.loaded198==2);
    auto slot=[&](unsigned ext)->auto&{
        unsigned lane=w.lane184[ext];
        assert(w.owner198(lane)==ext);
        return w.slots[lane];
    };
    auto clear=[&]{
        be.discard184();
        for(unsigned j=0;j<4;j++){w.slots[j]={};w.lane184[j]=int(j);}
    };
    unsigned rid=7000;
    auto run=[&](unsigned owner,unsigned n,unsigned cap,unsigned hit,int token){
        request(++rid,owner,n,1,cap,token);
        assert(slot(owner).rid==long(rid) && slot(owner).used==hit && !slot(owner).host198);
        drive(owner,true);
        const auto &s=slot(owner);
        assert(!s.rid && !s.tail95 && !s.wide98 && s.held==std::vector<int>(n,token));
        assert(be.comp_ids==s.held);
    };
    auto conditional=[&](unsigned owner,int held,int n,int token,bool admitted,int budget=1,int cap=131072){
        const auto before=slot(owner).held;
        const auto queued=w.deferred184;
        const auto saved=be.saved198, loaded=be.loaded198;
        const auto old=be.pool.get(w.lane184[owner]);
        const bool host=bool(slot(owner).host198);
        std::string line="D! "+std::to_string(++rid)+" "+std::to_string(held)+" "+
            std::to_string(cap)+" "+std::to_string(owner)+" "+std::to_string(budget)+" 0 "+std::to_string(n);
        for(int i=0;i<n;++i)line+=" "+std::to_string(token);
        w.request(line);
        assert(w.deferred184==queued && be.saved198==saved && be.loaded198==loaded);
        assert(old.generation==be.pool.get(w.lane184[owner]).generation);
        if(admitted){
            assert(slot(owner).rid==long(rid) && slot(owner).used==unsigned(held));
            drive(owner,true);
            assert(slot(owner).held==std::vector<int>(n,token));
        }else{
            assert(slot(owner).rid!=long(rid) && slot(owner).held==before && bool(slot(owner).host198)==host);
        }
    };
    clear();
    conditional(0,200,215,7,false);
    run(0,4100,131072,0,7);
    conditional(0,4100,4100,7,false);
    conditional(0,4099,4140,7,false);
    conditional(0,4100,4140,8,false);
    conditional(0,4100,4140,7,false,1,65536);
    conditional(0,4100,4140,7,false,131072);
    w.deferred184.emplace_back(9051,"D dummy");
    conditional(0,4100,4140,7,false);
    w.deferred184.clear();
    conditional(0,4100,4140,7,true);
    clear();
    run(0,500,131072,0,7);
    request(++rid,1,32,1,131072,9);
    conditional(0,500,550,7,false);
    drive(1,false);
    conditional(0,500,550,7,true);
    // Exercise a three-way displacement. Each large fresh owner remaps zero.
    clear();
    run(0,212030,262144,0,9);
    run(1,48359,131072,0,10);
    run(2,24287,131072,0,11);
    assert(slot(0).host198 && slot(1).host198);
    conditional(0,212030,212041,9,false,1,262144);
    run(1,48440,131072,48359,10);
    run(2,24730,131072,24287,11);
    run(0,212204,262144,212030,9);
    for(unsigned u=0;u<3;u++)assert(!slot(u).host198);
    // Capacity pressure through ordinary book87, including four 256K aliases.
    run(3,60,262144,0,12);
    unsigned n[4]={212204,48440,24730,60};
    for(unsigned u:{1u,2u}){
        n[u]+=10;
        run(u,n[u],262144,0,9+u);
    }
    for(unsigned i=0;i<64;i++){
        unsigned u=(i*3+2)%4;
        run(u,n[u]+1,262144,n[u],9+u);
        ++n[u];
    }
    // A changed prompt and a changed declared capacity must discard old data.
    run(0,n[0]+2,262144,0,14);
    run(0,n[0]+4,262144,n[0]+2,14);
    run(3,5000,65536,0,16);
    run(3,5001,131072,0,16);
    clear();
    // Fast cancellation, including a queued resume before the first span completes.
    run(2,8193,131072,0,7);
    request(10000,1,16384,8,131072,13);
    w.prefill(w.lane184[1],true);
    request(10001,2,8200,1,131072,7);
    assert(w.deferred184.size()==1 && slot(2).host198);
    w.request("C 10000");
    assert(slot(1).held.empty() && slot(2).host198);
    w.receive(false);
    assert(w.deferred184.empty() && slot(2).used==8193);
    drive(2,true);
    // Arrival during borrowed decode releases scratch before restoring.
    request(10002,1,9000,8,131072,13);
    drive(1,true);
    assert(be.borrowed && slot(2).host198);
    request(10003,2,8208,1,131072,7);
    assert(!be.borrowed && !slot(2).host198 && slot(2).used==8200);
    drive(2,false);
    w.request("C 10002");
    // A failed overcommit must neither consume a saved lease nor clear held.
    clear();
    run(3,4097,262144,0,9);
    run(0,4097,262144,0,4);
    request(11000,0,4100,10,262144,4);
    request(11001,1,302,10,262144,6);
    assert(slot(0).rid && slot(1).rid && slot(3).host198);
    request(11002,3,33,1,262144,99);
    assert(!slot(3).rid && slot(3).host198 && slot(3).held.size()==4097);
    request(11002,3,4098,1,262144,9);
    assert(!slot(3).rid && slot(3).host198 && slot(3).held.size()==4097);
    w.request("C 11001");w.request("C 11000");
    run(3,4098,262144,4097,9);
    clear();
    for(unsigned u=0;u<4;u++)run(u,4352,131072,0,42+u);
    for(unsigned u:{1u,0u,2u,3u})run(u,4896,131072,4352,42+u);
    for(unsigned u=0;u<4;u++)assert(!slot(u).host198);
    // New input on a recycled slot removes a previous tenant's snapshot.
    run(0,8832,131072,0,66);
    assert(slot(1).host198);
    run(1,16,65536,0,77);
    run(1,4897,131072,0,43);
    assert(!slot(1).host198);
    clear();
    // A non-extension with a large old snapshot frees it after a successful
    // preview, before a GPU victim needs the last remaining host bytes.
    run(0,4097,262144,0,9);
    run(1,4097,262144,0,8);
    run(2,4097,262144,0,7);
    run(3,256,262144,0,6);
    assert(slot(0).host198 && slot(1).host198);
    slot(0).host198.mocked=16ull<<30;
    slot(1).host198.mocked=16ull<<30;
    run(1,22,262144,0,33);
    assert(slot(0).host198 && !slot(1).host198);
    clear();
    // An idle sequence with an inconsistent cursor degrades to a miss.
    run(0,512,65536,0,3);
    be.comp_ids.pop_back();
    run(2,4500,65536,0,4);
    assert(slot(0).held.empty() && !slot(0).host198);
    run(0,513,65536,0,3);
    clear();
    // Simulate RAM pressure without allocating tens of GiB. Keep the
    // requested owner pinned while selecting the oldest other record.
    for(unsigned u=0;u<3;u++){
        slot(u).stamp198=u+1;
        slot(u).host198.generation=u+1;
        slot(u).host198.mocked=10ull<<30;
    }
#ifdef OWN_LAB_ELASTIC234
    for(unsigned u=0;u<3;u++)slot(u).host198.mocked=14ull<<30;
    assert(w.room198(14ull<<30,w.lane184[0]));
    assert(slot(0).host198 && slot(1).host198 && slot(2).host198);
    assert(w.room198(15ull<<30,w.lane184[0]));
    assert(slot(0).host198 && !slot(1).host198 && slot(2).host198);
    assert(!w.room198(57ull<<30,0) && !w.room198(0,0));
    assert(!w.room198(43ull<<30,0) && slot(0).host198);
#else
    assert(w.room198(12ull<<30,w.lane184[0]));
    assert(slot(0).host198 && !slot(1).host198 && slot(2).host198);
    assert(!w.room198(33ull<<30,0));
    assert(!w.room198(0,0));
    assert(!w.room198(24ull<<30,0) && slot(0).host198);
#endif
    clear();
    // A cold 256K client arriving mid-decode must not be forced through
    // thousands of tiny verifier passes. Enqueue without seizing the lane.
    request(20301,3,20000,8,131072,9);drive(3,true);
    assert(be.borrowed && slot(3).held.size()==20000);
    request(20302,2,204807,1,262144,11);
    assert(w.wait203 && w.deferred184.size()==1 && !slot(2).rid);
    assert(!w.admit_queued() && be.borrowed && slot(3).rid==20301);
    request(20303,0,9,1);
    request(20304,1,23,1);
    w.request("C 20303");
    assert(w.wait203 && w.deferred184.size()==2 && !slot(1).rid);
    w.request("C 20301");
    assert(w.admit_queued() && !w.wait203 && w.deferred184.size()==1);
    assert(w.lane184[2]==0 && slot(2).wide98 && slot(2).aligned.size()==204800);
    assert(slot(3).host198 && slot(3).held.size()==20000);
    assert(!w.admit_queued());
    drive(2,true);
    assert(slot(2).held.size()==204807 && w.admit_queued() && w.deferred184.empty());
    drive(1,true);
    run(3,20001,131072,20000,9);
    clear();
    // Two decoders, FIFO, full queue, cancellation of the head. A short
    // follower can now enter immediately alongside the existing decoders.
    request(20305,0,24,8);drive(0,true);
    request(20306,1,4095,8);drive(1,false);
    request(20307,2,4096,1);
    request(20308,3,31,1);
    request(20309,2,7000,1);
    request(20310,2,19,1);
    request(20311,3,5,1);
    assert(w.wait203 && w.deferred184.size()==4 && !w.admit_queued());
    w.request("C 20307");
    w.request("C 20310");
    assert(!w.wait203 && w.admit_queued() && slot(3).rid==20308);
    assert(w.wait203 && w.deferred184.size()==1 && !slot(2).rid);
    drive(3,false);
    w.request("C 20305");assert(!w.admit_queued());
    w.request("C 20306");assert(w.admit_queued());
    assert(slot(2).rid==20309 && slot(2).wide98 && w.deferred184.empty());
    drive(2,true);
    clear();
#ifdef OWN_LAB_ELASTIC234
    // A small capacity waiter must proceed after just one departure. A
    // cold follower must still wait for all active decoders to leave.
    request(23401,0,100,8,262144,1);drive(0,true);
    request(23402,1,100,8,524288,2);drive(1,false);
    assert(slot(1).cap==262144);
    request(23403,2,100,8,65536,3);
    request(23404,3,4200,8,65536,4);
    assert(w.need234 && !w.admit_queued() && w.deferred184.size()==2);
    w.request("C 23401");
    assert(w.admit_queued() && slot(1).rid==23402 && slot(2).rid==23403);
    assert(!w.need234 && w.wait203 && !w.admit_queued() && w.deferred184.size()==1);
    drive(2,false);
    w.request("C 23404");
    assert(!w.wait203 && !w.need234 && w.deferred184.empty());
    w.request("C 23402");
    w.request("C 23403");
    clear();
#endif
    // Back-to-back fast prompts. Replaying during the first decode defers
    // exactly once. A queued cancellation must not clear a parked prefix.
    run(1,4300,131072,0,8);
    request(20312,2,4100,4);
    request(20313,1,4500,1);
    assert(!w.wait203 && !w.admit_queued());
    drive(2,true);
    assert(w.admit_queued() && w.wait203 && !w.admit_queued() && be.borrowed);
    w.request("C 20313");
    assert(w.deferred184.empty() && !w.wait203 && slot(1).host198);
    request(20314,1,4301,1,131072,8);
    assert(slot(1).used==4300 && !slot(1).wide98 && !w.wait203);
    drive(1,false);
    request(20315,3,4352,1,524288);
#ifdef OWN_LAB_ELASTIC234
    assert(!slot(3).rid && w.wait203 && w.deferred184.size()==1 && !w.admit_queued());
    w.request("C 20315");
    assert(slot(2).rid==20312 && slot(1).held.size()==4301);
#endif
    assert(!slot(3).rid && !w.wait203 && w.deferred184.empty());
    w.request("C 20312");
    clear();
    std::fprintf(stderr,"203 cold admission, FIFO, capacity, parked extension and cancellation PASS\n");
    std::fprintf(stderr,"198 remap, capacity, failed admission, isolation, cancellation, queued arrival PASS saves=%u loads=%u\n",be.saved198,be.loaded198);
    // Exercise opt-in real progress on host-only fixtures, not a time estimate.
    auto watch207=[&](int id,int owner,int n){
        std::string line="D+ "+std::to_string(id)+" 262144 "+std::to_string(owner)+" 1 0 "+std::to_string(n);
        for(int t=0;t<n;++t)line+=" 42";
        w.request(line);
    };
    watch207(20701,1,8193);
    auto &live207=slot(1);
    assert(live207.progress207 && live207.used==0);
    live207.next207={};
    w.prefill(w.lane184[1],true);
    assert(live207.used>0 && live207.used<8193 && live207.next207.time_since_epoch().count());
    drive(1,true);
    watch207(20702,1,8199);
    assert(slot(1).used==8193 && slot(1).progress207);
    drive(1,true);
    request(20703,1,8200,1,262144,42);
    assert(!slot(1).progress207 && slot(1).used==8199);
    drive(1,true);
    request(20704,1,8201,2,262144,42);
    drive(1,true);
    watch207(20705,2,4096);
    watch207(20706,3,4097);
    assert(w.wait203 && w.deferred184.size()==2);
    w.request("C 20705");
    w.request("C 20704");
    assert(w.admit_queued() && slot(3).progress207);
    drive(3,true);
    watch207(20707,3,12289);
    w.request("C 20707");
    w.request("D+ 20708 262144 3 1 0 1 42 trailing");
    clear();
    std::fprintf(stderr,"207 fresh, extension, legacy, deferred, cancelled and malformed PASS\n");
#ifdef OWN_LAB_CARRY216
    clear();
    run(3,262144,524288,0,11);
    const auto old216=be.pool.get(0);
    assert(old216.limit==cap183::lease+kv83::Pool::page);
    const auto starts216=be.started;
    request(600,3,262145,1024,524288,11);
    assert(slot(3).used==262144 && !slot(3).wide98 && slot(3).cap==524288);
    assert(!be.pool.holds(old216) && !be.pool.get(0).begin);
    drive(3,true);
    assert(be.started==starts216 && be.comp_ids==std::vector<int>(262145,11));
    w.request("C 600");
    for(int variant=0;variant<5;variant++){
        request(600,2,245760,1,524288,51);drive(2,true);
        const auto start=be.pool.get(0);
        const unsigned n=variant==2 ? 262145u : 249213u;
        if(variant==3)be.comp_ids.back()=99;
        if(variant==4)w.slots[0].held.back()=99;
        request(601,2,n,16384,524288,variant==1?52:51);
        const auto &s=w.slots[w.lane184[2]];
        assert(!be.pool.holds(start) && s.cap==524288 && s.rid==601);
        assert(s.wide98==(variant!=0) && s.used==(variant?0u:245760u));
        drive(2,true);
        assert(be.comp_ids==std::vector<int>(n,variant==1?52:51));
        w.request("C 601");
    }
    std::fprintf(stderr,"216 full lease, strict prefix, stale KV, differing last token, large suffix PASS\n");
#endif
#ifdef OWN_LAB_BORROW217
    // Exercise every exit at the real transport boundary. No alias, test
    // arm or client-supplied mode enters the worker protocol.
    clear();
    assert(w.solo57 && !w.checking195 && !w.lab93);
    for(unsigned cap:{65536u,131072u,262144u,524288u}) {
        for(int variant=0;variant<6;variant++) {
            clear();
            const int len=cap==524288?265597:8193;
            run(0,len,cap,0,9);
            const auto prior=be.starts217;
#ifdef OWN_LAB_PROBE217
            w.test217=unsigned(variant);
            const unsigned modes[]={0,1,2,2,1,0};
            const auto profile=modes[variant];
#else
            const unsigned profile=2;
#endif
            request(800,0,len+300,256,cap,9);
            assert(slot(0).used==size_t(len));
            drive(0,true);
            assert(slot(0).anchor>=0 && !slot(0).wide98 && slot(0).tail95==bool(profile));
            assert(be.resumed217==profile && be.starts217==prior+unsigned(bool(profile)));
            if((variant==2 || variant==4) && cap!=524288) {
                request(801,1,16,2,65536,7);
                assert(slot(1).rid==801 && !be.resumed217 && !slot(0).tail95);
                w.request("C 801");
            }
            w.request("C 800");
            assert(!slot(0).rid && !be.resumed217 && !be.borrowed && be.starts217==be.ends217);
        }
    }
    clear();
    run(0,8193,131072,0,9);
    const auto prior=be.starts217;
    request(802,0,8195,127,131072,9);
    drive(0,true);
    assert(!slot(0).tail95);
    w.request("C 802");
    run(1,111,65536,0,6);
    request(803,0,8197,256,131072,9);
    drive(0,true);
    assert(!slot(0).tail95 && be.starts217==prior);
    w.request("C 803");
    clear();
    run(0,8193,131072,0,7);
    request(804,0,8493,256,131072,7);
    w.prefill(w.lane184[0],false);
    drive(0,true);
    assert(!slot(0).tail95 && be.starts217==prior);
    w.request("C 804");
    std::fprintf(stderr,"217 strict extension, four caps, handover, cancel, busy and parked PASS\n");
#endif
    return 0;
