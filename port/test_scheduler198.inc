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
    // Exercise a three-way displacement. Each large fresh owner remaps zero.
    clear();
    run(0,212030,262144,0,9);
    run(1,48359,131072,0,10);
    run(2,24287,131072,0,11);
    assert(slot(0).host198 && slot(1).host198);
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
    assert(w.room198(12ull<<30,w.lane184[0]));
    assert(slot(0).host198 && !slot(1).host198 && slot(2).host198);
    assert(!w.room198(33ull<<30,0));
    assert(!w.room198(0,0));
    assert(!w.room198(24ull<<30,0) && slot(0).host198);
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
    return 0;
