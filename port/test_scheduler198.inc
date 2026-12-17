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
    std::fprintf(stderr,"198 remap, capacity, failed admission, isolation, cancellation, queued arrival PASS saves=%u loads=%u\n",be.saved198,be.loaded198);
    return 0;
