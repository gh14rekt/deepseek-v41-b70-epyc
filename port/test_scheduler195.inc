    // Synthetic proof isolation and fallback. Deliberately corrupt just
    // one candidate logit. Nothing can enable the path on that result.
    be.damage195=true;
    w.proof195();
    assert(!w.enabled195 && !w.checking195 && be.witnesses195==4);
    for(const auto &q:w.slots)assert(!q.rid && q.held.empty());
    be.damage195=false;
    w.enabled195=true;
    auto parked=[&](unsigned user)->Live86::Slot&{return w.slots[w.lane184[user]];};
    auto done=[&](unsigned user,unsigned n,unsigned visits){
        auto &q=parked(user);
        assert(!q.rid && q.held.size()==n && q.anchor==24 && q.visits195==visits);
    };
    request(4000,3,4097,1);
    drive(3,true);done(3,4097,0);
    request(4001,2,127,1);
    drive(2,true);done(2,127,0);
    auto layout=be.layout195();
    const unsigned drops=be.drops195;
    request(4002,3,8000,1);
    assert(parked(3).used==4097 && parked(3).window195);
    drive(3,true);
    done(3,8000,(7936-4352)/128);
    assert(parked(3).last195==8 && be.drops195==drops && be.layout195()==layout);
    request(4003,2,128,1);
    assert(parked(2).used==127);
    drive(2,true);done(2,128,0);
    // Arrival after one native tile permanently demotes the rest.
    request(4004,3,11069,1);
    while(!parked(3).visits195)w.prefill(w.lane184[3],true);
    request(4005,2,130,1);
    w.prefill(w.lane184[3],false);
    assert(!parked(3).window195);
    drive(2,false);done(2,130,0);
    drive(3,true);done(3,11069,1);
    assert(be.drops195==drops && be.layout195()==layout);
    // Cancellation after a drained tile invalidates this prefix only.
    request(4006,3,13000,1);
    while(parked(3).visits195<2)w.prefill(w.lane184[3],true);
    w.request("C 4006");
    assert(!parked(3).rid && parked(3).held.empty() && be.safe);
    request(4007,2,131,1);assert(parked(2).used==130);drive(2,true);
    request(4008,3,13000,1);assert(!parked(3).used && parked(3).wide98);
    w.request("C 4008");
    // All four physical lanes, non-zero mirror offsets, changing owners.
    for(unsigned u=0;u<4;++u)request(4100+u,u,u?4096+u:4095,1,65536,9+u);
    for(unsigned u=0;u<4;++u)drive(u,false);
    request(4104,0,4096,1,65536,9);drive(0,true);
    layout=be.layout195();
    for(unsigned u=0;u<4;++u){
        const unsigned n=6201+u;
        request(4200+u,u,n,1,65536,9+u);
        assert(parked(u).used==4096+u && parked(u).window195);
        drive(u,true);
        done(u,n,(6144-(u?4352:4096))/128);
        assert(layout==be.layout195());
    }
    request(4300,0,6712,1,65536,9);
    assert(!parked(0).window195);
    drive(0,true);
    request(4301,1,6714,1,65536,10);
    assert(parked(1).window195);
    w.deferred184.emplace_back(4302,"C 4302");
    w.prefill(w.lane184[1],true);w.deferred184.clear();
    assert(!parked(1).window195);
    drive(1,true);done(1,6714,0);
    // A changed prefix cannot borrow the old lease as a suffix hit.
    request(4303,0,8001,1,65536,42);
    assert(!parked(0).used && parked(0).wide98 && !parked(0).window195);
    w.request("C 4303");
    std::fprintf(stderr,"195 proof fallback, remap, all owners, interleaving, cancellation and strict histories OK\n");
