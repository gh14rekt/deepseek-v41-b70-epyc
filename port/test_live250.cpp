#include "test_live_model.hpp"
using namespace native76;

static void checkVerifier(int defect){
    (void)&native76::live86;
    std::vector<int32_t> map(129280);
    for(int i=0;i<129280;i++)map[i]=i;
    Model be{};be.defect=defect;
    Live86 w{524288,{},be,map,123456};
    w.solo57=true;
    w.boot184();
    w.on233=false; w.enabled195=true;w.first228=128;

    bool failed=false;
    try{w.proof250();}catch(const std::runtime_error&e){failed=!strcmp(e.what(),"250 changed prediction, RNG or distribution");}
    assert(failed==bool(defect));
    if(!defect)assert(!w.checking195 && be.ok && be.samples==8 && be.covered==40 && !w.slots[0].rid);
}

static void checkMixed(){
    (void)&native76::live86;
    std::vector<int32_t> map(129280);
    for(int i=0;i<129280;i++)map[i]=i;
    Model be{};
    Live86 w{524288,{},be,map,123456};
    w.solo57=true;
    w.boot184();
    w.on233=false; w.enabled195=true;w.first228=128;

    w.proof239();
    w.proof245();
    w.proofing233=true;w.proofing245=true;
    w.proof233(4096,4729,{4352,4608,4728},0,true);
    w.proofing233=false;w.proofing245=false;
    w.on233=true;w.on245=true;be.rule235=true;
    int rid=8000;
    auto s=[&](unsigned i)->Live86::Slot&{return w.slots[w.lane184[i]];};
    auto req=[&](unsigned i,unsigned n,unsigned left,bool sample=false){
        std::string line=(sample?"S ":"D ")+std::to_string(++rid)+(sample?" 0.9 1.0 ":" ")+
          "65536 "+std::to_string(i)+" "+std::to_string(left)+" 0 "+std::to_string(n);
        for(unsigned j=0;j<n;++j)line+=" "+std::to_string(7+i);
        w.request(line);
        assert(s(i).rid==rid);
    };
    auto advance=[&](unsigned i){
        while(s(i).rid && s(i).anchor<0)w.prefill(w.lane184[i],true);
    };
    // S+ reports progress. An invalid or mismatched S! must leave the resident prefix usable.
    w.request("S+ 150 0.9 1 65536 0 1 0 3 7 7 7");
    assert(s(0).rid==150 && s(0).progress207 && s(0).sampling231.enabled());
    advance(0);
    const auto held=s(0).held;
    assert(held==std::vector<int>(3,7));
    w.request("S 151 0 1 65536 0 1 0 4 7 7 7 7");
    assert(!s(0).rid && s(0).held==held);
    w.request("S! 152 0.9 1 2 65536 0 1 0 4 7 7 7 7");
    assert(!s(0).rid && s(0).held==held && w.deferred184.empty());
    // N adds min_p. Zero, more than one or a missing third number is refused.
    for(const char *bad:{"N 160 0.9 1 0 65536 0 1 0 4 7 7 7 7","N 161 0.9 1 1.5 65536 0 1 0 4 7 7 7 7","N 162 0 1 0.1 65536 0 1 0 4 7 7 7 7",
                         "N 163 0.9 1 -0.1 65536 0 1 0 4 7 7 7 7","N 164 0.9 1 65536 0 1 0 4 7 7 7 7","N! 165 0.9 1 0.1 2 65536 0 1 0 4 7 7 7 7"}){
        w.request(bad);
        assert(!s(0).rid && s(0).held==held && w.deferred184.empty());
    }
    w.request("N+ 166 0.9 0.8 0.25 65536 1 1 0 3 7 7 7");
    assert(s(1).rid==166 && s(1).progress207 && s(1).sampling231.enabled() && s(1).sampling231.temperature==0.9f &&
           s(1).sampling231.top_p==0.8f && s(1).sampling231.min_p==0.25f);
    advance(1);
    w.request("S! 153 0.9 1 3 65536 0 1 0 4 7 7 7 7");
    assert(s(0).rid==153 && s(0).sampling231.enabled() && s(0).used==3 && s(0).sampling231.min_p==0.f);
    advance(0);
    assert(!s(0).rid && s(0).held==std::vector<int>(4,7));

    // Grow a parked 512K client past the shared class. Test the exact 1/16 boundary.
    for(unsigned add:{256u,257u}){
        be.discard184();
        for(int i=0;i<4;i++){w.slots[i]=Live86::Slot{}; w.lane184[i]=i;}
        auto sendFull=[&](unsigned user,unsigned n,unsigned left){
            std::string line="D "+std::to_string(++rid)+" 524288 "+std::to_string(user)+
                " "+std::to_string(left)+" 0 "+std::to_string(n);
            for(unsigned j=0;j<n;++j)line+=" "+std::to_string(13+user);
            w.request(line);
            assert(s(user).rid==rid);
        };
        sendFull(0,4096,1);advance(0);
        sendFull(1,5000,1);advance(1);
        assert(s(0).host198 && s(0).cap==262144);
        const auto promotions=w.promoted234;
        const auto loads=be.loaded198;
        sendFull(0,4096+add,262144);
        const unsigned keep=add==256;
        assert(s(0).cap==524288 && s(0).used==4096u*keep);
        assert(w.promoted234==promotions+keep && be.loaded198==loads+keep);
        assert(s(1).host198 && !s(0).host198);
        advance(0);
        assert(s(0).held==std::vector<int>(4096+add,13));
        w.request("C "+std::to_string(rid));
    }
    std::fprintf(stderr,"250 sampled continuation and parked growth boundary OK\n");

    unsigned total=0,slow=0;
    for(int sample=0;sample<2;++sample) for(unsigned delta=1;delta<=129;++delta){
        const auto before=be.completions;
        be.discard184();
        for(int i=0;i<4;i++){w.slots[i]=Live86::Slot{}; w.lane184[i]=i;}
        w.share233=Live86::Share233{};
        req(0,4096,1,sample);advance(0);
        req(1,80,40);advance(1);
        assert(s(1).rid && s(1).anchor>=0);
        req(0,4096+delta,1,sample);
        assert(s(0).used==4096);
        w.share233.owed_ns=1000000; w.share233.beneficiaries=1u<<w.lane184[1];
        w.prefill_turn86(2);
        if(delta>96){
            assert(s(0).used==4096 && w.share233.deferred==1);
            w.share233.owed_ns=0; w.prefill_turn86(2);
            if(delta<=128){
                assert(s(0).tails245 && s(0).used==4096+(delta-1)/8*8);
                ++total;
            }else assert(!s(0).tails245 && s(0).visits195==1);
            w.share233.owed_ns=1000000;
            w.prefill_turn86(2);
            assert(!s(0).rid && s(0).last195==(delta-1)%8+1);
        }else{
            assert(s(0).used>4096 && !s(0).tails245 && !w.share233.deferred);
            // Drain the smaller verifier steps even while a neighbour is owed decode time.
            for(unsigned turn=1;turn<12 && s(0).rid;++turn)w.prefill_turn86(2);
            ++slow;
        }
        assert(!s(0).rid && s(0).held.size()==4096+delta && be.completions==before+2);
        assert(s(1).rid && s(1).anchor>=0);
        w.request("C "+std::to_string(s(1).rid));
        assert(!s(1).rid && !w.share233.owed_ns && be.completions==before+3);
    }
    assert(total==64 && slow==192);
    std::fprintf(stderr,"245 controller paired arm pass, 258 mixed checks, both sampled and greedy, 64 tails, 192 immediate verifiers, 2 aligned\n");
}

// The worker boots once per process. Isolate each injected failure.
int main(int argc, char **argv){
    if(argc==1)checkMixed();
    else {
        assert(argc==2 && std::strlen(argv[1])==1 && argv[1][0]>='0' && argv[1][0]<='3');
        checkVerifier(argv[1][0]-'0');
    }
}
