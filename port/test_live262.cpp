// Boot proofs and scheduling of the shelf, shared tiles and wide appends
// against the strict host double.
#include "test_live_model.hpp"
using namespace native76;

int main(){
    (void)&native76::live86;
    std::vector<int32_t> map(129280);
    for(int i=0;i<129280;i++)map[i]=i;
    Model be{};
    Live86 w{524288,{},be,map,123456};
    w.solo57=true;
    w.boot184();
#ifdef OWN_LAB_FULLBOOT
    assert(be.started==2*std::size(serve184::proofs186) && serve184::last186==32768);
    w.on233=false;w.enabled195=true;w.first228=128;
    w.proof239();
    w.proof245();
    w.on233=true;w.on245=true;be.rule235=true;
    w.proof260();
    assert(be.renamed260>=1 && be.alone>=1);
    be.rule235=false;
    w.proof262();
#if __has_include("notes262.inc")
    constexpr unsigned spans=10;            // two more appends are measured
#else
    constexpr unsigned spans=8;
#endif
#else
    // The short start: same settings, one case per path.
    assert(be.started==2 && serve184::last186==4351);
    w.quick263();
    assert(w.enabled195 && w.first228==suffix195::zero261 && w.on262 && !w.on233 && !w.on245 &&
           !w.proofing233 && !w.proofing245 && !be.rule235 && !w.checking195);
    w.on233=true;w.on245=true;be.rule235=true;
    w.proof260(true);
    assert(be.renamed260>=1);
    constexpr unsigned spans=2;
#endif
    be.rule235=true;
    assert(be.closed262==spans && w.on262 && !w.proofing262 && !be.poison262);
    {
        auto lane=[&](unsigned i)->Live86::Slot&{return w.slots[w.lane184[i]];};
        auto go=[&](long rid,unsigned i,unsigned n,unsigned left){
            std::string line="D "+std::to_string(rid)+" 131072 "+std::to_string(i)+" "+std::to_string(left)+" 0 "+std::to_string(n);
            for(unsigned j=0;j<n;++j)line+=" "+std::to_string(7+i);
            w.request(line);
        };
        auto reset=[&]{be.discard184();for(int i=0;i<4;i++){w.slots[i]=Live86::Slot{};w.lane184[i]=i;}w.shelf260.clear();be.closed262=0;};
        auto all=[&](unsigned i){while(lane(i).rid && lane(i).anchor<0)w.prefill(w.lane184[i],true);};
        // Two passes, then the ordinary tail. Every row exactly once.
        reset();go(1,0,5001,1);all(0);assert(!be.closed262);
        go(2,0,30001,1);assert(lane(0).used==5001 && lane(0).wide262);
        all(0);
        assert(be.closed262==2 && lane(0).spans262==7 && lane(0).held.size()==30001 && be.comp_ids==std::vector<int>(30001,7));
        // One short span, then the smallest one, then tiles only.
        go(3,0,30001+4096,1);all(0);assert(be.closed262==3 && lane(0).spans262==1);
        reset();go(1,0,8192,1);all(0);go(2,0,8192+1024,1);all(0);assert(!be.closed262 && lane(0).visits195);
        reset();go(1,0,8192,1);all(0);go(2,0,8192+1025,1);all(0);assert(be.closed262==1 && lane(0).last195==1 && !lane(0).visits195);
        reset();go(1,0,8192,1);all(0);go(2,0,8192+4097,1);all(0);assert(be.closed262==1 && lane(0).last195==1 && !lane(0).visits195);
        // A decoding client between passes: the rest runs on shared tiles.
        reset();go(1,0,5001,1);all(0);go(2,0,40001,400);
        while(!be.closed262)w.prefill(w.lane184[0],true);
        assert(lane(0).used==5120+16384 && lane(0).held.size()==lane(0).used);
        w.request("C 2");
        assert(!lane(0).rid && lane(0).held.empty() && !be.core && !be.active);
        // Contention after the first pass: the rest runs on ordinary tiles.
        reset();go(1,0,5001,1);all(0);go(4,0,40001,1);
        while(!be.closed262)w.prefill(w.lane184[0],true);
        w.prefill(w.lane184[0],false);assert(!lane(0).wide262 && be.closed262==1 && lane(0).used>5120+16384);
        all(0);assert(be.closed262==1 && be.comp_ids==std::vector<int>(40001,7));
        // A resident neighbour keeps its lease: no spans beside it.
        reset();go(1,0,5001,1);all(0);go(2,1,600,1);all(1);go(3,0,12001,1);all(0);
        assert(!be.closed262 && lane(0).held.size()==12001);
        reset();
        std::fprintf(stderr,"262 scheduler pass\n");
    }
    w.on233=false;w.on245=false;be.rule235=false;
    // The same short chain as the service start, for every gate result.
    for(unsigned first:{suffix195::zero261,suffix195::block,suffix195::late228}){
        w.proofing233=true;be.rule235=true;w.first228=first;
        w.shorts241();
        assert(w.first228==first && !w.on241 && !w.narrow235);
        w.proofing233=false;be.rule235=false;
    }
}
