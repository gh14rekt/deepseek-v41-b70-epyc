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
#ifdef OWN_LAB_SHORT276
    w.first228=suffix195::zero261;w.proof245();w.first228=128;       // with the partial tiles below 4096
#endif
#ifdef OWN_LAB_HEAD267
    w.proof267();
    assert(be.heads267==(120-suffix195::least267)/8+4 && !w.on267 && !w.proofing267);
#endif
    w.on233=true;w.on245=true;be.rule235=true;
    w.proof260();
    assert(be.renamed260>=1 && be.alone>=1);
    be.rule235=false;
    w.on245=false;w.proof262();w.on245=true;
#if __has_include("notes262.inc")
    constexpr unsigned spans=10;            // two more appends are measured
#else
#ifdef OWN_LAB_SHORT276
    constexpr unsigned spans=15;
#else
    constexpr unsigned spans=8;
#endif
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
#ifdef OWN_LAB_SHORT276
    constexpr unsigned spans=3;
#else
    constexpr unsigned spans=2;
#endif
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
#ifdef OWN_LAB_SHORT276
        // Fresh prompts below 4096: one span, then ordinary tiles, every row once.
        const unsigned gate276=w.first228;w.first228=suffix195::zero261;
        for(unsigned n:{1280u,1281u,1500u,2048u,2305u,3000u,4095u}){
            reset();go(1,0,n,1);all(0);
            assert(be.closed262==(n>=1281) && lane(0).spans262==(n>=1281) && be.comp_ids==std::vector<int>(n,7) && lane(0).held.size()==n);
            assert(lane(0).tails245==unsigned((n-1)%128>=96));
        }
        // The one after 4096 keeps its own path.
        reset();go(1,0,4096,1);all(0);assert(!be.closed262);
        // An idle neighbour is parked first, and its conversation comes back.
        reset();go(1,1,6001,1);all(1);go(2,0,2000,1);all(0);
        assert(be.closed262==1 && lane(1).host198 && lane(1).held.size()==6001 && be.comp_ids==std::vector<int>(2000,7));
        go(3,1,6101,1);assert(lane(1).used==6001);all(1);assert(lane(1).held.size()==6101);
        // The same external owner in another lane moves to lane zero.
        reset();go(1,0,900,1);all(0);go(2,2,1900,1);assert(!w.lane184[2]);all(2);assert(be.closed262==1 && lane(2).held.size()==1900);
        // A busy neighbour or one arriving before the pass: tiles only.
        reset();go(1,1,900,400);all(1);assert(lane(1).anchor>=0);
        go(2,0,2000,1);assert(!lane(0).wide262);while(lane(0).rid && lane(0).anchor<0)w.prefill(w.lane184[0],false);
        assert(!be.closed262 && lane(0).held.size()==2000);
        reset();go(1,0,2000,1);assert(lane(0).wide262);while(lane(0).rid && lane(0).anchor<0)w.prefill(w.lane184[0],false);
        assert(!be.closed262 && !lane(0).wide262 && lane(0).held.size()==2000);
        w.first228=gate276;
#endif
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
#ifdef OWN_LAB_HEAD267
        {
            const unsigned least=suffix195::least267;
            auto heads=[&](unsigned held,unsigned added,unsigned want,unsigned before,int alone=-1){
                reset();be.heads267=0;w.on267=true;
                go(1,0,held,1);all(0);assert(!be.heads267);
                go(2,0,held+added,1);
                for(int i=0;lane(0).rid && lane(0).anchor<0;++i)w.prefill(w.lane184[0],i!=alone);
                assert(be.heads267==want && lane(0).heads267==want && be.comp_ids==std::vector<int>(held+added,7));
                if(want)assert(lane(0).steps195>=before && !lane(0).head267);
                w.on267=false;
            };
            heads(8200,400,1,0);                      // starts at a multiple of eight
            heads(8201,400,1,1);                      // one short group first
            heads(8201,5000,1,1);assert(be.closed262>=1);     // spans follow
            heads(8320-least,least+129,1,0);          // shortest head and shortest append
            heads(8320-least,least+128,0,0);              // no native tile would follow
            heads(8320-least+1,400,0,0);              // too short after the first group
            heads(8192,400,0,0);                      // already on the grid
            heads(3000,2000,0,0);                     // below the floor
            heads(8201,400,0,0,0);                    // a second client from the start
            heads(8201,400,0,0,1);                    // and one arriving before the head
            // Off by default and never for a second owner that is not alone.
            reset();be.heads267=0;go(1,0,8200,1);all(0);go(2,0,8600,1);all(0);assert(!be.heads267);
        }
#endif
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
