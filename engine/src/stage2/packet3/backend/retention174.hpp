#pragma once
#include "cache62.hpp"
#include <cstdint>
#include <stdexcept>

namespace retention174 {
// Score each distinct cold expert touched in one verifier visit once. Within
// an epoch each later visit adds a larger Q24 weight. Shifting every 32
// visits gives a 32-round half life, even for experts no longer resident.
// The low half of age keeps the original monotonically increasing LRU tie.
struct History {
    static constexpr uint32_t weights[32]={
        16777216u,17144589u,17520007u,17903645u,18295684u,18696307u,19105703u,19524063u,
        19951585u,20388467u,20834917u,21291142u,21757357u,22233781u,22720638u,23218155u,
        23726566u,24246111u,24777031u,25319578u,25874004u,26440571u,27019544u,27611195u,
        28215802u,28833647u,29465022u,30110222u,30769550u,31443315u,32131834u,32835430u,
    };
    uint32_t score[cache62::Plan::total]{};
    unsigned rounds=0;

    void update(cache62::Layer &state,const cache62::Batch &batch,
                unsigned cap,unsigned hot,unsigned n,const uint32_t *map) {
        static_assert(cache62::max_capacity<=64 && cache62::Plan::total==384);
        if(!batch.cached || !n || n>cache62::max_slots || !map || hot!=150 ||
           (cap!=36 && cap!=40 && !(cap183::long_enabled && cap==cache215::capacity(batch.layer))) || batch.unique>cap || batch.uploads>batch.unique ||
           state.clock>0xffffffffu || rounds>=131072)
            throw std::runtime_error("174 metadata bounds");
        unsigned phase=rounds++%32;
        if(!phase && rounds!=1) for(auto &value:score)value>>=1;
        uint64_t used=0;
        unsigned total=0;
        for(unsigned j=0;j<n;++j) {
            unsigned dst=map[j];
            if(dst<hot)continue;
            dst-=hot;
            if(dst>=cap || unsigned(state.tags[dst])>=cache62::Plan::total)
                throw std::runtime_error("174 cache destination");
            const uint64_t bit=uint64_t(1)<<dst;
            if(used&bit)continue;
            used|=bit;
            auto &v=score[state.tags[dst]];
            if(v>0xffffffffu-weights[phase]) throw std::runtime_error("174 score overflow");
            v+=weights[phase];
            ++total;
        }
        if(total!=batch.unique)throw std::runtime_error("174 distinct lookups");
        for(unsigned i=0;i<cap;++i){
            const int expert=state.tags[i];
            if(expert==-1 && !state.age[i])continue;
            if(unsigned(expert)>=cache62::Plan::total || !uint32_t(state.age[i]))
                throw std::runtime_error("174 tag mismatch");
            state.age[i]=(uint64_t(score[expert])<<32) | uint32_t(state.age[i]);
        }
    }
};
}

namespace retention174 {
// CPU-only shadow. No DMA and no pointer into device or staging memory.
struct Shadow {
    cache62::Layer hypothetical[18];
    History history[18];
    uint64_t lookups=0,misses=0,actual=0,visits=0;
    unsigned fewer=0,more=0;
    void observe(const cache62::Plan::Bank &bank,unsigned layer,const uint32_t *ids,
                 unsigned n,const cache62::Batch &seen) {
        if(!seen.cached || layer!=22+visits%18 || layer!=seen.layer || bank.active()!=150)
            throw std::runtime_error("174 shadow order");
        const auto cap=cache163::capacity(layer);
        auto &hyp=hypothetical[layer-22];
        uint32_t slots[cache62::max_slots];
        auto b=hyp.plan(bank,layer,ids,n,slots,cap);
        if(!b.cached || b.unique!=seen.unique || b.uploads>seen.unique)
            throw std::runtime_error("174 shadow membership");
        history[layer-22].update(hyp,b,cap,bank.active(),n,slots);
        for(unsigned j=0;j<n;++j){
            const auto idx=slots[j];
            if(idx<150 ? int(idx)!=bank.local[ids[j]] :
               (idx>=150+cap || int(ids[j])!=hyp.tags[idx-150]))
                throw std::runtime_error("174 shadow attribution");
        }
        visits++;
        lookups+=b.unique;
        misses+=b.uploads;
        actual+=seen.uploads;
        fewer+=b.uploads<seen.uploads;
        more+=b.uploads>seen.uploads;
    }
    void verify(uint64_t rounds,uint64_t total,uint64_t expected) const {
        if(!rounds || visits!=rounds*18 || lookups!=total || actual!=expected ||
           misses>lookups || !actual || fewer+more>visits)
            throw std::runtime_error("174 shadow coverage");
        for(const auto &h:history)
            if(h.rounds!=rounds)throw std::runtime_error("174 shadow round count");
    }
};
}
