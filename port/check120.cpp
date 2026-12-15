// Verify the complete ordering of the laboratory transport screen without a GPU.
#include "stage2/packet3/backend/split36.hpp"
#include <cassert>
#include <array>
int main() {
    constexpr std::array<unsigned,5> expected{750,0,1500,3000,3000};
    for (unsigned arm=0;arm<expected.size();++arm) {
        const unsigned spans=arm ? 4 : 1;
        const unsigned sites=arm==1 ? 0 : arm==2 ? 1 : 2;
        unsigned events=0,visits=0,tails=0;
        for (unsigned span=0;span<spans;++span) {
            split36::schedule(span*4096,[&](split36::Range r) {
                ++visits;
                if (r.pass!=2) return;
                assert(r.begin>=15 && r.begin<40 && r.end==r.begin+1);
                if (r.slot==15) { ++tails; return; }
                for (unsigned site=0;site<sites;++site) {
                    const unsigned idx=((span*25+r.begin-15)*15+r.slot)*sites+site;
                    assert(idx==events && idx<3000);
                    ++events;
                }
            },false,true,16,true,true,true);
        }
        assert(visits==816*spans && tails==25*spans && events==expected[arm]);
    }
}
