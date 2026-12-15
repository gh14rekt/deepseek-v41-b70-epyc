#pragma once
#include <stdexcept>
#include <cstdlib>

// TP8 native lab only. A visit must finish on every card before the next visit.
// This first schedule retains all transfers and arithmetic of a 256-token step.
namespace split36 {
constexpr int width = 256, blocks = 4, chunk = width * blocks;
constexpr int middle = 22, tail = 37, layers = 40;
// Fixed-size validation and 4-slot controls only. Grouped spans 8 and 16 uses the runtime width.
constexpr int visits = (2 + tail - middle) * blocks;

struct Range {
    int slot, begin, end;
    int pass=0; // 0 full, 1 through router, 2 gate through stream post
    bool prefix() const { return begin == 0; }
    bool last() const { return end == layers && pass!=1; }
    long position(long base) const { return base + slot * width; }
};

template<class Visit>
void schedule(long base, Visit visit, bool identity=false, bool grouped=false, int span=blocks, bool tail47=false, bool resident60=false, bool start70=false) {
    if(start70 && !resident60) throw std::invalid_argument("start70 requires resident60");
    if(resident60 && (!tail47 || !grouped || (span!=8 && !(start70 && (span==1 || span==16))) || identity))
        throw std::invalid_argument("invalid resident60 schedule");
    const int first=start70 ? 15 : resident60 ? 20 : middle;
    if(tail47 && !grouped)throw std::invalid_argument("tail requires grouped");
    if(!(start70 && (span==1 || span==16)) && span!=blocks && (span!=8 || !grouped))throw std::invalid_argument("unsupported span");
    if (base < 0 || base % (width*span) || (identity && grouped)) throw std::invalid_argument("unaligned E1 base");
    if (identity) {
        for (int s = 0; s < span; ++s) {
            visit(Range{s, 0, middle});
            for (int l = middle; l < tail; ++l) visit(Range{s, l, l + 1});
            visit(Range{s, tail, layers});
        }
        return;
    }
    for (int s = 0; s < span; ++s) visit(Range{s, 0, first});
    for (int l = first; l < (tail47?layers:tail); ++l) {
        for (int pass=grouped?1:0; pass<=(grouped?2:0); ++pass)
            for (int s = 0; s < span; ++s) visit(Range{s, l, l + 1, pass});
    }
    if(!tail47) for (int s = 0; s < span; ++s) visit(Range{s, tail, layers});
}
}
