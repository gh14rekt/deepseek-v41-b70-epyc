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
#ifdef OWN_LAB_SPAN171
void schedule(long base, Visit visit, bool identity=false, bool grouped=false, int span=blocks, bool tail47=false, bool resident60=false, bool start70=false, bool start110=false, int split168=0, int live171=0) {
#else
void schedule(long base, Visit visit, bool identity=false, bool grouped=false, int span=blocks, bool tail47=false, bool resident60=false, bool start70=false, bool start110=false, int split168=0) {
#endif
    if(start70 && !resident60) throw std::invalid_argument("start70 requires resident60");
    if(start110 && !start70) throw std::invalid_argument("start110 requires start70");
    if(resident60 && (!tail47 || !grouped || (span!=8 && !(start70 && (span==1 || span==16))) || identity))
        throw std::invalid_argument("invalid resident60 schedule");
    if(split168 && (!start70 || start110 || span!=16 || !resident60 ||
        (split168!=2 && split168!=9 && split168!=14 && split168!=15)))
        throw std::invalid_argument("168 unsupported split");
    const int first=split168 ? split168 : start110 ? 14 : start70 ? 15 : resident60 ? 20 : middle;
    if(tail47 && !grouped)throw std::invalid_argument("tail requires grouped");
    if(!(start70 && (span==1 || span==16)) && span!=blocks && (span!=8 || !grouped))throw std::invalid_argument("unsupported span");
#ifdef OWN_LAB_SPAN171
    if (live171) {
        if (!grouped || !start70 || !split168 || span!=16 || live171<1 || live171>16 ||
            identity || base<0 || base%width)
            throw std::invalid_argument("171 unaligned schedule");
        span=live171;
    } else if (base < 0 || base % (width*span) || (identity && grouped)) throw std::invalid_argument("unaligned E1 base");
#else
    if (base < 0 || base % (width*span) || (identity && grouped)) throw std::invalid_argument("unaligned E1 base");
#endif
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
