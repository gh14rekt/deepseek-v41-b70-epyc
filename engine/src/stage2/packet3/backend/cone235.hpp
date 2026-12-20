// CONE235: per-tile block count for native suffix tiles, and the ring bookkeeping that proves a schedule exact.
// Host-only header. Layers are zero-based: L0..L21 always run; L22..L39 read a 128-row window of the layer below.
#pragma once
#include <algorithm>
#include <array>
#include <stdexcept>
namespace cone235 {
constexpr int layers=40, full=22, window=128, reach=window-1;
// Rows of lower-layer output needed below the end of the input: 128 + 18*127, as Plan164::history.
constexpr long history=window+long(layers-full)*reach;
static_assert(history==2414);
// Number of leading layers a native tile must run when `after` rows of the input follow it.
constexpr int blocks(long after) {
    if(after<0)throw std::invalid_argument("235 rows after tile");
    if(after==0)return layers;
    const long drop=(after+reach-1)/reach-1;          // ceil(after/127) - 1
    return int(std::clamp(long(layers)-drop,long(full),long(layers)));
}
#ifdef OWN_LAB_BLEND242
// A 256-row tile using at most 26 layers took approximately as long
// as the most expensive 128-row tile in the eight-card trace. Width
// legality (including the high-position ceiling) remains in suffix195.
constexpr bool split242(bool shared, bool narrow, bool blend, unsigned natural,
                        unsigned at, unsigned n, unsigned end) {
    if(!shared)return false;
    if(narrow)return true;
    if(!blend || natural!=256)return false;
    if(at>=end || end>=n || end-at<256)return true;
    return blocks(long(n)-long(at+natural))>26;
}
static_assert(!split242(true,false,true,256,6144,8193,8192));
static_assert(split242(true,false,true,256,6400,8193,8192));
static_assert(!split242(false,true,true,256,6400,8193,8192));
#endif

static_assert(blocks(0)==40 && blocks(1)==40 && blocks(127)==40 && blocks(128)==39 && blocks(254)==39 && blocks(255)==38);
static_assert(blocks(17*127)==24 && blocks(17*127+1)==23 && blocks(18*127)==23 && blocks(18*127+1)==22 && blocks(1000000)==22);
// What each layer holds, with the ring belonging to the layer's own KV (written when the layer runs at a row).
//   kv[l]  : first row from which the layer's own KV rows are exact, contiguous up to to[l];
//   out[l] : first row from which the layer's output is exact.
// Layer l at row r attends its own KV rows r-127..r. Its KV row r is exact when its input (output of l-1 at r) is
// exact. So a layer that resumes after skipped rows has a hole in its ring: its KV is exact again from the row where
// both it runs and its input is exact, and its output 127 rows later. Rows a tile writes before that are poison.
struct Rings {
    std::array<long,layers> kv{},out{},to{};
    static Rings complete(long n) { Rings r; r.to.fill(n); return r; }      // a prompt processed exactly, all layers
    void step(long at,long rows,int count) {
        if(rows<1 || count<full || count>layers)throw std::invalid_argument("235 step shape");
        const long end=at+rows;
        for(int l=0;l<count;++l) {
            if(to[l]>at)throw std::logic_error("235 rewind");
            if(l<full) { if(to[l]!=at)throw std::logic_error("235 gap in a full layer"); continue; }
            const long input=l==full?0:out[l-1];                 // L21 and below are exact for every row
            long first=std::max(at,input);                       // first exact KV row written by this step
            if(to[l]==at && kv[l]<=at && input<=at)first=kv[l];   // unbroken: the old ring rows stay usable
            kv[l]=std::min(first,end);
            out[l]=kv[l]==0?0:std::min(kv[l]+reach,end);          // a full own window is needed; row 0 has no history
        }
        for(int l=0;l<count;++l)to[l]=end;
    }
    // After n rows: every layer can take row n, the last logit is exact, and the draft has exact inputs of
    // L37, L38 and L39 (outputs of L36, L37, L38) for the last 128 rows.
    bool ready(long n) const {
        for(int l=0;l<layers;++l)if(to[l]!=n)return false;
        for(int l=full;l<layers;++l)if(kv[l]>std::max(0l,n-reach))return false;
        if(out[layers-1]>std::max(0l,n-1))return false;
        for(int l=layers-4;l<layers-1;++l)if(out[l]>std::max(0l,n-window))return false;
        return true;
    }
};
}
