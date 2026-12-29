// ---- multi-token tensor-parallel step (prompt blocks) ----------------------
// Included inside Backend41 (f32-activation build, OWN_TP > 1, threaded).
// A block of mt_n tokens at positions pos .. pos + mt_n - 1 runs layer by layer
// on every card. Weight rows run once for all tokens (the kernels' rowm: each
// token's operations, order and reduction unchanged); every per-token piece
// runs the one-token code on that token's own buffers (tok_set) in token order.
// So every value is the one-token step's value, bit for bit. The attention runs
// token by token: token t's window append follows token t-1's attention, so the
// 128-row ring never runs ahead of a reader.

// tokens in the running block (0: one-token steps). OWN_PX: while a card thread runs a half (px_layers), every read
// of mt_n on that thread gives the half's count (MtN::half), so the layer code runs the half as a block of that size
struct MtN {
    int v = 0;
    static inline thread_local int half = 0;
    operator int() const { return half ? half : v; }
    MtN &operator=(int n) {
        v = n;
        return *this;
    }
};
MtN mt_n;
// Single target row per request. Never treat adjacent owners as a causal prefix.
int packed78=0;
int stride79=1;
long position78[8]{};
const std::vector<int64_t> *history78[8]{};
long bpos() const { return packed78 ? position78[px_tok] : pos + px_tok; } // the running block's (OWN_PX: half's) first position
const int32_t *mt_toks = nullptr;
std::vector<Scratch> scm[TILES];  // per-token views of the block's buffers (mtb_n() tokens, mt_alloc)
Scratch sc_keep[TILES] = {};
act_t *strm[TILES] = {}, *streams_keep[TILES] = {};
act_t *tengm[TILES][2] = {};
std::vector<act_t> h_engm[TILES][2];
std::vector<uint8_t> h_engrm[TILES][2]; // OWN_ENG_DEV: raw rows (ordinary host memory, like h_engm)
uint8_t *tengrm[TILES][2] = {};         // OWN_ENG_DEV: raw rows on the card
int eng_t0 = 0;                   // OWN_ENG_EARLY: the block's first token whose rows the card threads ask for
bool eng_anchor_asked = false;    // OWN_ENG_EARLY: draft_tp asked for the anchor's rows (position pos)
unsigned eng_sink[TILES] = {};
int32_t *cidxm[TILES][8] = {};   // one 512-row list per token per index slot
// privmem-1 (2026-11-16): the index kernels' per-token tables in card memory (kernels LensPut, sycl_v41.hpp): LSL
// slots of MTX ints per card, each holding the table qs[c] wrote last into it; a table equal to a slot's (the same
// n values) is not written again (a block step's index layers share theirs). Every writer and reader of a slot is
// on qs[c], in order, from the card's thread: a slot is rewritten only after every earlier reader ran.
static constexpr int LSL = 16;
int *lensd[TILES] = {};
int lens_h[TILES][LSL][MTX] = {};  // the values written (the first lens_hn of them)
unsigned lens_hn[TILES][LSL] = {}; // 0: empty
unsigned lens_next[TILES] = {};
long lens_puts[TILES] = {};        // LensPut launches (diagnostic)
// privmem-2: the kernels' LensT: up to LT_IN tokens in the arguments, else lens_dev's slot
ops41sycl::LensT lens_arg(int c, const int *v, unsigned n) {
    ops41sycl::LensT r{};
    if (n <= ops41sycl::LT_IN) {
        for (unsigned t = 0; t < n; ++t) r.v[t] = v[t];
        return r;
    }
    r.p = lens_dev(c, v, n);
    return r;
}
const int *lens_dev(int c, const int *v, unsigned n) {
    if (n > (unsigned)MTX) throw std::runtime_error("lens_dev: more than MTX tokens");
    if (!lensd[c]) throw std::runtime_error("lens_dev: no table slots (mt_alloc)");
    if (!n) return lensd[c]; // (no reader indexes it)
    for (int k = 0; k < LSL; ++k)
        if (lens_hn[c][k] == n && std::memcmp(lens_h[c][k], v, n * sizeof(int)) == 0) return lensd[c] + (size_t)k * MTX;
    const int k = (int)(lens_next[c]++ % LSL);
    ops41sycl::LensPut lp{};
    std::memcpy(lp.v, v, n * sizeof(int));
    std::memcpy(lens_h[c][k], v, n * sizeof(int));
    lens_hn[c][k] = n;
    int *dst = lensd[c] + (size_t)k * MTX;
    // (not launch(): a pending exchange tail stays with the kernel that carries it today)
    auto e = qs[c].submit([&](sycl::handler &hh) {
        hh.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) { lp(it, dst); });
    });
    kev(c, kname<ops41sycl::LensPut>(), e);
    ++lens_puts[c];
    return dst;
}
int32_t *blm[TILES] = {};        // OWN_IDX_CAND: per token the layer-20 block list (2048 + 64 ints each)
float *score2m[TILES] = {};      // OWN_IDX_CAND=2: the full scores per token (stride max_seq + 64)
// idxrows-1 (OWN_IDX_ROWS): the compact block index scores / candidate marks (ixr_R rows per half region), or off
float *ixr_score[TILES] = {};
uint8_t *ixr_cand[TILES] = {};
unsigned ixr_R = 0;
bool ixr_on = false;
bool ixr_shared = false; // idxrows-2 (OWN_IDX_ROWS=2, default since tp126): halves A and B share one region of SCORE rows
                         // (each half's scores are read only by its own selects, issued right after them on the same
                         // in-order queue, before the other half's scoring); the candidate marks stay per half (layer 20's
                         // marks are read again at layers 24-36)
// the rows per half region a card's block index can need: its idxsplit-1 token share of any block / half of
// OWN_IDX_SPLIT_MIN .. MTX tokens, a whole block below OWN_IDX_SPLIT_MIN, a check (<= 8); 0 = the MTB-row layout
// (every mode where a whole block or half of up to MTX tokens scores on every card: no split, its diagnostics,
// OWN_IDX_CAND=2's comparison, halves without the copy engines)
unsigned ixr_rows() const {
    if (!o.idx_rows || !o.idx_split || o.idx_split_check || o.idx_cand == 2 || o.dev_index_check || o.tp < 2) return 0;
    if (o.px && !o.px_bcs) return 0;
    unsigned r = std::max(o.idx_split_min > 1 ? o.idx_split_min - 1 : 1u, 8u), a[6], b[6];
    for (unsigned m = std::max(o.idx_split_min, 2u); m <= (unsigned)MTX; ++m) {
        ix_split(m, a, b);
        for (int d = 0; d < o.tp && d < 6; ++d) r = std::max(r, b[d] - a[d]);
    }
    return (o.px ? 2 : 1) * r < (unsigned)mtb_n() ? r : 0;
}
int32_t *list2m[TILES] = {};     // OWN_IDX_CAND=2: the full select's lists (512 per token)
uint32_t *egrp[TILES] = {};      // the layer's expert groups (RUGrp layout, mt_eu)
long mlen[TILES][4][MTB] = {};   // rows of each kv source after token t's publish
unsigned xoaM = 0, xobM = 0, xactM = 0, xengM = 0, xfcM = 0; // xfcM: the draft's dsp.fc rows (dr_inject)
unsigned xdsA = 0, xdsF = 0; // OWN_MT_DSPLIT: the partial regions (MTA tokens of 25 * HC_SEG doubles each)
struct XR2 {                 // OWN_MT_DSPLIT: the second region of card c's next pull exchange (ds_arm; xchg clears it)
    bool on = false;
    unsigned off = 0, stride = 0, nslot = 0, c0[6] = {}, c1[6] = {};
};
XR2 xr2[TILES] = {};
uint32_t eng_seqm[TILES] = {};
float *pkv[TILES][3] = {}, *psc[TILES][3] = {}; // the block's ratio-2 states per source (row 0: the carried even one)
// the head for every token of a block (draft checking): logits rows of this card, argmax candidates
bool mt_heads = false;
float *tlogm[TILES] = {}, *tamvm[TILES] = {};
int32_t *tamim[TILES] = {};
sycl::event head_ev[TILES]; // OWN_HEAD_CQ: a checked block's argmax launch (its readback waits for it on the copy queue)
std::vector<float> h_amvm[TILES];
std::vector<int32_t> h_amim[TILES];
#ifdef OWN_LAB_HEAD236
// The service projects all rows only in target verification and draft.
// Full prompt heads still use the separate last-token destination.
#ifdef OWN_LAB_ATTN246
static constexpr unsigned att246=OWN_LAB_ATTN246;
static_assert(att246>0 && att246<=3);
struct alignas(64) Tally246 { unsigned long long cases[2][2]{}; };
Tally246 usage246[8]{};
std::atomic<bool> measuring246{true};
#endif
static constexpr int limit236=8;
static constexpr int pad236=32;
static_assert(MTX>=limit236 && sizeof(float)==4 && sizeof(int32_t)==4);
static void rows236(int m) {
    if(m<1 || m>limit236)throw std::runtime_error("236 service head extent");
}
int high236[TILES]={},draft236[TILES]={};
public:
#ifdef OWN_LAB_ATTN246
void check246(){
    if(!measuring246.load(std::memory_order_relaxed))throw std::runtime_error("246 repeated boot");
    for(int col=0;col<2;++col)for(int width=0;width<2;++width) {
        const auto count=usage246[0].cases[col][width];
        const bool selected=bool(att246&(1u<<col));
        if((count!=0)!=selected)throw std::runtime_error("246 missing boot coverage");
        for(int c=1;c<8;++c)if(usage246[c].cases[col][width]!=count)
            throw std::runtime_error("246 rank coverage");
        std::fprintf(stderr,"proof246 projection=%d rows=%d selected=%d ranks=8 count=%llu\n",
                     col,width?256:128,int(selected),count);
    }
    measuring246.store(false,std::memory_order_relaxed);
}
#endif
void check236(){
    if(!o.head || o.tp!=8 || !o.dspark || o.px)throw std::runtime_error("236 profile");
    uint32_t pad[8][3][pad236];
    size_t saved=0;
    int peak=0,dpeak=0;
    for(int c=0;c<8;++c){
        const int nl=tv1[c]-tv0[c],G=(nl+AM_CH-1)/AM_CH;
        if(nl<=0 || !tlogm[c] || !tamvm[c] || !tamim[c])
            throw std::runtime_error("236 uninitialised shard");
        saved+=((nl+2*G)*(MTX-limit236)-3*pad236)*sizeof(float);
        peak=std::max(peak,high236[c]);
        dpeak=std::max(dpeak,draft236[c]);
        qs[c].memcpy(pad[c][0],tlogm[c]+nl*limit236,sizeof(pad[c][0]));
        qs[c].memcpy(pad[c][1],tamvm[c]+G*limit236,sizeof(pad[c][1]));
        qs[c].memcpy(pad[c][2],tamim[c]+G*limit236,sizeof(pad[c][2]));
    }
    for(int c=0;c<8;++c)qs[c].wait_and_throw();
    for(auto &card:pad)for(auto &part:card)for(auto word:part)
        if(word!=0xd6d6d6d6u)throw std::runtime_error("236 head guard");
    std::fprintf(stderr,"head236 ranks=8 saved_bytes=%zu width=%d draft=%d guards=24\n",saved,peak,dpeak);
}
private:
#endif
long vpos0 = -1; // the position of a checked block's first token until commit_block
bool pend[TILES] = {};             // commit_block's card work not yet run on card c (commit_pending)
long pend_p0 = 0;
int pend_n = 0;
bool pend_state = false;
void commit_pending(int c) {
    if (!pend[c]) return;
    pend[c] = false;
    if (pend_state)
        for (int si = 0; si < 3; ++si) {
            const size_t so = (size_t)si * 2 * g.hd;
            qs[c].memcpy(sc[c].kv_state + so, pkv[c][si] + (size_t)pend_n * g.hd, (size_t)g.hd * 4);
            qs[c].memcpy(sc[c].score_state + so, psc[c][si] + (size_t)pend_n * g.hd, (size_t)g.hd * 4);
        }
    // OWN_RING_ONE: the same moves of every ring below in one launch (RingCommitN; 43 launches of ~2.4 us each
    // were ~100 us of card time at the start of every draft step after a check that kept guesses)
    const int nring = (o.layer_end - o.layer_begin) + (o.dspark ? DR_STAGES : 0);
    if (ring_one && nring >= 1 && nring <= ops41sycl::RingCommitN::MAXR) {
        ops41sycl::RingCommitN k{128, g.hd, (int)pend_p0, pend_n, 0, {}};
        for (int L = o.layer_begin; L < o.layer_end; ++L) k.r[k.nr++] = ring[c][L];
        if (o.dspark)
            for (int s = 0; s < DR_STAGES; ++s) k.r[k.nr++] = dring[c][s];
        launch(c, (size_t)k.nr * pend_n * g.hd, 64, k);
        return;
    }
    for (int L = o.layer_begin; L < o.layer_end; ++L) // the kept tokens' window rows (left in the block area)
        launch(c, (size_t)pend_n * g.hd, 64, ops41sycl::RingCommitM{128, g.hd, (int)pend_p0, pend_n}, ring[c][L]);
    if (o.dspark) // the draft's rows of the kept tokens (staged by the checking step; a dropped one's row would
        for (int s = 0; s < DR_STAGES; ++s) // overwrite position - 128, which the next draft still reads)
            launch(c, (size_t)pend_n * g.hd, 64, ops41sycl::RingCommitM{128, g.hd, (int)pend_p0, pend_n}, dring[c][s]);
}
bool mx_ready[TILES] = {};
static constexpr float k_pm1[4] = {1, 0, 0, 0};
public:
bool mt_small = true; // the per-token small launches as one launch per block (OWN_MT_SMALL=0: one per token)
private:
// rows of R for every token of the block, token t's pointers moved by t * the strides (TokRows)
template <typename R> ops41sycl::TokRows<R> tokr(R r, size_t s0, size_t s1 = 0, size_t s2 = 0, size_t s3 = 0) const {
    return {r, (unsigned)mt_n, s0, s1, s2, s3};
}
// small row launches (norms, mix finishes, rope of a few tokens) as one sub-group per work-group when there
// are at most mt_rwg rows (OWN_MT_RWG): 16 rows in one 512-wide group all ran on one core
template <typename R> void rows_launch(int c, R r) {
    if (r.n() <= mt_rwg) launch_rows<0, 32>(c, r.n(), 0, ops41sycl::RowsP<R>{r});
    else launch_rows<0>(c, r.n(), 0, ops41sycl::RowsP<R>{r});
}
public:
int mt_xpush = 1;      // block exchanges: 0 XchgP's one group, 1 XchgPushM, 2 XchgPushD (a group per peer)
unsigned mt_xgpp = 4;  // XchgPushD: work-groups per peer
unsigned mt_tg = 0;      // OWN_MT_TG=1/2/4: dense rows run token groups of that many on separate sub-groups (0: off)
unsigned mt_tg_max = 8;  // ... for blocks of at most this many tokens (OWN_MT_TG_MAX)
// (the tables below: entries past MTF tokens take the MTF entry unless set; own_run_v41.cpp's option parsing)
unsigned mt_tgm[MTX + 1] = {}; // OWN_MT_TGM="m:g,...": dense token groups g (1-4) for blocks of exactly m tokens
                               // (overrides OWN_MT_TG for that m; 9 = all tokens in one sub-group, DenseRowsM)
unsigned mt_tgr[MTX + 1] = {}; // OWN_MT_TGR="m:r,...": blocks of m tokens run the token-group dense rows (OWN_MT_TGM)
                               // r = 2 or 4 rows per sub-group where the kernel has rowgr (Q8_0): activations read once per r rows
unsigned mt_tgr_rows = 2048; // ... only for matrices of at least this many rows on the card (OWN_MT_TGR_ROWS)
unsigned mt_tgr_fmt = 3;      // ... for these formats (OWN_MT_TGR_FMT: 1 Q8_0, 2 Q6_K, 3 both)
bool mt_tgr_draft = true;     // ... also in the draft's steps (OWN_MT_TGR_DRAFT)
bool mt_w16 = false;          // OWN_MT_W16: blocks of 9 or more tokens pick token groups and row blocks per matrix shape
                              // (w16_g / w16_r below; overrides OWN_MT_TG / OWN_MT_TGR for those matrices)
bool mt_ws = true;            // OWN_MT_WS (default on since tg90; =0: off): weight-stationary dense rows (ops41sycl::DenseRowsWS) for the matrix
                              // shapes and block sizes ops41sycl::WsTab lists (ahead of OWN_MT_W16 / TG / TGR)
unsigned mt_tgw_rows = 0;     // OWN_MT_TGW_ROWS=n: packed matrices of at least n rows on the card (the vocabulary head)
                              // run their own token groups (mt_tgwm) with NO row blocks; 0: off. Same sums (rowg is
                              // per token). bench_q6k_rows, the head's 21,547 Q6_K rows, 6 tokens: 4-row blocks in
                              // groups of 3 651 us, groups of 3 305, one group of 6 457 -- but OFF: with 16384 the
                              // four 230 W cards run every kernel at ~2,600 instead of 2,800 MHz (round18 e67/e68)
unsigned mt_tgwm[MTX + 1] = {0, 0, 2, 3, 2, 3, 3}; // OWN_MT_TGWM="m:g,...": token group g (1-6) for blocks of m tokens
unsigned mt_tgu = 0;     // OWN_MT_TGU=1/2/3: the unpacked rows (GemvTM) in token groups over sub-groups (0: all 16 at once)
bool mt_ride = false;    // OWN_MT_RIDE=1: the stream mix's dot rows ride in q_a's and the router's launches
unsigned mt_rwg = 0;     // OWN_MT_RWG=n: row launches of at most n rows use one sub-group per work-group (rows_launch)
bool mt_rfuse = false;   // OWN_MT_RFUSE=1: router top-k + FFN mix finish + shared gate/up rows in one launch
unsigned mt_eu = 0;      // OWN_MT_EU=6: routed rows expert-major (RoutedU, groups of at most 6 slots; 0: slot-major)
// with OWN_MT_EU, blocks of at least OWN_MT_EU_BIG_M tokens (128): groups of at most OWN_MT_EU_BIG slots (16; 0: as
// OWN_MT_EU; 8 at most in layers whose gate / up rows are IQ2_S at 5,120 columns, where RoutedU<.., 16> spills), the
// heaviest groups first unless OWN_MT_EU_HEAVY=0. The same sums: a slot's output does not depend on its group.
unsigned mt_eu_big = 16, mt_eu_big_m = 128;
bool mt_eu_heavy = false; // default off since tp106 (rux3 + tg105h: plain order, 3K read -1.5 % px-512, -2.4 % at 256; traces identical)
unsigned eu_cap_c[TILES] = {}; // the cap card c's current layer was grouped with (tpm_layer's ExpertGroupM; routed_m)
bool mt_idstat = false; // OWN_MT_IDSTAT=1: count distinct experts per block and layer on card 0 (diagnostic, waits)
FILE *mt_iddump = nullptr; // OWN_MT_IDDUMP=<file> (with OWN_MT_IDSTAT=1): write each block's ids per layer
long ids_picks = 0, ids_unique = 0, ids_blocks = 0; // block exchanges: the push over many work-groups (OWN_MT_XPUSH=0: XchgP's one group)
// ---- the stream mixes' dot rows in prompt blocks (pcd-1, 2026-11-11, prefill plan item C; off by default, each a
// bit-identical form). OWN_MT_DSPLIT=1 (o.mt_dsplit: the arena grows by two regions): in blocks of at least
// mt_dsplit_min tokens each card computes the dot rows of its own tokens only (ds_split), into the arena (xdsA: the
// attention mix's partials, xdsF: the FFN mix's, 25 * HC_SEG doubles per token); the shares ride the output-a and
// the expert-act pulls as XchgPull2's second region, and every card then runs every token's finish from the
// gathered partials. A token's partials are HcDotsRows's rows (SkDotsWM's with OWN_MT_SKDOTS) on that token's
// streams, which every card holds alike: the same code on the same inputs, run on one card instead of on all six.
unsigned mt_dsplit_min = 4;  // OWN_MT_DSPLIT_MIN=m: only in blocks of at least m tokens (4 since tune92: checks of 4-6 too; 2 loses at 2-3)
int mt_dsplit_fin = 2;       // OWN_MT_DSPLIT_FIN: the finishes as their own launches after the pulls (0), as riders
                             // in output-b's and shared down's launches (1), or 2 (default): 1 unless OWN_MT_WS (with a
                             // rider dense_m looks up WsTab WS_DOTS, which has no entries there unless OWN_MT_DRIDE);
                             // with OWN_MT_DRIDE (dride-1) 1 also under OWN_MT_WS in the block sizes it names, wherever
                             // the rider keeps the matrix's form (ops41sycl::ws_ride_keeps)
unsigned mt_skdots = 8;      // OWN_MT_SKDOTS=8 (default since tg91; or 4; 0: off): the blocks' dot rows as SkDotsWM<K> launches (the
                             // one-token path's SkDotsFF rows, its default since tg89) instead of HcDotsRows rows
unsigned mt_skdots_min = 4;  // OWN_MT_SKDOTS_MIN=m: only in blocks of at least m tokens (4 since tune92)
// ---- ck2-1 (2026-11-12; off by default, each a bit-identical form; kernels/sycl_v41_ck2.hpp, bench and numbers
// /home/steve/dsv41-work/ck2/README.md): OWN_CK2=mask over block sizes 2 .. 6 (bit m - 2; OWN_CK2=1: 2 and 3 tokens),
// OWN_CK2_FORMS=bits (default 3): 1 a block of 2 tokens runs its FFN pre-norm, the FFN mix's dot rows and the router
// rows in ONE launch (FlNormKM<2, 1, 1>, fl-1's FlNormK for 2 tokens) instead of the norm launch + the router rows
// with the HcDotsRows rows riding; 2 the router rows' TokRows<HcDotsRows> rider (blocks of 2-3 tokens: the FFN mix's
// dot rows) runs as SkDotsFF<8> work-groups in the router's launch (RowsDotsK; SkDotsWM<8>'s rows, the one-token
// path's) instead of sub-group rows. The rows, normalized vectors and the mixes' finish outputs are the same bits (the dot
// rows' partial words differ where SkDotsFF's proof holds, as under OWN_MT_SKDOTS).
unsigned mt_ck2 = 0x3, mt_ck2_forms = 3; // blocks of 2-3 tokens by default since tp107 (tg106: +0.6-1.1 % guessing, identical); OWN_CK2=0: off
bool ck2_on(int c, unsigned bit) const {
    return (mt_ck2_forms & bit) && mt_n >= 2 && mt_n <= 6 && ((mt_ck2 >> (mt_n - 2)) & 1u) && mt_small && !dr_step &&
           !xt[c].on;
}
// OWN_CK2 bit 2: the router's rows d (dense_m's form for GemvH16P<160>) with the dot rows rider hd as RowsDotsK;
// false (nothing launched) for other matrices and riders (the q_a + kv pair loses with it: README section 5)
template <typename DK, typename RD, typename D> bool ck2_dots(int c, const RD &hd, const D &d) {
    if constexpr (!std::is_same_v<RD, ops41sycl::TokRows<ops41sycl::HcDotsRows<5120, 8>>> ||
                  !std::is_same_v<DK, ops41sycl::GemvH16P<160, Act>>)
        return false;
    else {
        if (!ck2_on(c, 2u)) return false;
        const auto k = ops41sycl::rows_dots(hd, d);
        using K = std::decay_t<decltype(k)>;
        auto e = qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<uint32_t, 1> lm(K::lm_words(), hh);
            hh.parallel_for(sycl::nd_range<1>(k.groups() * 512, 512),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k(it, &lm[0]); });
        });
        kev(c, kname<K>(), e);
        return true;
    }
}
// OWN_CK2 bit 1: FlNormKM's launch (its local memory: the norm partials' words, MODE 0's normalized vectors)
template <typename K> void ck2_launch(int c, const K &k) {
    auto e = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<uint32_t, 1> lm(K::lm_words(), hh);
        sycl::local_accessor<float, 1> xl(K::xl_floats(), hh);
        hh.parallel_for(sycl::nd_range<1>(k.groups() * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            k(it, &lm[0], xl.template get_multi_ptr<sycl::access::decorated::yes>());
        });
    });
    kev(c, kname<K>(), e);
}
// ---- skn-1 (2026-11-11; off by default, each a bit-identical form): the one-token path's one-work-group norms
// (smallk) for the m tokens of a block, one work-group per token (ops41sycl::SkNormWM / SkNormPairWM / SkNormDotsWM /
// SkCompressPoolWM). OWN_MT_SKNORM=mask: 1 the 5,120 norms that run alone (pre-norms beside riding or SKDOTS dot rows,
// the head's output norm) as SkNormWM<5120, 16>; 2 where OWN_MT_SKDOTS runs: the pre-norm and its SkDotsWM rows in one
// launch (SkNormDotsWM); 4 the q_a + kv norms where they run alone (OWN_MT_FIN_QB / OWN_MT_DSPLIT) as SkNormPairWM;
// 8 the compressor's ratio-2 pools as SkCompressPoolWM; 16 the compressor's ratio-1 512 norm as SkNormWM<512, 2>.
// Where a bit is off, or the norm launch also carries other rows, the production launch runs unchanged.
unsigned mt_sknorm = 15; // default 15 (bits 1, 2, 4, 8) since tg93 (+3.3-3.5 % guessing); =0: off
// OWN_MT_SKNORM_MIN / _MAX: only in blocks of min .. max tokens. MAX limits bits 1, 2 and 16 only (bench_skn: these
// per-token norms lose from ~96 tokens, where the production rows fill the card better); bits 4 and 8 win at every
// block size measured (to 256 tokens) and take only MIN
unsigned mt_sknorm_min = 1, mt_sknorm_max = 64;
bool skn_on(unsigned bit) const {
    const bool capped = (bit & (1u | 2u | 16u)) != 0;
    return (mt_sknorm & bit) && mt_small && (unsigned)mt_n >= mt_sknorm_min &&
           (!capped || (unsigned)mt_n <= mt_sknorm_max);
}
// OWN_MT_SKNORM bit 1: a block's 5,120 norm (x -> y, token strides xs / ys) as SkNormWM<5120, 16>; false: not taken
// (the caller runs the production rows)
bool skn_norm5(int c, const float *x, const float *w, float *y, size_t xs, size_t ys) {
    if (!skn_on(1) || g.h != 5120 || !al16(x) || !al16(w) || !al16(y) || x == y || xs % 4 || ys % 4) return false;
    launch_wgl<32>(c, (size_t)mt_n, 512, ops41sycl::SkNormWM<5120, 16>{(unsigned)mt_n, xs, ys}, x, w, y);
    return true;
}
// OWN_MT_HCPP (skn-1, default on since tg93, =0: off; the same values): the block's HcPostPrePM launches as HcPostPrePMG (the item
// index split by work-group instead of a 64-bit division of the global id)
bool mt_hcpp = true;
template <typename... A> void hcpp_launch(int c, const ops41sycl::HcPostPrePM<Act> &k, A... args) {
    if (mt_hcpp && k.h % 64 == 0) launch(c, (size_t)k.m * (size_t)k.h, 64, ops41sycl::HcPostPrePMG<Act>{k}, args...);
    else launch(c, (size_t)k.m * (size_t)k.h, 64, k, args...);
}
// ---- the check path's fixed cost (ckpath-1, 2026-11-11; every switch off by default, each a bit-identical form)
bool ck1 = true;          // OWN_CK1 (default on since tg90; =0: off): a check of the anchor alone (no guesses) runs as the one-token step (tpm_card_step1)
unsigned mt_ride_min = 0; // OWN_MT_RIDE_MIN=m: OWN_MT_RIDE only in blocks of at least m tokens (smaller: dots in the norms' launches)
bool mt_kvpair = true;    // OWN_MT_KVPAIR (default on since tg90 for blocks <= OWN_MT_MS_MAX; =0: off): q_a's and kv's rows in one launch (gemv_pair_m; the one-token path's pair)
bool mt_fin_qb = true;    // OWN_MT_FIN_QB (default on since tg90 for blocks <= OWN_MT_MS_MAX; =0: off): the attention mix's finish rides in q_b's launch (the one-token path's place)
unsigned mt_ms_max = 16;  // OWN_MT_MS_MAX=m: OWN_MT_KVPAIR / OWN_MT_FIN_QB only in blocks of at most m tokens (tg90: with OWN_MT_WS
                          // they slowed the 3K read at 64 / 256 from 416 / 397 to 390 / 373 tok/s; checks gained ~0.5 %)
unsigned mt_eu_min = 0;   // OWN_MT_EU_MIN=m: OWN_MT_EU only in blocks of at least m tokens (smaller: slot-major rows)
// ---- rux-1 (2026-11-11; off by default, a bit-identical form): row-tiled expert-major routed rows in prompt blocks
// (ops41sycl::RoutedUT, kernels/sycl_v41_routed_rux.hpp: each x load feeds R rows of one expert; the same sums in the
// same order per (slot, row) as RoutedU3 / RoutedU). OWN_MT_RUX=1 (with OWN_MT_EU): blocks of at least OWN_MT_RUX_MIN
// tokens (16) run the RUX selectors (RoutedIQ*SUX) in place of RoutedIQ*SU; OWN_MT_RUX_CAP=c (0: off) lowers those
// blocks' group cap to c (the groups change, no output does: a slot's sum does not depend on its group).
// default since tp97 (tg96b: 3K read 472 -> 497 tok/s): OWN_MT_RUX=1, OWN_MT_RUX_CAP=6 (OWN_MT_RUX=0: off)
bool mt_rux = true;
unsigned mt_rux_min = 16, mt_rux_cap = 6;
// rux4-1 (2026-11-13; off by default, bit-identical): OWN_RUX4=1 runs the OWN_MT_RUX blocks' cap-6 routed launches
// on the pipelined RoutedUP (ops41sycl::RoutedIQ*SUP, kernels/sycl_v41_routed_rux4.hpp: each sub-block's grid gathers
// first, then the values, then the multiply-adds; per format 2-row tiles at 128 registers or 4-row tiles at 256 with
// slot i + 1's x read before slot i's products and 64 work-groups (Rux4Pick); per (slot, row) the same sums in the
// same order as RoutedIQ*SUX). Bench (card 2, 256-token blocks): -5 .. -18 % per launch, -270 ms of card 2's routed
// time per 3K read; /home/steve/dsv41-work/rux4/README.md. Formats without a pick (Rux4Pick R = 0) keep RoutedIQ*SUX.
bool rux4 = true; // OWN_RUX4 (rux4-1): default on since tp109; false = the tp108 prompt routed forms
// rux5-1 (2026-11-13; off by default, bit-identical): OWN_RUX5=1 runs the one-token routed launches (routed_pair /
// routed_gemv, no extra rows) and the checks' cap-6 expert-major routed launches (blocks of 2-6 tokens below
// OWN_MT_RUX_MIN) on RoutedUQ (ops41sycl::Rux5Q1 / Rux5QK, kernels/sycl_v41_routed_rux5.hpp: rux4's gathers-first
// form, one-token through the slot ids). Formats without a pick (R = 0) keep today's kernels;
// /home/steve/dsv41-work/rux5/README.md.
bool rux5 = true; // OWN_RUX5 (rux5-1): default on since tp110 (tg109: checks -0.3..-0.5 ms, guessing +2-3 %); false = the tp109 forms
// rux6-1 (2026-11-13; off by default, bit-identical): OWN_RUX6=1 runs the OWN_MT_RUX blocks' cap-6 routed launches of
// the formats with a rux6 pick (ops41sycl::Rux6Pick) on RoutedUX (Rux6Q, kernels/sycl_v41_routed_rux6.hpp): rux4's pick
// (the same code: tiles, decode, x reads, products, reduction and stores) plus prefetches of the x blocks ahead of use
// (gate + up pairs: one sub-group per slot, the sub-group block prefetch into L1, 4 blocks ahead; downs: the SYCL
// prefetch extension (L3), 1-2 blocks ahead). A prefetch moves no value into a register: every output float is the
// pick's. Formats without a rux6 pick (IQ2_XXS gate + up) keep rux4's / today's kernels;
// /home/steve/dsv41-work/rux6/README.md.
bool rux6 = true; // OWN_RUX6 (rux6-1): default on since tp112 (rx6ab: 3K read -2 %, exact); false = rux4's picks without prefetches
// rux7-1 (2026-11-13; off by default, bit-identical): OWN_RUX7 bit 1 runs layer 0's Q2_K routed down rows (GGUF layout, not
// packed) in the OWN_MT_RUX blocks (>= OWN_MT_RUX_MIN tokens, cap-6 groups) on the layer's expert groups (ops41sycl::Rux7Q2K =
// RoutedQ2KG, kernels/sycl_v41_routed_rux7.hpp: each row block read and its values formed once per group, every slot's x
// block read once for the tile's rows) instead of RoutedQ2KF (one sub-group per slot and row). Per (slot, row) the same
// values, products and sums in the same order and the same butterfly; /home/steve/dsv41-work/rux7/README.md.
// Bit 2 (with bit 1): the same form without its x prefetch (Rux7Q2KPick<9, 0>; the A/B of the prefetch in the engine).
// rux9-1 (2026-11-17; opt-in, bit-identical by construction, gated by /home/steve/dsv41-work/rux9's bench): OWN_RUX9=v runs
// the OWN_MT_RUX blocks' cap-6 IQ2_S gate + up launches (20 blocks: the biggest prompt expert kernel, ~26 % of card 2's
// routed time) on ops41sycl::RoutedS9 (kernels/sycl_v41_routed_rux9.hpp): 1024-item work-groups, each slot's x blocks
// copied once into local memory (two buffers, one barrier per stage) and read from there by all 64 rows of the job;
// the decode, the products, their order and the reduction are Rux6Q's. v = 1 A1 (2 rows, E 4), 2 A1w (+ rows ahead),
// 3 A3 (next slot's x read early), 4 B1 (1 row per sub-group); 0 = Rux6Q
unsigned rux9 = 0;
unsigned rux9_ty = 1; // OWN_RUX9_TY (rux9-2): the gate + up types on RoutedS9 by bit: 1 IQ2_S, 2 IQ2_XXS, 4 IQ1_S
unsigned rux7 = 1; // OWN_RUX7 (rux7-1): bit 1 = the Q2_K down form above (+ bit 2: no x prefetch); default 1 since tp113 (rux7 ab1: 3K -0.9 %, 10K -1.5 %, exact); 0 = tp112
// OWN_U3_NOPAIR (xperm-4, 2026-11-12; default 1 since tp106; a bit-identical form): IQ2_XXS / IQ2_XS expert-major blocks on the
// MT 6 kernels with fewer than RoutedU3::PAIR_NSL slots (16 tokens: the checks) run RoutedU3 without the row-pair code.
// Below PAIR_NSL the pair branch never runs (npair = 0, every row through the single-row job), so the sums are the
// same; compiled in, the unused pair code costs IQ2_XXS gate+up 1.4-2.1 %, IQ2_XS down 1.5-2.1 %, IQ2_XXS down
// 1.0-1.6 % per launch (card 5, M 2-6; xperm/README-ledger.txt section 11 A).
bool u3_nopair = true; // default on since tp106 (tg105: identical, faster checks)
bool ring_one = true;     // OWN_RING_ONE (default on since tg90; =0: off): commit_pending's ring moves in one launch (RingCommitN)
bool dr_nowait = true;    // OWN_DR_NOWAIT (default on since tg90; =0: off): the draft step's embed does not wait for the card (no host buffer to protect)
// ---- draft-head-1 (2026-11-11; DR_ANCHOR_ARG and DR_WS on by default since tg91, the rest off; the draft only proposes, the check decides)
unsigned dr_tgw = 0;      // OWN_DR_TGW=g (1..6): the draft step's plain dense rows (stages + head) in token groups of g, no row blocks
bool dr_anchor_arg = true;  // OWN_DR_ANCHOR_ARG (default on since tg91; =0: off): the Markov chain's row 0 takes the anchor as a kernel argument (no host copy)
bool dr_ws = true;        // OWN_DR_WS (default on since tg91; =0: off): OWN_MT_WS's weight-stationary forms (WsTab) in the draft's steps too (same sums)
private:
bool ck1_run = false;     // decode_verify_tp -> tpm_card_step: this check is one token and OWN_CK1 is on
bool vck1 = false;        // the checked block ran as a one-token step (commit_block: nothing staged)
// xchg for a block: the stores by XchgPushM, then XchgP without slots for the release, flags and wait
uint32_t xchg_m(int c, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1, int mode, int part) {
    return xchg(c,off,stride,nslot,r0,r1,mode,0,part);
}
// OWN_MT_DSPLIT: the cards' tokens [t0[d], t1[d]) of a block of M, consecutive in card order, by integer weights:
// OWN_MT_DSPLIT_WA / _WF if set, else for the attention mix (fa) 4 on the cards with fewer heads than the most in
// layout h (their attention ends earlier, so their larger share fills the wait before the output-a pull) and 1 on
// the others, for the FFN mix 1 on every card. Host arithmetic of (M, layout, options) only: the same on every card.
void ds_split(unsigned M, bool fa, const HeadLay &h, unsigned *t0, unsigned *t1) const {
    const int *ow = fa ? o.dsplit_wa : o.dsplit_wf;
    long w[TILES] = {}, W = 0;
    bool set = false;
    int hmax = 0;
    for (int d = 0; d < o.tp; ++d) set |= ow[d] > 0, hmax = std::max(hmax, h.hq1[d] - h.hq0[d]);
    for (int d = 0; d < o.tp; ++d) W += w[d] = set ? std::max(ow[d], 0) : fa && h.hq1[d] - h.hq0[d] < hmax ? 4 : 1;
    long cw = 0;
    unsigned prev = 0;
    for (int d = 0; d < 6; ++d) {
        t0[d] = t1[d] = 0;
        if (d >= o.tp) continue;
        cw += w[d];
        const unsigned e = d == o.tp - 1 ? M : (unsigned)std::min<long>(M, ((long)M * cw + W / 2) / W);
        t0[d] = prev;
        t1[d] = prev = std::max(prev, e);
    }
}
// OWN_MT_DSPLIT in a block of M tokens: both pulls are XchgPull exchanges (use_pull: the same on every card)
bool ds_on(unsigned M) const {
    return o.mt_dsplit && mt_small && o.tp > 1 && M >= mt_dsplit_min && M <= (unsigned)MTX && use_pull(xp_oa_m(M), M) &&
           use_pull(XP_ACT, 7u * M);
}
// OWN_MT_DSPLIT: card c's next pull exchange also gathers every card's tokens [t0[d], t1[d]) of the partial region
// at arena offset off (25 * HC_SEG doubles = 50 * HC_SEG floats per token, one slot)
void ds_arm(int c, unsigned off, const unsigned *t0, const unsigned *t1) {
    XR2 &r = xr2[c];
    r.on = true, r.off = off, r.stride = 0, r.nslot = 1;
    for (int d = 0; d < 6; ++d) r.c0[d] = t0[d] * 50u * (unsigned)HC_SEG, r.c1[d] = t1[d] * 50u * (unsigned)HC_SEG;
}
// xchg's pull exchange with xr2[c] as XchgPull2's second region (x, nv: as xchg built them); clears xr2[c]
uint32_t xchg_pull2(int c, const ops41sycl::XchgPull &x, size_t nv, int mode, int part, float *const *P) {
    const XR2 r = xr2[c];
    xr2[c].on = false;
    ops41sycl::XchgPull2 x2{x, r.off, r.stride, r.nslot, {}, {}};
    for (int d = 0; d < 6; ++d) x2.c0[d] = r.c0[d], x2.c1[d] = r.c1[d];
    for (int d = 0; d < o.tp; ++d)
        if (d != c) nv += (size_t)r.nslot * ((r.c1[d] - r.c0[d]) / 4);
    const size_t nwg = mode == 1 ? 1 : std::clamp<size_t>((nv + 511) / 512, 4, 64);
    float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
    uint32_t *err = xerr[c];
    const int xk = xw_arm(c, mode, part, true);
    if (xk >= 0) throw std::runtime_error("OWN_MT_DSPLIT: no OWN_XWAIT record form");
    if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)xk, (int8_t)mode};
    if (px_q[c]) { // OWN_PX: on the exchange queue, px_g[c]'s register mode, px_n[c] work-groups
        const size_t nw = mode != 1 && px_n[c] ? px_n[c] : nwg;
        const unsigned gr = px_g[c] ? px_g[c] : o.xpull_grf == 128 ? 128u : 256u;
        const sycl::nd_range<1> xq(nw * 256, 256);
        const sycl::event e = px_submit(c, [&](sycl::handler &hh) {
            if (gr == 256) hh.parallel_for(xq, XPullK256x2{x2, p0, p1, p2, p3, p4, p5, err});
            else hh.parallel_for(xq, XPullK128x2{x2, p0, p1, p2, p3, p4, p5, err});
        });
        kev(c, kname<ops41sycl::XchgPull2>(), e);
        px_note(c, x.seq, 1, mode);
        return x.seq;
    }
    const sycl::nd_range<1> xr(nwg * 256, 256);
    auto e = o.xpull_grf == 128 ? qs[c].parallel_for(xr, XPullK128x2{x2, p0, p1, p2, p3, p4, p5, err})
                                : qs[c].submit([&](sycl::handler &hh) {
                                      hh.parallel_for(xr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                                          x2(it, p0, p1, p2, p3, p4, p5, err);
                                      });
                                  });
    kev(c, kname<ops41sycl::XchgPull2>(), e);
    return x.seq;
}
// ngr work-groups of wg items with SLM floats of local memory each (RoutePM)
template <size_t SLM, typename K, typename... A> void launch_wgs(int c, size_t ngr, size_t wg, K k, A... args) {
    auto e = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(SLM, hh);
        hh.parallel_for(sycl::nd_range<1>(ngr * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            k(it, args..., &lt[0]);
        });
    });
    kev(c, kname<K>(), e);
}

// (every region holds MTA tokens: MTX + the token groups' spare reads, see MTA)
#ifdef OWN_LAB_OWNER146
#include "owner146.inc"
#ifdef OWN_LAB_INDEX147
#include "index147.inc"
#ifdef OWN_LAB_CARRY148
#include "carry148.inc"
#ifdef OWN_LAB_AHEAD152
#include "ahead152.inc"
#endif
#ifdef OWN_LAB_RESIDENT153
#ifdef OWN_LAB_GUARD156
#include "guard156.inc"
#endif
#ifdef OWN_LAB_TOKEN159
#include "token159.inc"
#ifdef OWN_LAB_MHC162
#include "mhc162.inc"
#endif
#endif
#include "resident153.inc"
#endif
#endif
#endif
#endif
size_t mt_arena_floats() const { // the block's exchange regions, after the one-token ones (+ the head outputs)
    const size_t A = mtba_n(); // (MTA; OWN_PX_BIG: 2 x MTX + 8)
    return
#ifdef OWN_LAB_OWNER146
           extra146+
#ifdef OWN_LAB_INDEX147
           extra147+
#endif
#endif
           A * ((size_t)g.ototal + (size_t)g.h + 7 * (size_t)g.mid + 10 * (size_t)g.h) + dr_arena_floats() +
           A * (size_t)g.h + A * obs() + // (obpad-1: the head outputs' stride)
           (o.mt_dsplit ? (o.px_bcs ? 16 : 4) + (size_t)2 * A * 50 * HC_SEG : 0) + // OWN_MT_DSPLIT: xdsA, xdsF (+ alignment)
           (o.idx_split ? 16 + (size_t)8 * 512 * mtb_n() : 0) + // OWN_IDX_SPLIT: the 8 index slots' lists (xidxM, cidxm)
           (o.prt ? 16 + (size_t)2 * prt_rs() : 0); // OWN_PRT: the router's ids and weights (xrtM)
}
void mt_offsets(size_t base) {
    if (base + mt_arena_floats() > (size_t)UINT32_MAX) throw std::runtime_error("multi-token step: arena offsets");
    const unsigned A = (unsigned)mtba_n(); // (MTA; OWN_PX_BIG: 2 x MTX + 8)
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_INDEX147
    base147=unsigned(base+mt_arena_floats()-extra147+15)&~15u;
    base146=base147-extra146;
#else
    base146=unsigned(base+mt_arena_floats()-extra146+15)&~15u;
#endif
    if(base146+n146+plane146>base+mt_arena_floats())throw std::runtime_error("owner extent");
#endif
    xoaM = (unsigned)base;
    xobM = xoaM + A * (unsigned)g.ototal;
    xactM = xobM + A * (unsigned)g.h;
    xengM = xactM + A * 7 * (unsigned)g.mid; // [token][engram layer] rows of 5 * h
    xdrM = (xengM + A * 10 * (unsigned)g.h + 31u) & ~31u; // the draft's argmax rows, 128-byte aligned (draft.inc)
    xfcM = xengM + A * 10 * (unsigned)g.h + (unsigned)dr_arena_floats(); // the draft's feature rows (its own region: dr_inject can follow the
                                               // last layer's exchange on xobM with no exchange in between)
    xhoM = xfcM + A * (unsigned)g.h;           // the head outputs (OWN_TP_HEADS), A tokens of qh * hd
    if (o.mt_dsplit) { // OWN_MT_DSPLIT: the partial regions, 16-byte aligned (doubles; XchgPull's vec4 rows)
        xdsA = (xhoM + A * (unsigned)obs() + 3u) & ~3u;
        if (o.px_bcs) xdsA = (xhoM + A * (unsigned)obs() + 15u) & ~15u; // (OWN_PX_BCS: 64-byte lines)
        xdsF = xdsA + A * 50u * (unsigned)HC_SEG;
    }
    if (o.idx_split) { // OWN_IDX_SPLIT: the 8 index slots' lists (cidxm[c][k] = arena + xidxM + k * 512 * mtb_n()), 64-byte lines
        const unsigned e = o.mt_dsplit ? xdsF + A * 50u * (unsigned)HC_SEG : xhoM + A * (unsigned)obs();
        xidxM = (e + 15u) & ~15u;
    }
    if (o.prt) { // prt-1 (OWN_PRT): the router's ids (6 per token) then weights (6 per token), prt_rs() words each, 64-byte lines
        const unsigned e = o.idx_split    ? xidxM + 8u * 512u * (unsigned)mtb_n()
                           : o.mt_dsplit ? xdsF + A * 50u * (unsigned)HC_SEG
                                         : xhoM + A * (unsigned)obs();
        xrtM = (e + 15u) & ~15u;
    }
}
#include "union37.inc"
// Slot zero uses the original device buffers. Rebind the other three only
// between joined ranges. Keep the 256-token kernel shapes and allocation padding.
sycl::half *input56[TILES]={};
uint8_t *panel56[TILES]={};
void shared_pair56(int c,const std::string &p,const float *x,float *yg,float *yu) {
    const auto gn=p+"ffn_gate_shexp.weight",un=p+"ffn_up_shexp.weight";
#ifdef OWN_LAB_FFN103
    if (shared104 && borrowed95.limit && !active36 && !dr_step && mt_heads && (mt_n==6 || mt_n==8)) {
        const auto &ga=wgt[c].at(gn),&up=wgt[c].at(un);
        if (!ga.packed || !up.packed || !ga.p || !up.p || ga.nrows!=288 || up.nrows!=288 ||
            we(gn).type!=iq3::Type::Q8_0 || we(un).type!=iq3::Type::Q8_0 ||
            we(gn).cols!=5120 || we(un).cols!=5120 || g.h!=5120 || g.mid!=2304 || mt_tg_of(mt_n))
            throw std::runtime_error("shared104 eligibility");
        using D=ops41sycl::DenseRowsM<ops41sycl::GemvQ8P<160,Act>,MTF>;
        using P=ops41sycl::RowsPair<D,D>;
        const unsigned m=unsigned(mt_n);
        const P pair{D{{288,0},static_cast<const uint8_t*>(ga.p),x,5120,yg,2304,m},
                     D{{288,0},static_cast<const uint8_t*>(up.p),x,5120,yu,2304,m}};
        launch_rows<0>(c,pair.n(),0,ops41sycl::RowsP<P>{pair});
        ++hits103[c].shared;
        return;
    }
#endif
    if(!o.shared_mode56 || !active36) {
        gemv_m(c,gn,x,g.h,yg,g.mid);
        gemv_m(c,un,x,g.h,yu,g.mid);
        return;
    }
    if(!o.pipe49 || mt_n!=256 || g.h!=5120 || g.mid!=2304 || !qs[c].is_in_order() || dr_step)
        throw std::runtime_error("shared56 shape");
    auto project=[&](const std::string &name,float *out,bool prep){
        const auto &dp=wgt[c].at(name);
        if(!dp.p || !dp.packed || dp.nrows!=288 || we(name).cols!=5120 || we(name).type!=iq3::Type::Q8_0)
            throw std::runtime_error("shared56 weight");
        auto w=static_cast<const uint8_t*>(dp.p);
#ifdef OWN_LAB_BCS116
        if(fused120()){
            require115(o.shared_mode56==2 && !coop108 && x && yg && yu && yg!=yu,"paired shared");
            constexpr unsigned size=288*160*34;
            auto panel=panel56[c];
            shared56::prepare_panel120(qs[c],w,x,out,input56[c],panel+(prep?0:size),prep);
            if(!prep){
#ifdef OWN_LAB_FLOW172
                flow172::note("@shared",qs[c].parallel_for(sycl::nd_range<1>(256/8*18,8),
                    shared56::Pair118{panel,panel+size,input56[c],yg,yu}));
#else
                qs[c].parallel_for(sycl::nd_range<1>(256/8*18,8),
                    shared56::Pair118{panel,panel+size,input56[c],yg,yu});
#endif
                ++copy115[c].fused;
            }
            return;
        }
#endif
        if (o.shared_mode56==1) {
            using D=ops41sycl::DenseRowsWSC<ops41sycl::WsQ8<160>,8,2,2,1>;
            D rows{{288,0},w,x,5120,out,2304,256,32,4};
            launch_rows<0>(c,rows.n(),0,ops41sycl::RowsP<D>{rows});
        } else shared56::enqueue(qs[c],w,x,out,input56[c],panel56[c],prep,coop108);
    };
    project(gn,yg,true);
    project(un,yu,false);
    ++stats[c].shared56_calls;
}
struct Carry36 {
    act_t *stream = nullptr;
    float *mix = nullptr;
    int32_t *index[5] = {};
    long length[split36::width] = {}, length14[split36::width] = {};
};
Carry36 carry36[TILES][15]{};
unsigned eng110[TILES] = {}; // STEVE-110: L14 Engram visits (one per slot per span)
// Compare after the worker join. The timed pass has no diagnostic readbacks.
bool check110=false;
struct State110 {
    long len;
    uint64_t len2,len3,idx,eng,post;
    bool operator==(const State110 &) const = default;
};
State110 reference110[TILES][16]{}, observed110[TILES][16]{};
unsigned checked110[TILES]{}, post143[TILES]{};
bool ready110=false;
std::vector<float> logits110;
static uint64_t fnv110(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
void diag110_slot(int c) {
    const size_t H = (size_t)g.h, tok = split36::width;
    std::vector<int32_t> list((size_t)512 * tok);
    std::vector<float> eng(tok * 10 * H);
    qs[c].memcpy(list.data(), cidxm[c][2], list.size() * 4).wait_and_throw();
    qs[c].memcpy(eng.data(), xarena[c] + xengM, eng.size() * 4).wait_and_throw();
    uint64_t he = 1469598103934665603ull; // L14's half only: token t's rows at t * 10H + 5H
    for (size_t t = 0; t < tok; ++t) he = fnv110(eng.data() + t * 10 * H + 5 * H, 5 * H * 4, he);
    const unsigned slot=range36.slot;
    if (slot>=16 || slot!=checked110[c]++ || pos!=long(slot*tok))
        throw std::runtime_error("110 unexpected slot");
    auto &dst=o.start110 ? observed110[c][slot] : reference110[c][slot];
    dst={tlen[c][2], fnv110(mlen[c][2],tok*sizeof(long)), fnv110(mlen[c][3],tok*sizeof(long)),
         fnv110(list.data(),list.size()*4), he, 0};
}
// Compare L14 stream and collapse coefficients only after its full FFN.
// S15 ends the prefix here. S14 finishes the slot in the second pass.
void diag143_post(int c) {
    const unsigned slot=range36.slot;
    if(slot>=16 || post143[c]++!=slot || checked110[c]<=slot || pos!=long(slot*split36::width))
        throw std::runtime_error("143 post order");
    auto &dst=o.start110 ? observed110[c][slot] : reference110[c][slot];
    std::vector<act_t> stream(size_t(split36::width)*4*g.h);
    float mix[split36::width*4];
    qs[c].memcpy(stream.data(),strm[c],stream.size()*sizeof(act_t)).wait_and_throw();
    qs[c].memcpy(mix,scm[c][0].cur_pre,sizeof(mix)).wait_and_throw();
    dst.post=fnv110(mix,sizeof(mix),fnv110(stream.data(),stream.size()*sizeof(act_t)));
}
// STEVE-110: does this visit of layer 14 own the L14 Engram rows? Only a grouped [14,15) visit may contain
// layer 14 (the prefix ends at 14). Pass 1 (through the router, Engram gate in phase 0) does; pass 2 does not.
static bool engram110(const split36::Range &r) {
    if (r.begin != 14 || r.end != 15 || (r.pass != 1 && r.pass != 2)) throw std::runtime_error("STEVE-110 L14 visit");
    return r.pass == 1;
}
// First layer of the grouped (layer-major) prompt pass: 14 (STEVE-110), 15 (start70), 20 (resident60), 22.
int first36() const {
#ifdef OWN_LAB_RETAINED168
    if(request115)return retained168::first(request115);
#endif
    return o.start110 ? 14 : o.start70 ? 15 : o.resident60 ? 20 : 22;
}
split36::Range range36{0,0,40};
bool active36 = false;
#include "verify250.inc"
void swap36(int slot) {
#ifdef OWN_LAB_SLOTS157
    if(!span98.limit || borrowed95.limit || o.q4_span46!=16 || !arena83.holds(span98))
        throw std::runtime_error("157 unowned visit");
#endif
    if((slot>=8 && enabled98() && !span98.limit) || slot<0 || slot>=o.q4_span46 || slot>=16) throw std::runtime_error("invalid prompt slot");
    if (range36.pass) {
        for (int c=0;c<o.tp;++c) bind37(c,slot);
    } else if (o.q4_split36>=3) {
        for (int c=0;c<o.tp;++c) {
            const auto &u=un37[c];
            if (u.bound || u.next || u.live) throw std::runtime_error("E2b slot zero still in use");
        }
    }
    if (!slot) return;
    for (int c=0; c<o.tp; ++c) {
        auto &v=carry36[c][slot-1];
        std::swap(strm[c],v.stream);
        float *old=scm[c][0].cur_pre;
        for (int t=0; t<split36::width; ++t) {
            scm[c][t].cur_pre=v.mix+4*t;
            std::swap(mlen[c][3][t],v.length[t]);
            if (o.start70) std::swap(mlen[c][2][t],v.length14[t]);
#ifdef OWN_LAB_RETAINED168
            if(first36()<=9) {
                for(unsigned si=0;si<2;++si)
                    std::swap(mlen[c][si][t],hold168[c].len[slot][si][t]);
            }
#endif
        }
        v.mix=old;
        // Slot zero keeps its native lists. Each other slot recycles the
        // first carry list as the corresponding source expires.
#ifdef OWN_LAB_RETAINED168
        const int first=retained168::source(first36(),range36.begin);
#else
        const int first = o.start70 && range36.begin<20 ? 2 : 3;
#endif
        std::swap(cidxm[c][first],v.index[0]);
        for (int k=1; k<5; ++k) std::swap(cidxm[c][3+k],v.index[k]);
    }
}
void mt_alloc(int c) {
    if(o.shared_mode56==2 || lab108()) {
        input56[c]=reinterpret_cast<sycl::half*>(dalloc<uint32_t>(c,256*5120,false));
        // Each in-order compute queue keeps two non-overlapping packed panels.
#ifdef OWN_LAB_BCS116
        panel56[c]=dalloc<uint8_t>(c,2*288*160*34,false);
#else
        panel56[c]=dalloc<uint8_t>(c,288*160*34,false);
#endif
    }
    // per-token buffers of MTA tokens (token t at t * n; tokens >= MTX only take token groups' spare reads)
    const size_t TB = (size_t)mtb_n(), TA = mtba_n(); // (MTX, MTA; OWN_PX_BIG: 2 x MTX, + 8)
    auto md = [&](size_t n) { return dalloc<act_t>(c, n * TA); };
    auto mf = [&](size_t n) { return dalloc<float>(c, n * TA); };
    const size_t H = g.h, Q = obs(), nm = (size_t)(tm1[c] - tm0[c]), nd = (size_t)(td1[c] - td0[c]);
    act_t *x = md(H), *xn = md(H), *qa = md(g.qrank), *qn = md(g.qrank), *q = md(Q), *kv = md(g.hd), *kvn = md(g.hd);
    act_t *qi = md(32 * 128), *wv = md(32);
    // (idxrows-1: SR rows, half A's region rows [0, R), half B's [R, 2R); else TB rows, token t at row t)
#ifdef OWN_LAB_CARRY148
    if(ixr_rows() || o.px || !o.idx_cand || o.idx_split || TB!=256 ||
       max_seq<131072 || size_t(max_seq)+64>16*row148)throw std::runtime_error("148 allocation");
    const size_t XR=0, SR=use148rows;
#else
    const size_t XR = ixr_rows(), SR = XR ? (o.px ? 2 : 1) * XR : TB;
#endif
    const size_t SRS = XR && o.idx_rows >= 2 ? XR : SR; // idxrows-2: one score region for both halves
#ifdef OWN_LAB_SCRATCH154
    if(size_t(max_seq)+64!=native154 || SRS!=32)throw std::runtime_error("154 allocation");
#ifdef OWN_LAB_GUARD156
    allocate156(c);
#endif
    float *score=allocate154<float>(c,0,score154);
#else
    float *score = dalloc<float>(c, ((size_t)max_seq + 64) * SRS); // (index scores: only t < mt is read)
#endif
    int64_t *lens = dalloc<int64_t>(c, TB);
    // (OWN_PRT: ids and weights in the arena, where the peers' shares land; token t at 6 t as before)
    float *router = mf(g.experts), *prob = o.prt ? xarena[c] + xrtM + prt_rs() : mf(6);
    uint32_t *ids = o.prt ? (uint32_t *)(xarena[c] + xrtM) : dalloc<uint32_t>(c, 6 * TB);
    act_t *expg = md(6 * nm), *expu = md(6 * nm), *expd = md(6 * nd), *shg = md(g.mid), *shu = md(g.mid), *shd = md(H);
    float *of = mf(Q), *attn_w = mf((size_t)g.qh * 640);
    // (split attention groups: the head outputs in the arena, where the partner card reads them)
    act_t *obuf = any_split() ? (act_t *)(xarena[c] + xhoM) : md(Q), *cw = md(g.hd), *scg = md(g.hd), *latent = md(g.hd), *kk = md(128);
    float *pa = mf(4), *qa4 = mf(4), *ca = mf(16), *pf = mf(4), *qf = mf(4), *cf = mf(16), *cur = mf(4);
    double *d25 = dalloc<double>(c, (size_t)25 * HC_SEG * TB);
    float *rs = mf(g.experts), *rsb = mf(g.experts);
    int32_t *cat = dalloc<int32_t>(c, (size_t)640 * TB), *widx = dalloc<int32_t>(c, (size_t)128 * TB);
    act_t *old = md(4 * H);
#ifdef OWN_LAB_SCRATCH154
    uint8_t *cand=allocate154<uint8_t>(c,1,marks154);
#elif defined(OWN_LAB_CARRY148)
    uint8_t *cand=dalloc<uint8_t>(c,16*use148rows*row148);
#else
    uint8_t *cand = dalloc<uint8_t>(c, ((size_t)max_seq + 64) * SR);
#endif
    ixr_R = (unsigned)XR, ixr_on = XR != 0, ixr_shared = SRS != SR, ixr_score[c] = score, ixr_cand[c] = cand;
    if (c == 0 && XR)
        std::fprintf(stderr, "OWN_IDX_ROWS=%u: block index score rows per card %zu, candidate rows %zu (2 x %zu) of %zu: %.2f GiB "
                             "less per card\n", o.idx_rows, SRS, SR, XR, TB,
                     (double)((TB - SRS) * ((size_t)max_seq + 64) * 4 + (TB - SR) * ((size_t)max_seq + 64)) / (1u << 30));
#ifdef OWN_LAB_CARRY148
    blm[c]=dalloc<int32_t>(c,block148*16*use148rows);
#else
    if (o.idx_cand) blm[c] = dalloc<int32_t>(c, (size_t)(2048 + 64) * TB);
#endif
    // (score2m: one row of max_seq + 64 per token, as score; it was mf(... * MTX), i.e. MTX rows per token)
    if (o.idx_cand == 2) { score2m[c] = dalloc<float>(c, ((size_t)max_seq + 64) * TB); list2m[c] = dalloc<int32_t>(c, (size_t)512 * TB); }
    strm[c] = md(4 * H);
#ifdef OWN_LAB_SLOTS157
    if(!enabled98() || !lab108() || !o.q4_split36 || o.q4_span46!=8 || !o.pipe49 ||
       !o.start70 || o.tp!=8 || TB!=256 || TA!=264 || H!=5120)
        throw std::runtime_error("157 static profile required");
#else
    if (o.q4_split36) for(int i=0;i<o.q4_span46-1;++i) {
        auto &v=carry36[c][i];
        v.stream=md(4*H);
        v.mix=mf(4);
        for (auto &ix:v.index) ix=dalloc<int32_t>(c,512*TB);
    }
#endif
    scm[c].assign(TB, Scratch{});
    for (int t = 0; t < (int)TB; ++t) {
        Scratch s = sc[c]; // kv_state, score_state, warm, eng_rows, kvbuf stay the card's own
        s.x = x + t * H; s.xn = xn + t * H;
        s.qa = qa + (size_t)t * g.qrank; s.qn = qn + (size_t)t * g.qrank; s.q = q + t * Q;
        s.kv = kv + (size_t)t * g.hd; s.kvn = kvn + (size_t)t * g.hd;
        s.qi = qi + (size_t)t * 4096; s.wv = wv + (size_t)t * 32;
#ifdef OWN_LAB_SCRATCH154
        s.score=t<8 ? score+size_t(t)*native154 : nullptr;
        s.lens=lens+t;
#else
        s.score = (size_t)t < SRS ? score + (size_t)t * ((size_t)max_seq + 64) : nullptr; s.lens = lens + t; // (idxrows-1/2: tpm_index's regions)
#endif
        s.router = router + (size_t)t * g.experts; s.ids = ids + 6 * t; s.prob = prob + 6 * t;
        s.expg = expg + t * 6 * nm; s.expu = expu + t * 6 * nm; s.expd = expd + t * 6 * nd;
        s.shg = shg + (size_t)t * g.mid; s.shu = shu + (size_t)t * g.mid; s.shd = shd + t * H;
        s.of = of + t * Q; s.attn_w = attn_w + (size_t)t * g.qh * 640; s.obuf = obuf + t * Q;
        s.cw = cw + (size_t)t * g.hd; s.scg = scg + (size_t)t * g.hd; s.latent = latent + (size_t)t * g.hd;
        s.kk = kk + (size_t)t * 128;
        s.pre_a = pa + 4 * t; s.post_a = qa4 + 4 * t; s.comb_a = ca + 16 * t;
        s.pre_f = pf + 4 * t; s.post_f = qf + 4 * t; s.comb_f = cf + 16 * t; s.cur_pre = cur + 4 * t;
        s.d25 = d25 + (size_t)t * 25 * HC_SEG;
        s.rs = rs + (size_t)t * g.experts; s.rsb = rsb + (size_t)t * g.experts;
        s.idxs_cat = cat + (size_t)t * 640; s.widx = widx + (size_t)t * 128;
        s.old = old + t * 4 * H;
#ifdef OWN_LAB_SCRATCH154
        s.cand=t<8 ? cand+size_t(t)*native154 : nullptr;
#else
        s.cand = (size_t)t < SR ? cand + (size_t)t * ((size_t)max_seq + 64) : nullptr;
#endif
        s.oa = xarena[c] + xoaM + (size_t)t * g.ototal;
        s.ob = xarena[c] + xobM + (size_t)t * H;
        s.act = xarena[c] + xactM + (size_t)t * 7 * g.mid;
        s.sha = s.act + (size_t)6 * g.mid;
        scm[c][t] = s;
    }
    for (int li = 0; li < 2; ++li) {
        tengm[c][li] = dalloc<act_t>(c, (size_t)24 * g.engram_dim * TA); // (engram_kv rows' input: MTA)
        if (!o.eng_dev) h_engm[c][li].resize((size_t)24 * g.engram_dim * TB); // hostmem-1: read only without eng_dev (144 MiB)
        if (o.eng_dev) {
            tengrm[c][li] = dalloc<uint8_t>(c, (size_t)24 * 264 * TB);
            h_engrm[c][li].resize((size_t)24 * 264 * TB);
        }
    }
    for (int k = 0; k < 8; ++k) // (OWN_IDX_SPLIT: in the arena, where the peers' shares land)
        cidxm[c][k] = o.idx_split ? (int32_t *)(xarena[c] + xidxM + (size_t)k * 512 * TB) : dalloc<int32_t>(c, (size_t)512 * TB);
    lensd[c] = dalloc<int>(c, (size_t)LSL * MTX); // privmem-1: the index kernels' per-token tables
    if (o.idx_split_check) { // OWN_IDX_SPLIT_CHECK: the full index's lists, the card's own q / proj rows
        ixl2[c] = dalloc<int32_t>(c, (size_t)512 * TB);
        ixq2[c] = dalloc<act_t>(c, (size_t)4096 * TB);
        ixw2[c] = dalloc<act_t>(c, (size_t)32 * TB);
    }
    egrp[c] = dalloc<uint32_t>(c, ops41sycl::RUGrp::WORDS);
    if (o.px) px_egrp[c][1] = dalloc<uint32_t>(c, ops41sycl::RUGrp::WORDS); // OWN_PX: half B's expert groups
    if (o.skip39_check) { // skip39-1 check: the shadow rows of up to S39_WIN tokens (+ 8: the dense forms' spare reads)
        const size_t ST = (size_t)S39_WIN + 8;
        s39_xn[c] = dalloc<act_t>(c, ST * H);
        s39_kv[c] = dalloc<act_t>(c, ST * g.hd);
        s39_kvn[c] = dalloc<act_t>(c, ST * g.hd);
        s39_ring[c] = dalloc<uint16_t>(c, (size_t)S39_WIN * g.hd);
        s39_bad[c] = dalloc<uint32_t>(c, 4); // (zeroed)
    }
    if (o.dspark) dr_alloc(c);
    for (int k = 0; k < 3; ++k) {
        pkv[c][k] = dalloc<float>(c, (size_t)(MTX + 1) * g.hd);
        psc[c][k] = dalloc<float>(c, (size_t)(MTX + 1) * g.hd);
    }
    if (o.head) {
        const int nl = tv1[c] - tv0[c], G = (nl + AM_CH - 1) / AM_CH;
#ifdef OWN_LAB_HEAD236
        tlogm[c] = dalloc<float>(c, (size_t)nl * limit236 + pad236);
        tamvm[c] = dalloc<float>(c, (size_t)G * limit236 + pad236);
        tamim[c] = dalloc<int32_t>(c, (size_t)G * limit236 + pad236);
        h_amvm[c].resize((size_t)G * limit236);
        h_amim[c].resize((size_t)G * limit236);
        qs[c].memset(tlogm[c]+nl*limit236,0xd6,pad236*sizeof(float));
        qs[c].memset(tamvm[c]+G*limit236,0xd6,pad236*sizeof(float));
        qs[c].memset(tamim[c]+G*limit236,0xd6,pad236*sizeof(int32_t)).wait_and_throw();
#else
        tlogm[c] = dalloc<float>(c, (size_t)nl * MTX);
        tamvm[c] = dalloc<float>(c, (size_t)G * MTX);
        tamim[c] = dalloc<int32_t>(c, (size_t)G * MTX);
        h_amvm[c].resize((size_t)G * MTX);
        h_amim[c].resize((size_t)G * MTX);
#endif
    }
}
void tok_set(int c, int t) { // (OWN_PX: t counts from the running half's first token, px_tok; strm[c] is the half's)
    sc[c] = scm[c][px_tok + t];
    streams[c] = strm[c] + (size_t)t * 4 * g.h;
    tokoff[c] = px_tok + t;
}
void tok_end(int c) {
    sc[c] = sc_keep[c];
    streams[c] = streams_keep[c];
    tokoff[c] = 0;
}

// ---- weight rows for all tokens (rowm) ------------------------------------
// y + t * ys = rows of the matrix (this card's slice when split) . (x + t * xs), t < mt_n
// rider: other rows in the same launch, first (OWN_MT_RIDE: the stream mix's double dot rows behind a matrix)
// OWN_MT_W16's forms for blocks of 9-16 tokens (and larger blocks, as 16), from tools/bench/bench_dense_m16.cpp (round18 d1/d3/d4, one 230 W
// card, 16 tokens, cold, bitwise, us per launch at a 12-head card's shapes, engine form -> this one):
//   Q8_0 5120 columns (1792 rows) G4 80.4 -> G8 R2 70.3-70.8; 8192 (output-b, 864) G4 67.0-67.6 ->
//   G8 R2 52.7-52.9; 2304 (shared down, 864) G4 26.6-26.8 -> G4 R2 23.8-24.0; 4096 (output-a, 768) G4 37.1-37.3
//   -> G2 R4 34.3-34.4; 1280 (q_b) keeps G4 R4 (from 4,096 rows).
//   Q6_K 5120 (1792 rows) G4 144.5 -> G4 R2 89.6; 4096 (768) G4 72.0 -> G4 R2 39.7; 8192 (864) G4 77.9 -> G4 R2
//   75.5; 1280 (q_b, 6144) G4 R4 114.8 -> G4 107.0.
// In the engine (p78, OWN_GPROF=2 on cards 2 and 4, the 3K document, per launch off -> on) Q8_0's 5120-column rows
// lost: q_a with the stream mix's dot rows in its launch 107.9 -> 121.4 us, kv alone 22.0 -> 24.4 (fewer rows than
// the bench's 1792: groups of 8 with 2-row blocks leave the card under-filled), and output-a's 4096 columns 28.2 ->
// 30.4 (the engine's launches hold fewer rows than the bench's 768); those keep the general rules. Kept: Q8_0
// output-b 61.0 -> 49.0, shared down 25.6 -> 24.0 (card 4), Q6_K q_a with the dot rows 140.0 -> 122.0, output-a
// 42.3 -> 30.5, output-b 71.9 -> 65.4, q_b 112.0 -> 105.8.
// Other column counts (the engram rows, 6144), formats, matrices of > 8,192 rows on the card (the head) and the
// draft's steps keep the general rules. w16_r == 1: no row blocks.
template <typename DK> static constexpr unsigned w16_g() {
    constexpr unsigned n = ops41sycl::dense_cols_v<DK>;
    if constexpr (ops41sycl::is_q6kp_v<DK>) return n == 1280 || n == 4096 || n == 5120 || n == 8192 ? 4 : 0;
    else return n == 8192 ? 8 : n == 2304 ? 4 : 0;
}
template <typename DK> static constexpr unsigned w16_r() {
    constexpr unsigned n = ops41sycl::dense_cols_v<DK>;
    if constexpr (ops41sycl::is_q6kp_v<DK>) return n == 1280 ? 1 : 2;
    else return 2;
}
template <typename DK, typename RD = ops41sycl::NoRows>
void dense_m(int c, DK dk, const void *w, const act_t *x, size_t xs, act_t *y, size_t ys, unsigned mt = 0,
             const RD &rider = {}) {
    if (!mt) mt = (unsigned)mt_n;
#ifdef OWN_LAB_ROWS250
    const bool candidate250=measured250<DK,RD>(c,dk,xs,ys,mt);
#endif
    auto go = [&](const auto &d) {
        using D = std::decay_t<decltype(d)>;
#ifdef OWN_LAB_ROWS250
        if constexpr(rank250<DK>()>=0 && std::is_same_v<RD,ops41sycl::NoRows> &&
                     std::is_same_v<D,ops41sycl::DenseRowsM<DK,16>>) {
            if(candidate250 && switch250(c,d))return;
        }
#endif
#ifdef OWN_LAB_ATTN246
        // Same rows, weight format, dot products and existing launch path.
        // Narrow to the two measured non-grouped shapes, including original
        // form, token count and both pitches. No draft or exchange riders.
        using Q246=ops41sycl::DenseRowsWSC<ops41sycl::WsQ8<40>,16,2,2,0>;
        using O246=ops41sycl::DenseRowsWS<ops41sycl::WsQ8<256>,3,2,2,0,15>;
        if constexpr (std::is_same_v<RD,ops41sycl::NoRows> &&
                      (std::is_same_v<D,Q246> || std::is_same_v<D,O246>)) {
            constexpr bool qb=std::is_same_v<D,Q246>;
            if ((active36 || partial170) && !dr_step && !xt[c].on && o.tp==8 &&
                (mt==128 || mt==256) && !d.k.xn && d.k.rows==(qb?4096u:640u) &&
                xs==(qb?1280u:8192u) && ys==(qb?32768u:5120u)) {
                const bool apply=(att246 & (qb?2u:1u))!=0;
                bool base246=true;
                if constexpr(qb)base246=d.cg==2;
                if(base246 && apply && measuring246.load(std::memory_order_relaxed))++usage246[c].cases[qb][mt==256];
                if (base246 && apply) {
                    if constexpr(qb) {
                        auto k=d;
                        k.cg=4;
                        return launch_dense(c,k);
                    } else {
                        using K=ops41sycl::DenseRowsWSC<ops41sycl::WsQ8<256>,16,2,2,0>;
                        const K k{d.k,d.w,d.x,d.xs,d.y,d.ys,mt,mt/16,2};
                        return launch_dense(c,k);
                    }
                }
            }
        }
#endif
#ifdef OWN_LAB_KV129
        // Match only the measured G8 launch on a complete prompt block.
        using Base129 = ops41sycl::DenseRowsG<ops41sycl::GemvQ8P<192, ops41sycl::ActF32>, 8>;
        if constexpr (std::is_same_v<RD, ops41sycl::NoRows> && std::is_same_v<D, Base129>) {
            if (active36 && !dr_step && mt==256 && d.k.rows==3200 && !d.k.xn && xs==6144 && ys==51200 &&
                (x==tengm[c][0] || x==tengm[c][1])) {
                ++kv129[c].calls[x==tengm[c][1]];
#ifdef OWN_LAB_SHORT138
                {
#else
                if (request115!=20) {
#endif
                    using K = ops41sycl::DenseRowsWSC<ops41sycl::WsQ8<192>,8,2,2,1>;
                    const K k{{d.k.rows,0},static_cast<const uint8_t *>(w),x,xs,y,ys,mt,mt/8,32/8};
                    return launch_dense(c,k);
                }
            }
        }
#endif
        if constexpr (std::is_same_v<RD, ops41sycl::NoRows>) launch_dense(c, d);
        else if constexpr (ops41sycl::is_qbm_heavy_v<RD>) qbm_heavy_launch(c, rider, d); // OWN_QB_OFF_M (qb-off-2)
        else if (!ck2_dots<DK>(c, rider, d)) { // (OWN_CK2 bit 2: the router's dot rows as work-groups)
            const ops41sycl::RowsPair<RD, D> rp{rider, d};
            launch_rows<0>(c, rp.n(), 0, ops41sycl::RowsP<ops41sycl::RowsPair<RD, D>>{rp});
        }
    };
    auto split = [&](auto gc) { // token groups of G over sub-groups (DenseRowsG; DenseRowsGR: r rows per sub-group)
        constexpr unsigned G = decltype(gc)::value;
        if constexpr (requires { &DK::template rowgr<G, 2>; }) {
            constexpr unsigned fb = ops41sycl::is_q6kp_v<DK> ? 2u : 1u; // 1: Q8_0 rows, 2: Q6_K rows
            const bool on = (mt_tgr_fmt & fb) && (!dr_step || mt_tgr_draft);
            const unsigned rr = on && mt <= MTX && dk.rows >= mt_tgr_rows ? mt_tgr[mt] : 0;
            if (rr == 2 && dk.xn % 2 == 0)
                return go(ops41sycl::DenseRowsGR<DK, G, 2>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + G - 1) / G});
            if (rr == 4 && dk.xn % 4 == 0)
                return go(ops41sycl::DenseRowsGR<DK, G, 4>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + G - 1) / G});
        }
        go(ops41sycl::DenseRowsG<DK, G>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + G - 1) / G});
    };
    // pace-1 (OWN_MT_PACE, opt-in): the 16-head cards' q_b (8,192 rows) and output-a (2,048 rows, two groups) at checks
    // of 2-6 tokens in persistent, pipelined launches (ops41sycl::pace_rows: the same sums as ws_rows' forms, bit for
    // bit; the attention mix's finish on its own work-group). Not in the draft's steps, not with an exchange tail.
    if constexpr (std::is_same_v<act_t, float> && !ops41sycl::is_qbm_heavy_v<RD>)
        if (((ops41sycl::g_pace_sw & 1u) ? ops41sycl::pace_sw_on(mt) : ops41sycl::g_pace_mask && ops41sycl::pace_on(mt)) &&
            !dr_step && mt_ws && !xt[c].on) // (OWN_MT_SW & 1: the switch-counted table at 2-6 tokens)
            if (ops41sycl::pace_rows<DK>(dk, (const uint8_t *)w, x, xs, y, ys, mt, rider, pace_cu(c),
                                         [&](const auto &k, size_t nwg) {
                                             using K = std::decay_t<decltype(k)>;
                                             auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 512, 512), k);
                                             kev(c, kname<K>(), e);
                                         }))
                return;
    // OWN_MT_WS: the (matrix shape, block size) pairs bench_dense_ws measured faster than the forms below
    // (ops41sycl::WsTab; the same sums per row and token, bit for bit). The draft's steps keep the general rules
    // unless OWN_DR_WS=1 (the same table there: at 5 tokens the draft's q_b rows and its full head).
    if ((dr_step ? dr_ws : mt_ws) && mt <= MTX) {
        // (OWN_QB_OFF_M's QbmHeavy rider: the kind of the rider it carries)
        constexpr unsigned KIND = std::is_same_v<ops41sycl::qbm_base_t<RD>, ops41sycl::NoRows> ? ops41sycl::WS_PLAIN
                                                                                               : ops41sycl::WS_DOTS;
        if (ops41sycl::ws_rows<DK, KIND>(dk, (const uint8_t *)w, x, xs, y, ys, mt, MTA, [&](const auto &d) { go(d); })) return;
    }
    if constexpr (requires { &DK::template rowgr<2, 2>; }) {
        constexpr unsigned WG = w16_g<DK>(), WR = w16_r<DK>();
        if constexpr (WG != 0)
            if (mt_w16 && mt >= 9 && mt <= MTX && !dr_step && dk.rows <= 8192 && (WR == 1 || dk.xn % WR == 0)) {
                if constexpr (WR == 1)
                    return go(ops41sycl::DenseRowsG<DK, WG>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + WG - 1) / WG});
                else
                    return go(ops41sycl::DenseRowsGR<DK, WG, WR>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + WG - 1) / WG});
            }
    }
    if constexpr (std::is_same_v<RD, ops41sycl::NoRows> && requires { &DK::template rowgr<2, 2>; }) {
        // OWN_DR_TGW=g: in a draft step every plain dense launch takes this rule (one read of the rows per g tokens)
        const unsigned gw = dr_step && dr_tgw ? std::min(dr_tgw, 6u)
                            : mt_tgw_rows && dk.rows >= mt_tgw_rows && mt <= MTX ? mt_tgwm[mt] : 0;
        if (gw) { // OWN_MT_TGW_ROWS: the head's token groups, no row blocks
            auto grp = [&](auto gc) {
                constexpr unsigned G = decltype(gc)::value;
                go(ops41sycl::DenseRowsG<DK, G>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + G - 1) / G});
            };
            switch (gw) {
            case 1: return grp(std::integral_constant<unsigned, 1>{});
            case 2: return grp(std::integral_constant<unsigned, 2>{});
            case 3: return grp(std::integral_constant<unsigned, 3>{});
            case 4: return grp(std::integral_constant<unsigned, 4>{});
            case 5: return grp(std::integral_constant<unsigned, 5>{});
            default: return grp(std::integral_constant<unsigned, 6>{});
            }
        }
    }
    const unsigned tg = mt_tg_of(mt);
    if (tg == 1) return split(std::integral_constant<unsigned, 1>{});
    if (tg == 2) return split(std::integral_constant<unsigned, 2>{});
    if (tg == 3) return split(std::integral_constant<unsigned, 3>{});
    if (tg == 4) return split(std::integral_constant<unsigned, 4>{});
    if (mt <= (unsigned)MTF) return go(ops41sycl::DenseRowsM<DK, MTF>{dk, (const uint8_t *)w, x, xs, y, ys, mt});
    // past MTF tokens: DenseRowsM's token groups (rowg<DK::MTG>, the same calls as its rowm chain) on their own
    // sub-groups instead of one after another on one (a DenseRowsM<DK, MTX> would unroll MTX / MTG of them)
    constexpr unsigned GM = DK::MTG;
    go(ops41sycl::DenseRowsG<DK, GM>{dk, (const uint8_t *)w, x, xs, y, ys, mt, (mt + GM - 1) / GM});
}
// the dense token-group size for a block of mt tokens (0: none): OWN_MT_TGM's entry for mt, else OWN_MT_TG for
// blocks of at most OWN_MT_TG_MAX tokens; a block of more than MTF tokens follows that rule as a block of MTF
// does (the runner gives OWN_MT_TGM / OWN_MT_TGR / OWN_MT_TGWM entries past MTF the MTF entry unless set)
unsigned mt_tg_of(unsigned mt) const {
    const unsigned mq = std::min(mt, (unsigned)MTF);
    return mt <= (unsigned)MTX && mt_tgm[mt] ? mt_tgm[mt] : mq <= mt_tg_max && mq > mt_tg ? mt_tg : 0;
}
// (mt: tokens, default the block's; the publish runs its pooled rows only; rider: see dense_m, packed rows only)
// (ra, rb: packed rows only, the card's rows [ra, rb) with y row ra's output; rb == 0: all)
template <typename RD = ops41sycl::NoRows>
void gemv_m(int c, const std::string &wn, const act_t *x, size_t xs, act_t *y, size_t ys, unsigned xn = 0,
            unsigned mt = 0, const RD &rider = {}, unsigned ra = 0, unsigned rb = 0) {
    if (!mt) mt = (unsigned)mt_n;
    const auto &e = we(wn);
    const auto &dp = wgt[c].at(wn);
    if (!dp.packed) { // the generic per-format rows (GemvT's rowm), whole matrix
        if (xn) throw std::runtime_error("multi-token step: grouped unpacked rows " + wn);
        if (rb) throw std::runtime_error("multi-token step: a row range of unpacked rows " + wn);
        if constexpr (!std::is_same_v<RD, ops41sycl::NoRows>) rows_launch(c, rider);
        const unsigned rows = (unsigned)e.rows, cols = (unsigned)e.cols;
        if (o.packed && e.type == iq3::Type::F32 && cols == 5120) // gemv's block-read F32 rows
            return dense_m(c, ops41sycl::GemvF32P<160, Act>{rows}, wp(c, wn), x, xs, y, ys, mt, ops41sycl::NoRows{});
        if (bf16_h16(e, wp(c, wn))) // gemv's block-read BF16 rows, every token in the dense token groups
            return h16_rows(cols, rows, [&](auto dk) { dense_m(c, dk, wp(c, wn), x, xs, y, ys, mt, ops41sycl::NoRows{}); });
        auto tgu = [&](auto ty, auto gc) { // OWN_MT_TGU: tokens in groups over sub-groups
            constexpr iq3::Type TY = decltype(ty)::value;
            constexpr unsigned G = decltype(gc)::value;
            const unsigned ng = (mt + G - 1) / G;
            launch_sg(c, (size_t)rows * ng, ops41sycl::GemvTMG<TY, Act, G>{{rows, cols, false}, xs, ys, mt, ng},
                      (const uint8_t *)wp(c, wn), x, (void *)y);
        };
        switch (e.type) {
#define X(TY)                                                                                            \
    case iq3::Type::TY:                                                                                    \
        if (mt_tgu == 1) return tgu(std::integral_constant<iq3::Type, iq3::Type::TY>{}, std::integral_constant<unsigned, 1>{}); \
        if (mt_tgu == 2) return tgu(std::integral_constant<iq3::Type, iq3::Type::TY>{}, std::integral_constant<unsigned, 2>{}); \
        if (mt_tgu == 3) return tgu(std::integral_constant<iq3::Type, iq3::Type::TY>{}, std::integral_constant<unsigned, 3>{}); \
        if (mt > (unsigned)MTF) /* GemvTM's rowg<MTG> groups on their own sub-groups (as dense_m) */     \
            return tgu(std::integral_constant<iq3::Type, iq3::Type::TY>{},                                 \
                       std::integral_constant<unsigned, ops41sycl::GemvT<iq3::Type::TY, Act>::MTG>{});     \
        launch_sg(c, rows, ops41sycl::GemvTM<iq3::Type::TY, Act, MTF>{{rows, cols, false}, xs, ys, mt}, \
                  (const uint8_t *)wp(c, wn), x, (void *)y);                                               \
        return;
            X(F32) X(BF16) X(Q8_0)
#undef X
        default: throw std::runtime_error("multi-token step: no unpacked rows form for " + wn);
        }
    }
    const unsigned cols = (unsigned)e.cols;
    if (!rb) rb = dp.nrows;
    if (ra >= rb || rb > dp.nrows) throw std::runtime_error("multi-token step: rows of " + wn);
    const unsigned rows = rb - ra;
    const void *wr = (const uint8_t *)dp.p + (size_t)ra * pk41::packed_row_bytes(e.type, (size_t)cols);
#define XQ(COLS)                                                                                           \
    if (cols == COLS) return dense_m(c, ops41sycl::GemvQ8P<COLS / 32, Act>{rows, xn}, wr, x, xs, y, ys, mt, rider);
#define X(KERN, NB)                                                                                        \
    if (cols == NB * 256) return dense_m(c, ops41sycl::KERN<NB, Act>{rows, xn}, wr, x, xs, y, ys, mt, rider);
    if (e.type == iq3::Type::Q8_0) { XQ(1280) XQ(2304) XQ(4096) XQ(5120) XQ(6144) XQ(8192) XQ(15360) }
    if (e.type == iq3::Type::Q6_K) { X(GemvQ6KP, 5) X(GemvQ6KP, 16) X(GemvQ6KP, 20) X(GemvQ6KP, 24) X(GemvQ6KP, 32) }
    if (e.type == iq3::Type::Q5_K) { X(GemvQ5KP, 9) X(GemvQ5KP, 20) }
    if (e.type == iq3::Type::F32 && cols == 5120 && !xn)
        return dense_m(c, ops41sycl::GemvH16P<160, Act>{rows}, wr, x, xs, y, ys, mt, rider);
#undef X
#undef XQ
    throw std::runtime_error("multi-token step: no packed kernel for " + wn);
}
// f(kernel, packed weights) for a packed dense matrix (the kernel gemv_m picks); false when there is none
template <typename F> bool dense_kernel(int c, const std::string &wn, F &&f) {
    const auto &e = we(wn);
    const auto &dp = wgt[c].at(wn);
    if (!dp.packed) return false;
    const unsigned rows = dp.nrows, cols = (unsigned)e.cols;
    const uint8_t *w = (const uint8_t *)dp.p;
#define XQ(COLS)                                                                                           \
    if (cols == COLS) { f(ops41sycl::GemvQ8P<COLS / 32, Act>{rows, 0}, w); return true; }
#define X(KERN, NB)                                                                                        \
    if (cols == NB * 256) { f(ops41sycl::KERN<NB, Act>{rows, 0}, w); return true; }
    if (e.type == iq3::Type::Q8_0) { XQ(1280) XQ(2304) XQ(4096) XQ(5120) XQ(6144) XQ(8192) }
    if (e.type == iq3::Type::Q6_K) { X(GemvQ6KP, 5) X(GemvQ6KP, 16) X(GemvQ6KP, 20) X(GemvQ6KP, 24) X(GemvQ6KP, 32) }
    if (e.type == iq3::Type::Q5_K) { X(GemvQ5KP, 9) X(GemvQ5KP, 20) }
#undef X
#undef XQ
    return false;
}
// qkv-1 (OWN_QKV_SPLIT bit 4, blocks of 2-6 tokens): this card's q_a rows [a0, a1) and kv rows [b0, b1) for mt tokens
// in ONE launch, the rider first, then RowsPair<DenseRowsG<DK, G>, DenseRowsG<DK, G>> (G = OWN_QKV_FORM: 1 or 2) over
// the share's packed rows; token t's outputs at the arena slot xqk + t * QKN (q_a rows, then kv rows), where the
// exchange gathers every card's rows. Each (row, token) is rowg<G>'s sum, the same as the one-token rows' and every
// WS / pair form's (bench_qkv: all six shares in G1 / G2 / WS_PAIR forms against gemv_pair_m's launch, bit for bit)
template <typename RD> void qkv_share_m(int c, const std::string &p, const act_t *x, size_t xs, unsigned mt, const RD &rider) {
    const auto &ea = we(p + "attn_q_a.weight");
    const auto &da = wgt[c].at(p + "attn_q_a.weight"), &db = wgt[c].at(p + "attn_kv.weight");
    unsigned a0, a1, b0, b1;
    qkv_rows(c, a0, a1, b0, b1);
    const size_t RB = pk41::packed_row_bytes(ea.type, (size_t)ea.cols);
    const uint8_t *wa = (const uint8_t *)da.p + (size_t)a0 * RB, *wb = (const uint8_t *)db.p + (size_t)b0 * RB;
    float *ya = xarena[c] + xqk + a0, *yb = xarena[c] + xqk + g.qrank + b0;
    auto go = [&](auto dka, auto dkb, auto gc) {
        constexpr unsigned G = decltype(gc)::value;
        using D = ops41sycl::DenseRowsG<decltype(dka), G>;
        using P = ops41sycl::RowsPair<D, D>;
        using R = ops41sycl::RowsPair<RD, P>;
        const unsigned ng = (mt + G - 1) / G;
        const R r{rider, P{D{dka, wa, x, xs, ya, QKN, mt, ng}, D{dkb, wb, x, xs, yb, QKN, mt, ng}}};
        qkv_launch_wg(c, r.n(), ops41sycl::RowsP<R>{r});
    };
    auto form = [&](auto dka, auto dkb) {
        if (o.qkv_form == 2) go(dka, dkb, std::integral_constant<unsigned, 2>{});
        else go(dka, dkb, std::integral_constant<unsigned, 1>{});
    };
    if (ea.type == iq3::Type::Q8_0) form(ops41sycl::GemvQ8P<160, Act>{a1 - a0, 0}, ops41sycl::GemvQ8P<160, Act>{b1 - b0, 0});
    else form(ops41sycl::GemvQ6KP<20, Act>{a1 - a0, 0}, ops41sycl::GemvQ6KP<20, Act>{b1 - b0, 0}); // (qkv_on: Q6_K)
}
// qkv-1 (OWN_QKV_SPLIT bit 8, blocks of more than 6 tokens): this card's q_a rows [a0, a1) and kv rows [b0, b1) through
// gemv_m's row ranges (the production call's own form rules for the share's row count; every dense form sums each
// (row, token) as the one-token rows do), outputs at the arena slots xqk + t * QKN as qkv_share_m's. A card whose
// share lies in one matrix launches once, the card holding both (card 4 of 6) twice.
void qkv_share_big(int c, const std::string &p, const act_t *x, size_t xs) {
    unsigned a0, a1, b0, b1;
    qkv_rows(c, a0, a1, b0, b1);
    if (a1 > a0) gemv_m(c, p + "attn_q_a.weight", x, xs, xarena[c] + xqk + a0, QKN, 0, 0, ops41sycl::NoRows{}, a0, a1);
    if (b1 > b0)
        gemv_m(c, p + "attn_kv.weight", x, xs, xarena[c] + xqk + g.qrank + b0, QKN, 0, 0, ops41sycl::NoRows{}, b0, b1);
}
// OWN_MT_KVPAIR: two packed matrices of one kernel that read the same activations (q_a and kv) in ONE launch,
// rider rows first, then a's rows, then b's (RowsPair: a row's code does not depend on its launch). Each matrix
// runs in the plain token groups dense_m would give it (DenseRowsG<DK, mt_tg_of>); false, nothing launched,
// wherever dense_m could pick another form (row blocks OWN_MT_TGR, OWN_MT_W16, OWN_MT_TGW_ROWS, DenseRowsM), so
// every row runs the same rowg<G> code on the same inputs as in its own launch
template <typename RD>
bool gemv_pair_m(int c, const std::string &wa, act_t *ya, size_t ysa, const std::string &wb, act_t *yb, size_t ysb,
                 const act_t *x, size_t xs, const RD &rider) {
    const auto &ea = we(wa), &eb = we(wb);
    const auto &da = wgt[c].at(wa), &db = wgt[c].at(wb);
    if (ea.type != eb.type || ea.cols != eb.cols || !da.packed || !db.packed) return false;
    const unsigned mt = (unsigned)mt_n, nra = da.nrows, nrb = db.nrows;
    if (mt < 1 || mt > (unsigned)MTX) return false;
    if (mt_w16 && mt >= 9) return false;
    if (mt_tgw_rows && std::max(nra, nrb) >= mt_tgw_rows) return false;
    const unsigned tg = mt_tg_of(mt);
#ifdef OWN_LAB_PAIR101
    // Exclusive S control vs S+pair. Keep exactly the two DenseRowsM row functions,
    // with an optional dot rider in front. No graph state or pointer caching.
    if constexpr (std::is_same_v<act_t,float>) {
        if(pair101 && borrowed95.limit && !dr_step && !tg && ((m2_138 && mt==2) || (m4_128 && mt==4) || mt==6 || mt==8)
            && ea.type==iq3::Type::Q8_0 && ea.cols==5120 && nra==1280 && nrb==512
            && xs==5120 && ysa==1280 && ysb==512 && (!mt_tgr_rows || mt_tgr_rows>1280)) {
            using D=ops41sycl::DenseRowsM<ops41sycl::GemvQ8P<160,Act>,MTF>;
            using P=ops41sycl::RowsPair<D,D>;
            const P pr{D{{nra,0},static_cast<const uint8_t*>(da.p),x,xs,ya,ysa,mt},
                       D{{nrb,0},static_cast<const uint8_t*>(db.p),x,xs,yb,ysb,mt}};
            if constexpr (std::is_same_v<RD,ops41sycl::NoRows>) {
                launch_rows<0>(c,pr.n(),0,ops41sycl::RowsP<P>{pr});
            } else {
                using PR=ops41sycl::RowsPair<RD,P>;
                const PR rp{rider,pr};
                launch_rows<0>(c,rp.n(),0,ops41sycl::RowsP<PR>{rp});
            }
            ++(mt==2 ? hits101[c].two : mt==4 ? hits101[c].four : mt==6 ? hits101[c].six : hits101[c].eight);
            return true;
        }
    }
#endif
    if (tg < 1 || tg > 4) return false;
    const uint8_t *wpb = (const uint8_t *)db.p;
    bool ok = false;
    dense_kernel(c, wa, [&](auto dk, const uint8_t *wpa) {
        using DK = decltype(dk);
        if (mt_ws && !dr_step) { // OWN_MT_WS: false where dense_m gives either matrix a weight-stationary form
            // pace-2 (OWN_MT_PACE + OWN_MT_PACE_ROLES & 8, opt-in): both matrices in one persistent pipelined launch,
            // the dot rows (2-3 tokens) on work-groups of their own (ops41sycl::pace_pair_rows; bit for bit)
            if constexpr (std::is_same_v<act_t, float>)
                if ((ops41sycl::g_pace_mask || (ops41sycl::g_pace_sw & 1u)) && !xt[c].on &&
                    ops41sycl::pace_pair_rows(dk, nra, nrb, wpa, wpb, x, xs, ya, ysa, yb, ysb, mt, rider, pace_cu(c),
                                              [&](const auto &k, size_t nwg) {
                                                  using K = std::decay_t<decltype(k)>;
                                                  auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 512, 512), k);
                                                  kev(c, kname<K>(), e);
                                              })) {
                    ok = true;
                    return;
                }
            using O = ops41sycl::WsOf<DK>;
            constexpr unsigned KA = std::is_same_v<RD, ops41sycl::NoRows> ? ops41sycl::WS_PLAIN : ops41sycl::WS_DOTS;
            // (unless WS_PAIR picks a pair form, OWN_MT_CK: pa/ck2, Q6_K's pair with the dot rows in one launch beats
            // q_a + dots and kv in two at 2 / 3 tokens)
            if (!ops41sycl::ws_pair_id<DK>(nra, nrb, mt) &&
                (ops41sycl::WsTab<O::fmt, O::cols, KA>::pick(nra, mt) ||
                 ops41sycl::WsTab<O::fmt, O::cols, ops41sycl::WS_PLAIN>::pick(nrb, mt)))
                return;
            // OWN_MT_CK: both matrices' rows in check forms (WsTab WS_PAIR), still one launch, the rider first
            if (ops41sycl::ws_pair_rows(dk, nrb, wpa, wpb, x, xs, ya, ysa, yb, ysb, mt, MTA, [&](const auto &pr) {
                    using P = std::decay_t<decltype(pr)>;
                    if constexpr (std::is_same_v<RD, ops41sycl::NoRows>) {
                        launch_rows<0>(c, pr.n(), 0, ops41sycl::RowsP<P>{pr});
                    } else {
                        using PR = ops41sycl::RowsPair<RD, P>;
                        const PR rp{rider, pr};
                        launch_rows<0>(c, rp.n(), 0, ops41sycl::RowsP<PR>{rp});
                    }
                })) {
                ok = true;
                return;
            }
        }
        auto split = [&](auto gc) {
            constexpr unsigned G = decltype(gc)::value;
            if constexpr (requires { &DK::template rowgr<G, 2>; }) { // dense_m's row-block rule (xn = 0 here)
                constexpr unsigned fb = ops41sycl::is_q6kp_v<DK> ? 2u : 1u;
                const bool on = (mt_tgr_fmt & fb) && (!dr_step || mt_tgr_draft);
                for (const unsigned nr : {nra, nrb}) {
                    const unsigned rr = on && nr >= mt_tgr_rows ? mt_tgr[mt] : 0;
                    if (rr == 2 || rr == 4) return;
                }
            }
            DK dkb = dk;
            dkb.rows = nrb;
            using D = ops41sycl::DenseRowsG<DK, G>;
            using P = ops41sycl::RowsPair<D, D>;
            const unsigned ng = (mt + G - 1) / G;
            const P pr{D{dk, wpa, x, xs, ya, ysa, mt, ng}, D{dkb, wpb, x, xs, yb, ysb, mt, ng}};
            if constexpr (std::is_same_v<RD, ops41sycl::NoRows>) {
                launch_rows<0>(c, pr.n(), 0, ops41sycl::RowsP<P>{pr});
            } else {
                using PR = ops41sycl::RowsPair<RD, P>;
                const PR rp{rider, pr};
                launch_rows<0>(c, rp.n(), 0, ops41sycl::RowsP<PR>{rp});
            }
            ok = true;
        };
        if (tg == 1) return split(std::integral_constant<unsigned, 1>{});
        if (tg == 2) return split(std::integral_constant<unsigned, 2>{});
        if (tg == 3) return split(std::integral_constant<unsigned, 3>{});
        return split(std::integral_constant<unsigned, 4>{});
    });
    return ok;
}
// OWN_MT_RFUSE: the block's router top-k (a work-group per token), the FFN mix's finish and the shared expert's
// gate + up rows in ONE launch (the one-token path's route_with_shared). False (nothing launched) when the gate
// and up matrices are not the same packed kernel. (prt-1, OWN_PRT bit 1: the top-k of tokens [u0, u0 + un) only,
// the work-groups' logits / ids / weights pointers moved to token u0; the finish and shared rows of every token)
bool route_shared_m(int c, const std::string &p, const float *bias, bool with_fin = true, unsigned u0 = 0,
                    unsigned un = ~0u) {
    const std::string gn = p + "ffn_gate_shexp.weight", un_ = p + "ffn_up_shexp.weight";
    const auto &eg = we(gn), &eu = we(un_);
    if (eg.type != eu.type || eg.cols != eu.cols || !wgt[c].at(gn).packed || !wgt[c].at(un_).packed) return false;
    if (wgt[c].at(gn).nrows != wgt[c].at(un_).nrows || g.experts % 32 != 0 || g.experts > 512) return false;
    const unsigned mt = (unsigned)mt_n;
    const Scratch &b = scm[c][px_tok]; // (OWN_PX: the half's rows; px_tok 0: the block's)
    const size_t H = g.h, FS = (size_t)25 * HC_SEG;
    const uint8_t *wu = (const uint8_t *)wgt[c].at(un_).p;
    const unsigned rm = un == ~0u ? mt : un; // (OWN_PRT bit 1: the top-k work-groups of the card's tokens)
    const bool full = u0 == 0 && rm == mt;
    const float *rlog = (const float *)b.router + (size_t)u0 * g.experts;
    uint32_t *rids = b.ids + (size_t)6 * u0;
    float *rprob = b.prob + (size_t)6 * u0;
    tok_set(c, 0);
    using FR = ops41sycl::TokRows<ops41sycl::HcFinishRows>;
    FR fin = tokr(hc_finish(c, p + "hc_ffn_", b.pre_f, b.post_f, b.comb_f), FS, 4, 4, 16);
#ifdef OWN_LAB_MHC162
    if(on162()) {
        if(!with_fin || !full)throw std::runtime_error("162 FFN rider");
        finish162(c,true,fin);
    }
#endif
    if (!with_fin) fin.m = 0; // (OWN_MT_DSPLIT: no finish rows here; the gate / up rows unchanged)
    const unsigned tg = mt_tg_of(mt);
    return dense_kernel(c, gn, [&](auto dk, const uint8_t *wg) {
        using DK = decltype(dk);
        auto go = [&](const auto &dg, const auto &du) {
            using DG = std::decay_t<decltype(dg)>;
            using RX = ops41sycl::RowsPair<FR, ops41sycl::RowsPair<DG, DG>>;
            const RX rx{fin, {dg, du}};
            const ops41sycl::RoutePMRows<RX> k{ops41sycl::RouteP{g.experts, 6}, (size_t)g.experts, rm, rx};
            launch_wgs<2 * 1024 + 6>(c, (size_t)rm + (rx.n() + 15) / 16, 512, k, rlog, bias, rids, rprob);
        };
        auto split = [&](auto gc) {
            constexpr unsigned G = decltype(gc)::value;
            using D = ops41sycl::DenseRowsG<DK, G>;
            const unsigned ng = (mt + G - 1) / G;
            go(D{dk, wg, b.xn, H, b.shg, (size_t)g.mid, mt, ng}, D{dk, wu, b.xn, H, b.shu, (size_t)g.mid, mt, ng});
        };
        // pace-2 (OWN_MT_PACE + OWN_MT_PACE_ROLES & 64, opt-in): the router, the finish and both matrices' rows in one
        // persistent pipelined launch (ops41sycl::pace_gu_rows; bit for bit)
        if constexpr (std::is_same_v<act_t, float>)
            if (full && (ops41sycl::g_pace_mask || (ops41sycl::g_pace_sw & 1u)) && mt_ws && !dr_step && !xt[c].on &&
                ops41sycl::pace_gu_rows(dk, wgt[c].at(gn).nrows, wg, wu, b.xn, H, b.shg, b.shu, (size_t)g.mid, mt, fin,
                                        ops41sycl::RouteP{g.experts, 6}, (size_t)g.experts, (const float *)b.router, bias,
                                        b.ids, b.prob, pace_cu(c), [&](const auto &k, size_t nwg) {
                                            using K = std::decay_t<decltype(k)>;
                                            auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 512, 512), k);
                                            kev(c, kname<K>(), e);
                                        }))
                return;
        if (mt_ws && !dr_step) { // OWN_MT_WS (as dense_m): both matrices in the same form
            const bool ws = ops41sycl::ws_rows<DK, ops41sycl::WS_SHARED>(dk, wg, b.xn, H, b.shg, (size_t)g.mid, mt, MTA,
                                                                         [&](const auto &dg) {
                                                                             auto du = dg;
                                                                             du.w = wu, du.y = b.shu;
                                                                             go(dg, du);
                                                                         });
            if (ws) return;
        }
        if (tg == 1) return split(std::integral_constant<unsigned, 1>{});
        if (tg == 2) return split(std::integral_constant<unsigned, 2>{});
        if (tg == 3) return split(std::integral_constant<unsigned, 3>{});
        if (tg == 4) return split(std::integral_constant<unsigned, 4>{});
        if (mt > (unsigned)MTF) { // as dense_m past MTF tokens
            constexpr unsigned GM = DK::MTG;
            using D = ops41sycl::DenseRowsG<DK, GM>;
            const unsigned ng = (mt + GM - 1) / GM;
            return go(D{dk, wg, b.xn, H, b.shg, (size_t)g.mid, mt, ng}, D{dk, wu, b.xn, H, b.shu, (size_t)g.mid, mt, ng});
        }
        using D = ops41sycl::DenseRowsM<DK, MTF>;
        go(D{dk, wg, b.xn, H, b.shg, (size_t)g.mid, mt}, D{dk, wu, b.xn, H, b.shu, (size_t)g.mid, mt});
    });
}
// the stream-mix dot rows of every token (HcMixDotsP rows, fn values read once)
// (OWN_MT_SMALL=0 only; one launch per MTF tokens, token t's rows on its own streams and partials as before)
void hc_dots_m(int c, const std::string &prefix) {
    using R = ops41sycl::HcDotsRowsM<5120, HC_SEG, MTF>;
    for (int t0 = 0; t0 < mt_n; t0 += MTF) {
        const R r{(const float *)(strm[c] + (size_t)t0 * 4 * g.h), (size_t)4 * g.h, wp<float>(c, prefix + "fn.weight"),
                  scm[c][px_tok].d25 + (size_t)t0 * 25 * HC_SEG, (size_t)25 * HC_SEG, (unsigned)std::min(MTF, mt_n - t0)};
        launch_rows<0>(c, r.n(), 0, ops41sycl::RowsP<R>{r});
    }
}
// routed gate + up (and down) for 6 * mt_n slots: slot s is token s / 6's choice s % 6
template <typename EX = ops41sycl::NoRows>
void routed_m(int c, const std::string &wn, const std::string &wn2, const act_t *x, size_t xtok, const uint32_t *ids,
              act_t *y, act_t *y2, bool per_slot) {
    const auto &e = we(wn);
    const auto &dp = wgt[c].at(wn);
    const unsigned nsl0 = 6u * (unsigned)mt_n;
    if (e.type==iq3::Type::MXFP4) {
        if (mx_up[c] && (!dp.p || (dp.bank && mx_fixed_pair)) && !wn2.empty() && !per_slot && !xt[c].on)
            return target_mx(c,wn,x,xtok,ids,y,nsl0,false,&wn2,y2);
        target_mx(c,wn,x,xtok,ids,y,nsl0,per_slot);
        if (!wn2.empty()) target_mx(c,wn2,x,xtok,ids,y2,nsl0,per_slot);
        return;
    }
#ifdef OWN_Q4_XL
    throw std::runtime_error("expected routed MXFP4");
#else
    if (!dp.packed) { // the generic per-format kernel (layer 0's Q2_K down rows)
        if (!wn2.empty()) throw std::runtime_error("multi-token step: unpacked expert pair " + wn);
        const unsigned rows = dp.nrows, cols = (unsigned)e.cols;
#ifndef OWN41_ACT_BF16
        // OWN_RUX7 bit 1 (rux7-1): the prompt blocks' Q2_K down rows on the layer's expert groups (tpm_layer's grouping,
        // shared with the gate + up launch), as the packed formats' row-tiled forms; checks and one-token steps keep RoutedQ2KF
        if ((rux7 & 1u) && e.type == iq3::Type::Q2_K && cols == 9 * 256 && per_slot && mt_eu && (unsigned)mt_n >= mt_eu_min &&
            mt_rux && (unsigned)mt_n >= mt_rux_min && eu_cap_c[c] >= 1 && eu_cap_c[c] <= 6) {
            auto q2kg = [&](auto kt) {
                using K = typename decltype(kt)::type;
                K k{rows, per_slot};
                k.nsl = nsl0;
                k.xtok = (unsigned)xtok;
                k.tile_nsl = 6 * mt_rux_min;
                size_t mw = (size_t)o.down_wg;
                if (K::WGCAP && (!mw || mw > K::WGCAP)) mw = K::WGCAP;
                launch_rows<K::TAB>(c, (size_t)nsl0 * rows, mw, k, (const uint8_t *)wp(c, wn), x, (const uint32_t *)egrp[c], y);
            };
            if (rux7 & 2u) q2kg(std::type_identity<ops41sycl::Rux7Q2K<9, ops41sycl::Rux7Q2KPick<9, 0>>>{});
            else q2kg(std::type_identity<ops41sycl::Rux7Q2K<9>>{});
            return;
        }
        if (o.q2k_fast && e.type == iq3::Type::Q2_K && (cols == 9 * 256 || cols == 20 * 256)) { // as routed_gemv
            if (cols == 9 * 256)
                launch_sg(c, (size_t)nsl0 * rows, ops41sycl::RoutedQ2KF<9>{rows, cols, per_slot, nsl0, (unsigned)xtok},
                          wp(c, wn), x, ids, y);
            else
                launch_sg(c, (size_t)nsl0 * rows, ops41sycl::RoutedQ2KF<20>{rows, cols, per_slot, nsl0, (unsigned)xtok},
                          wp(c, wn), x, ids, y);
            return;
        }
#endif
        switch (e.type) {
#define X(TY)                                                                                              \
    case iq3::Type::TY:                                                                                    \
        launch_sg(c, (size_t)nsl0 * rows,                                                                  \
                  ops41sycl::RoutedGemvT<iq3::Type::TY, Act>{rows, cols, per_slot, nsl0, (unsigned)xtok},  \
                  wp(c, wn), x, ids, y);                                                                     \
        return;
            OWN41_WEIGHT_TYPES(X)
#undef X
        default: throw std::runtime_error("unsupported weight format: " + wn);
        }
    }
    const uint8_t *w2 = nullptr;
    if (!wn2.empty()) {
        const auto &e2 = we(wn2);
        const auto &dp2 = wgt[c].at(wn2);
        if (!dp2.packed || e2.type != e.type || e2.cols != e.cols || dp2.nrows != dp.nrows)
            throw std::runtime_error("multi-token step: expert pair shape " + wn);
        w2 = (const uint8_t *)dp2.p;
    }
    const unsigned rows = dp.nrows, nsl = 6u * (unsigned)mt_n;
    const size_t npos = (size_t)(w2 ? 2 : 1) * nsl * rows;
    const size_t maxwg = per_slot ? (size_t)o.down_wg
                                  : e.type == iq3::Type::IQ1_S && o.pair_wg_iq1 > 0 ? (size_t)o.pair_wg_iq1 : (size_t)o.pair_wg;
    auto go = [&](auto kt) {
        using K = typename decltype(kt)::type;
        K k{rows, per_slot};
        k.w2 = w2;
        k.out2 = y2;
        k.nsl = nsl;
        k.xtok = (unsigned)xtok;
        launch_rows<K::TAB>(c, npos, maxwg, k, (const uint8_t *)dp.p, x, ids, y);
    };
    using namespace ops41sycl;
    const unsigned cols = (unsigned)e.cols;
    if (mt_eu && (unsigned)mt_n >= mt_eu_min) { // expert-major: the layer's groups (ExpertGroupM, tpm_layer) in place of the ids; grid for nu = nsl
        if (mt_eu > 6) throw std::runtime_error("OWN_MT_EU: groups of at most 6 slots (the kernels' MT)");
        const unsigned cap = eu_cap_c[c]; // <= 6: the MT 6 kernels; else MT 16 (MT 8 for IQ2_S at 5,120 columns)
        if (cap < 1 || cap > 16) throw std::runtime_error("OWN_MT_EU_BIG: groups of 1 .. 16 slots");
        auto gu = [&](auto kt) {
            using K = typename decltype(kt)::type;
            K k{rows, per_slot};
            k.w2 = w2;
            k.out2 = y2;
            k.nsl = nsl;
            k.xtok = (unsigned)xtok;
            if constexpr (requires { k.tile_nsl; }) k.tile_nsl = 6 * mt_rux_min; // RoutedUT: tiles from OWN_MT_RUX_MIN tokens
            size_t mw = maxwg; // OWN_RUX4: a pipelined form's own work-group cap (RoutedUP::WGCAP, 0: none)
            if constexpr (requires { K::WGCAP; })
                if (K::WGCAP && (!mw || mw > K::WGCAP)) mw = K::WGCAP;
            launch_rows<K::TAB>(c, npos, mw, k, (const uint8_t *)dp.p, x, (const uint32_t *)egrp[c], y);
        };
        if (mt_rux && (unsigned)mt_n >= mt_rux_min) { // OWN_MT_RUX: the row-tiled forms (MT 6 / 8 / 16 by the cap)
#ifndef OWN41_ACT_BF16
            // rux9-2 (OWN_RUX9_TY): the types by bit, 1 IQ2_S (default), 2 IQ2_XXS, 4 IQ1_S (the bench's 20-block formats)
            const unsigned r9t = e.type == iq3::Type::IQ2_S ? 1u : e.type == iq3::Type::IQ2_XXS ? 2u : e.type == iq3::Type::IQ1_S ? 4u : 0u;
            if (rux9 && (rux9_ty & r9t) && cap <= 6 && w2 && !per_slot && cols == 20 * 256) { // rux9-1 (OWN_RUX9)
                auto g9 = [&](auto kt) {
                    using K = typename decltype(kt)::type;
                    if (rows % K::RRV) throw std::runtime_error("OWN_RUX9: rows not a multiple of the rows per sub-group: " + wn);
                    K k{rows, per_slot};
                    k.w2 = w2;
                    k.out2 = y2;
                    k.nsl = nsl;
                    k.xtok = (unsigned)xtok;
                    launch_rows<K::TAB, K::WG>(c, npos, K::WGCAP, k, (const uint8_t *)dp.p, x, (const uint32_t *)egrp[c], y);
                };
                auto f9 = [&](auto ft) {
                    using F9 = typename decltype(ft)::type;
                    switch (rux9) {
                    case 1: return g9(std::type_identity<RoutedS9<F9, 6, 2, 4, 4, 0, 2, 1024, 0, 0>>{}); // A1
                    case 2: return g9(std::type_identity<RoutedS9<F9, 6, 2, 4, 4, 0, 2, 1024, 0, 2>>{}); // A1w
                    case 3: return g9(std::type_identity<RoutedS9<F9, 6, 2, 4, 4, 1, 2, 1024, 0, 0>>{}); // A3
                    case 4: return g9(std::type_identity<RoutedS9<F9, 6, 1, 8, 8, 1, 2, 1024, 0, 0>>{}); // B1
                    default: throw std::runtime_error("OWN_RUX9: 1 (A1), 2 (A1w), 3 (A3) or 4 (B1)");
                    }
                };
                // (the IQ2_XXS / IQ1_S forms only in builds with -DOWN_RUX9_TY: the build adds it when the rux9 bench
                // compiles them, -DRUX4_FMT=7)
#ifdef OWN_RUX9_TY
                if (r9t == 2) return f9(std::type_identity<typename ops41sycl::rux6::Fmt<iq3::Type::IQ2_XXS, 20>::T>{});
                if (r9t == 4) return f9(std::type_identity<typename ops41sycl::rux6::Fmt<iq3::Type::IQ1_S, 20>::T>{});
#endif
                if (r9t != 1) throw std::runtime_error("OWN_RUX9_TY: this build has the IQ2_S form only (no -DOWN_RUX9_TY)");
                return f9(std::type_identity<typename ops41sycl::rux6::Fmt<iq3::Type::IQ2_S, 20>::T>{});
            }
#endif
            if (rux6 && cap <= 6) { // OWN_RUX6: rux4's picks + x prefetches (rux6_has false: the forms below)
#define X6(TY, NB)                                                                                           \
    if constexpr (rux6_has<iq3::Type::TY, NB>)                                                               \
        if (e.type == iq3::Type::TY && cols == NB * 256) return gu(std::type_identity<Rux6Q<iq3::Type::TY, NB>>{});
                X6(IQ2_XXS, 20) X6(IQ2_S, 20) X6(IQ3_XXS, 20) X6(IQ2_XS, 20) X6(IQ1_S, 20)
                X6(IQ2_XXS, 9) X6(IQ2_S, 9) X6(IQ3_XXS, 9) X6(IQ2_XS, 9) X6(IQ1_S, 9)
#undef X6
            }
            if (rux4 && cap <= 6) { // OWN_RUX4: the pipelined forms at MT 6 (R = 0 picks: the same kernel as below)
#define XP(TY, KERN, NB) \
    if (e.type == iq3::Type::TY && cols == NB * 256) return gu(std::type_identity<KERN<NB, 6>>{});
                XP(IQ2_XXS, RoutedIQ2XXSUP, 20) XP(IQ2_S, RoutedIQ2SUP, 20) XP(IQ3_XXS, RoutedIQ3XXSUP, 20)
                XP(IQ2_XS, RoutedIQ2XSUP, 20) XP(IQ1_S, RoutedIQ1SUP, 20) XP(IQ2_XXS, RoutedIQ2XXSUP, 9)
                XP(IQ2_S, RoutedIQ2SUP, 9) XP(IQ3_XXS, RoutedIQ3XXSUP, 9) XP(IQ2_XS, RoutedIQ2XSUP, 9) XP(IQ1_S, RoutedIQ1SUP, 9)
#undef XP
            }
#define XR(TY, KERN, NB)                                                                                     \
    if (e.type == iq3::Type::TY && cols == NB * 256) {                                                       \
        if (cap <= 6) return gu(std::type_identity<KERN<NB, 6>>{});                                          \
        if (cap <= 8) return gu(std::type_identity<KERN<NB, 8>>{});                                          \
        return gu(std::type_identity<KERN<NB, 16>>{});                                                       \
    }
            XR(IQ2_XXS, RoutedIQ2XXSUX, 20) XR(IQ2_S, RoutedIQ2SUX, 20) XR(IQ3_XXS, RoutedIQ3XXSUX, 20)
            XR(IQ2_XS, RoutedIQ2XSUX, 20) XR(IQ1_S, RoutedIQ1SUX, 20) XR(IQ2_XXS, RoutedIQ2XXSUX, 9)
            XR(IQ2_S, RoutedIQ2SUX, 9) XR(IQ3_XXS, RoutedIQ3XXSUX, 9) XR(IQ2_XS, RoutedIQ2XSUX, 9) XR(IQ1_S, RoutedIQ1SUX, 9)
#undef XR
            throw std::runtime_error("multi-token step: no row-tiled routed kernel for " + wn);
        }
        if (rux5 && cap <= 6 && mt_n >= 2 && mt_n <= 6) { // OWN_RUX5: checks on the pipelined forms (Rux5PickK; R = 0: below)
#define XK1(TY, NB, M)                                                                                       \
    case M:                                                                                                  \
        if constexpr (Rux5PickK<iq3::Type::TY, NB, M>::R != 0) return gu(std::type_identity<Rux5QK<iq3::Type::TY, NB, M>>{}); \
        break;
#define XK(TY, NB)                                                                                           \
    if (e.type == iq3::Type::TY && cols == NB * 256) switch (mt_n) {                                         \
        XK1(TY, NB, 2) XK1(TY, NB, 3) XK1(TY, NB, 4) XK1(TY, NB, 5) XK1(TY, NB, 6) default: break;          \
        }
            XK(IQ2_XXS, 20) XK(IQ2_S, 20) XK(IQ3_XXS, 20) XK(IQ2_XS, 20) XK(IQ1_S, 20)
            XK(IQ2_XXS, 9) XK(IQ2_S, 9) XK(IQ3_XXS, 9) XK(IQ2_XS, 9) XK(IQ1_S, 9)
#undef XK
#undef XK1
        }
        if (u3_nopair && cap <= 6) { // OWN_U3_NOPAIR: no pair code where it cannot run (same sums)
#define XN(TY, F, NB)                                                                                        \
    if (e.type == iq3::Type::TY && cols == NB * 256 && nsl < RoutedU3<F<NB>, 6, NoRows, 6, true>::PAIR_NSL)  \
        return gu(std::type_identity<RoutedU3<F<NB>, 6, NoRows, 6, false>>{});
            XN(IQ2_XXS, RU3IQ2XXS, 20) XN(IQ2_XXS, RU3IQ2XXS, 9) XN(IQ2_XS, RU3IQ2XS, 20) XN(IQ2_XS, RU3IQ2XS, 9)
#undef XN
        }
#define XU(TY, KERN, NB, MB)                                                                                 \
    if (e.type == iq3::Type::TY && cols == NB * 256) {                                                       \
        if (cap <= 6) return gu(std::type_identity<KERN<NB, 6>>{});                                          \
        if (cap <= MB) return gu(std::type_identity<KERN<NB, MB>>{});                                        \
        throw std::runtime_error("multi-token step: expert groups of more than " #MB " slots for " + wn);   \
    }
        XU(IQ2_XXS, RoutedIQ2XXSU, 20, 16) XU(IQ2_S, RoutedIQ2SU, 20, 8) XU(IQ3_XXS, RoutedIQ3XXSU, 20, 16)
        XU(IQ2_XS, RoutedIQ2XSU, 20, 16) XU(IQ1_S, RoutedIQ1SU, 20, 16) XU(IQ2_XXS, RoutedIQ2XXSU, 9, 16)
        XU(IQ2_S, RoutedIQ2SU, 9, 16) XU(IQ3_XXS, RoutedIQ3XXSU, 9, 16) XU(IQ2_XS, RoutedIQ2XSU, 9, 16)
        XU(IQ1_S, RoutedIQ1SU, 9, 16)
#undef XU
        throw std::runtime_error("multi-token step: no expert-major routed kernel for " + wn);
    }
#define X(TY, KERN, NB)                                                                                    \
    if (e.type == iq3::Type::TY && cols == NB * 256) return go(std::type_identity<KERN<NB, Act>>{});
#define X1(NB)                                                                                             \
    if (e.type == iq3::Type::IQ1_S && cols == NB * 256) return go(std::type_identity<RoutedIQ1SPx<NB, Act>>{});
    X(IQ2_XXS, RoutedIQ2XXSPx, 20) X(IQ2_S, RoutedIQ2SPx, 20) X(IQ3_XXS, RoutedIQ3XXSPx, 20) X(IQ2_XS, RoutedIQ2XSPx, 20) X1(20)
    X(IQ2_XXS, RoutedIQ2XXSPx, 9) X(IQ2_S, RoutedIQ2SPx, 9) X(IQ3_XXS, RoutedIQ3XXSPx, 9) X(IQ2_XS, RoutedIQ2XSPx, 9) X1(9)
#undef X1
#undef X
    throw std::runtime_error("multi-token step: no packed routed kernel for " + wn);
#endif
}

// ---- step pieces ------------------------------------------------------------
void tpm_engram_prefetch() {
    const long keep = pos;
    for (int t = 0; t < mt_n; ++t) {
        pos = keep + t;
        engram_prefetch();
    }
    pos = keep;
}
// OWN_ENG_EARLY: this card thread's share of the block's row reads (every o.tp-th row from token eng_t0 on; the
// anchor's rows were asked for during the draft), asked for, then waited on, before it reads all the rows
void tpm_engram_share(int c, unsigned mask = 3u) {
    static const long page = sysconf(_SC_PAGESIZE);
    const size_t engram_stride = eng_fmt.row_bytes;
    const uint8_t *mine[2 * 24 * MTB];
    int nm = 0, r = 0;
    for (int li = 0; li < 2; ++li) {
        const int L = li == 0 ? 1 : 14;
        if (!(mask >> li & 1u) || L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
        for (int t = eng_t0; t < mt_n; ++t) {
            const long p_ = packed78 ? position78[t] : pos + t;
            if (long((packed78 ? *history78[t] : comp_ids).size()) <= p_) throw std::runtime_error("comp_ids behind position");
            int64_t ids[24];
            engram_hash((int)p_, li, ids, -2, nullptr, packed78 ? history78[t] : nullptr);
            for (int k = 0; k < 24; ++k, ++r) {
                if (r % o.tp != c) continue;
                const uint8_t *row = eng_base[li] + (size_t)ids[k] * engram_stride;
                const uintptr_t a = (uintptr_t)row, a0 = a & ~(uintptr_t)(page - 1);
                madvise((void *)a0, (size_t)(a + engram_stride - a0), MADV_WILLNEED);
                mine[nm++] = row;
            }
        }
    }
    unsigned sink = 0;
    for (int i = 0; i < nm; ++i) sink += *(volatile const uint8_t *)mine[i] + *(volatile const uint8_t *)(mine[i] + engram_stride - 1);
    eng_sink[c] += sink;
}
void tpm_engram_upload(int c, unsigned mask = 3u) {
#ifdef OWN_LAB_AHEAD152
    const bool take152=use152(c,mask);
    if(take152 && !proof152()){
        copy152(c,0,nullptr);
        copy152(c,1,nullptr);
        return;
    }
#endif
    const size_t engram_stride = eng_fmt.row_bytes;
    if (o.eng_early) {
        const auto s0 = std::chrono::steady_clock::now();
        tpm_engram_share(c, mask);
        eng_tsh[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
    }
    const size_t per = (size_t)24 * g.engram_dim;
    for (int li = 0; li < 2; ++li) {
        const int L = li == 0 ? 1 : 14;
        if (!(mask >> li & 1u) || L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
        if (o.eng_dev) { // raw rows to the card, decoded there (same decode as the host's, EngRowsA)
            if (eng_fmt.t != iq3::Type::MXFP8) throw std::runtime_error("OWN_ENG_DEV: card decode is MXFP8 only (engram1214)");
            uint8_t *raw = h_engrm[c][li].data();
            for (int t = 0; t < mt_n; ++t) {
                const long p_ = packed78 ? position78[t] : pos + t;
                if (long((packed78 ? *history78[t] : comp_ids).size()) <= p_) throw std::runtime_error("comp_ids behind position");
                int64_t ids[24];
                engram_hash((int)p_, li, ids, -2, nullptr, packed78 ? history78[t] : nullptr);
                for (int k = 0; k < 24; ++k)
                    std::memcpy(raw + (size_t)(t * 24 + k) * engram_stride, eng_base[li] + (size_t)ids[k] * engram_stride, engram_stride);
            }
            const auto q0 = std::chrono::steady_clock::now();
            if (o.eng_cq) { // OWN_ENG_CQ: the copy on the card's copy queue, the decode launch waits for it by event
                const sycl::event ce = cqs[c].memcpy(tengrm[c][li], raw, (size_t)mt_n * 24 * engram_stride);
                const ops41sycl::EngRowsA<Act> k{(unsigned)mt_n * 24u};
                const uint8_t *src = tengrm[c][li];
                act_t *dst = tengm[c][li];
                const size_t n = (size_t)mt_n * 24 * 256;
                auto e = qs[c].submit([&](sycl::handler &hh) {
                    hh.depends_on(ce);
                    hh.parallel_for(sycl::nd_range<1>(n, 256), [=](sycl::nd_item<1> it) { k(it, src, dst); });
                });
                kev(c, kname<ops41sycl::EngRowsA<Act>>(), e);
            } else {
                qs[c].memcpy(tengrm[c][li], raw, (size_t)mt_n * 24 * engram_stride);
                launch(c, (size_t)mt_n * 24 * 256, 256, ops41sycl::EngRowsA<Act>{(unsigned)mt_n * 24u},
                       (const uint8_t *)tengrm[c][li], tengm[c][li]);
            }
            eng_tq[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
            continue;
        }
        std::vector<act_t> &rows = h_engm[c][li]; // the embed's twait below finishes the copy before any reuse
        for (int t = 0; t < mt_n; ++t) {
            const long p_ = packed78 ? position78[t] : pos + t;
            if (long((packed78 ? *history78[t] : comp_ids).size()) <= p_) throw std::runtime_error("comp_ids behind position");
            int64_t ids[24];
            engram_hash((int)p_, li, ids, -2, nullptr, packed78 ? history78[t] : nullptr);
            for (int k = 0; k < 24; ++k) {
                const uint8_t *row = eng_base[li] + (size_t)ids[k] * engram_stride;
#ifndef OWN41_ACT_BF16
                if(lut94) {
                    if(eng_fmt.t!=iq3::Type::MXFP8) throw std::runtime_error("Engram LUT requires MXFP8 (engram1214)");
                    lut94->unpack(row,rows.data()+t*per+k*256);
                    ++lut_rows94[c];
                    continue;
                }
#endif
                if (eng_fmt.t == iq3::Type::Q8_0) { // engram1214: bit for bit iq3::decode(Q8_0) per value
                    act_t *dst=rows.data()+t*per+k*256;
                    if (fast_q8_1214) {
                        eng1214::unpack_q8_0_row<Act>(row,dst);
                        ++q8_rows1214[c];
                    }
                    else for (unsigned i=0;i<256;++i) dst[i]=Act::wr(eng1214::decode_row(eng_fmt,row,i));
                    continue;
                }
                if (eng_fmt.t != iq3::Type::MXFP8) throw std::runtime_error("engram table format (engram1214)");
                for (int i = 0; i < 256; ++i)
                    rows[t * per + k * 256 + i] = Act::wr(iq3::decode(iq3::Type::MXFP8, row, i));
            }
        }
#ifdef OWN_LAB_AHEAD152
        if(take152)copy152(c,li,rows.data());
        else
#endif
        qs[c].memcpy(tengm[c][li], rows.data(), (size_t)mt_n * per * sizeof(act_t));
    }
}
void tpm_embed(int c, bool wait = true) {
    const uint8_t *staged=o.host_embed73 ? gather73(c,mt_toks,mt_n) : nullptr;
    const auto &te = we("token_embd.weight");
    if (staged && o.pre_k && mt_n > 1) { // one launch for the block instead of two per token
        const Scratch &a = scm[c][px_tok], &b = scm[c][px_tok + 1], &z = scm[c][px_tok + mt_n - 1];
        const ptrdiff_t H = g.h, last = mt_n - 1;
        if (b.x - a.x != H || z.x - a.x != last * H || b.cur_pre - a.cur_pre != 4 || z.cur_pre - a.cur_pre != last * 4)
            throw std::runtime_error("273 token buffers are not evenly spaced");
        launch(c, size_t(mt_n) * g.h, 32, embed273::Rows<Act>{te.type, unsigned(g.h), 5440, staged, a.x, strm[c], a.cur_pre});
        if (wait) twait(c);
        return;
    }
    for (int t = 0; t < mt_n; ++t) {
        tok_set(c, t);
        const uint8_t *row = staged ? staged+size_t(t)*5440 : (const uint8_t *)wgt[c].at("token_embd.weight").p + (size_t)mt_toks[t] * wrb(te);
        launch(c, g.h, 32, ops41sycl::EmbedRowA<Act>{te.type, g.h}, row, sc[c].x);
        if (o.pre_k) { // OWN_PRE_K: the pre-mix weights by the broadcast launch, no host copy
            launch(c, g.h, 32, ops41sycl::Broadcast4PA<Act>{g.h}, (const act_t *)sc[c].x, streams[c], sc[c].cur_pre);
        } else {
            launch(c, g.h, 32, ops41sycl::Broadcast4A<Act>{g.h}, (const act_t *)sc[c].x, streams[c]);
            qs[c].memcpy(sc[c].cur_pre, k_pm1, 16);
        }
    }
    tok_end(c);
    if (wait) twait(c);
}
// mask: Engram layers to project (bit 0 = L1, bit 1 = L14). STEVE-110 projects L1 in the prefix visit and
// L14 in that slot's L14 visit. The exchange always moves the whole 2 x M slot layout: the half not projected in
// this visit is stale and no layer of this visit reads it (L1 is never layer-major, L14 never in a 110 prefix).
void tpm_engram_kv(int c, unsigned mask = 3u) {
    if (!o.eng_split) throw std::runtime_error("multi-token step needs OWN_ENG_SPLIT=1");
    bool any = false;
    for (int li = 0; li < 2; ++li) {
        const int L = li == 0 ? 1 : 14;
        if (!(mask >> li & 1u) || L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
        if (mt_n > MTX) { // OWN_PX_BIG: in pieces of at most MTX tokens (each the launch of a plain block of that size)
            const int MB = mt_n, h0 = MtN::half;
            for (int t0 = 0; t0 < MB; t0 += MTX) {
                const int n = std::min(MTX, MB - t0);
                MtN::half = n;
                gemv_m(c, "blk." + std::to_string(L) + ".engram_kv.weight", tengm[c][li] + (size_t)t0 * 24 * g.engram_dim,
                       (size_t)24 * g.engram_dim, xarena[c] + xengM + (size_t)t0 * 10 * g.h + (size_t)li * 5 * g.h + te0[c],
                       (size_t)10 * g.h, 0, (unsigned)n);
            }
            MtN::half = h0;
        } else
        gemv_m(c, "blk." + std::to_string(L) + ".engram_kv.weight", tengm[c][li], (size_t)24 * g.engram_dim,
               xarena[c] + xengM + (size_t)li * 5 * g.h + te0[c], (size_t)10 * g.h);
        any = true;
    }
#ifdef OWN_LAB_OWNERS176
    if(on176()){
        if(!any || mask!=3u || !eng_base[0] || !eng_base[1] || !range36.prefix() ||
           o.layer_begin!=0 || o.layer_end<15)throw std::runtime_error("176 projections");
        eng_seqm[c]=exchange176(c,-1);
        return;
    }
#endif
    if (any && bcs_blk()) { // OWN_PX_BCS: the block's rows pushed once by the copy engine (px_eng waits at layer 1)
        unsigned b0[6], b1[6];
        xbounds(XP_ENG, b0, b1);
        if (b0[c] != (unsigned)te0[c] || b1[c] != (unsigned)te1[c]) throw std::runtime_error("exchange: engram rows");
        eng_seqm[c] = bcs_push(c, xengM, 5u * (unsigned)g.h, 2u * (unsigned)mt_n, (unsigned)te0[c], (unsigned)te1[c],
                               (const XR2 *)nullptr);
        bcs_eng_pend[c] = true;
    } else if (any)
        eng_seqm[c] = xchg_m(c, xengM, 5u * (unsigned)g.h, 2u * (unsigned)mt_n, te0[c], te1[c], 1, XP_ENG);
}

// publish_tp for every token of the block: ratio 1 (layer 20) publishes every position, ratio 2 the odd ones
// (each pooled with the even position before it: the block's own row, or the carried state at a block
// that starts odd). The same kernels' rows per published row; mlen = rows after each token.
void tpm_publish(int L, int c, int si, bool yarn) {
    const int M = mt_n;
    const long pos = bpos(); // (OWN_PX: the half's first position; else the member pos)
    const Scratch &b = scm[c][px_tok];
    const std::string p = "blk." + std::to_string(L) + ".";
    const size_t hd = (size_t)g.hd;
    if (g.hd != 512 || !o.small_fast) throw std::runtime_error("multi-token publish: form");
    const long tl0 = tlen[c][si];
    unsigned np;   // rows published
    long gpos0;    // position of the first
    size_t pstep;  // positions between them
    gemv_m(c, p + "attn_compressor_kv.weight", b.xn, g.h, b.cw, hd);
    if (cr_of(L) == 1) {
        const float *cnw = wp<float>(c, p + "attn_compressor_norm.weight");
        if (skn_on(16) && hd == 512 && al16(b.cw) && al16(cnw) && al16(b.latent) && b.cw != b.latent) // (OWN_MT_SKNORM bit 16)
            launch_wgl<4>(c, (size_t)M, 64, ops41sycl::SkNormWM<512, 2>{(unsigned)M, hd, hd}, (const float *)b.cw, cnw,
                          (float *)b.latent);
        else
            rows_launch(c, tokr(ops41sycl::NormRows<512, 2>{b.cw, cnw, b.latent}, hd, hd));
        np = (unsigned)M;
        gpos0 = pos;
        pstep = 1;
        for (int t = 0; t < M; ++t) mlen[c][si][px_tok + t] = tl0 + t + 1;
    } else {
        gemv_m(c, p + "attn_compressor_gate.weight", b.xn, g.h, b.scg, hd);
        const size_t so = (size_t)si * 2 * hd;
        launch(c, (size_t)(M + 1) * hd, 64, ops41sycl::StatePackM<Act>{g.hd, (unsigned)M}, (const act_t *)b.cw,
               (const act_t *)b.scg, (const float *)(sc[c].kv_state + so), (const float *)(sc[c].score_state + so),
               pkv[c][si], psc[c][si]);
        const unsigned t0 = (unsigned)(pos % 2 == 1 ? 0 : 1); // the first odd position's token
        np = t0 < (unsigned)M ? ((unsigned)M - t0 + 1) / 2 : 0;
        long n_ = tl0;
        for (int t = 0; t < M; ++t) {
            if ((pos + t) % 2 == 1) ++n_;
            mlen[c][si][px_tok + t] = n_;
        }
#ifdef OWN_LAB_EDGE175
        if(active36 && edge175::fixture(request115).at(pos)){
            auto plan=edge175::fixture(request115);
            if(M!=256 || mt_heads || si<0 || si>=3 || count175[c].pending[si]++)
                throw std::runtime_error("175 state owner");
            if(plan.valid%2){
                const auto off=size_t(plan.valid)*hd;
                qs[c].memcpy(sc[c].kv_state + so,pkv[c][si]+off,hd*4);
                qs[c].memcpy(sc[c].score_state + so,psc[c][si]+off,hd*4);
            }
        }
#endif
        if ((pos + M - 1) % 2 == 0) { // the last token is even: its state carries to the next step (slot 0)
            qs[c].memcpy(sc[c].kv_state + so, pkv[c][si] + (size_t)M * hd, hd * 4);
            qs[c].memcpy(sc[c].score_state + so, psc[c][si] + (size_t)M * hd, hd * 4);
        }
        if (!np) return;
        if (skn_on(8) && g.hd == 512) // OWN_MT_SKNORM bit 8: SkCompressPoolW per pooled row (the same outputs)
            launch_wgs<1024>(c, np, 512, ops41sycl::SkCompressPoolWM<Act>{{2, g.hd}, t0, np}, (const float *)pkv[c][si],
                             (const float *)psc[c][si], wp<float>(c, p + "attn_compressor_norm.weight"), b.latent);
        else
            launch_wgs<1024>(c, np, 32, ops41sycl::CompressPoolPM<Act>{{2, g.hd}, t0, np}, (const float *)pkv[c][si],
                             (const float *)psc[c][si], wp<float>(c, p + "attn_compressor_norm.weight"), b.latent);
        gpos0 = pos + t0 - 1;
        pstep = 2;
    }
    const size_t cap = si == 3 ? size_t(active83()) + 2 : size_t(active83()) / 2 + 2;
    if ((size_t)tl0 + np > cap) throw std::runtime_error("compressed cache full (max_seq)");
    if (gpos0 < 0 || gpos0 + (long)pstep * (np - 1) >= max_seq) throw std::runtime_error("position beyond max_seq");
    gemv_m(c, p + "indexer.attn_k.weight", b.latent, hd, b.kk, 128, 0, np);
    launch_sg(c, np, ops41sycl::RmsNormA<Act>{128}, (const act_t *)b.kk, wp<float>(c, p + "indexer.k_norm.weight"), b.kk);
    using RR = ops41sycl::TokRows<ops41sycl::RopeRows<Act>>;
    if (rwin && np && (long)pstep * (np - 1) > RW_NEED) throw std::runtime_error("OWN_ROPE_WIN: a block's rope rows span beyond the window margin");
    const float *cb = rope_t(c, yarn, false, gpos0), *sb = rope_t(c, yarn, true, gpos0); // (ropewin-1: rows on from gpos0)
    rows_launch(c, ops41sycl::RowsPair<RR, RR>{RR{{b.kk, cb, sb, 1u, 128u, false}, np, 128, 32 * pstep, 0, 0},
                                               RR{{b.latent, cb, sb, 1u, (unsigned)g.hd, false}, np, hd, 32 * pstep, 0, 0}});
    if (o.kv_shard) // kvshard-1: the rows into their tail slots, their owners' chunks (OWN_KV_SHARD=2: and the mirror)
        launch(c, (size_t)np * std::max(g.hd, 128), 64,
               ops41sycl::PubAppendSM<Act>{g.hd, 128, (int)tl0, np, o.kv_shard_r, (unsigned)o.tp, (unsigned)c, o.kv_tail},
               (const act_t *)b.latent, (const act_t *)b.kk, kvs_tail[c][si], kvs_chunk[c] + kvs_coff[si] * hd,
               o.kv_shard == 2 ? ckv_mirror[c][si] : (uint16_t *)nullptr, ik_mirror[c][si]);
    else
        launch(c, (size_t)np * std::max(g.hd, 128), 64, ops41sycl::PubAppendAM<Act>{g.hd, 128, (int)tl0, np},
               (const act_t *)b.latent, (const act_t *)b.kk, ckv_mirror[c][si], ik_mirror[c][si]);
    tlen[c][si] = tl0 + np;
}
// every token's index list at once (dev_index's steps, one launch each for the block): tokens whose source
// has at most 512 rows take all of them in order, the others score + select on the card
// (split, OWN_IDX_SPLIT: the scores and selects (OWN_IDX_SPLIT=1: also the q_b / rope / proj rows) of this card's
// tokens ix_split only, then its lists pushed / published to every peer; ix_wait gathers the others: idxsplit-1 below)
void tpm_index(int L, int c, int si, bool yarn, int slot, bool split = false) {
    const int M = mt_n;
#if defined(OWN_LAB_SERVE184) && defined(OWN_LAB_SCRATCH154)
    const unsigned end187=packed78 ? Packed187::end(packed78,mt_n.v,stride79,MtN::half,px_tok,M) : 0;
    if (packed78 && (!end187 || end187>scm[c].size() || !mt_heads || !mt_small ||
                     split || ixr_on || dr_step || active36 || borrowed95.limit || span98.limit ||
                     o.px || o.idx_split || o.idx_dsplit || o.idx_cand!=1 || o.dev_index_check || o.mt_dsplit))
        throw std::runtime_error("187 packed index state");
#elif defined(OWN_LAB_SCRATCH154)
    constexpr unsigned end187=0;
#endif
    const long pos = bpos(); // (OWN_PX: the half's first position; else the member pos)
#ifdef OWN_LAB_TOKEN159
    // One owner per token only where every list of the round is long.
    const bool verify159=borrowed95.limit && Token159::selected(request115), below159=verify159 && pos<4096;
    if(below159) {
        if(split || px_tok || packed78 || dr_step || !mt_heads || active36)throw std::runtime_error("159 short round");
        tokens159[c].below(c,L,slot,unsigned(M),pos);
    }
#endif
    const Scratch &b = scm[c][px_tok];
    // (OWN_PX: the half's tokens' lists and layer-20 block lists; px_tok 0: the block's)
    int32_t *const cix = cidxm[c][slot] + (size_t)px_tok * 512;
    int32_t *const blh = blm[c] ? blm[c] + (size_t)px_tok * (2048 + 64) : nullptr;
    const std::string p = "blk." + std::to_string(L) + ".";
    ops41sycl::CidxFillM cf{};
    cf.m = (unsigned)M;
    int lens[MTX] = {}, cfl[MTX] = {}, nshort = 0, nlong = 0;
    long lmax = 0;
    for (int t = 0; t < M; ++t) {
        const long len = mlen[c][si][px_tok + t];
        if (len > (long)INT32_MAX / 2) throw std::runtime_error("multi-token index: rows");
        cfl[t] = len <= 512 ? (int)len : -1;
        lens[t] = len > 512 ? (int)len : 0;
        (len <= 512 ? nshort : nlong)++;
        lmax = std::max(lmax, len);
    }
    // (split with long tokens: this card's tokens [ua[c], ub[c]) only, also their fills; the peers' lists, short
    // ones too, arrive by the exchange, so no 64-byte line of the lists is written by two engines)
    unsigned ua[6] = {}, ub[6] = {};
    const bool sx = split && nlong > 0;
    if (sx) ix_split((unsigned)M, ua, ub);
    if (nshort && sx) {
        ops41sycl::CidxFillM co = cf;
        int col[MTX] = {};
        for (int t = 0; t < M; ++t) col[t] = (unsigned)t < ua[c] || (unsigned)t >= ub[c] ? -1 : cfl[t];
        co.lens = lens_arg(c, col, (unsigned)M);
        launch(c, (size_t)M * 512, 64, co, cix);
    } else if (nshort) {
        cf.lens = lens_arg(c, cfl, (unsigned)M);
        launch(c, (size_t)M * 512, 64, cf, cix);
    }
#ifdef OWN_LAB_INDEX147
    if(active146()) {
#ifdef OWN_LAB_CARRY148
        constexpr long max_input=cap183::prompt;
#else
        constexpr long max_input=16384;
#endif
        if(split || px_tok || slot<0 || slot>=8 || pos<0 || pos+M>max_input ||
           (nshort && nlong && !(slot<3 && pos==1024 && nshort==1)) || o.q4_span46!=16 || range36.slot<0 || range36.slot>=16)
            throw std::runtime_error("index147 block");
        if(nlong)++index147[c].used[slot]; else ++index147[c].fills;
    }
#endif
#ifdef OWN_LAB_SMALL228
    // A direct-fill index on a short native tile must still be accounted
    // for, in order, by the scratch lease before returning.
    if(!nlong && !(partial170 && lane195.limit))return;
#else
    if (!nlong) return; // (split: no exchange either; every card the same)
#endif
#ifdef OWN_LAB_CARRY148
    const bool carry=active146() && share147();
#ifdef OWN_LAB_SCRATCH154
#ifdef OWN_LAB_TAIL170
    const bool nativeTail=partial170;
    if(nativeTail) {
        auto &v=space170[c];
#ifdef OWN_LAB_CAP183
        const bool geometry170=
#ifdef OWN_LAB_SUFFIX195
            lane195.limit ? valid195(unsigned(M)) :
#endif
            span98.limit && M==int(serve184::active(request115).tail(unsigned(pos)).count);
#ifdef OWN_LAB_SUFFIX218
        const bool extra218=lane195.limit && M==int(suffix195::align) && suffix195::large218(begin195);
#ifdef OWN_LAB_SPLIT260
        if(v.halves!=(extra218 && suffix195::split260(begin195,force260)))
            throw std::runtime_error("260 split state");
        if(v.stride!=(v.halves?suffix195::stride260:extra218?suffix195::stride218:row148) || pos+M+64>long(v.stride))
#elif defined(OWN_LAB_SHARE261)
        if(v.shared!=(share261 && lane195.limit) || (v.shared && M%8) ||
           v.stride!=(extra218 && !v.shared?suffix195::stride218:row148) || pos+M+64>long(v.stride))
#else
        if(v.stride!=(extra218?suffix195::stride218:row148) || pos+M+64>long(v.stride))
#endif
            throw std::runtime_error("218 native scratch extent");
#else
        constexpr bool extra218=false;
#endif
        const bool source170=
#ifdef OWN_LAB_SMALL228
            lane195.limit && pos<long(suffix195::floor) ?
                suffix195::index228(pos,M,si,slot,nshort,nlong,mlen[c][si]) :
#endif
            pos>=4096 && nlong==M && !nshort;
        if(!geometry170 || borrowed95.limit || carry || active36 || packed78 ||
           mt_heads || dr_step || px_tok || ixr_on || split || sx || !blh || !v.scores ||
           !v.marks || !qs[c].is_in_order() || M<1 || (!extra218 && M>255) || !source170 ||
           pos+M>long(cap183::prompt) || slot!=int(v.seen) || v.seen>=8)
#else
        if(!span98.limit || borrowed95.limit || carry || active36 || packed78 ||
           mt_heads || dr_step || px_tok || ixr_on || split || sx || !blh || !v.scores ||
           !v.marks || !qs[c].is_in_order() || M<1 || M>255 || pos<4096 ||
           M!=int(tail170::rows(request115)) || pos!=long(tail170::core(request115)) ||
           pos+M>131072 || nlong!=M || nshort || slot!=int(v.seen) || v.seen>=8)
#endif
            throw std::runtime_error("170 native index geometry");
        ++v.seen;
#ifdef OWN_LAB_SMALL228
        if(!nlong)return;
#endif
    }
#else
    constexpr bool nativeTail=false;
#endif
#ifdef OWN_LAB_CAP183
    // A nonzero offset may also mean an OWN_PX half, which remains forbidden.
    // Only native packed owners own disjoint score, mask and L20 list rows.
    if(end187 && (carry || nativeTail || !blh || !qs[c].is_in_order() ||
                  !scm[c][0].score || !scm[c][0].cand ||
                  b.score!=scm[c][0].score+size_t(px_tok)*native154 ||
                  b.cand!=scm[c][0].cand+size_t(px_tok)*native154))
        throw std::runtime_error("187 packed scratch layout");
    if((px_tok && !end187) || split || (!nativeTail && !carry && (M<1 || M>8 || active36)) ||
#else
    if(px_tok || split || (!nativeTail && !carry && (M<1 || M>8 || active36)) ||
#endif
       lmax>((carry || nativeTail) ? long(row148)-64 : long(native154)-64))
        throw std::runtime_error("154 needs bounded scratch");
    const bool wide154=carry && pos>=16384;
    const size_t SS=
#ifdef OWN_LAB_TAIL170
        nativeTail ? space170[c].stride :
#endif
        carry ? row148 : native154;
    const size_t cs154=carry ? (wide154 ? row148 : short154) : SS;
    const size_t offset154=(carry && !wide154) ? 32u*unsigned(range36.slot)*cs154 : 0;
#ifdef OWN_LAB_CAP183
    const size_t active154=carry ? 32 : (end187 ? end187 : unsigned(M));
#else
    const size_t active154=carry ? 32 : unsigned(M);
#endif
    if((!nativeTail && (active154*SS>score154 || offset154+active154*cs154>marks154)) ||
       lmax+64>long(cs154))throw std::runtime_error("154 invalid extent");
#else
    if(px_tok || split || (!carry && (M>int(use148rows) || active36)))
        throw std::runtime_error("148 needs bounded scratch");
    bool lastSlotShadow=false;
#endif
#endif
    sync_rows(c, si);
#ifndef OWN_LAB_SCRATCH154
    const size_t SS = (size_t)max_seq + 64; // per-token score / candidate stride (mt_alloc)
#endif
    // idxrows-1 (OWN_IDX_ROWS): this half's region of the compact rows (half B's from row R), the card's first row
    // its share's first token (split) or token 0 (a whole block: below OWN_IDX_SPLIT_MIN, a check); the same
    // partition at every index layer, so the layer-20 candidate marks stay in the rows the same token reads later
    const unsigned rb = ixr_on && sx ? ua[c] : 0u;
    float *const rsc =
#ifdef OWN_LAB_TAIL170
        nativeTail ? space170[c].scores :
#endif
        ixr_on ? ixr_score[c] + (size_t)(px_tok && !ixr_shared ? ixr_R : 0u) * SS : b.score; // (idxrows-2: shared)
    uint8_t *const rcd =
#ifdef OWN_LAB_TAIL170
        nativeTail ? space170[c].marks :
#endif
        ixr_on ? ixr_cand[c] + (size_t)(px_tok ? ixr_R : 0u) * SS : b.cand;
    if (ixr_on && (sx ? ub[c] - ua[c] : (unsigned)M) > ixr_R)
        throw std::runtime_error("OWN_IDX_ROWS: a block's index needs more than " + std::to_string(ixr_R) +
                                 " score rows (OWN_IDX_ROWS=0)");
    // OWN_IDX_CAND: past layer 20, when every long token has more rows than candidates, only each token's
    // layer-20 candidate rows are scored and selected (the others are -inf in the masked select)
    // (decided from every token of the block, as the selects' forms below: the same launches for any share)
    bool ccm = o.idx_cand && L > 20;
    for (int t = 0; t < M && ccm; ++t)
        if (lens[t] > 0 && lens[t] <= 2048 * 8) ccm = false;
    // OWN_TOPK_Q: the register selects (the block select past 2,048 blocks, the rows' select from 4,096 rows)
    const int qb = qsel_ok() && (lmax + 7) / 8 > 2048 ? ops41sycl::qsel_span((int)((lmax + 7) / 8)) : 0;
    const int qr = qsel_ok() && lmax >= 4096 ? ops41sycl::qsel_span((int)lmax) : 0;
    // the indexer's query rows, rope and head weights of tokens [u0, u0 + un) into qd / wd (token t at + t * 4096 / 32)
    auto qrows = [&](unsigned u0, unsigned un, act_t *qd, act_t *wd) {
        if (!un) return;
        gemv_m(c, p + "indexer.attn_q_b.weight", b.qn + (size_t)u0 * g.qrank, g.qrank, qd + (size_t)u0 * 4096, 4096, 0, un);
        {
            const float *cb = rope_t(c, yarn, false, pos + (long)u0), *sbp = rope_t(c, yarn, true, pos + (long)u0);
            rows_launch(c, ops41sycl::TokRows<ops41sycl::RopeRows<Act>>{
                               ops41sycl::RopeRows<Act>{qd + (size_t)u0 * 4096, cb, sbp, 32u, 128u, false}, un, 4096, 32, 0, 0});
        }
        gemv_m(c, p + "indexer.proj.weight", b.xn + (size_t)u0 * g.h, g.h, wd + (size_t)u0 * 32, 32, 0, un);
    };
    // idxsplit-2 (OWN_IDX_DSPLIT bit 2): blocks of up to 6 tokens (checks), not the candidate-only layers: each card
    // scores its rows of every token into the arena (xscM + t * SS + row), gathered by one pull (ixm_score); the
    // selects read the scores there (sbase)
    const bool ms = !split && ixm_on(c, (unsigned)M, lmax, ccm);
    float *const sbase = ms ? xarena[c] + xscM : rsc;
#ifdef OWN_LAB_TOKEN159
    // Keep projection sizes, RoPE, ccm and qsel decisions for the whole
    // block. Only score/select is invoked with a single token on its owner.
    bool one159=false;
    const bool take159=verify159 && !below159;
    const bool dual159=take159 && Token159::proof(request115);
    if(take159 && (carry || ms || sx || rb || px_tok || split || packed78 || dr_step ||
                   !mt_heads || active36 || nshort || M!=nlong || !blh || !rcd ||
                   !rsc || !ik_mirror[c][si] || !lab108()))
        throw std::runtime_error("159 score dispatch");
#endif
    // the scores and selects of tokens [u0, u0 + un) (queries qd / wd as qrows), lists into out + t * 512; every
    // pointer is token t's of the block (score, candidates, block lists), every kernel as for the whole block
    auto score_sel = [&](unsigned u0, unsigned un, const act_t *qd, const act_t *wd, int32_t *out) {
        if (!un) return;
        const int *ln = lens + u0;
        const act_t *qi = qd + (size_t)u0 * 4096, *wv = wd + (size_t)u0 * 32;
#ifdef OWN_LAB_CARRY148
#ifdef OWN_LAB_TOKEN159
        if(one159) {
            if(!take159 || un!=1 || u0!=unsigned(c) || u0>=unsigned(M))
                throw std::runtime_error("159 token extent");
        } else
#endif
#ifdef OWN_LAB_TAIL170
        if(nativeTail) {
#ifdef OWN_LAB_SPLIT260
            const bool half=space170[c].halves;
            if((half ? (M!=int(suffix195::align) || un!=suffix195::half260 || u0%un || u0>=unsigned(M)) :
                       (u0 || un!=unsigned(M))) || ms ||
#elif defined(OWN_LAB_SHARE261)
            if((space170[c].shared ? (un!=unsigned(M)/8 || u0!=un*unsigned(c)) : (u0 || un!=unsigned(M))) || ms ||
#else
            if(u0 || un!=unsigned(M) || ms ||
#endif
               sx || rb || offset154 || SS!=space170[c].stride || cs154!=SS)
                throw std::runtime_error("170 native score dispatch");
        } else
#endif
        if((carry && (u0!=32*unsigned(c) || un!=32)) || (!carry && (u0 || un>use148rows)) || ms || sx || rb)
            throw std::runtime_error("148 row span");
#ifdef OWN_LAB_SCRATCH154
        // Long visits share transient bytes. The block list never aliases.
        const size_t row=carry ? 32u*unsigned(range36.slot) : 0;
        const size_t CS=cs154;
        float *const sco=sbase;
#ifdef OWN_LAB_TOKEN159
        // Every rank needs only its first scratch row. During dual proof
        // retain the unmodified reference state for every token on every rank.
#ifdef OWN_LAB_SPLIT260
        // Only the split tile calls with a second group. Scores restart.
        const size_t skip260=nativeTail ? u0 : 0;
#else
        // A shared tile also starts at row zero: marks and block lists of
        // these rows are only ever read again by the same rank.
        constexpr size_t skip260=0;
#endif
        uint8_t *const cnd=(one159 && dual159) ? marks159(c) : rcd+offset154+skip260*CS;
#else
        uint8_t *const cnd=rcd+offset154;
#endif
#else
        // Scoring consumes only this visit. Both candidate representations
        // live until the last use of this L20 slot at L36.
        const size_t row=carry ? 32u*(lastSlotShadow?15u:unsigned(range36.slot)) : 0;
        const size_t CS=carry ? row148 : SS;
        float *const sco=sbase;
        uint8_t *const cnd=rcd+row*CS;
#endif
#ifdef OWN_LAB_TOKEN159
        int32_t *const bl0=(one159 && dual159) ? blocks159(c) : blh+(row+skip260)*block148;
#else
        int32_t *const bl0=blh+row*block148;
#endif
#else
        const size_t CS=SS;
        float *const sco = sbase + (size_t)(u0 - rb) * SS;
        uint8_t *const cnd = rcd + (size_t)(u0 - rb) * SS;
        int32_t *const bl0 = blh ? blh + (size_t)u0 * (2048 + 64) : nullptr;
#endif
        int32_t *const ox = out + (size_t)u0 * 512;
        if (ccm) {
          // idxfilt-4 (OWN_IDX_FILT_BC): the filter in place of the exact candidate scores (the selects unchanged);
          // with OWN_IDX_FILT=2 the exact scores again and the selects into the shadows, compared (counts [4], [5])
          const bool fb = o.idx_filt_bc && lmax >= o.idx_filt_min;
          if (fb) ifl_bc(c, si, un, ln, qi, wv, sco, SS, bl0);
          auto bcm = [&]() {
            using KS = ops41sycl::IndexerScoreBCM<Act>;
            constexpr size_t WG = 128;
            KS k{};
            k.lens = lens_arg(c, ln, un);
            k.m = un;
            k.gpt = (unsigned)(2048 * 8 / WG);
            k.qs = 4096;
            k.ws = 32;
            k.ss = SS;
            k.bls = 2048 + 64;
            const uint16_t *ik = ik_mirror[c][si];
            const int32_t *bl = bl0;
            float *scw = sco;
            auto e = qs[c].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>((size_t)un * k.gpt * WG, WG),
                                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { k(it, qi, ik, wv, scw, bl, &lt[0]); });
            });
            kev(c, kname<KS>(), e);
          };
          if (!fb) bcm();
          auto selc = [&](int32_t *oxs) {
            constexpr size_t SLMC = (size_t)ops41sycl::TopKSelC::NSG * 256 + 8;
            if (qsel_ok()) { // OWN_TOPK_Q
                ops41sycl::TopKSelMCQ kq{};
                kq.lens = lens_arg(c, ln, un);
                kq.m = un;
                kq.ss = SS;
                kq.cs = CS;
                kq.bls = 2048 + 64;
                launch_wgs<SLMC>(c, (size_t)un, ops41sycl::TopKSelC::WG, kq, (const float *)sco, (const uint8_t *)cnd,
                                 (const int32_t *)bl0, oxs);
            } else {
                ops41sycl::TopKSelMC kt{};
                kt.lens = lens_arg(c, ln, un);
                kt.m = un;
                kt.ss = SS;
                kt.cs = CS;
                kt.bls = 2048 + 64;
                kt.rwalk = o.topk_r;
                launch_wgs<SLMC>(c, (size_t)un, ops41sycl::TopKSelC::WG, kt, (const float *)sco, (const uint8_t *)cnd,
                                 (const int32_t *)bl0, oxs);
            }
          };
          selc(ox);
          if (fb) {
            ++iflb_calls[c], iflb_tok[c] += un;
            if (o.idx_filt == 2) {
                bcm();
                selc(ifl_ox2[c]);
                for (unsigned u = 0; u < un; ++u)
                    dtk_cmp(c, ox + (size_t)u * 512, ifl_ox2[c] + (size_t)u * 512, nullptr, nullptr, nullptr, nullptr, 0,
                            ifl_cnt[c] + 4);
            }
          }
          return;
        }
        // Unsplit TP8 prompt only. Keep the decode, candidate and split paths unchanged.
        const unsigned r67 = !split && !mt_heads && M==256 && active36 ? o.prompt_idx67 : 0u;
        const unsigned rp = split ? o.idx_rp : r67;
        const bool rmj = split && o.idx_rmaj;
        // dtopk-2 (OWN_IDX_DTOPK_M): a check's split layers 2-20 by candidates, every token as dtopk-1's one token; the
        // check mode (=2) goes on to the gather and the unchanged selects below and compares at the end
        const bool dk = ms && dtkm_on(L, un, ln);
        if (dk) {
            dtkm_index(L, c, si, un, ln, qi, wv, lmax, sco, cnd, bl0, ox, SS);
            if (o.idx_dtopk_m != 2) return;
        }
        // idxfilt-2 (OWN_IDX_FILT): prompt halves' split layers from idx_filt_min rows (layer 20 with its block lists):
        // the pre-filter's lower bounds into the scores, thresholds from their per-8-row maxima (IdxFiltT), exact scores
        // where a row can still be kept or hold a block's key (IdxFiltX2); then the selects below, once
        const bool ff = o.idx_filt && split && !ms && !dk && L <= 20 && lmax >= o.idx_filt_min && (L != 20 || bl0);
#ifdef OWN_LAB_GUARD156
        const bool quick156=carry && use156() && pos>=4096*cr_of(L) && (L<=20 || pos<16384);
        size_t stride156=SS;
        if(!quick156 || proof148()) {
#endif
        if (ff) {
            ifl_score(c, si, un, ln, qi, wv, lmax, sco, SS);
            ifl_exact(c, si, un, ln, qi, wv, lmax, sco, SS, L == 20);
            ++ifl_calls[c], ifl_tok[c] += un;
        } else if (o.idx_r == 2 || o.idx_r == 4 || rp == 2 || rp == 4) {
            long ll[MTX] = {};
            for (unsigned t = 0; t < un; ++t) ll[t] = ln[t];
            if (r67) ++stats[c].idx67_calls;
            idx_score_r(c, (o.idx_r == 2 || o.idx_r == 4) ? o.idx_r : rp, (int)un, ll, qi, wv, ik_mirror[c][si], sco, 4096, 32,
                        SS, rmj);
        } else if (ms) { // idxsplit-2: this card's rows of every token, then every card's (dtopk-2's check: the gather only)
            ixm_score(c, si, un, ln, qi, wv, lmax, sco, SS, dk ? 2u : 3u);
        } else {
            if (o.cache63_on) ++stats[c].bm67_calls;
            using KS = ops41sycl::IndexerScoreBM<Act>;
            constexpr size_t WG = 128;
            const unsigned gpt = (unsigned)((((lmax + 31) / 32 * 32) + WG - 1) / WG); // (the block's longest)
            KS k{};
            k.lens = lens_arg(c, ln, un);
            k.m = un;
            k.gpt = gpt;
            k.qs = 4096;
            k.ws = 32;
            k.ss = SS;
            k.rmaj = rmj ? 1u : 0u;
            const uint16_t *ik = ik_mirror[c][si];
            float *scw = sco;
            auto e = qs[c].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>((size_t)un * gpt * WG, WG),
                                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { k(it, qi, ik, wv, scw, &lt[0]); });
            });
            kev(c, kname<KS>(), e);
        }
#ifdef OWN_LAB_GUARD156
        }
#endif
        using KR = ops41sycl::TopKSelP<false>;
        constexpr size_t SLM = (size_t)KR::NSG * 256 + 8;
        // the selects (marks into cd, block lists into bo, lists into oo; idxfilt-1's check: its shadows)
        auto sels = [&](uint8_t *cd, int32_t *bo, int32_t *oo) {
            if (L == 20) {
                auto blk = [&](auto kb) {
                    kb.lens = lens_arg(c, ln, un);
                    kb.m = un;
#ifdef OWN_LAB_GUARD156
                    kb.ss=stride156;
#else
                    kb.ss = SS;
#endif
                    kb.cs = CS;
                    kb.bls = 2048 + 64;
                    launch_wgs<SLM>(c, (size_t)un, KR::WG, kb, (const float *)sco, cd, bo); // blm: OWN_IDX_CAND (else null)
                };
                if (qb && qb <= 16) blk(ops41sycl::TopKSelMBQ<16>{});
                else if (qb && qb <= 32) blk(ops41sycl::TopKSelMBQ<32>{});
                else blk(ops41sycl::TopKSelM<true>{});
            }
            auto rws = [&](auto kt) {
                kt.lens = lens_arg(c, ln, un);
                kt.m = un;
                kt.mask = L > 20;
#ifdef OWN_LAB_GUARD156
                kt.ss=stride156;
#else
                kt.ss = SS;
#endif
                kt.cs = CS;
                launch_wgs<SLM>(c, (size_t)un, KR::WG, kt, (const float *)sco, cd, oo);
            };
            if (qr && qr <= 16) rws(ops41sycl::TopKSelMQ<16>{});
            else if (qr && qr <= 32) rws(ops41sycl::TopKSelMQ<32>{});
            else if (qr && qr <= 64) rws(ops41sycl::TopKSelMQ<64>{});
            else if (qr && qr <= 96) rws(ops41sycl::TopKSelMQ<96>{});
            else {
                ops41sycl::TopKSelM<false> kt{};
                kt.rwalk = o.topk_r;
                rws(kt);
            }
        };
#ifdef OWN_LAB_GUARD156
        if (quick156) {
            auto &state=stats156[c];
            const unsigned run156=(unsigned(ln[31])+255u)&~255u;
            if(un!=32 || !o.idx_bc || (o.idx_r!=2 && rp!=2) || rp==4 || o.idx_r==4 || rmj || ff || dk || split || ms || ccm ||
               !ik_mirror[c][si] || !run156 || run156>cap183::prompt || (proof148() && run156>proofN156) ||
               ln[0]<4096 || size_t(ln[31])+64>CS || run156>SS || slot<0 || slot>=8)
                throw std::runtime_error("156 shape or native reference");
            for(unsigned t=0;t<32;t++){
                if(ln[t]<4096 || ln[t]>ln[31])throw std::runtime_error("156 lengths");
                state.valid+=unsigned(ln[t]);
            }
            ++state.index[slot];
            lab149::IndexData view{qi,wv,ik_mirror[c][si],sco,state.factor,state.panel,
                lens_dev(c,ln,32),ox,L==20?bl0:nullptr,cnd,32,run156};
            const auto env=state.b;
            auto &q=qs[c];
            if(proof148()){
                sels(cnd,bl0,ox);
                auto raw=state.raw;
                auto mask=state.mask;
                q.memcpy(state.out,ox,32*512*4);
                if(L==20)q.memcpy(state.blocks,bl0,32*2112*4);
                q.parallel_for(sycl::range<1>(32*run156),[=](sycl::id<1> id){
                    unsigned j=id[0],t=j/run156,k=j%run156;
                    if(k<unsigned(view.len[t])){
                        raw[j]=sco[t*SS+k];
                        if(view.blocks)mask[j]=cnd[t*CS+k];
                    }
                });
            }
            // The score tile is transient. Candidates keep the slot-specific
            // stride, and the original top-k routines are used both times.
            stride156=run156;
            band155::publish(q,view,env);
            lab149::pack_index<true,2>(q,view);
            lab149::dot_index<true,2>(q,view);
            sels(cnd,bl0,ox);
            band155::threshold(q,view,env,false);
            band155::collect(q,view,env);
            if(proof148())check_band156(c,view);
            band155::rescore(q,view,env);
            sels(cnd,bl0,ox);
            if(proof148())check_lists156(c,view,CS);
            return;
        }
#endif
        if (ff && o.idx_filt_sel) { // idxfilt-3 (OWN_IDX_FILT_SEL): the selects over the rows at or above the thresholds
            const float *thr = ifl_thr[c];
            if (L == 20) {
                ops41sycl::TopKSelF<true> kb{};
                kb.lens = lens_arg(c, ln, un);
                kb.m = un;
                kb.ss = SS;
                kb.cs = CS;
                kb.bls = 2048 + 64;
                launch_wgs<decltype(kb)::SLM>(c, (size_t)un, decltype(kb)::WG, kb, (const float *)sco, thr, cnd, bl0);
            }
            ops41sycl::TopKSelF<false> kr{};
            kr.lens = lens_arg(c, ln, un);
            kr.m = un;
            kr.ss = SS;
            kr.cs = CS;
            launch_wgs<decltype(kr)::SLM>(c, (size_t)un, decltype(kr)::WG, kr, (const float *)sco, thr, cnd, ox);
            ++ifl_sel_calls[c];
        } else {
            sels(cnd, bl0, ox);
        }
        if (ff) {
            if (o.idx_filt == 2) { // check: every row exact (the R-row form), the unchanged selects into the shadows
                if (SS > (size_t)max_seq + 64) throw std::runtime_error("OWN_IDX_FILT=2: score stride past the shadows");
                long ll[MTX] = {};
                for (unsigned t = 0; t < un; ++t) ll[t] = ln[t];
                const bool dg = o.ifl_diag && L == 20 && bl0; // ifldiag-1: the filtered pass's stored values
                const std::vector<float> s1 = dg ? ifl_diag_cap(c, un, sco, SS, 0u, (unsigned)((lmax + 31) / 32 * 32))
                                                 : std::vector<float>{};
                idx_score_r(c, (o.idx_r == 2 || o.idx_r == 4) ? o.idx_r : (rp == 2 || rp == 4) ? rp : 2u, (int)un, ll, qi,
                            wv, ik_mirror[c][si], sco, 4096, 32, SS, rmj);
                int32_t *b2 = bl0 ? ifl_bl2[c] : nullptr;
                sels(ifl_cd2[c], b2, ifl_ox2[c]);
                for (unsigned u = 0; u < un; ++u)
                    dtk_cmp(c, ox + (size_t)u * 512, ifl_ox2[c] + (size_t)u * 512,
                            L == 20 && bl0 ? bl0 + (size_t)u * (2048 + 64) : nullptr,
                            L == 20 && bl0 ? b2 + (size_t)u * (2048 + 64) : nullptr, L == 20 ? cnd + (size_t)u * SS : nullptr,
                            L == 20 ? ifl_cd2[c] + (size_t)u * SS : nullptr, ln[u] > 0 ? ln[u] : 0, ifl_cnt[c]);
                if (dg)
                    ifl_diag_report(L, c, un, ln, sco, SS, bl0, b2, cnd, ifl_cd2[c], s1, 0u, (unsigned)((lmax + 31) / 32 * 32),
                                    "prompt");
            }
        }
        if (dk) dtkm_cmp(L, c, un, ln, ox, bl0, cnd, SS); // dtopk-2 check: its shadows against these selects
    };
#ifdef OWN_LAB_INDEX147
    if(active146() && share147()) {
#ifdef OWN_LAB_CARRY148
        if(ms)throw std::runtime_error("148 distributed score");
        track148(c,L,pos,lens,ccm);
#ifdef OWN_LAB_SCRATCH154
        if(ccm) {
            if(!wide154 || offset154 || !blh)throw std::runtime_error("154 mask geometry");
            rebuild154(c,pos,rcd,blh+32*unsigned(range36.slot)*block148);
        }
#ifdef OWN_LAB_WIDE262
        else if(L>20 && !wide154 && mixed262() && remask262) {
            if(!blh)throw std::runtime_error("262 mask geometry");
            rebuild154(c,pos,rcd+offset154,blh+32*unsigned(range36.slot)*block148,true);
        }
#endif
#endif
#else
        if(ms || ccm)throw std::runtime_error("index147 rows");
#endif
        // Preserve the original kernels and R=2. The reference is
        // evaluated first only in diagnostic prime requests.
        const unsigned u=32*c;
        if(!localq147() || proof147())qrows(0,256,b.qi,b.wv);
        if(proof147())score_sel(0,256,b.qi,b.wv,cix);
        if(localq147()){
            qrows(u,32,b.qi,b.wv);
            ++index147[c].query;
        }
        auto *staging=reinterpret_cast<int32_t*>(xarena[c]+base147);
        // The first row at 1024 is still short (compressed length 512).
        // Its owner copies only that finished fill. No cross-rank writes here.
        if(nshort && !c)qs[c].memcpy(staging,cix,512*4);
#ifdef OWN_LAB_CARRY148
        if(proof148() && ccm) {
            // Independent path. Score every row with R2 and use this
            // token's own mask, then compare with the candidate-only path.
            ccm=false;
            score_sel(u,32,b.qi,b.wv,cix);
            ccm=true;
        }
#endif
        score_sel(u,32,b.qi,b.wv,staging);
#ifdef OWN_LAB_CARRY148
        if(proof148() && L>=20) {
            unsigned s=range36.slot;
#ifdef OWN_LAB_SCRATCH154
            mask148(c,L,s,pos,rcd+offset154,blh+32*s*block148);
            if(ccm){
                ++carry148[c].proofs;
                compare148(c,cix,staging,false);
            }
#else
            mask148(c,L,s,pos,rcd+32*s*row148,blh+32*s*block148);
            if(!c && L==20 && pos==32512) {
                if(lmax!=32768 || s!=15)throw std::runtime_error("148 sample");
                sample147(0,b.qi,32*4096*4);
                sample147(1,b.wv,32*32*4);
                sample147(2,ik_mirror[c][si],32768*128*2);
                sample147(3,staging,32*512*4);
                sample147(4,blh+32*s*block148,32*block148*4);
            }
            if(ccm){
                ++carry148[c].proofs;
                compare148(c,cix,staging,false);
                lastSlotShadow=true;
                score_sel(u,32,b.qi,b.wv,cix);
                lastSlotShadow=false;
                compare148(c,cix,staging,true);
            }
#endif
        }
#endif
        lists147(c,cix);
        return;
    }
#endif
#ifdef OWN_LAB_TOKEN159
    if(take159) {
        auto &v=tokens159[c];
        if(dual159 && !v.lists)qs[c].memset(errors159(c),0,badWords159*4);
        const auto &a=xp8[c];
        v.visit(c,L,slot,unsigned(M),pos,lens,lmax,ccm,a.families[0]+a.families[5]);
        qrows(0,unsigned(M),b.qi,b.wv);
        auto *stage=reinterpret_cast<int32_t*>(xarena[c]+base147);
        const unsigned t=c<M ? unsigned(c) : 0u;
        if(dual159)score_sel(0,unsigned(M),b.qi,b.wv,cix);
        if(c<M) {
            if(dual159) {
                qs[c].memset(sbase,0xff,SS*sizeof(float));
                qs[c].memset(stage+t*512,0x7f,512*sizeof(int32_t));
                if(L==20)qs[c].memset(marks159(c),0xff,(maskWords159+block148)*4);
            }
            one159=true;
            score_sel(t,1,b.qi,b.wv,stage);
        }
        lists159(c,unsigned(M),L,cix,rcd+t*SS,blh+t*block148,unsigned(lens[t]));
        return;
    }
#endif
    if (!split) { // every token (as always)
        qrows(0, (unsigned)M, b.qi, b.wv);
#ifdef OWN_LAB_SHARE261
        if(nativeTail && space170[c].shared) {
            const unsigned rows=unsigned(M)/8;
            score_sel(rows*unsigned(c),rows,b.qi,b.wv,reinterpret_cast<int32_t*>(xarena[c]+base147));
            lists261(c,unsigned(M),cix);
            return;
        }
#endif
#ifdef OWN_LAB_SPLIT260
        if(nativeTail && space170[c].halves)
            for(unsigned u=0;u<unsigned(M);u+=suffix195::half260)
                score_sel(u,suffix195::half260,b.qi,b.wv,cix);
        else
#endif
        score_sel(0, (unsigned)M, b.qi, b.wv, cix);
#ifdef OWN_LAB_INDEX147
        if(!c && request115==710 && active146() && pos==3840 && L==20){
            if(lmax!=4096 || ccm || nshort)throw std::runtime_error("index147 diagnostic length");
            sample147(0,b.qi,256*4096*4);
            sample147(1,b.wv,256*32*4);
            sample147(2,ik_mirror[c][si],4096*128*2);
            sample147(3,cix,256*512*4);
        }
#endif
        if (ccm && o.idx_cand == 2) idx_cand_check_m(L, c, si, M, lens, slot);
        return;
    }
    // ---- idxsplit-1: this card's tokens, then the lists to every peer
    IxPend &q = ixp[c];
    if (q.kind) throw std::runtime_error("OWN_IDX_SPLIT: an index exchange left pending");
    const unsigned u0 = ua[c], un = ub[c] - ua[c];
    const bool oq = o.idx_split == 1; // the q_b / rope / proj rows of the card's tokens only
    if (o.idx_split_check) { // diagnostic: the full index first (every token, lists into ixl2), then the card's share
        int32_t *l2 = ixl2[c] + (size_t)px_tok * 512;
        if (nshort) launch(c, (size_t)M * 512, 64, cf, l2);
        qrows(0, (unsigned)M, b.qi, b.wv);
        score_sel(0, (unsigned)M, b.qi, b.wv, l2);
        act_t *q2 = oq ? ixq2[c] + (size_t)px_tok * 4096 : b.qi, *w2 = oq ? ixw2[c] + (size_t)px_tok * 32 : b.wv;
        if (oq) qrows(u0, un, q2, w2);
        score_sel(u0, un, q2, w2, cix);
    } else {
        if (oq) qrows(u0, un, b.qi, b.wv);
        else qrows(0, (unsigned)M, b.qi, b.wv);
        score_sel(u0, un, b.qi, b.wv, cix);
    }
    q.off = xidxM + (unsigned)slot * 512u * (unsigned)mtb_n() + (unsigned)px_tok * 512u;
    for (int d = 0; d < 6; ++d) q.a[d] = ua[d], q.b[d] = ub[d];
    q.m = (unsigned)M, q.pt = (unsigned)px_tok, q.slot = slot, q.L = L;
    if (px_run[c]) { // OWN_PX_BCS (ix_on): the card's lists on its copy engine into every peer, after the selects
        q.kind = 1;
        q.seq = bcs_push(c, q.off, 512u, 1u, ua[c] * 512u, ub[c] * 512u, (const XR2 *)nullptr);
    } else { // a plain block: published now (XchgPull mode 1), every peer's pulled at ix_wait (mode 2)
        q.kind = 2;
        q.seq = ix_pull(c, q.off, ua, ub, 1, 0);
    }
}
// ---- idxsplit-1 (OWN_IDX_SPLIT, opt-in; /home/steve/dsv41-work/idxsplit/README.md) ------------------------------------
// Prompt blocks (OWN_PX: halves) of at least OWN_IDX_SPLIT_MIN tokens, not checks: at each index layer (2, 8, 14, 20,
// 24, 28, 32, 36) card c computes the index of its tokens [t0[c], t1[c]) only (ix_split: a fixed partition of the
// block's / half's tokens, the same at every layer, so the layer-20 candidate masks and block lists, which only the
// same token reads at layers 24-36, stay on the card that made them). OWN_IDX_SPLIT=1: the indexer's q_b rows, their
// rope, the proj rows, the scores and the selects; =2: the scores and selects (q_b / rope / proj for every token as
// before). Then the card's lists (512 ints per token, in the arena: cidxm[c][slot] = arena + xidxM + slot * 512 * TB)
// go to every peer at the same offsets: OWN_PX_BCS halves by a copy-engine push (bcs_push, waited for by XchgWaitB,
// as the X1..X4 rows), plain blocks by XchgPull (mode 1 publish after the selects, mode 2 wait + copy at ix_wait).
// tpm_layer runs the publish and this index before the attention's q_b rows and rope (independent buffers), so the
// exchange runs beside those; ix_wait sits right before the attention, the first reader of the lists.
// Bits: every token's list comes from the same kernels (the same struct, the same per-token inputs: its query rows,
// weights, score row, candidate row, block list, the same rows of the card's key mirror, which every card holds
// whole) as before; a kernel's per-token work never reads another token's data (work-groups t * gpt .. for token t;
// one work-group per token in the selects), and the forms are chosen from the whole block (lmax, ccm, qb, qr) as
// before, so a share is the whole block's launch restricted to some tokens. OWN_IDX_SPLIT=1 runs gemv_m / RopeRows
// for fewer tokens: every dense form computes each token's row with the same sums whatever the token count (the
// property every block size already relies on; OWN_IDX_SPLIT_CHECK compares these rows bitwise too). The copies move
// bytes only. So every card's lists are the bits it computed before, and so is everything after them.
// Hazards (each list region is written once per block per half, read by that half's attention at the index layer
// and the layers up to the next index layer): (BCS) a push into a peer starts after the producer and lands before
// the peer's XchgWaitB passes; the next push into the same region is a block later, after every card's last
// exchange of this block (X4 of the last layer: every card's readers are done); the source slice is rewritten only
// in the next block (block end: every queue and copy list drained). (pulls) XchgPull's rule: a card rewrites its
// slice only after later exchanges whose flags every peer raised after its copy. The copy flags / exchange numbers
// stay the same on every card (every card pushes / publishes at the same host-order places, also when it has no
// tokens). Short tokens (<= 512 rows) of a split layer: each card fills its own tokens' lists, the rest arrive with
// the exchange (CidxFill's lists: the same bytes whichever card makes them).
// ---- idxsplit-2, bit 2 (OWN_IDX_DSPLIT; the one-token part and the reasoning: backend_sycl_v41.hpp "idxsplit-2") ------
// Blocks of 1-6 tokens outside the prompt halves (checks), layers whose tokens score all rows (not the candidate-only
// layers past 20), from o.idx_dsplit_min rows (the block's longest): each card runs IndexerScoreBM over its rows [r0, r1)
// of every token (ixd_bounds of the block's longest row count rounded up to 32: the same on every card) with the key rows
// and the score rows moved by r0 and lens[t]' = min(lens[t], r1) - r0 (<= 0: the token's work-groups return), so each row
// gets IndexerScoreBM's own sums and the rows [lens[t], lens[t] rounded up to 32) their -inf (r0, r1 multiples of 32, or
// r1 = T); then an XchgPull (mode 0, nslot M, stride SS) copies every peer's rows of every token to the same offsets
// (xscM + t * SS + row) and the unchanged selects read them there. Reuse: as the one-token part (next write at the next
// split layer, after this layer's output-a exchange). Exchange numbers: the decision is host state every card shares.
bool ixm_on(int c, unsigned M, long lmax, bool ccm) const {
    return (o.idx_dsplit & 2u) && o.tp > 1 && xscM && M >= 1 && M <= 6 && !ccm && lmax >= o.idx_dsplit_min &&
           !(o.idx_r == 2 || o.idx_r == 4) && !px_q[c] && !px_run[c] && !o.dev_index_check && !qbm_any();
}
// part (dtopk-2): bit 1 this card's scores, bit 2 the gather (3: both, as always)
void ixm_score(int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, float *sco, size_t SS,
               unsigned part = 3u) {
    unsigned b0[6], b1[6];
    ixd_bounds((lmax + 31) / 32 * 32, b0, b1);
    const unsigned r0 = b0[c], r1 = b1[c];
    if ((part & 1u) && r1 > r0 && (o.idx_ck_r == 2 || o.idx_ck_r == 4)) { // idxbc-2 (OWN_IDX_CK_R): the R-row form
        long cl[MTX] = {};
        for (unsigned t = 0; t < un; ++t) cl[t] = ln[t] > (int)r0 ? std::min(ln[t], (int)r1) - (int)r0 : 0;
        idx_score_r(c, o.idx_ck_r, (int)un, cl, qi, wv, ik_mirror[c][si] + (size_t)r0 * 128, sco + r0, 4096, 32, SS,
                    o.idx_ck_rmaj);
    } else if ((part & 1u) && r1 > r0) {
        using KS = ops41sycl::IndexerScoreBM<Act>;
        constexpr size_t WG = 128;
        KS k{};
        int cl[MTX] = {};
        for (unsigned t = 0; t < un; ++t) cl[t] = ln[t] > (int)r0 ? std::min(ln[t], (int)r1) - (int)r0 : 0;
        k.lens = lens_arg(c, cl, un);
        k.m = un;
        k.gpt = (unsigned)(((size_t)(r1 - r0) + WG - 1) / WG);
        k.qs = 4096;
        k.ws = 32;
        k.ss = SS;
        const uint16_t *ik = ik_mirror[c][si] + (size_t)r0 * 128;
        float *so = sco + r0;
        auto e = qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
            hh.parallel_for(sycl::nd_range<1>((size_t)un * k.gpt * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { k(it, qi, ik, wv, so, &lt[0]); });
        });
        kev(c, kname<KS>(), e);
    }
    if (SS % 4) throw std::runtime_error("OWN_IDX_DSPLIT: the score stride is not a multiple of 4");
    if (part & 2u) ixd_pull(c, (unsigned)(sco - xarena[c]), (unsigned)SS, un, b0, b1); // (sco: token u0's rows; u0 = 0 today)
    if (part & 1u) ++ixm_calls[c];
    if (o.idx_dsplit_check && (part & 2u)) ixm_check(c, si, un, ln, qi, wv, lmax, sco, SS);
}
// idxfilt-1 (OWN_IDX_FILT; sycl_v41_idxfilt.hpp): un tokens' lower bounds LO = s~ - E for rows [0, round32(lmax)) into
// sco (token t at + t * SS; rows past a token's length -inf as the exact kernels), the row norms into ifl_n2[c] and the
// bound factors into ifl_ac[c] (IdxFiltQ + IdxFiltS, two BF16 passes)
// (r0: the rows start at key row r0, sco and ln relative to it: idxfilt-2c's share of a card)
// idxmem-1: the most tokens one filtered call can have on a card: a split block's or half's share (OWN_IDX_SPLIT_MIN ..
// MTX tokens; ix_split), a whole block below OWN_IDX_SPLIT_MIN, a check (dtopk-2: <= 6); ixr_rows' bound, in every mode
unsigned ifl_cap() const {
    unsigned r = std::max(o.idx_split_min > 1 ? o.idx_split_min - 1 : 1u, 8u), a[6], b[6];
    for (unsigned m = std::max(o.idx_split_min, 2u); m <= (unsigned)MTX; ++m) {
        ix_split(m, a, b);
        for (int d = 0; d < o.tp && d < 6; ++d) r = std::max(r, b[d] - a[d]);
    }
    return std::min(r, (unsigned)MTX);
}
void ifl_score(int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, float *sco, size_t SS,
               size_t r0 = 0) {
    if (un > ifl_tcap) throw std::runtime_error("OWN_IDX_FILT: " + std::to_string(un) + " tokens, rows for " + std::to_string(ifl_tcap));
    ops41sycl::IdxFiltQ<Act> kq{};
    kq.qs = 4096, kq.ws = 32, kq.two = true;
    uint16_t *bh = ifl_bh[c], *bl = ifl_bl[c];
    float *ac = ifl_ac[c], *n2 = ifl_n2[c];
    auto e1 = qs[c].submit([&](sycl::handler &hh) {
        hh.parallel_for(sycl::nd_range<1>((size_t)un * ops41sycl::IdxFiltQ<Act>::WG, ops41sycl::IdxFiltQ<Act>::WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { kq(it, qi, wv, bh, bl, ac); });
    });
    kev(c, kname<ops41sycl::IdxFiltQ<Act>>(), e1);
    using KS = ops41sycl::IdxFiltS<Act, 2>;
    KS ks{};
    ks.lens = lens_arg(c, ln, un);
    ks.m = un;
    ks.nr = (unsigned)((lmax + 31) / 32 * 32);
    ks.ss = SS, ks.ws = 32, ks.two = true;
    ks.cm = ifl_cm[c], ks.cms = ifl_cms;
    if ((size_t)ks.nr > (size_t)max_seq + 64) throw std::runtime_error("OWN_IDX_FILT: rows past the norms");
    const uint16_t *ik = ik_mirror[c][si] + r0 * 128;
    const size_t ng = (ks.nr + KS::ROWS - 1) / KS::ROWS;
    auto e2 = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(KS::SLM, hh);
        hh.parallel_for(sycl::nd_range<1>(ng * KS::WG, KS::WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            ks(it, ik, bh, bl, ac, wv, sco, n2, &lt[0]);
        });
    });
    kev(c, kname<KS>(), e2);
}
// idxfilt-4 (OWN_IDX_FILT_BC): the candidate layers' filter: the queries' BF16 parts and bound factors (IdxFiltQ), LO of
// every candidate row (IdxFiltSC), the threshold (IdxFiltTC: the 512th largest LO among them), the exact scores of the
// rows with HI at or above it (IdxFiltXC); bl: token u's block list at bl + u * (2048 + 64)
void ifl_bc(int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, float *sco, size_t SS,
            const int32_t *bl) {
    if (un > ifl_tcap) throw std::runtime_error("OWN_IDX_FILT_BC: " + std::to_string(un) + " tokens, rows for " + std::to_string(ifl_tcap));
    if (!bl) throw std::runtime_error("OWN_IDX_FILT_BC: no block lists");
    ops41sycl::IdxFiltQ<Act> kq{};
    kq.qs = 4096, kq.ws = 32, kq.two = true;
    uint16_t *bh = ifl_bh[c], *bq = ifl_bl[c];
    float *ac = ifl_ac[c], *n2 = ifl_n2[c], *thr = ifl_thr[c];
    auto e1 = qs[c].submit([&](sycl::handler &hh) {
        hh.parallel_for(sycl::nd_range<1>((size_t)un * ops41sycl::IdxFiltQ<Act>::WG, ops41sycl::IdxFiltQ<Act>::WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { kq(it, qi, wv, bh, bq, ac); });
    });
    kev(c, kname<ops41sycl::IdxFiltQ<Act>>(), e1);
    const uint16_t *ik = ik_mirror[c][si];
    using KS = ops41sycl::IdxFiltSC<Act, 1>;
    KS ks{};
    ks.lens = lens_arg(c, ln, un);
    ks.m = un;
    ks.gpt = (2048 + KS::BPG - 1) / KS::BPG;
    ks.ss = SS, ks.ws = 32, ks.bls = 2048 + 64;
    auto e2 = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(KS::SLM, hh);
        hh.parallel_for(sycl::nd_range<1>((size_t)un * ks.gpt * KS::WG, KS::WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            ks(it, ik, bh, bq, ac, wv, bl, sco, n2, &lt[0]);
        });
    });
    kev(c, kname<KS>(), e2);
    ops41sycl::IdxFiltTC<> kt{};
    kt.lens = lens_arg(c, ln, un);
    kt.m = un;
    kt.ss = SS, kt.bls = 2048 + 64;
    launch_wgs<ops41sycl::IdxFiltTC<>::SLM>(c, (size_t)un, ops41sycl::IdxFiltTC<>::WG, kt, (const float *)sco, bl, thr);
    using KX = ops41sycl::IdxFiltXC<Act, 2>;
    KX kx{};
    kx.lens = lens_arg(c, ln, un);
    kx.m = un;
    kx.ns = (2048 + KX::SB - 1) / KX::SB;
    kx.ss = SS, kx.qs = 4096, kx.ws = 32, kx.bls = 2048 + 64;
    auto e3 = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(KX::SLM, hh);
        hh.parallel_for(sycl::nd_range<1>((size_t)un * kx.ns * KX::WG, KX::WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            kx(it, qi, ik, wv, ac, n2, thr, bl, sco, &lt[0]);
        });
    });
    kev(c, kname<KX>(), e3);
}
// idxfilt-2: the thresholds from the filter's per-8-row maxima (IdxFiltT: the 512th largest, and the 2048th at layer
// 20 (blk)), then every row that can still be kept, or hold the largest score of a block that can be kept, gets its
// exact score in sco (IdxFiltX2, 2 blocks of 8 rows per item, 4096 rows per work-group)
void ifl_exact(int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, float *sco, size_t SS,
               bool blk, size_t r0 = 0) {
    if (un > ifl_tcap) throw std::runtime_error("OWN_IDX_FILT: " + std::to_string(un) + " tokens, rows for " + std::to_string(ifl_tcap));
    using KT = ops41sycl::IdxFiltT<>;
    KT kt{};
    kt.lens = lens_arg(c, ln, un);
    kt.m = un;
    kt.cms = ifl_cms;
    kt.blk = blk;
    const float *cm = ifl_cm[c];
    float *thr = ifl_thr[c];
    auto e1 = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(KT::SLM, hh);
        hh.parallel_for(sycl::nd_range<1>((size_t)un * KT::WG, KT::WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { kt(it, cm, thr, &lt[0]); });
    });
    kev(c, kname<KT>(), e1);
    using KX = ops41sycl::IdxFiltX2<Act, 2>;
    KX kx{};
    kx.lens = lens_arg(c, ln, un);
    kx.m = un;
    kx.ns = (unsigned)((lmax + KX::SR - 1) / KX::SR);
    kx.ss = SS, kx.qs = 4096, kx.ws = 32;
    const uint16_t *ik = ik_mirror[c][si] + r0 * 128;
    const float *ac = ifl_ac[c], *n2 = ifl_n2[c];
    auto e2 = qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(KX::SLM, hh);
        hh.parallel_for(sycl::nd_range<1>((size_t)un * kx.ns * KX::WG, KX::WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                            kx(it, qi, ik, wv, ac, n2, thr, sco, &lt[0]);
                        });
    });
    kev(c, kname<KX>(), e2);
}
// ---- dtopk-2 (OWN_IDX_DTOPK_M; the method and its exactness: backend_sycl_v41.hpp "dtopk-1") --------------------------
// A check block's split index layers (ixm_on: 1-6 tokens, every token scores all its rows; layers 2 / 8 / 14 / 20 where
// every token has dtopk-1's row counts) without gathering every card's score rows of every token: ixm_score's own rows
// only (the shares of the block's longest row count, as always), then per token u dtopk-1's stage 1 over this card's
// rows below lens[u] (TopKSelD1<16>; layer 20 also TopKSelDB1<8> over its blocks, which zeroes the token's marks
// [0, lens[u]) as dtopk-1 does), into token u's area at xscKM + u * (o.tp * q.u), this card's chunk at + c * q.u; one
// XchgPull (nslot = the block's tokens, stride o.tp * q.u) copies every peer's chunk of every token; then per token
// dtopk-1's merges (TopKSelDQB: block list + marks; TopKSelDQ: the list) into the outputs the unchanged selects write
// (token u's list at ox + u * 512, block list bl0 + u * (2048 + 64), marks cnd + u * SS). Each token's list, block list
// and marks are dtopk-1's for that token's scores: the same bits as the full selects (dtopk-1's argument, per token).
// The geometry (dtk_geo of the longest row count rounded to 32) and the decision (dtkm_on: every token's row count) are
// host state every card shares: one pull per such layer on every card, as idxsplit-2's gather it replaces. Reuse: as
// dtopk-1's area (the next write at the next such layer, after this layer's later exchanges).
bool dtkm_on(int L, unsigned un, const int *ln) const {
    if (!o.idx_dtopk_m || !xscKM || L > 20 || un < 1 || un > 6) return false;
    for (unsigned u = 0; u < un; ++u)
        if (!dtk_on(L, (long)ln[u])) return false;
    return true;
}
// idxfilt-2c (OWN_IDX_FILT_CK): dtopk-2 with this card's share scored by the pre-filter (ifl_score / ifl_exact over
// rows [r0, r1), lengths relative to r0, thresholds from the share). Exact: a card's K-th largest score is at most the
// overall K-th largest (its rows are a subset), so every row left at its LO is strictly below every row the overall
// select can keep; the selected blocks are candidates on their cards likewise; dtopk-2's stage 1 + merge keep the
// top k of the stored values, which are then the exact scores' (the argument of idxfilt-1, per card). With
// OWN_IDX_FILT=2: dtopk-2 again on exact shares into idxfilt's shadows, compared on the card.
void dtkm_index(int L, int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, float *sco,
                uint8_t *cnd, int32_t *bl0, int32_t *ox, size_t SS) {
    const int T_ = (int)((lmax + 31) / 32 * 32);
    const bool flt = o.idx_filt_ck && L <= 20 && (long)T_ / o.tp >= o.idx_filt_ck_min; // (the same on every card)
    const bool chk = o.idx_dtopk_m == 2, l20 = L == 20;
    dtkm_core(L, c, si, un, ln, qi, wv, lmax, sco, cnd, bl0, ox, SS, flt, nullptr, nullptr, nullptr);
    if (flt && o.idx_filt == 2) {
        if (SS > (size_t)max_seq + 64) throw std::runtime_error("OWN_IDX_FILT=2: score stride past the shadows");
        int32_t *b2 = bl0 ? ifl_bl2[c] : nullptr;
        // ifldiag-1: the first pass's share scores and thresholds, kept on the host
        const bool dg = o.ifl_diag && l20; // (checks: often marks only, no block list)
        std::vector<float> s1;
        unsigned g0 = 0, g1 = 0;
        const DtkGeo qg = dtk_geo(T_, true);
        const size_t TUg = (size_t)o.tp * qg.u;
        std::vector<float> kb1;
        if (dg) {
            g0 = qg.b0[c], g1 = qg.b1[c];
            s1 = ifl_diag_cap(c, un, sco, SS, g0, g1);
            kb1.resize((size_t)un * TUg); // the pulled stage-1 candidates of every card (pass 1)
            qs[c].memcpy(kb1.data(), xarena[c] + xscKM, kb1.size() * 4).wait();
        }
        dtkm_core(L, c, si, un, ln, qi, wv, lmax, sco, cnd, bl0, ox, SS, false, ifl_ox2[c], b2, ifl_cd2[c]);
        if (dg) { // ifldiag-1c: every card's block candidates (value, index) after the pull, pass 1 vs pass 2
            std::vector<float> kb2(kb1.size());
            qs[c].memcpy(kb2.data(), xarena[c] + xscKM, kb2.size() * 4).wait();
            for (unsigned u = 0; u < un; ++u)
                for (int d = 0; d < o.tp; ++d) {
                    const float *p1 = kb1.data() + u * TUg + (size_t)d * qg.u + 2 * qg.nr, *p2 = kb2.data() + u * TUg + (size_t)d * qg.u + 2 * qg.nr;
                    long nd = 0, f = -1;
                    for (unsigned i = 0; i < qg.nb; ++i)
                        if (std::memcmp(p1 + i, p2 + i, 4) || std::memcmp(p1 + qg.nb + i, p2 + qg.nb + i, 4)) nd += 1, f = f < 0 ? (long)i : f;
                    if (nd && ifl_kbd_shown[c] < 40) {
                        ++ifl_kbd_shown[c];
                        std::fprintf(stderr, "IFLDIAG kb L%d card %d token %u/%u len %d: card %d's block candidates differ in %ld of %u "
                                             "(first %ld: pass 1 %.9g @ %.0f, pass 2 %.9g @ %.0f)\n", L, c, u, un, ln[u], d, nd, qg.nb, f,
                                     p1[f], p1[qg.nb + f], p2[f], p2[qg.nb + f]);
                    }
                }
        }
        int32_t *const lo1 = chk ? dtkm_l2[c] : ox;
        int32_t *const bo1 = bl0 ? (chk ? dtkm_bl2[c] : bl0) : nullptr;
        uint8_t *const co1 = chk ? dtkm_cd2[c] : cnd;
        for (unsigned u = 0; u < un; ++u)
            dtk_cmp(c, lo1 + (size_t)u * 512, ifl_ox2[c] + (size_t)u * 512, bo1 ? bo1 + (size_t)u * (2048 + 64) : nullptr,
                    b2 ? b2 + (size_t)u * (2048 + 64) : nullptr, l20 ? co1 + (size_t)u * SS : nullptr,
                    l20 ? ifl_cd2[c] + (size_t)u * SS : nullptr, ln[u] > 0 ? ln[u] : 0, ifl_cnt[c]);
        if (dg) ifl_diag_report(L, c, un, ln, sco, SS, bo1, b2, co1, ifl_cd2[c], s1, g0, g1, "check");
    }
}
// ifldiag-1: after a layer-20 filter compare (the prompt's, or a check's share), a new difference on this card: per
// differing token, the block counts, the blocks in one list only, and over the token's rows in [g0, g1) (s1: the
// filtered pass's stored values, rows from g0; sco now: the exact ones; n2 / ac: the filter's norms (rows from g0) and
// bound factors), the rows whose stored value is not the exact one, by kind: exact-like (|d| <= 8 ulp: a rescored row
// whose sums differ from the reference's), LO above exact (lower bound broken), LO + 2E below exact (upper bound
// broken); the first few of each kind, and the 8 rows of the first differing blocks
uint32_t ifl_diag_seen[TILES] = {};
int ifl_kbd_shown[TILES] = {};
std::vector<float> ifl_diag_cap(int c, unsigned un, const float *sco, size_t SS, unsigned g0, unsigned g1) {
    std::vector<float> v((size_t)un * (g1 > g0 ? g1 - g0 : 0));
    qs[c].wait();
    for (unsigned u = 0; u < un && g1 > g0; ++u)
        qs[c].memcpy(v.data() + (size_t)u * (g1 - g0), sco + (size_t)u * SS + g0, (size_t)(g1 - g0) * 4);
    qs[c].wait();
    return v;
}
void ifl_diag_report(int L, int c, unsigned un, const int *ln, const float *sco, size_t SS, const int32_t *bA, const int32_t *bB,
                     const uint8_t *cA, const uint8_t *cB, const std::vector<float> &s1, unsigned g0, unsigned g1,
                     const char *where) {
    uint32_t h[16] = {};
    qs[c].memcpy(h, ifl_cnt[c], sizeof h).wait();
    if (h[3] == ifl_diag_seen[c]) return;
    ifl_diag_seen[c] = h[3];
    const size_t BL = 2048 + 64, G = g1 > g0 ? g1 - g0 : 0;
    std::vector<int32_t> a((size_t)un * BL, 0), b((size_t)un * BL, 0);
    std::vector<float> th((size_t)2 * un), ac(un), n2(G);
    if (bA && bB) qs[c].memcpy(a.data(), bA, a.size() * 4), qs[c].memcpy(b.data(), bB, b.size() * 4);
    qs[c].memcpy(th.data(), ifl_thr[c], th.size() * 4);
    qs[c].memcpy(ac.data(), ifl_ac[c], ac.size() * 4);
    if (G) qs[c].memcpy(n2.data(), ifl_n2[c], G * 4);
    qs[c].wait();
    std::vector<float> s2(G);
    for (unsigned u = 0; u < un; ++u) {
        const long len = ln[u];
        if (len <= 0) continue;
        std::vector<uint8_t> ma((size_t)len), mb((size_t)len);
        qs[c].memcpy(ma.data(), cA + (size_t)u * SS, (size_t)len);
        qs[c].memcpy(mb.data(), cB + (size_t)u * SS, (size_t)len).wait();
        const int32_t *pa = a.data() + (size_t)u * BL, *pb = b.data() + (size_t)u * BL;
        const int na = std::clamp(pa[0], 0, 2048), nb = std::clamp(pb[0], 0, 2048);
        long md = 0, m0 = -1;
        for (long r = 0; r < len; ++r)
            if (ma[r] != mb[r]) md += 1, m0 = m0 < 0 ? r : m0;
        const bool ld = pa[0] != pb[0] || std::memcmp(pa + 1, pb + 1, (size_t)std::min(na, nb) * 4) != 0;
        if (!ld && !md) continue;
        std::set<int> A(pa + 1, pa + 1 + na), Bs(pb + 1, pb + 1 + nb);
        if (!bA || !bB) { // marks only: the blocks with a marked row, from each pass's marks
            A.clear(), Bs.clear();
            for (long r = 0; r < len; ++r) {
                if (ma[r]) A.insert((int)(r / 8));
                if (mb[r]) Bs.insert((int)(r / 8));
            }
        }
        std::vector<int> onlyA, onlyB;
        for (int x : A) if (!Bs.count(x)) onlyA.push_back(x);
        for (int x : Bs) if (!A.count(x)) onlyB.push_back(x);
        std::fprintf(stderr, "IFLDIAG %s L%d card %d token %u/%u len %ld rows [%u, %u) Lr %.9g Lb %.9g ac %.9g: blocks %d / %d "
                             "(filtered / exact), %zu only filtered, %zu only exact; marks differ %ld rows (first %ld)\n",
                     where, L, c, u, un, len, g0, g1, th[2 * u], th[2 * u + 1], ac[u], bA && bB ? pa[0] : (int)A.size(),
                     bA && bB ? pb[0] : (int)Bs.size(), onlyA.size(), onlyB.size(), md, m0);
        { // the differing marks as row ranges (first 8), and per range whether its block is marked in each pass
            int shown_r = 0;
            for (long r = 0; r < len && shown_r < 8;) {
                if (ma[r] == mb[r]) { ++r; continue; }
                long e = r;
                while (e < len && ma[e] != mb[e] && ma[e] == ma[r]) ++e;
                std::fprintf(stderr, "IFLDIAG   marks rows [%ld, %ld): filtered %d exact %d (block %ld..%ld)\n", r, e, ma[r], mb[r], r / 8, (e - 1) / 8);
                ++shown_r, r = e;
            }
        }
        if (!G) continue;
        qs[c].memcpy(s2.data(), sco + (size_t)u * SS + g0, G * 4).wait();
        const float *v1 = s1.data() + (size_t)u * G;
        const long hiR = std::min<long>(len, (long)g1) - (long)g0;
        long neq = 0, nx = 0, nlo = 0, nhi = 0, nok = 0, shown = 0;
        for (long r = 0; r < hiR; ++r) {
            const float x1 = v1[r], x2 = s2[r];
            if (std::memcmp(&x1, &x2, 4) == 0) { ++neq; continue; }
            const float E = ac[u] * n2[r] + 1e-30f, d = x2 - x1;
            const float ulp = std::max(std::fabs(x2), 1e-30f) * 1.2e-7f;
            int kind = std::fabs(d) <= 8 * ulp ? 1 : d < 0 ? 2 : d > 2 * E ? 3 : 0;
            (kind == 1 ? nx : kind == 2 ? nlo : kind == 3 ? nhi : nok) += 1;
            if (kind && shown < 12) {
                ++shown;
                std::fprintf(stderr, "IFLDIAG   row %ld (block %ld) %s: stored %.9g exact %.9g E %.9g n2 %.9g\n", r + (long)g0,
                             (r + (long)g0) / 8, kind == 1 ? "exact-like (sums differ)" : kind == 2 ? "LO above exact" : "LO + 2E below exact",
                             x1, x2, E, n2[r]);
            }
        }
        std::fprintf(stderr, "IFLDIAG   rows [%u, %ld): %ld same, %ld LO within bounds, %ld exact-like, %ld LO above exact, %ld LO + 2E below exact\n",
                     g0, (long)g0 + hiR, neq, nok, nx, nlo, nhi);
        int bs = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int x : pass ? onlyB : onlyA) {
                const long b0 = (long)x * 8 - (long)g0;
                if (b0 < 0 || b0 >= hiR || bs >= 6) continue;
                ++bs;
                std::string ln1, ln2;
                char t[64];
                float k1 = -INFINITY, k2 = -INFINITY, bmh = -INFINITY;
                for (long r = b0; r < std::min(b0 + 8, hiR); ++r) {
                    std::snprintf(t, sizeof t, " %.9g", v1[r]), ln1 += t;
                    std::snprintf(t, sizeof t, " %.9g", s2[r]), ln2 += t;
                    k1 = std::max(k1, v1[r]), k2 = std::max(k2, s2[r]);
                    bmh = std::max(bmh, v1[r] + 2 * (ac[u] * n2[r] + 1e-30f));
                }
                std::fprintf(stderr, "IFLDIAG   block %d only %s%s: key stored %.9g exact %.9g, largest stored+2E %.9g\n"
                                     "IFLDIAG     stored:%s\nIFLDIAG     exact: %s\n",
                             x, pass ? "exact" : "filtered", (long)x == (len + 7) / 8 - 1 ? " (newest)" : "", k1, k2, bmh,
                             ln1.c_str(), ln2.c_str());
            }
    }
}
// dtopk-2's index layer (flt: this card's share by the pre-filter; lo_o / bo_o / co_o: outputs in place of the usual)
void dtkm_core(int L, int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, float *sco,
               uint8_t *cnd, int32_t *bl0, int32_t *ox, size_t SS, bool flt, int32_t *lo_o, int32_t *bo_o, uint8_t *co_o) {
    const bool l20 = L == 20, chk = o.idx_dtopk_m == 2;
    const int T_ = (int)((lmax + 31) / 32 * 32); // (ixm_score's shares: ixd_bounds of this)
    const DtkGeo q = dtk_geo(T_, l20);
    if (q.u > dtk_umax) throw std::runtime_error("OWN_IDX_DTOPK_M: more rows than the candidate area was made for");
    const unsigned r0 = q.b0[c], r1 = q.b1[c];
    if (flt) { // idxfilt-2c: this card's share by the pre-filter
        int lnl[MTX] = {};
        long ml = 0;
        for (unsigned u = 0; u < un; ++u)
            lnl[u] = (int)std::clamp<long>((long)ln[u] - (long)r0, 0, (long)(r1 - r0)), ml = std::max<long>(ml, lnl[u]);
        if (ml > 0) {
            ifl_score(c, si, un, lnl, qi, wv, ml, sco + r0, SS, r0);
            ifl_exact(c, si, un, lnl, qi, wv, ml, sco + r0, SS, l20, r0);
        }
        ++iflk_calls[c], iflk_tok[c] += un;
    } else {
        ixm_score(c, si, un, ln, qi, wv, lmax, sco, SS, 1u); // this card's rows of every token, no gather
    }
    const size_t TU = (size_t)o.tp * q.u; // one token's area: every card's chunk
    float *const kb = xarena[c] + xscKM;
    // (check: into the shadows; the unchanged selects write the outputs)
    int32_t *const lo = lo_o ? lo_o : chk ? dtkm_l2[c] : ox;
    int32_t *const bo = bl0 ? (bo_o ? bo_o : chk ? dtkm_bl2[c] : bl0) : nullptr;
    uint8_t *const co = co_o ? co_o : chk ? dtkm_cd2[c] : cnd;
    constexpr size_t SLM = (size_t)DtkR1::NSG * 256 + 8;
    if (o.idx_dtopk_mb && un > 1) { // OWN_IDX_DTOPK_MB: every token in one launch per kernel (the same groups' work)
        ops41sycl::DtkTok6 lpv{}, nbv{}, nwv{}, lnv{};
        for (unsigned u = 0; u < un; ++u) {
            const long len = ln[u];
            const int lp = (int)std::clamp<long>(len - (long)r0, 0, (long)(r1 - r0));
            const int nbl = (lp + 7) / 8, bb0 = (int)(r0 / 8), last = (int)((len + 7) / 8) - 1;
            lpv.v[u] = lp, nbv.v[u] = nbl, nwv.v[u] = last >= bb0 && last < bb0 + nbl ? last - bb0 : -1, lnv.v[u] = (int)len;
        }
        float *mine = kb + (size_t)c * q.u; // (token 0's chunk; token u's at + u * TU)
        const float *s0 = sco + r0;
        launch_local_g<SLM>(c, (size_t)q.gr * un, DtkR1::WG,
                            ops41sycl::TopKSelD1M<16>{DtkR1{{0, DTK_K, 0, 0, 0, 0, 0}, (int)r0}, (unsigned)q.gr, lpv, SS, TU}, s0,
                            mine, mine + q.nr);
        if (l20)
            launch_local_g<SLM>(c, (size_t)q.gb * un, DtkB1::WG,
                                ops41sycl::TopKSelDB1M<8>{DtkB1{{0, DTK_KB, 0, 0, 0, 8, 0}, (int)(r0 / 8), -1, 0}, (unsigned)q.gb,
                                                          nbv, lpv, nwv, lnv, SS, TU, SS},
                                s0, mine + 2 * q.nr, mine + 2 * q.nr + q.nb, co);
        unsigned c0[6] = {}, c1[6] = {};
        for (int d = 0; d < o.tp; ++d) c0[d] = (unsigned)d * q.u, c1[d] = (unsigned)(d + 1) * q.u;
        ixd_pull(c, (unsigned)xscKM, (unsigned)TU, un, c0, c1);
        if (l20) {
            const int n = o.tp * (int)q.nb, qc = ops41sycl::qsel_span(n);
            auto go = [&](auto mc) {
                constexpr int M = decltype(mc)::value;
                launch_local_g<SLM>(c, un, 1024,
                                    ops41sycl::TopKSelDQBM<M>{ops41sycl::TopKSelDQB<M>{n, (int)q.nb, q.u, DTK_KB, 0}, lnv, TU,
                                                              (size_t)(2048 + 64), SS},
                                    (const float *)(kb + 2 * q.nr), (const float *)(kb + 2 * q.nr + q.nb), bo, co);
            };
            if (qc <= 16) go(std::integral_constant<int, 16>{});
            else if (qc <= 32) go(std::integral_constant<int, 32>{});
            else if (qc <= 64) go(std::integral_constant<int, 64>{});
            else if (qc <= 96) go(std::integral_constant<int, 96>{});
            else throw std::runtime_error("OWN_IDX_DTOPK_M: more block candidates than one work-group holds");
        }
        {
            const int n = o.tp * (int)q.nr, qc = ops41sycl::qsel_span(n);
            auto go = [&](auto mc) {
                constexpr int M = decltype(mc)::value;
                launch_local_g<SLM>(c, un, 1024,
                                    ops41sycl::TopKSelDQM<M>{ops41sycl::TopKSelDQ<M>{n, (int)q.nr, q.u, DTK_K, 128, 512}, TU,
                                                             (size_t)512},
                                    (const float *)kb, (const float *)(kb + q.nr), lo);
            };
            if (qc <= 16) go(std::integral_constant<int, 16>{});
            else if (qc <= 32) go(std::integral_constant<int, 32>{});
            else if (qc <= 64) go(std::integral_constant<int, 64>{});
            else if (qc <= 96) go(std::integral_constant<int, 96>{});
            else throw std::runtime_error("OWN_IDX_DTOPK_M: more row candidates than one work-group holds");
        }
        ++dtkm_calls[c];
        dtkm_tok[c] += (long)un;
        return;
    }
    for (unsigned u = 0; u < un; ++u) {
        const long len = ln[u];
        const int lp = (int)std::clamp<long>(len - (long)r0, 0, (long)(r1 - r0)); // its rows below len
        float *mine = kb + (size_t)u * TU + (size_t)c * q.u;
        const float *su = sco + (size_t)u * SS + r0;
        launch_local_g<SLM>(c, (size_t)q.gr, DtkR1::WG, DtkR1{{lp, DTK_K, 0, 0, 0, 0, 0}, (int)r0}, su,
                            (const uint8_t *)nullptr, mine, mine + q.nr);
        if (l20) {
            const int nbl = (lp + 7) / 8, bb0 = (int)(r0 / 8), last = (int)((len + 7) / 8) - 1;
            const int newest = last >= bb0 && last < bb0 + nbl ? last - bb0 : -1;
            launch_local_g<SLM>(c, (size_t)q.gb, DtkB1::WG, DtkB1{{nbl, DTK_KB, 0, 0, 0, 8, lp}, bb0, newest, (int)len}, su,
                                mine + 2 * q.nr, mine + 2 * q.nr + q.nb, co + (size_t)u * SS);
        }
    }
    unsigned c0[6] = {}, c1[6] = {};
    for (int d = 0; d < o.tp; ++d) c0[d] = (unsigned)d * q.u, c1[d] = (unsigned)(d + 1) * q.u;
    ixd_pull(c, (unsigned)xscKM, (unsigned)TU, un, c0, c1);
    for (unsigned u = 0; u < un; ++u) {
        const float *ku = kb + (size_t)u * TU;
        if (l20) dtk_merge_blocks(c, q, (long)ln[u], bo ? bo + (size_t)u * (2048 + 64) : nullptr, co + (size_t)u * SS, ku);
        dtk_merge_rows(c, q, lo + (size_t)u * 512, ku);
    }
    ++dtkm_calls[c];
    dtkm_tok[c] += (long)un;
}
// dtopk-2 check (OWN_IDX_DTOPK_M=2): every token's shadow list (block list, marks) against the unchanged selects'
void dtkm_cmp(int L, int c, unsigned un, const int *ln, const int32_t *ox, const int32_t *bl0, const uint8_t *cnd, size_t SS) {
    const bool l20 = L == 20;
    for (unsigned u = 0; u < un; ++u) {
        const int32_t *ba = l20 && bl0 ? bl0 + (size_t)u * (2048 + 64) : nullptr;
        const int32_t *bb = ba ? dtkm_bl2[c] + (size_t)u * (2048 + 64) : nullptr;
        dtk_cmp(c, ox + (size_t)u * 512, dtkm_l2[c] + (size_t)u * 512, ba, bb, l20 ? cnd + (size_t)u * SS : nullptr,
                l20 ? dtkm_cd2[c] + (size_t)u * SS : nullptr, l20 ? (long)ln[u] : 0, dtkm_cnt[c]);
        ++dtkm_chk[c];
        if (l20) ++dtkm_chkb[c];
    }
}
// OWN_IDX_DSPLIT_CHECK: the full launch (tpm_index's IndexerScoreBM) into the block's score rows, every token's rows
// [0, lens[t] rounded up to 32) compared bitwise with the gathered ones (on the card: diagnostic only)
void ixm_check(int c, int si, unsigned un, const int *ln, const act_t *qi, const act_t *wv, long lmax, const float *sco,
               size_t SS) {
    const Scratch &b = scm[c][px_tok];
    using KS = ops41sycl::IndexerScoreBM<Act>;
    constexpr size_t WG = 128;
    KS k{};
    k.lens = lens_arg(c, ln, un);
    k.m = un;
    k.gpt = (unsigned)((((lmax + 31) / 32 * 32) + WG - 1) / WG);
    k.qs = 4096;
    k.ws = 32;
    k.ss = SS;
    const uint16_t *ik = ik_mirror[c][si];
    float *so = b.score;
    qs[c].submit([&](sycl::handler &hh) {
        sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
        hh.parallel_for(sycl::nd_range<1>((size_t)un * k.gpt * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { k(it, qi, ik, wv, so, &lt[0]); });
    });
    for (unsigned t = 0; t < un; ++t) { // compared on the card (ixd_cmp: no host wait; the total is read at the end)
        if (ln[t] <= 0) continue;
        const size_t T = (size_t)(ln[t] + 31) / 32 * 32;
        ixd_cmp(c, b.score + t * SS, sco + t * SS, T);
        ++ixd_chk[c];
        ixd_rows[c] += (long)T;
    }
}
struct IxPend {
    int kind = 0; // 0 none, 1 copy-engine push (seq: push number), 2 pull (seq: exchange number)
    uint32_t seq = 0;
    unsigned off = 0, a[6] = {}, b[6] = {}, m = 0, pt = 0;
    int slot = 0, L = 0;
};
IxPend ixp[TILES];
unsigned xidxM = 0;                  // OWN_IDX_SPLIT: arena offset of the 8 index slots' lists (mt_offsets)
int32_t *ixl2[TILES] = {};           // OWN_IDX_SPLIT_CHECK: the full index's lists (mtb_n() tokens)
act_t *ixq2[TILES] = {}, *ixw2[TILES] = {}; // ... the card's own query / proj rows (OWN_IDX_SPLIT=1)
long ixc_n[TILES] = {}, ixc_lists[TILES] = {}, ixc_bad[TILES] = {}, ixc_qrows[TILES] = {}, ixc_qbad[TILES] = {};
// card d's tokens [t0[d], t1[d]) of a block (OWN_PX: half) of M tokens (OWN_IDX_SPLIT_W weights; unset: equal)
void ix_split(unsigned M, unsigned *t0, unsigned *t1) const {
    long w[TILES] = {}, W = 0;
    bool set = false;
    for (int d = 0; d < o.tp; ++d) set |= o.idx_split_w[d] > 0;
    for (int d = 0; d < o.tp; ++d) W += w[d] = set ? std::max(o.idx_split_w[d], 0) : 1;
    long cw = 0;
    unsigned prev = 0;
    for (int d = 0; d < 6; ++d) {
        t0[d] = t1[d] = 0;
        if (d >= o.tp) continue;
        cw += w[d];
        const unsigned e = d == o.tp - 1 ? M : (unsigned)std::min<long>(M, ((long)M * cw + W / 2) / W);
        t0[d] = prev;
        t1[d] = prev = std::max(prev, e);
    }
}
// whether card c's index layers of the running block (OWN_PX: half) of M tokens run split (host state the same on
// every card: options, block size, whether the block runs as halves on the copy engines)
bool ix_on(int c, unsigned M) const {
    if (!o.idx_split || !mt_small || mt_heads || o.dev_index_check || M < o.idx_split_min || M > (unsigned)MTX) return false;
    if (qbm_any()) return false;
    return px_run[c] ? bcs_blk() : !px_q[c]; // (OWN_PX without OWN_PX_BCS: not split)
}
// the lists' pull (plain blocks): XchgPull over every card's tokens [a[d], b[d]) x 512 words at arena offset off;
// mode 1 publishes (a new exchange number), mode 2 waits for number seq and copies
uint32_t ix_pull(int c, unsigned off, const unsigned *a, const unsigned *b, int mode, uint32_t seq) {
    float *P[TILES] = {};
    for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
    if (mode != 2) seq = ++xseq[c];
    ops41sycl::XchgPull x{o.tp, c, off, 0u, 1u, {}, {}, seq, XSPIN, mode};
    x.lb = o.xpull_lb ? 1 : 0;
    size_t nv = 0;
    for (int d = 0; d < 6; ++d) x.b0[d] = a[d] * 512u, x.b1[d] = b[d] * 512u;
    for (int d = 0; d < o.tp; ++d)
        if (d != c) nv += (x.b1[d] - x.b0[d]) / 4;
    const size_t nwg = mode == 1 ? 1 : std::clamp<size_t>((nv + 511) / 512, 4, 64);
    if (tl_on[c]) tl_x[c] = {(int16_t)-1, (int16_t)-1, (int8_t)mode};
    auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 256, 256), XPullK128{x, P[0], P[1], P[2], P[3], P[4], P[5], xerr[c]});
    kev(c, kname<ops41sycl::XchgPull>(), e);
    return seq;
}
// before the attention of a split index layer: every peer's lists in place (OWN_IDX_SPLIT_CHECK: compared)
void ix_wait(int c) {
    IxPend &q = ixp[c];
    if (!q.kind) return; // (no long token: nothing was split; every card the same)
    if (q.kind == 1) bcs_wait(c, q.seq);
    else ix_pull(c, q.off, q.a, q.b, 2, q.seq);
    q.kind = 0;
    if (o.idx_split_check) ix_check(c, q);
}
// OWN_IDX_SPLIT_CHECK: the gathered lists of every token against the full index's (ixl2), and (OWN_IDX_SPLIT=1) the
// card's own query / proj rows against the full ones, bitwise (host; the card waits)
void ix_check(int c, const IxPend &q) {
    const size_t n = (size_t)q.m * 512;
    std::vector<int32_t> a(n), r(n);
    qs[c].memcpy(a.data(), cidxm[c][q.slot] + (size_t)q.pt * 512, n * 4);
    qs[c].memcpy(r.data(), ixl2[c] + (size_t)q.pt * 512, n * 4).wait();
    long bad = 0, first = -1;
    for (unsigned t = 0; t < q.m; ++t)
        if (std::memcmp(a.data() + (size_t)t * 512, r.data() + (size_t)t * 512, 2048)) {
            if (first < 0) first = t;
            ++bad;
        }
    long qbad = 0, qn = 0;
    const unsigned u0 = q.a[c], un = q.b[c] - q.a[c];
    if (o.idx_split == 1 && un) {
        const Scratch &b = scm[c][q.pt];
        std::vector<act_t> x((size_t)un * 4096), y((size_t)un * 4096), v((size_t)un * 32), w((size_t)un * 32);
        qs[c].memcpy(x.data(), b.qi + (size_t)u0 * 4096, x.size() * sizeof(act_t));
        qs[c].memcpy(y.data(), ixq2[c] + ((size_t)q.pt + u0) * 4096, y.size() * sizeof(act_t));
        qs[c].memcpy(v.data(), b.wv + (size_t)u0 * 32, v.size() * sizeof(act_t));
        qs[c].memcpy(w.data(), ixw2[c] + ((size_t)q.pt + u0) * 32, w.size() * sizeof(act_t)).wait();
        for (unsigned t = 0; t < un; ++t) {
            ++qn;
            if (std::memcmp(x.data() + (size_t)t * 4096, y.data() + (size_t)t * 4096, 4096 * sizeof(act_t)) ||
                std::memcmp(v.data() + (size_t)t * 32, w.data() + (size_t)t * 32, 32 * sizeof(act_t)))
                ++qbad;
        }
    }
    const long k = ++ixc_n[c];
    ixc_lists[c] += q.m, ixc_bad[c] += bad, ixc_qrows[c] += qn, ixc_qbad[c] += qbad;
    if (bad || qbad)
        std::fprintf(stderr, "OWN_IDX_SPLIT_CHECK: card %d layer %d (%u tokens from %u): %ld lists DIFFER (first token %ld), "
                             "%ld of %ld own q/proj rows differ\n", c, q.L, q.m, q.pt, bad, first, qbad, qn);
    else if ((k & (k - 1)) == 0)
        std::fprintf(stderr, "OWN_IDX_SPLIT_CHECK: card %d: %ld exchanges, %ld lists compared, %ld differ; %ld own q/proj rows, %ld differ\n",
                     c, k, ixc_lists[c], ixc_bad[c], ixc_qrows[c], ixc_qbad[c]);
}
// ---- prt-1 (OWN_PRT, opt-in; /home/steve/dsv41-work/prt/README.md) --------------------------------------------------
// Prompt blocks (OWN_PX: halves) of OWN_PRT_MIN..MTX tokens, not checks / draft steps: work that every card repeated
// for every token runs for the card's tokens [t0[c], t1[c]) only (prt_split: whole units of 16 tokens, OWN_PRT_W
// weights, the same partition at every layer), then the card's rows go to every peer at the same arena offsets
// (bits copied). Bit 1, the router (phase 3a): the logits (ffn_gate_inp rows) and the top-k (RoutePMRows / RoutePM
// work-groups) of the card's tokens; ids and weights live in the arena (xrtM: ids, then weights, prt_rs() words each,
// token t at 6 t); gathered before phase 3b's expert groups. Bit 2, q_a + kv (OWN_PX halves, end of phase 0a): both
// matrices' rows of the card's tokens into qkv-1's arena slots (xqk + t * QKN), gathered before phase 0b's norms,
// which read the slots (stride QKN) as qkv-1's. OWN_PX_BCS=1 halves push on the copy engine (bcs_push, XchgWaitB at
// the reader); plain blocks (bit 1 only) publish with XchgPull mode 1 and pull with mode 2. px_layers runs phase 0a
// (bit 2) / phase 3a (bit 1) of both halves before the next phase of either, so each gather runs beside the other
// half's work (bits 4 / 8, diagnostic: the old order, each gather waited for right after its push).
// Bits: every dense form computes each (row, token) with the same sums whatever the token count (the property every
// block size relies on; idxsplit-1 / qkv-1 shares are the same kind of call); RouteP of token t reads only token t's
// logits and writes only token t's ids / weights; the copies move bytes. Hazards: README section 3 (the bcs-1 chain;
// the next producer of a card's slice runs after a wait for an exchange that every peer pushed after reading it).
struct PrtPend {
    int kind = 0; // 0 none, 1 copy-engine push (seq: push number), 2 pull (seq: exchange number)
    uint32_t seq = 0;
    unsigned off = 0, a[6] = {}, b[6] = {}; // (pulls: arena offset, every card's words [a[d], b[d]) of each slot)
};
PrtPend prt_r[TILES][2], prt_q[TILES][2]; // per card and half (plain blocks: [0]): the router's, q_a + kv's
unsigned xrtM = 0;                        // OWN_PRT: arena offset of the router's ids (then weights, + prt_rs())
size_t prt_rs() const { return ((size_t)6 * mtba_n() + 15) & ~(size_t)15; } // words per slot (6 per token, MTA tokens)
// card d's tokens [t0[d], t1[d]) of a block (OWN_PX: half) of M tokens: whole units of 16 tokens (the last card's
// share ends at M), cumulative rounding of the OWN_PRT_W weights (all 0 over the tp cards: equal)
void prt_split(unsigned M, unsigned *t0, unsigned *t1) const {
    const unsigned U = (M + 15) / 16;
    long W = 0;
    for (int d = 0; d < o.tp; ++d) W += std::max(o.prt_w[d], 0);
    long cw = 0;
    unsigned prev = 0;
    for (int d = 0; d < 6; ++d) {
        t0[d] = t1[d] = 0;
        if (d >= o.tp) continue;
        cw += W ? std::max(o.prt_w[d], 0) : 1;
        const long WW = W ? W : o.tp;
        const unsigned e = d == o.tp - 1 ? U : (unsigned)std::min<long>(U, ((long)U * cw + WW / 2) / WW);
        t0[d] = std::min(16u * prev, M);
        prev = std::max(prev, e);
        t1[d] = std::min(16u * prev, M);
    }
}
// whether card c's block (OWN_PX: half) of M tokens runs OWN_PRT's splits (host state the same on every card:
// options, block size, whether the block runs as halves on the copy engines). The router / q_a launches must carry
// no rider: the dot rows in their own launches (OWN_MT_SKDOTS from OWN_MT_SKDOTS_MIN tokens on; no OWN_MT_RIDE rows)
bool prt_on(int c, unsigned M) const {
    if (!o.prt || !mt_small || mt_heads || dr_step || M < o.prt_min || M > (unsigned)MTX) return false;
    if (qbm_any() || mt_idstat || !mt_skdots || M < mt_skdots_min) return false;
    return px_run[c] ? bcs_blk() && o.px_bcs == 1 && M % 16 == 0 : !px_q[c];
}
// bit 2: card c's half of M tokens at layer prefix p runs q_a + kv by tokens (OWN_PX halves only; qkv_on's matrix
// conditions; xqk holds a slot per token of the largest block)
bool prt_qkv_on(int c, const std::string &p, unsigned M) const {
    if (!(o.prt & 2u) || !xqk || qk_slots < (unsigned)mtba_n() || !px_run[c] || !prt_on(c, M)) return false;
    const auto &ea = we(p + "attn_q_a.weight"), &eb = we(p + "attn_kv.weight");
    const auto &da = wgt[c].at(p + "attn_q_a.weight"), &db = wgt[c].at(p + "attn_kv.weight");
    return da.packed && db.packed && ea.type == eb.type && ea.cols == 5120 && eb.cols == 5120 &&
           da.nrows == (unsigned)g.qrank && db.nrows == (unsigned)g.hd && g.qrank + g.hd == (int)QKN &&
           (ea.type == iq3::Type::Q8_0 || ea.type == iq3::Type::Q6_K);
}
// the router rows' pull (plain blocks): XchgPull over every card's words [a[d], b[d]) of both slots (ids, weights) at
// arena offset q.off; mode 1 publishes (a new exchange number), mode 2 waits for number seq and copies
uint32_t prt_pull(int c, const PrtPend &q, int mode, uint32_t seq) {
    float *P[TILES] = {};
    for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
    if (mode != 2) seq = ++xseq[c];
    ops41sycl::XchgPull x{o.tp, c, q.off, (unsigned)prt_rs(), 2u, {}, {}, seq, XSPIN, mode};
    x.lb = o.xpull_lb ? 1 : 0;
    size_t nv = 0;
    for (int d = 0; d < 6; ++d) x.b0[d] = q.a[d], x.b1[d] = q.b[d];
    for (int d = 0; d < o.tp; ++d)
        if (d != c) nv += 2 * ((x.b1[d] - x.b0[d]) / 4);
    const size_t nwg = mode == 1 ? 1 : std::clamp<size_t>((nv + 511) / 512, 4, 64);
    if (tl_on[c]) tl_x[c] = {(int16_t)-1, (int16_t)-1, (int8_t)mode};
    auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 256, 256), XPullK128{x, P[0], P[1], P[2], P[3], P[4], P[5], xerr[c]});
    kev(c, kname<ops41sycl::XchgPull>(), e);
    return seq;
}
// bit 1, after the card's top-k: its ids / weights rows to every peer (every card at the same host-order place, also
// with no tokens: the push / exchange numbers stay the same on every card)
void prt_route_send(int c, unsigned M) {
    if (xr2[c].on) throw std::runtime_error("OWN_PRT: a second region armed before the router exchange");
    unsigned t0[6], t1[6];
    prt_split(M, t0, t1);
    PrtPend &q = prt_r[c][px_run[c] ? px_hh[c] : 0];
    if (q.kind) throw std::runtime_error("OWN_PRT: a router exchange left pending");
    q.off = xrtM + 6u * (unsigned)px_tok;
    if (px_run[c]) { // OWN_PX_BCS=1 (prt_on): the card's rows of both slots on its copy engine, after the top-k
        q.kind = 1;
        q.seq = bcs_push(c, q.off, (unsigned)prt_rs(), 2u, 6u * t0[c], 6u * t1[c], (const XR2 *)nullptr);
        return;
    }
    for (int d = 0; d < 6; ++d) q.a[d] = 6u * t0[d], q.b[d] = 6u * t1[d];
    q.b[o.tp - 1] = (q.b[o.tp - 1] + 3u) & ~3u; // (XchgPull: multiples of 4 words; the 2 extra words are token M's)
    q.kind = 2;
    q.seq = prt_pull(c, q, 1, 0);
}
// bit 1, before phase 3b's first reader (the expert groups): every peer's router rows in place
void prt_route_wait(int c) {
    PrtPend &q = prt_r[c][px_run[c] ? px_hh[c] : 0];
    if (!q.kind) throw std::runtime_error("OWN_PRT: no router exchange to wait for");
    if (q.kind == 1) bcs_wait(c, q.seq);
    else prt_pull(c, q, 2, q.seq);
    q.kind = 0;
}
// bit 2, end of phase 0a (the pre-norm's xn of every token done): the card's tokens' q_a + kv rows into the arena
// slots, then pushed to every peer (one contiguous range of whole slots)
void prt_qkv_send(int c, const std::string &p, unsigned M, const act_t *xn) {
#ifndef OWN41_ACT_BF16
    unsigned t0[6], t1[6];
    prt_split(M, t0, t1);
    const unsigned u0 = t0[c], un = t1[c] - t0[c];
    const size_t pt = (size_t)px_tok, H = g.h;
    float *y = xarena[c] + xqk + (pt + u0) * QKN;
    if (un) {
        gemv_m(c, p + "attn_q_a.weight", xn + (size_t)u0 * H, H, y, QKN, 0, un);
        gemv_m(c, p + "attn_kv.weight", xn + (size_t)u0 * H, H, y + g.qrank, QKN, 0, un);
    }
    PrtPend &q = prt_q[c][px_hh[c]];
    if (q.kind) throw std::runtime_error("OWN_PRT: a q_a + kv exchange left pending");
    q.kind = 1;
    q.seq = bcs_push(c, (unsigned)(xqk + pt * QKN), QKN, 1u, u0 * QKN, t1[c] * QKN, (const XR2 *)nullptr);
#else
    (void)c, (void)p, (void)M, (void)xn;
    throw std::runtime_error("OWN_PRT: F32 activations only");
#endif
}
// bit 2, start of phase 0b: every peer's q_a + kv rows in place
void prt_q_wait(int c) {
    PrtPend &q = prt_q[c][px_hh[c]];
    if (q.kind != 1) throw std::runtime_error("OWN_PRT: no q_a + kv exchange to wait for");
    bcs_wait(c, q.seq);
    q.kind = 0;
}
// OWN_IDX_CAND=2, blocks (one call in 37 per card): each token's candidate-only scores and list against the full score (score2m) and the
// masked select over all its rows (list2m), bitwise; the block lists against the masks
long icc_m_n[TILES] = {};
void idx_cand_check_m(int L, int c, int si, int M, const int *lens, int slot) {
    if (icc_m_n[c]++ % 37) return; // one block layer in 37 (a prompt's blocks would copy ~9 bytes per row each)
    const Scratch &b = scm[c][px_tok]; // (OWN_PX excludes OWN_IDX_CAND=2; kept consistent)
    const size_t SS = (size_t)max_seq + 64;
    long lmax = 0;
    for (int t = 0; t < M; ++t) lmax = std::max<long>(lmax, lens[t]);
    {
        using KS = ops41sycl::IndexerScoreBM<Act>;
        constexpr size_t WG = 128;
        KS k{};
        k.lens = lens_arg(c, lens, (unsigned)M);
        k.m = (unsigned)M;
        k.gpt = (unsigned)((((lmax + 31) / 32 * 32) + WG - 1) / WG);
        k.qs = 4096;
        k.ws = 32;
        k.ss = SS;
        const act_t *qi = b.qi, *wv = b.wv;
        const uint16_t *ik = ik_mirror[c][si];
        float *sco = score2m[c];
        qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
            hh.parallel_for(sycl::nd_range<1>((size_t)M * k.gpt * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { k(it, qi, ik, wv, sco, &lt[0]); });
        });
    }
    using KR = ops41sycl::TopKSelP<false>;
    constexpr size_t SLM = (size_t)KR::NSG * 256 + 8;
    ops41sycl::TopKSelM<false> kt{};
    kt.lens = lens_arg(c, lens, (unsigned)M);
    kt.m = (unsigned)M;
    kt.mask = true;
    kt.ss = SS;
    kt.cs = SS;
    launch_wgs<SLM>(c, (size_t)M, KR::WG, kt, (const float *)score2m[c], b.cand, list2m[c]);
    qs[c].wait();
    for (int t = 0; t < M; ++t) {
        if (lens[t] <= 0) continue;
        const long len = lens[t];
        std::vector<float> a(len), f(len);
        std::vector<uint8_t> cm(len);
        std::vector<int32_t> la(512), lb(512), bl(2049);
        qs[c].memcpy(a.data(), b.score + t * SS, (size_t)len * 4);
        qs[c].memcpy(f.data(), score2m[c] + t * SS, (size_t)len * 4);
        qs[c].memcpy(cm.data(), b.cand + t * SS, (size_t)len);
        qs[c].memcpy(bl.data(), blm[c] + (size_t)t * (2048 + 64), 2049 * 4);
        qs[c].memcpy(la.data(), cidxm[c][slot] + (size_t)t * 512, 512 * 4);
        qs[c].memcpy(lb.data(), list2m[c] + (size_t)t * 512, 512 * 4).wait();
        long ncand = 0, sbad = 0;
        for (long j = 0; j < len; ++j)
            if (cm[j]) { ++ncand; if (std::memcmp(&a[j], &f[j], 4)) ++sbad; }
        bool lbad = la != lb, bbad = bl[0] < 0 || bl[0] > 2048;
        if (!bbad) {
            std::vector<uint8_t> m2(len, 0);
            for (int i = 0; i < bl[0]; ++i) {
                if (i && bl[1 + i] <= bl[i]) bbad = true;
                for (long j = (long)bl[1 + i] * 8; j < std::min<long>((long)bl[1 + i] * 8 + 8, len); ++j) m2[j] = 1;
            }
            if (m2 != cm) bbad = true;
        }
        const bool bad = sbad || lbad || bbad;
        const long n = ++icc_calls, nb_ = bad ? ++icc_bad : icc_bad.load();
        if (bad && nb_ <= 5)
            fprintf(stderr, "idx_cand check (blocks): MISMATCH card %d layer %d token %d len %ld: %ld of %ld candidate "
                            "scores differ, list %s, blocks %s\n", c, L, t, len, sbad, ncand, lbad ? "DIFFERS" : "same",
                    bbad ? "WRONG" : "ok");
        if ((n & (n - 1)) == 0 || n % 1024 == 0)
            fprintf(stderr, "idx_cand check: %ld lists, %ld mismatches (last: card %d layer %d len %ld, %ld candidates, block)\n",
                    n, nb_, c, L, len, ncand);
    }
}
// the block's output-a rows (layout h: oa_run) and their all-gather; wb: the first output-a row the card holds
void oa_m(int c, const std::string &p, const HeadLay &h, int part, unsigned wb) {
    const unsigned M = (unsigned)mt_n, per = (unsigned)g.ototal / 8;
    const Scratch &b = scm[c][px_tok];
#ifdef OWN_LAB_X1173
    const unsigned oaM = (phase173.half?which173(range36.slot):xoaM) + (unsigned)px_tok * (unsigned)g.ototal; // (OWN_PX: the half's slots)
#else
    const unsigned oaM = xoaM + (unsigned)px_tok * (unsigned)g.ototal; // (OWN_PX: the half's slots)
#endif
    oa_run(c, h, M, [&](unsigned r0, unsigned r1) {
        gemv_m(c, p + "attn_output_a.weight", b.obuf + (size_t)(r0 / per) * g.oin, obs(),
               xarena[c] + oaM + r0, (size_t)g.ototal, per, 0, ops41sycl::NoRows{}, r0 - wb, r1 - wb);
    });
#ifdef OWN_LAB_X1173
    if(phase173.half) {
        if(phase173.half!=x1_173::phaseA || phase173.slot!=range36.slot ||
           oaM!=which173(range36.slot) || ow146[c].armed)
            throw std::runtime_error("173 wrong OA destination");
        return;
    }
#endif
    xsite(c, PX_X1, oaM, (unsigned)g.ototal, M, h.oa0[c], h.oa1[c], part);
}
// seg (OWN_PX): which pieces of the layer run (PX_ALL: the whole layer, as always without OWN_PX); px_layers runs a
// half's pieces in its own order. Every piece's launches are the whole layer's, in the same order.
#ifdef OWN_LAB_TRACE180
#include "trace180.inc"
#endif
void tpm_layer(int L, int c, unsigned seg = PX_ALL) {
    const int M = mt_n;
#ifdef OWN_LAB_X2178
    // A, B and C run successively on each rank. Only B and C can
    // have a local slot. Neither consumes any attention lengths.
    auto range36=this->range36;
    range36.slot=slot178(c);
    const long pos=ex178[c].slot>=0?pos178(c):bpos();
    if(ex178[c].slot>=0 && seg!=PX_P3A && seg!=(PX_P2A|PX_P2B) &&
       seg!=(PX_P2A|PX_P2B|PX_P3A))throw std::runtime_error("178 local segment");
#else
    const long pos = bpos(); // (OWN_PX: the half's first position; else the member pos)
#endif
    const std::string p = "blk." + std::to_string(L) + ".";
    const int cr = cr_of(L);
    const bool yarn = cr > 0;
    const int si = src_index(L);
    const HeadLay &hla = lay_m((unsigned)M); // the block's attention layout (OWN_TP_HEADS_MIN)
    const int nh = hla.hq1[c] - hla.hq0[c];
    const size_t qo = (size_t)hla.hq0[c] * g.hd, H = g.h;
    const unsigned qbr0 = (unsigned)((hla.hq0[c] - qst0[c]) * g.hd), qbr1 = (unsigned)((hla.hq1[c] - qst0[c]) * g.hd);
    const Scratch &b = scm[c][px_tok]; // token 0's views are the bases of the block's arrays (OWN_PX: the half's)
    const size_t H4 = 4 * H, Q = obs(), FS = (size_t)25 * HC_SEG; // (obpad-1: the rows' stride)
    // the block's exchange regions from this block's (OWN_PX: half's) first token on (px_tok 0: the regions' starts)
    const size_t pt = (size_t)px_tok;
#ifdef OWN_LAB_X1173
    const unsigned oaM = (phase173.half?which173(range36.slot):xoaM) + (unsigned)(pt * g.ototal), obM = xobM + (unsigned)(pt * H),
#else
    const unsigned oaM = xoaM + (unsigned)(pt * g.ototal), obM = xobM + (unsigned)(pt * H),
#endif
                   actM = xactM + (unsigned)(pt * 7 * g.mid), dsA = xdsA + (unsigned)(pt * 50 * HC_SEG),
                   dsF = xdsF + (unsigned)(pt * 50 * HC_SEG);
    if (g.hd != 512) throw std::runtime_error("multi-token step: head dim");
    using NR5 = ops41sycl::NormRows<5120, 4>;
    // the mix's dot rows, one sub-group per (token, row): HcDotsRowsM's one sub-group for all tokens left the
    // card mostly idle (a serial double chain 16 times as long)
    using HD = ops41sycl::TokRows<ops41sycl::HcDotsRows<5120, HC_SEG>>;
    auto dots = [&](const std::string &prefix) {
        return tokr(ops41sycl::HcDotsRows<5120, HC_SEG>{(const float *)strm[c], wp<float>(c, prefix + "fn.weight"), b.d25},
                    H4, FS);
    };
    if (g.h != 5120 || g.qrank != 1280) throw std::runtime_error("multi-token step: model width");
    const bool ride = mt_ride && (unsigned)M >= mt_ride_min; // OWN_MT_RIDE (OWN_MT_RIDE_MIN: from m tokens on)
    // OWN_MT_DSPLIT (dsp: this card's tokens' dot rows only, into the arena; the finishes after the pulls) and
    // OWN_MT_SKDOTS (skd: the dot rows as SkDotsWM launches; rd: whether HcDotsRows rows still ride q_a / the router)
    const bool dsp = ds_on((unsigned)M), skd = mt_small && mt_skdots && (unsigned)M >= mt_skdots_min, rd = ride && !skd;
    // qkv-1 (OWN_QKV_SPLIT bits 4 and 8): this card's share of the q_a + kv rows, all-gathered before both norms (qsp).
    // The attention mix's dot rows then leave q_a's launch for the pre-norm's as SkDotsWM rows (skdA, rdA: what
    // OWN_MT_SKDOTS does from OWN_MT_SKDOTS_MIN tokens on; the finish's outputs the same bits): in a sixth of the rows
    // their double chains would set the launch's length (bench_qkv: 2 tokens 5.7 -> 11.8 us, 3 tokens 6.0 -> 16.6).
    // With OWN_MT_DSPLIT (blocks of >= 4 tokens) nothing else changes: skd is already on there, the dot rows of the
    // card's tokens go to the arena as before, the norms run in the DSPLIT branch, and ds_arm comes after this exchange
    const bool qsp = mt_small && mt_skdots && !dr_step && !px_run[c] && qkv_on(c, p, (unsigned)M);
    // prt-1 (OWN_PRT): bit 1 the router of this card's tokens (rsp), bit 2 q_a + kv of its tokens in OWN_PX halves
    // (qpx; skd is on wherever prt_on is, so no dot rows ride the router / q_a launches)
    const bool rsp = (o.prt & 1u) && prt_on(c, (unsigned)M), qpx = prt_qkv_on(c, p, (unsigned)M);
    if ((rsp || qpx) && !skd) throw std::runtime_error("OWN_PRT: dot rows riding");
    const bool skdA = skd || qsp, rdA = ride && !skdA;
    unsigned dA0[6] = {}, dA1[6] = {}, dF0[6] = {}, dF1[6] = {}; // OWN_MT_DSPLIT: the cards' tokens per mix
    if (dsp) ds_split((unsigned)M, true, hla, dA0, dA1), ds_split((unsigned)M, false, hla, dF0, dF1);
    // a mix's dot rows: all tokens' into the token buffers (production), or this card's tokens' into the arena region
    auto dmix = [&](const std::string &prefix, unsigned xr, const unsigned *t0, const unsigned *t1) {
        if (!dsp) return dots(prefix);
        auto d = tokr(ops41sycl::HcDotsRows<5120, HC_SEG>{(const float *)strm[c] + t0[c] * H4, wp<float>(c, prefix + "fn.weight"),
                                                           (double *)(xarena[c] + xr) + t0[c] * FS},
                      H4, FS);
        d.m = t1[c] - t0[c];
        return d;
    };
#ifdef OWN_LAB_OWNER146
    const bool ownA=owned146(false),ownF=owned146(true);
#ifdef OWN_LAB_X2178
    float *mixA=ownA?xarena[c]+offset178(c,false):nullptr;
    float *mixF=ownF?xarena[c]+offset178(c,true):nullptr;
#else
    float *mixA=ownA?xarena[c]+off146(false):nullptr;
    float *mixF=ownF?xarena[c]+off146(true):nullptr;
#endif
#ifdef OWN_LAB_MHC162
    const bool carry162=on162();
    if(carry162) {
        if(!skd || dsp || qsp || packed78 || px_tok || xt[c].on || seg!=PX_ALL ||
           !skn_on(2) || !skn_on(1) || mt_skdots!=8 || !route104 || graph103 ||
           !mt_small || ownA || ownF || HC_SEG!=8 || M!=mt_n)
            throw std::runtime_error("162 verifier path");
        mixA=xarena[c]+off162(false);
        mixF=xarena[c]+off162(true);
    }
#endif
    if(active146() && (!skd || dsp || o.q4_span46!=16 || px_tok || !mt_small || skn_on(2) || packed78))
        throw std::runtime_error("owner146 invalid prompt path");
    // All owners use the original SkDotsWM<8>. A compact transfer
    // contains the actual finish outputs (4+4+16 floats) for 32 tokens.
    auto finish146=[&](bool ff,const std::string &name,float *pre,float *post,float *comb){
        float *dst=ff?mixF:mixA;
        if(!dst)return tokr(hc_finish(c,name,pre,post,comb),FS,4,4,16);
        ++ow146[c].finished[ff];
        auto r=tokr(hc_finish(c,name,dst+128*c,dst+1024+128*c,dst+2048+512*c),FS,4,4,16);
        r.m=32;
        r.r.d=b.d25;
        return r;
    };
    auto reference146=[&](const std::string &name,float *pre,float *post,float *comb){
        if(!active146() || request115!=620)return;
        launch_wgl<64>(c,256u*25u,512,ops41sycl::SkDotsWM<8>{256,H4,FS},
            (const float*)strm[c],wp<float>(c,name+"fn.weight"),b.d25);
        tok_set(c,0);
        rows_launch(c,tokr(hc_finish(c,name,pre,post,comb),FS,4,4,16));
    };
#endif
    // OWN_MT_SKDOTS: the same tokens' dot rows as SkDotsWM<K> (one work-group per token and row)
    auto skmix = [&](const std::string &prefix, unsigned xr, const unsigned *t0, const unsigned *t1) {
        const unsigned u0 = dsp ? t0[c] : 0u, nt = dsp ? t1[c] - t0[c] : (unsigned)M;
        if (!nt) return;
        const float *sv = (const float *)strm[c] + u0 * H4, *fn = wp<float>(c, prefix + "fn.weight");
        double *out = (dsp ? (double *)(xarena[c] + xr) : b.d25) + u0 * FS;
#ifdef OWN_LAB_OWNER146
        if(active146()){
            const bool ff=t0==dF0;
            if(nt!=256 || u0 || (t0!=dA0 && !ff) || out!=b.d25) throw std::runtime_error("owner dot");
            if(ff?ownF:ownA){
                ++ow146[c].dot[ff];
                launch_wgl<64>(c,32u*25u,512,ops41sycl::SkDotsWM<8>{32,H4,FS},
                    sv+size_t(c)*32*H4,fn,out);
                return;
            }
            if(reuse146()){
                using W=mix145::SkDotsWMR<8,2,2>;
                ++ow146[c].reused;
                launch_wgl<W::SLM>(c,128u*W::NRG,512,W{256,H4,FS},sv,fn,out);
                return;
            }
            ++ow146[c].normal;
        }
#endif
        if (HC_SEG == mix271::SEG && H4 == mix271::N && !xt[c].on && mix271::fits(nt, sv, H4, fn, FS)) {
            auto e = mix271::launch(qs[c], nt, sv, H4, fn, out, FS);
            if (o.trace48 && pipe48[c].sample) pipe48[c].samples.push_back(e);
            kev(c, kname<mix271::Gram>(), e);
            return;
        }
        if (mt_skdots == 4) launch_wgl<64>(c, (size_t)nt * 25, 512, ops41sycl::SkDotsWM<4>{nt, H4, FS}, sv, fn, out);
        else launch_wgl<64>(c, (size_t)nt * 25, 512, ops41sycl::SkDotsWM<8>{nt, H4, FS}, sv, fn, out);
    };
    // OWN_MT_SKNORM bit 2 (with skd): the pre-norm (x -> y, all M tokens) and skmix's SkDotsWM rows (the same tokens,
    // streams, fn rows and partials pointers) in one launch, SkNormDotsWM; false: not taken (norm launch + skmix)
    auto sknd = [&](bool on, const float *x, const std::string &wn, float *y, const std::string &prefix, unsigned xr,
                    const unsigned *t0, const unsigned *t1) { // (on: skd, or skdA for the attention mix)
        if (!on || !skn_on(2) || HC_SEG != 8) return false;
        const float *w = wp<float>(c, wn);
        if (!al16(x) || !al16(w) || !al16(y) || x == y) return false;
        const unsigned u0 = dsp ? t0[c] : 0u, nt = dsp ? t1[c] - t0[c] : (unsigned)M;
        const float *sv = (const float *)strm[c] + u0 * H4, *fn = wp<float>(c, prefix + "fn.weight");
        double *out = (dsp ? (double *)(xarena[c] + xr) : b.d25) + u0 * FS;
        const size_t ng = (size_t)M + (size_t)nt * 25;
#ifdef OWN_LAB_MHC162
        if(carry162) {
            const bool ff=t0==dF0;
            if((!ff && t0!=dA0) || u0 || nt!=unsigned(M) || out!=b.d25)
                throw std::runtime_error("162 dots shape");
            mhc162[c].start(c,L,M,ff);
            if(Mhc162::proof(request115))
                launch_wgl<64>(c,ng,512,ops41sycl::SkNormDotsWM<8>{(unsigned)M,nt,H,H,H4,FS},x,w,y,sv,fn,out);
            const unsigned take=unsigned(c)<nt;
            launch_wgl<64>(c,M+25*take,512,ops41sycl::SkNormDotsWM<8>{(unsigned)M,take,H,H,H4,FS},
                x,w,y,sv+(take?size_t(c)*H4:0),fn,partial162(c));
            return true;
        }
#endif
        if (mt_skdots == 4)
            launch_wgl<64>(c, ng, 512, ops41sycl::SkNormDotsWM<4>{(unsigned)M, nt, H, H, H4, FS}, x, w, y, sv, fn, out);
        else
            launch_wgl<64>(c, ng, 512, ops41sycl::SkNormDotsWM<8>{(unsigned)M, nt, H, H, H4, FS}, x, w, y, sv, fn, out);
        return true;
    };
    // OWN_CK2 bit 1 (ck2-1): a block of 2 tokens' FFN pre-norm (x -> y, both tokens), its mix's dot rows (this card's
    // tokens under OWN_MT_DSPLIT, into the same partials as skmix / dmix) and the router rows (GemvH16P<160>'s rows,
    // both tokens' chains on one sub-group) in ONE launch, FlNormKM<2, 1, 1>; false: not taken (nothing launched)
    auto ck2n = [&](const float *x, const std::string &wn, float *y, const std::string &prefix, unsigned xr,
                    const unsigned *t0, const unsigned *t1) {
        if (M != 2 || !ck2_on(c, 1u) || HC_SEG != 8) return false;
        const float *w = wp<float>(c, wn);
        if (!al16(x) || !al16(w) || !al16(y) || x == y) return false;
        const std::string rn = p + "ffn_gate_inp.weight";
        const auto &e = we(rn);
        const auto &dp = wgt[c].at(rn);
        if (!dp.packed || e.type != iq3::Type::F32 || e.cols != 5120 || dp.nrows != (unsigned)e.rows) return false;
        const unsigned u0 = dsp ? t0[c] : 0u, nt = dsp ? t1[c] - t0[c] : (unsigned)M;
        const float *sv = (const float *)strm[c] + u0 * H4, *fn = wp<float>(c, prefix + "fn.weight");
        double *out = (dsp ? (double *)(xarena[c] + xr) : b.d25) + u0 * FS;
        ck2_launch(c, ops41sycl::FlNormKM<2, 1, 1>{x, w, y, H, H, sv, fn, out, H4, FS, nt, (const uint8_t *)dp.p,
                                                  (float *)b.router, (size_t)g.experts, dp.nrows});
        return true;
    };
    // OWN_MT_DSPLIT: a mix's finish for every token from the gathered partials (production's finish rows; only the
    // partials pointer differs), and whether it rides in the launch of matrix wn
    auto fmix = [&](const std::string &prefix, unsigned xr, float *pre, float *post, float *comb) {
        tok_set(c, 0);
        auto f = hc_finish(c, prefix, pre, post, comb);
        f.d = (const double *)(xarena[c] + xr);
        return tokr(f, FS, 4, 4, 16);
    };
    auto fride = [&](const std::string &wn) {
        if (!wgt[c].at(wn).packed || (mt_tgw_rows && wgt[c].at(wn).nrows >= mt_tgw_rows)) return false;
        if (mt_dsplit_fin == 1 || (mt_dsplit_fin == 2 && !mt_ws)) return true;
        // OWN_MT_DRIDE (dride-1): under OWN_MT_WS too, where the rider keeps the matrix's form (WsTab WS_DOTS)
        bool keep = false;
        if (mt_dsplit_fin == 2 && ops41sycl::ws_dride_on((unsigned)M))
            dense_kernel(c, wn, [&](auto dk, const uint8_t *) {
                keep = ops41sycl::ws_ride_keeps<decltype(dk)>(dk.rows, (unsigned)M);
            });
        return keep;
    };
    if ((seg & PX_P0A) && (!packed78 || stride79>1)) dr_capture(L, c); // the draft's input features (layers 37 .. 39; read only)
    // ---- phase 0: pre-norm, mix, query/key rows, publish, index
    if ((seg & PX_P0A) && (L == 1 || L == 14)) {
        const int li = L == 1 ? 0 : 1;
        // (OWN_PX: px_layers pulls the whole block's rows once, before half A's gate: px_eng)
        if (!px_run[c] && (use_pull(XP_ENG, 2u * (unsigned)M) || xseq[c] == eng_seqm[c]))
            xchg(c, xengM, 5u * (unsigned)g.h, 2u * (unsigned)M, te0[c], te1[c], 2, eng_seqm[c], XP_ENG);
        size_t step168=10*H;
        const float *rows168=(const float *)(xarena[c] + xengM + pt * 10 * H + (size_t)li * 5 * H);
#ifdef OWN_LAB_RETAINED168
        rows168=eng168(c,L,rows168,step168);
#endif
#ifdef OWN_LAB_OWNERS176
        proof176(c,li,rows168,step168,false);
        if(on176()){
            if(pt || M!=256 || H!=owner176::h)throw std::runtime_error("176 unowned shape");
            apply176(c,L,strm[c],rows168,step168,wp<float>(c,p+"engram_gate.weight"));
        }else
#endif
        if (mt_small && ops41sycl::g_eng_ff) { // OWN_ENG_FF: EngramGateW per token (the same gates bit for bit)
            launch_wgl<8 * 16 + 2>(c, (size_t)4 * M, 512,
                                   ops41sycl::EngramGateWM<16>{ops41sycl::EngramGateP{g.h}, (unsigned)M, H4, step168},
                                   strm[c], rows168,
                                   wp<float>(c, p + "engram_gate.weight"));
        } else if (mt_small) {
            launch_sg(c, (size_t)4 * M, ops41sycl::EngramGatePM{ops41sycl::EngramGateP{g.h}, (unsigned)M, H4, step168},
                      strm[c], rows168,
                      wp<float>(c, p + "engram_gate.weight"));
        } else {
            for (int t = 0; t < M; ++t) {
                tok_set(c, t);
                launch_sg(c, 4, ops41sycl::EngramGateP{g.h}, streams[c],
                          (const float *)(xarena[c] + xengM + ((pt + (size_t)t) * 2 + li) * 5 * H),
                          wp<float>(c, p + "engram_gate.weight"));
            }
        }
#ifdef OWN_LAB_OWNERS176
        proof176(c,li,strm[c],H4,true);
#endif
#ifdef OWN_LAB_RETAINED168
#ifdef OWN_LAB_SPAN171
        if(active146() && split168() && L==14 && range36.slot+1==width171())
#else
        if(active146() && split168() && L==14 && range36.slot==15)
#endif
            release168(c);
#endif
    }
    if (seg & PX_P0A) {
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::stream_in,strm[c]);
        observe180(c,L,trace180::pre_in,b.cur_pre);
    }
#endif
#ifdef OWN_LAB_FLOW172
        flow172::part(1);
#endif
    if (mt_small) { // collapse (unless the last phase 5 did) + norm, with the mix's dot rows in the norm's launch
#ifdef OWN_LAB_POST181
        auto *from181=receive181(c,L,b);
        if (!mx_ready[c] && from181==b.x)
#else
        auto *from181=b.x;
        if (!mx_ready[c])
#endif
            launch(c, (size_t)M * H, 32, ops41sycl::HcPreAM<Act>{g.h, (unsigned)M, H4, 4, H}, (const act_t *)strm[c],
                   (const float *)b.cur_pre, b.x);
        if (sknd(skdA, from181, p + "attn_norm.weight", b.xn, p + "hc_attn_", dsA, dA0, dA1)) {
            // OWN_MT_SKNORM bit 2: the norm and the SKDOTS rows in one launch
        } else {
            if (ride || skdA) { // the dot rows ride in q_a's launch below (OWN_MT_SKDOTS: their own launch)
                if (!skn_norm5(c, from181, wp<float>(c, p + "attn_norm.weight"), b.xn, H, H))
                    rows_launch(c, tokr(NR5{from181, wp<float>(c, p + "attn_norm.weight"), b.xn}, H, H));
            } else
                rows_launch(c, ops41sycl::RowsPair<ops41sycl::TokRows<NR5>, HD>{
                                   tokr(NR5{from181, wp<float>(c, p + "attn_norm.weight"), b.xn}, H, H),
                                   dmix(p + "hc_attn_", dsA, dA0, dA1)});
            if (skdA) skmix(p + "hc_attn_", dsA, dA0, dA1);
        }
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            if (mx_ready[c]) rmsnorm(c, sc[c].x, p + "attn_norm.weight", g.h, sc[c].xn);
            else pre_norm(c, (const float *)sc[c].cur_pre, p + "attn_norm.weight");
        }
        hc_dots_m(c, p + "hc_attn_");
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            launch_rows<0>(c, 1, 0, ops41sycl::RowsP<ops41sycl::HcFinishRows>{hc_finish(c, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a)});
        }
    }
    mx_ready[c] = false;
    // skip39-1 check (OWN_SKIP39_CHECK): the skip's kept rows of this block (half) into the shadow buffers, from the
    // layer input x as collapsed above (nothing before phase 3a's post rewrites x); compared after the layer
    if (s39_blk && o.skip39_check && L == o.layer_end - 1) s39_rows(c, L, true);
    if (qpx) prt_qkv_send(c, p, (unsigned)M, b.xn); // prt-1 bit 2: the card's tokens' q_a + kv rows, pushed
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::norm_att,b.xn);
    }
#endif
    } // (PX_P0A)
    if (seg & PX_P0B) {
#ifdef OWN_LAB_FLOW172
        flow172::part(2);
#endif
    // OWN_MT_KVPAIR: q_a + kv rows (+ the dot rows) in one launch, each matrix in the token groups dense_m gives it
    // qkv-1 (qsp): the share (no dot rows: skdA), the gather, and the norms below read the arena slots (stride QKN)
    const float *qa_in = (const float *)b.qa, *kv_in = (const float *)b.kv;
    size_t qxs = g.qrank, kxs = g.hd;
    if (qsp) {
        if (M <= 6) qkv_share_m(c, p, b.xn, H, (unsigned)M, ops41sycl::NoRows{});
        else qkv_share_big(c, p, b.xn, H);
        xchg(c, (unsigned)xqk, QKN, (unsigned)M, qkr0[c], qkr1[c], 0, 0, XP_QKV);
        qa_in = xarena[c] + xqk, kv_in = qa_in + g.qrank, qxs = kxs = QKN;
    }
    if (qpx) { // prt-1 bit 2: every card's rows in the half's slots (pushed at the end of phase 0a)
        prt_q_wait(c);
        qa_in = xarena[c] + xqk + pt * QKN, kv_in = qa_in + g.qrank, qxs = kxs = QKN;
    }
    const bool kvp = !qsp && !qpx && mt_small && mt_kvpair && (unsigned)M <= mt_ms_max &&
                     (rdA ? gemv_pair_m(c, p + "attn_q_a.weight", b.qa, g.qrank, p + "attn_kv.weight", b.kv, g.hd, b.xn, H,
                                        dmix(p + "hc_attn_", dsA, dA0, dA1))
                          : gemv_pair_m(c, p + "attn_q_a.weight", b.qa, g.qrank, p + "attn_kv.weight", b.kv, g.hd, b.xn, H,
                                        ops41sycl::NoRows{}));
    if (!qsp && !qpx && !kvp) {
        if (mt_small && rdA) gemv_m(c, p + "attn_q_a.weight", b.xn, H, b.qa, g.qrank, 0, 0, dmix(p + "hc_attn_", dsA, dA0, dA1));
        else gemv_m(c, p + "attn_q_a.weight", b.xn, H, b.qa, g.qrank);
        gemv_m(c, p + "attn_kv.weight", b.xn, H, b.kv, g.hd);
    }
    using N1 = ops41sycl::NormRows<1280, 4>;
    using N2 = ops41sycl::NormRows<512, 2>;
    using FR = ops41sycl::TokRows<ops41sycl::HcFinishRows>;
    // OWN_MT_FIN_QB: the mix's finish rides in q_b's launch (as the one-token step's); q_b's own rows keep their form
    // (a rider skips only dense_m's OWN_MT_TGW_ROWS branch, so not where that branch would take q_b)
    const bool fin_qb = mt_small && mt_fin_qb && (unsigned)M <= mt_ms_max && wgt[c].at(p + "attn_q_b.weight").packed &&
                        (!mt_tgw_rows || qbr1 - qbr0 < mt_tgw_rows);
    if (mt_small && (fin_qb || dsp)) { // both norms (OWN_MT_DSPLIT: the finish after the output-a pull)
        const float *wq = wp<float>(c, p + "attn_q_a_norm.weight"), *wk = wp<float>(c, p + "attn_kv_a_norm.weight");
        // OWN_MT_SKNORM bit 4: SkNormPairW per token (SkNormPairWM), its conditions as the one-token path's
        if (skn_on(4) && g.qrank == 1280 && g.hd == 512 && al16(qa_in) && al16(b.qn) && al16(kv_in) && al16(b.kvn) &&
            al16(wq) && al16(wk) && qa_in != (const float *)b.qn && kv_in != (const float *)b.kvn)
            launch_wgl<16>(c, (size_t)M, 256, ops41sycl::SkNormPairWM{(unsigned)M, qxs, (size_t)g.qrank, kxs, (size_t)g.hd},
                           qa_in, wq, (float *)b.qn, kv_in, wk, (float *)b.kvn);
        else {
            using R = ops41sycl::RowsPair<ops41sycl::TokRows<N1>, ops41sycl::TokRows<N2>>;
            rows_launch(c, R{tokr(N1{qa_in, wq, b.qn}, qxs, g.qrank), tokr(N2{kv_in, wk, b.kvn}, kxs, g.hd)});
        }
    } else if (mt_small) { // the mix's finish + both norms
        tok_set(c, 0);
        using R = ops41sycl::RowsPair<FR, ops41sycl::RowsPair<ops41sycl::TokRows<N1>, ops41sycl::TokRows<N2>>>;
        rows_launch(c, R{
#ifdef OWN_LAB_OWNER146
                         finish146(false,p+"hc_attn_",b.pre_a,b.post_a,b.comb_a),
#else
                         tokr(hc_finish(c, p + "hc_attn_", b.pre_a, b.post_a, b.comb_a), FS, 4, 4, 16),
#endif
                         {tokr(N1{qa_in, wp<float>(c, p + "attn_q_a_norm.weight"), b.qn}, qxs, g.qrank),
                          tokr(N2{kv_in, wp<float>(c, p + "attn_kv_a_norm.weight"), b.kvn}, kxs, g.hd)}});
#ifdef OWN_LAB_OWNER146
        reference146(p+"hc_attn_",b.pre_a,b.post_a,b.comb_a);
#endif
    } else {
        using NR = ops41sycl::RowsPair<N1, N2>;
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            const NR nr{{s.qa, wp<float>(c, p + "attn_q_a_norm.weight"), s.qn},
                        {s.kv, wp<float>(c, p + "attn_kv_a_norm.weight"), s.kvn}};
            launch_rows<0>(c, nr.n(), 0, ops41sycl::RowsP<NR>{nr});
        }
    }
    // idxsplit-1 (OWN_IDX_SPLIT): the publish and this card's share of the index before q_b and the rope, so the
    // lists' exchange runs beside them (ix_wait below, before the attention). The same launches, each reading what it
    // read before (publish / index: xn, qn, the published rows; q_b / rope: qn, q, kvn): only their queue order moves
    const bool ixe = cr && index_slot(L) >= 0 && ix_on(c, (unsigned)M);
    if (ixe) {
        if (is_kv_source(L)) tpm_publish(L, c, si, yarn);
        tpm_index(L, c, si, yarn, index_slot(L), true);
    }
    // OWN_QB_OFF_M (qb-off-2): a helper first computes and publishes its heavy neighbour's k heads for the block;
    // a heavy card runs its other heads' rows with the pull of those k + k heads as the launch's first rows
    int qbk = 0, qbr = 0;
    uint32_t qbs = 0;
#ifndef OWN41_ACT_BF16
    qbk = qbm_k((unsigned)M);
    qbr = qbk ? qbo[c].role : 0;
    qbs = qbk ? ++qbm_seq[c] : 0u;
    if (qbr == 2) qbm_send(c, p, b.qn, (unsigned)M, qbk, qbs);
#endif
    (void)qbs;
    auto q_b = [&](const auto &rd) {
#if !defined(OWN41_ACT_BF16) && defined(OWN41_QBOFF_M)
        // qb-off-2/3 (OWN_QB_OFF_M, parked since tg98): built only with -DOWN41_QBOFF_M. Its QbmHeavyK kernels hold
        // 8,960 bytes of private memory each, which pushed the whole module's private size past 256 KB per thread
        // and moved 92 kernels' private arrays from scratch to global memory (pb256 helper, tp97 o_b Q6 244 -> 317 us)
        if (qbr == 1) {
            const unsigned qx = (unsigned)qbk * (unsigned)g.hd;
            using B = std::decay_t<decltype(rd)>;
            return qbm_q_b(c, p + "attn_q_b.weight", b.qn, b.q + qo + qx, qbr0 + qx, qbr1 - qx,
                           ops41sycl::QbmHeavy<B>{rd, qbm_pull(c, b.q + qo, (unsigned)M, qbk, qbs)});
        }
#endif
        gemv_m(c, p + "attn_q_b.weight", b.qn, g.qrank, b.q + qo, Q, 0, 0, rd, qbr0, qbr1);
    };
    if (fin_qb && !dsp) {
        tok_set(c, 0); // (hc_finish reads token 0's partials pointer: the block's base)
#ifdef OWN_LAB_MHC162
        FR fin = tokr(hc_finish(c, p + "hc_attn_", b.pre_a, b.post_a, b.comb_a), FS, 4, 4, 16);
        if(carry162)finish162(c,false,fin);
#else
        const FR fin = tokr(hc_finish(c, p + "hc_attn_", b.pre_a, b.post_a, b.comb_a), FS, 4, 4, 16);
#endif
        q_b(fin);
    } else {
        q_b(ops41sycl::NoRows{});
    }
    if (packed78 && ixe) throw std::runtime_error("packed index split");
    attention_rows78(c,[&](int M,long pos,const Scratch &b,size_t) {
    if (pos < 0 || pos + M > max_seq) throw std::runtime_error("position beyond max_seq");
    if (mt_small) { // key and query rope, every token (positions pos .. pos + M - 1: 32 table entries apart)
        const float *cb = rope_t(c, yarn, false, pos), *sbp = rope_t(c, yarn, true, pos);
        using RR = ops41sycl::TokRows<ops41sycl::RopeRows<Act>>;
        rows_launch(c, ops41sycl::RowsPair<RR, RR>{
                           tokr(ops41sycl::RopeRows<Act>{b.kvn, cb, sbp, 1u, (unsigned)g.hd, false}, g.hd, 32),
                           tokr(ops41sycl::RopeRows<Act>{b.q + qo, cb, sbp, (unsigned)nh, (unsigned)g.hd, false}, Q, 32)});
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            const float *cb = rope_t(c, yarn, false, cpos(c)), *sbp = rope_t(c, yarn, true, cpos(c));
            launch_rows<0>(c, 1, 0, ops41sycl::RowsP<ops41sycl::RopeRows<Act>>{{s.kvn, cb, sbp, 1u, (unsigned)g.hd, false}});
            launch_rows<0>(c, (size_t)nh, 0,
                           ops41sycl::RowsP<ops41sycl::RopeRows<Act>>{{s.q + qo, cb, sbp, (unsigned)nh, (unsigned)g.hd, false}});
        }
    }
    if (ixe) {
        ix_wait(c); // (OWN_IDX_SPLIT) every card's lists of the block (half) in place before the attention reads them
    } else {
    if (cr && is_kv_source(L) && mt_small)
        tpm_publish(L, c, si, yarn);
    else if (cr && is_kv_source(L))
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            publish_tp(L, c, si, yarn);
            mlen[c][si][t] = tlen[c][si];
        }
    if (cr && index_slot(L) >= 0 && mt_small && !o.dev_index_check) {
#ifdef OWN_LAB_FLOW172
        flow172::part(3);
#endif
        tpm_index(L, c, si, yarn, index_slot(L));
#ifdef OWN_LAB_FLOW172
        flow172::part(2);
#endif
    } else if (cr && index_slot(L) >= 0) {
        const int slot = index_slot(L);
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            const long len = mlen[c][si][t];
            int32_t *out = cidxm[c][slot] + (size_t)t * 512;
            if (len <= 512) launch(c, 512, 64, ops41sycl::CidxFill{(int)len, 512}, out);
            else dev_index(L, c, si, yarn, len, out);
        }
    }
    } // (ixe)
    });
    } // (PX_P0B)
    // ---- phase 1: attention; output-a rows for all tokens
    if (seg & PX_P1) {
#ifdef OWN_LAB_FLOW172
        flow172::part(4);
#endif
#ifdef OWN_LAB_RETAINED168
        view168(c,L,si);
#endif
    attention_rows78(c,[&](int M,long pos,const Scratch &b,size_t pt) {
    // kvshard-1 (OWN_KV_SHARD): at an index layer every token's listed rows into the staging rows (the block's token
    // px_tok + t at rows (px_tok + t) * 512 ...), after every list is final (OWN_IDX_SPLIT: ix_wait above); this and
    // the layers up to the next index layer read them through the slot lists. kvshard push (OWN_KV_PUSH): in halves
    // (px_layers on the copy engines) the owners push their rows instead (kvs_fetch_push: the same staged bytes per
    // slot); blocks outside the halves pull (KvGather)
    if (o.kv_shard && cr && index_slot(L) >= 0) {
        const int32_t *kl = cidxm[c][isrc_for(L)] + (size_t)px_tok * 512;
        if (kvs_push_on(c)) kvs_fetch_push(c, si, kl, (unsigned)M, (size_t)px_tok * 512);
        else kvs_fetch(c, si, kl, (unsigned)M, (size_t)px_tok * 512, 1);
    }
    if (mt_small) { // every token at once: the block's key rows wait in the ring's block area until all have read
        const int nc = cr ? 512 : 0, W = 128 + MTX;
        int n_idx = 128 + nc;
        if (cr && o.att_trim) { // OWN_ATT_TRIM: every token's list below 512 rows: up to the longest, rounded up
            long lm = 0;
            for (int t = 0; t < M; ++t) lm = std::max<long>(lm, mlen[c][si][px_tok + t]);
            if (lm < 512) n_idx = att_trim_n(lm);
        }
        // (items per token: WindowAppendM's max(d, win + nc), whatever slots the attention reads)
        // OWN_ATT_WA: its work inside the OWN_ATT_T launches below instead (att_wa_form: 'F' one launch, 'T' score
        // launch, '-' none; the same rows and lists)
        const act_t *wkv = (const act_t *)b.kvn;
        const int32_t *wci = (const int32_t *)(cr ? (o.kv_shard ? kvs_sl[c] : cidxm[c][isrc_for(L)]) + pt * 512 : nullptr);
        const char waf = att_wa_form(nh, n_idx, (unsigned)M);
        const bool wa = waf != '-';
        if (!wa)
            launch(c, (size_t)M * std::max(g.hd, 128 + nc), 64,
                   ops41sycl::WindowAppendM<Act>{128, g.hd, (int)pos, nc, M, MTX, (size_t)g.hd, 512, 640}, ring[c][L],
                   wkv, b.idxs_cat, wci);
        const uint16_t *kvw = ring[c][L], *kvc = cr ? (o.kv_shard ? kvs_stg[c] : ckv_mirror[c][si]) : ring[c][L];
        if (!al16(kvw) || !al16(kvc)) throw std::runtime_error("multi-token step: kv alignment");
        const float *sinks = wp<float>(c, p + "attn_sinks.weight") + hla.hq0[c];
        const size_t WS = (size_t)g.qh * 640;
        const int32_t *ix = (const int32_t *)b.idxs_cat;
        // OWN_ATT_T: one launch (SparseOutF, at the output below) or score tiles + the output with the softmax
        // (blocks of up to OWN_ATT_T_M_MAX tokens, OUT_C on)
        const bool att2 = o.att_t && o.att_out_c && (unsigned)M <= o.att_t_m_max;
        const bool att1 = att2 && (wa ? waf == 'F' : att_f_on(nh, n_idx, (unsigned)M)); // (wa: att2 holds)
        if (att1) {
        } else if (att2 && wa) {
            score_ta(c, nh, n_idx, W, (unsigned)M, Q, WS, (int)pos, nc, (const act_t *)(b.q + qo), ring[c][L], kvc, wkv, wci,
                     b.idxs_cat, b.attn_w);
        } else if (att2) {
            score_t(c, nh, n_idx, W, (unsigned)M, Q, WS, (const act_t *)(b.q + qo), kvw, kvc, ix, b.attn_w);
        } else if (n_idx == 128) {
            const unsigned gpt = (unsigned)(nh * n_idx / 32);
            launch_sg(c, (size_t)M * gpt,
                      ops41sycl::ScoreM<ops41sycl::SparseScoreP<512>>{{n_idx, nh, W, g.hd}, gpt, (unsigned)M, Q, 640, WS},
                      (const act_t *)(b.q + qo), kvw, kvc, ix, b.attn_w);
            launch_sg(c, (size_t)M * nh,
                      ops41sycl::SoftmaxM<ops41sycl::SparseSoftmaxP<128>>{{nh}, (unsigned)nh, (unsigned)M, 640, WS}, sinks,
                      ix, b.attn_w);
        } else {
            // OWN_ATT_HG / OWN_ATT_PK in blocks too (OWN_ATT_M=1, 2026-11-11; the one-token forms' bit-identical
            // variants: heads per sub-group 1 / 2 / 4, the trimmed lists' softmax built per slot count)
            auto score_m = [&](auto hgc) {
                constexpr unsigned HG = decltype(hgc)::value;
                const unsigned gpt = (unsigned)((nh / HG) * (n_idx / 32));
                launch_sg(c, (size_t)M * gpt,
                          ops41sycl::ScoreM<ops41sycl::SparseScoreHG<512, HG>>{{n_idx, nh, W, g.hd}, gpt, (unsigned)M, Q, 640, WS},
                          (const act_t *)(b.q + qo), kvw, kvc, ix, b.attn_w);
            };
            const bool am = o.att_m && (unsigned)M <= o.att_m_max; // (tg88: blocks of 256 lost 1.7 % with them)
            if (!am || o.att_hg == 4) score_m(std::integral_constant<unsigned, 4>{}); // (nh: 8 or 16)
            else if (o.att_hg == 2 && nh % 2 == 0) score_m(std::integral_constant<unsigned, 2>{});
            else score_m(std::integral_constant<unsigned, 1>{});
            if (n_idx < 640) {
                if (!(am && o.att_pk && softmax_pk_m<160>(c, nh, n_idx, M, WS, sinks, ix, b.attn_w)))
                    launch_sg(c, (size_t)M * nh,
                              ops41sycl::SoftmaxM<ops41sycl::SparseSoftmaxPN<640>>{{nh, n_idx}, (unsigned)nh, (unsigned)M, 640, WS},
                              sinks, ix, b.attn_w);
            } else {
                launch_sg(c, (size_t)M * nh,
                          ops41sycl::SoftmaxM<ops41sycl::SparseSoftmaxP<640>>{{nh}, (unsigned)nh, (unsigned)M, 640, WS}, sinks,
                          ix, b.attn_w);
            }
        }
        const float *cbm = rope_t(c, yarn, false, pos), *sbm = rope_t(c, yarn, true, pos);
        // OWN_ATT_OUT_C: blocks of up to 8 tokens only (guess checks); from 12 tokens on (prompt reading, 16) the
        // 32 KiB of local memory per work-group leaves too few of them resident and OutM<JB> is faster (round18 s5:
        // 16 heads, 640 slots: M = 1..6 15.8-20.9 us vs 23.3-29.6, M = 8 24.3 vs 24.4, M = 16 44.9 vs 30.8)
        if (att1 && wa) {
#ifdef OWN_LAB_GUARD156
            if(use156() && !active36 && M==2 && pos>=4096 && nc==512 && nh==8 && n_idx==640)
                for(int row=0;row<M;row++)
                    if(mlen[c][si][px_tok+row]<512)throw std::runtime_error("156 incomplete attention list");
#endif
            out_f<128, false, true>(c, nh, n_idx, W, (unsigned)M, Q, WS, (const act_t *)(b.q + qo), ring[c][L], kvc,
                                    b.idxs_cat, wkv, wci, (int32_t *)nullptr, (int)pos, nc, sinks, b.attn_w, b.of + qo,
                                    (float *)(b.obuf + qo), cbm, sbm);
        } else if (att1) {
            out_f<128, false>(c, nh, n_idx, W, (unsigned)M, Q, WS, (const act_t *)(b.q + qo), (uint16_t *)kvw, kvc,
                              (int32_t *)ix, (const act_t *)nullptr, (const int32_t *)nullptr, (int32_t *)nullptr, 0, 0,
                              sinks, b.attn_w, b.of + qo, (float *)(b.obuf + qo), cbm, sbm);
        } else if (att2) {
            out_je<128>(c, nh, n_idx, W, true, (unsigned)M, Q, WS, kvw, kvc, ix, sinks, (const float *)b.attn_w, b.of + qo,
                        (float *)(b.obuf + qo), cbm, sbm);
        } else if (o.att_out_c && M <= 8) {
            using SC = ops41sycl::SparseOutJC<512, 16, 128>;
            SC so{n_idx, nh, W};
            so.ry = (float *)(b.obuf + qo);
            so.cosb = cbm;
            so.sinb = sbm;
            const unsigned gpo = (unsigned)SC::groups(nh);
            launch_wgl<SC::SLM>(c, (size_t)M * gpo, SC::WG, ops41sycl::OutMC<SC>{so, gpo, (unsigned)M, 640, WS, Q, Q}, kvw,
                                kvc, ix, (const float *)b.attn_w, b.of + qo);
        } else {
            using SO = ops41sycl::SparseOutJB<512, 1, 16>;
            SO so{n_idx, nh, W};
            so.ry = (float *)(b.obuf + qo);
            so.cosb = cbm;
            so.sinb = sbm;
            const unsigned gpo = (unsigned)(nh * g.hd / 64);
            launch_sg(c, (size_t)M * gpo, ops41sycl::OutM<SO>{so, gpo, (unsigned)M, 640, WS, Q, Q}, kvw, kvc, ix,
                      (const float *)b.attn_w, b.of + qo);
        }
        // draft checking: the rows move into the ring at commit_block, kept tokens only (a dropped token's row
        // would overwrite position - 128, which the next tokens' windows still read)
#ifdef OWN_LAB_EDGE175
        if (!mt_heads || (packed78 && stride79==1)) {
            int m=M;
            if(active36 && edge175::fixture(request115).at(pos)){
                if(L<0 || L>=40 || mt_heads || M!=256 || count175[c].window[L]++)
                    throw std::runtime_error("175 target window");
                m=int(edge175::fixture(request115).valid);
            }
            launch(c, size_t(m)*g.hd, 64, ops41sycl::RingCommitM{128,g.hd,int(pos),m},ring[c][L]);
        }
#else
        if (!mt_heads || (packed78 && stride79==1)) launch(c, (size_t)M * g.hd, 64, ops41sycl::RingCommitM{128, g.hd, (int)pos, M}, ring[c][L]);
#endif
    } else
    for (int t = 0; t < M; ++t) {
        tok_set(c, t);
        auto &s = sc[c];
        int n_idx = 128;
        if (cr) {
            launch(c, (size_t)std::max(g.hd, 512), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)cpos(c), 512},
                   ring[c][L], (const act_t *)s.kvn, s.widx, s.idxs_cat,
                   (const int32_t *)((o.kv_shard ? kvs_sl[c] : cidxm[c][isrc_for(L)]) + (size_t)t * 512));
            n_idx += 512;
        } else {
            launch(c, (size_t)std::max(g.hd, 128), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)cpos(c), 0},
                   ring[c][L], (const act_t *)s.kvn, s.widx, s.idxs_cat, (const int32_t *)nullptr);
        }
        const uint16_t *kvw = ring[c][L], *kvc = cr ? (o.kv_shard ? kvs_stg[c] : ckv_mirror[c][si]) : ring[c][L];
        if (!al16(kvw) || !al16(kvc)) throw std::runtime_error("multi-token step: kv alignment");
        const float *sinks = wp<float>(c, p + "attn_sinks.weight") + hla.hq0[c];
        const int32_t *ix = (const int32_t *)s.idxs_cat;
        if (n_idx == 128) {
            launch_sg(c, (size_t)nh * n_idx / 32, ops41sycl::SparseScoreP<512>{n_idx, nh, 128, g.hd},
                      (const act_t *)(s.q + qo), kvw, kvc, ix, s.attn_w);
            launch_sg(c, nh, ops41sycl::SparseSoftmaxP<128>{nh}, sinks, ix, s.attn_w);
        } else {
            launch_sg(c, (size_t)(nh / 4) * (n_idx / 32), ops41sycl::SparseScoreHG<512, 4>{n_idx, nh, 128, g.hd},
                      (const act_t *)(s.q + qo), kvw, kvc, ix, s.attn_w);
            launch_sg(c, nh, ops41sycl::SparseSoftmaxP<640>{nh}, sinks, ix, s.attn_w);
        }
        const float *cb = rope_t(c, yarn, false, cpos(c)), *sbp = rope_t(c, yarn, true, cpos(c));
        if (o.att_out_c) { // OWN_ATT_OUT_C
            using SC = ops41sycl::SparseOutJC<512, 16, 128>;
            SC so{n_idx, nh, 128};
            so.ry = (float *)(s.obuf + qo);
            so.cosb = cb;
            so.sinb = sbp;
            launch_wgl<SC::SLM>(c, SC::groups(nh), SC::WG, so, kvw, kvc, ix, (const float *)s.attn_w, s.of + qo);
        } else {
            ops41sycl::SparseOutJB<512, 1, 16> so{n_idx, nh, 128};
            so.ry = (float *)(s.obuf + qo);
            so.cosb = cb;
            so.sinb = sbp;
            launch_sg(c, (size_t)nh * g.hd / 64, so, kvw, kvc, ix, (const float *)s.attn_w, s.of + qo);
        }
    }
    });
    } // (PX_P1)
    if (seg & PX_P1B) {
#ifdef OWN_LAB_FLOW172
        flow172::part(5);
#endif
        if (dsp) ds_arm(c, dsA, dA0, dA1); // OWN_MT_DSPLIT: the attention mix's partials ride the output-a pull
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_X1173
        if(!phase173.half)arm146(c,false);
#else
        arm146(c,false);
#endif
#ifdef OWN_LAB_MHC162
        if(carry162)mhc162[c].arm(false);
#endif
#endif
        oa_m(c, p, hla, xp_oa_m((unsigned)M), ost0[c]);
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::projection_a,xarena[c]+oaM);
    }
#endif
#ifdef OWN_LAB_X1173
        if(phase173.half==x1_173::phaseA)return;
#endif
    }
    // ---- phase 2: output-b rows (OWN_MT_DSPLIT: + the attention mix's finish, riding or before)
    if (seg & (PX_P2A | PX_P2B)) {
#ifdef OWN_LAB_FLOW172
        flow172::part(6);
#endif
        const bool fr = dsp && fride(p + "attn_output_b.weight");
        if ((seg & PX_P2A) && dsp && !fr) rows_launch(c, fmix(p + "hc_attn_", dsA, b.pre_a, b.post_a, b.comb_a));
        if (seg & PX_P2B) {
#ifdef OWN_LAB_X1173
            compare173(c,L,xarena[c]+oaM,mixA);
#endif
            if (fr)
                gemv_m(c, p + "attn_output_b.weight", xarena[c] + oaM, (size_t)g.ototal, xarena[c] + obM + td0[c], H, 0, 0,
                       fmix(p + "hc_attn_", dsA, b.pre_a, b.post_a, b.comb_a));
            else
                gemv_m(c, p + "attn_output_b.weight", xarena[c] + oaM, (size_t)g.ototal, xarena[c] + obM + td0[c], H);
#ifdef OWN_LAB_X2178
            if(carry178(c)){
                if(ex178[c].t.pending!=range36.slot || seg!=(PX_P2A|PX_P2B) ||
                   !x1_173::selected(L) || !active146() || !phase173.half ||
                   obM!=xobM || b.ob!=xarena[c]+obM)
                    throw std::runtime_error("178 OB hold");
                return;
            }
#endif
            xsite(c, PX_X2, obM, (unsigned)g.h, (unsigned)M, td0[c], td1[c], XP_H);
        }
    }
    // ---- phase 3: stream post + FFN pre-norm, router, shared and routed gate/up, SwiGLU
    const float *bias = wp<float>(c, p + "exp_probs_b.bias");
    const int nm = tm1[c] - tm0[c], nd = td1[c] - td0[c];
    bool shared_done = false; // the shared expert's gate + up already ran with the router (route_shared_m)
    const size_t A7 = (size_t)7 * g.mid;
#ifdef OWN_LAB_FFN103
    const bool take103=graph103 && borrowed95.limit && mt_heads && !dr_step && (M==6 || M==8)
        && L>=begin103 && L<begin103+layers103;
    std::optional<Graph103> recording;
    Entry103 *entry=nullptr;
    bool replay103=false;
    if(take103){
        if(!mt_small || active36 || packed78 || px_tok || px_run[c] || mt_rfuse || rsp || dsp ||
            !skd || mt_idstat || seg!=PX_ALL || o.q4_groups!=2 || mt_eu || xt[c].on || o.xl2 ||
            tl_path || o.kprof || o.gprof || o.trace48 || !qs[c].is_in_order())
            throw std::runtime_error("graph103 eligibility");
        entry=&ffn103[c][2*(L-begin103)+(M==8)];
        Key103 key{strm[c],b.ob,b.post_a,b.comb_a,b.pre_a,b.x,b.xn,b.d25,b.router,b.ids,b.prob,b.pre_f,
                   b.post_f,b.comb_f,b.shg,b.shu,egrp[c]};
        replay103=entry->exec.has_value();
        if(replay103) {
            if(entry->key!=key)throw std::runtime_error("graph103 scratch changed");
            tok_set(c,0);
        } else {
            entry->key=key;
            recording.emplace(qs[c]);
            recording->begin_recording(qs[c]);
        }
    }
#else
    constexpr bool replay103=false;
#endif
    if (seg & PX_P3A) {
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::projection_b,b.ob);
        observe180(c,L,trace180::mix_a_pre,mixA);
        observe180(c,L,trace180::mix_a_post,mixA+1024);
        observe180(c,L,trace180::mix_a_comb,mixA+2048);
    }
#endif
#ifdef OWN_LAB_X2178
        proof178(c,L,b.ob);
#endif
#ifdef OWN_LAB_FLOW172
        flow172::part(7);
#endif
    unsigned ru0 = 0, ru1 = (unsigned)M; // prt-1 bit 1 (rsp): this card's tokens of the router
    if (rsp) {
        unsigned t0[6], t1[6];
        prt_split((unsigned)M, t0, t1);
        ru0 = t0[c], ru1 = t1[c];
    }
    if (replay103) {
        // group_run and route planning are still built on the host below.
    } else if (mt_small) {
#ifdef OWN_LAB_OWNER146
        if(mixA){
#ifdef OWN_LAB_MHC162
            if(carry162)post162(c,false,b.pre_a,b.post_a,b.comb_a);
            else
#endif
            {
                ++ow146[c].post[0];
                verify146(c,mixA,b.pre_a,b.post_a,b.comb_a);
            }
            hcpp_launch(c, ops41sycl::HcPostPrePM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 0, 0, 4, H}, // (OWN_MT_HCPP)
                        strm[c], (const act_t *)b.ob, (const float *)(mixA+1024), (const float *)(mixA+2048), (const float *)nullptr,
                        (float *)nullptr, (const float *)(mixA+0), b.x);
        }else
#endif
        {
            hcpp_launch(c, ops41sycl::HcPostPrePM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 0, 0, 4, H}, // (OWN_MT_HCPP)
                        strm[c], (const act_t *)b.ob, (const float *)b.post_a, (const float *)b.comb_a, (const float *)nullptr,
                        (float *)nullptr, (const float *)b.pre_a, b.x);
        }
        if (ck2n(b.x, p + "ffn_norm.weight", b.xn, p + "hc_ffn_", dsF, dF0, dF1)) {
            // OWN_CK2 bit 1: the pre-norm, the dot rows and the router rows in one launch
        } else if (rd) { // the dot rows ride in the router's launch
            if (!skn_norm5(c, b.x, wp<float>(c, p + "ffn_norm.weight"), b.xn, H, H)) // (OWN_MT_SKNORM bit 1)
                rows_launch(c, tokr(NR5{b.x, wp<float>(c, p + "ffn_norm.weight"), b.xn}, H, H));
            if (dsp && dF0[c] == dF1[c]) // (OWN_MT_DSPLIT, no tokens here: no rows to launch beside the unpacked router)
                gemv_m(c, p + "ffn_gate_inp.weight", b.xn, H, b.router, (size_t)g.experts);
            else
                gemv_m(c, p + "ffn_gate_inp.weight", b.xn, H, b.router, (size_t)g.experts, 0, 0, dmix(p + "hc_ffn_", dsF, dF0, dF1));
        } else {
            if (sknd(skd, b.x, p + "ffn_norm.weight", b.xn, p + "hc_ffn_", dsF, dF0, dF1)) {
                // OWN_MT_SKNORM bit 2: the norm and the SKDOTS rows in one launch
            } else if (skd) { // OWN_MT_SKDOTS: the norm, then the dot rows' own launch
                if (!skn_norm5(c, b.x, wp<float>(c, p + "ffn_norm.weight"), b.xn, H, H)) // (OWN_MT_SKNORM bit 1)
                    rows_launch(c, tokr(NR5{b.x, wp<float>(c, p + "ffn_norm.weight"), b.xn}, H, H));
                skmix(p + "hc_ffn_", dsF, dF0, dF1);
            } else {
                rows_launch(c, ops41sycl::RowsPair<ops41sycl::TokRows<NR5>, HD>{
                                   tokr(NR5{b.x, wp<float>(c, p + "ffn_norm.weight"), b.xn}, H, H), dmix(p + "hc_ffn_", dsF, dF0, dF1)});
            }
            if (!rsp) gemv_m(c, p + "ffn_gate_inp.weight", b.xn, H, b.router, (size_t)g.experts);
            else if (ru1 > ru0) // prt-1 bit 1: the logits of this card's tokens
                gemv_m(c, p + "ffn_gate_inp.weight", b.xn + (size_t)ru0 * H, H, b.router + (size_t)ru0 * g.experts,
                       (size_t)g.experts, 0, ru1 - ru0);
        }
#ifdef OWN_LAB_INDEX147
#if defined(OWN_LAB_CARRY148) && !defined(OWN_LAB_SCRATCH154)
        if(!c && proof148() && active146() && bpos()==3840 && L==10)
            sample147(5,bias,384*sizeof(float));
#endif
        if(!c && request115==710 && active146() && bpos()==3840 && L==10){
            if(H!=5120 || g.experts!=384 || rsp || dsp)throw std::runtime_error("router147 diagnostic shape");
            sample147(4,b.xn,256*5120*4);
            // GGUF tags this matrix as F32, but the live packed
            // allocation stores only its significant BF16 words.
            const auto &rt=wgt[c].at(p+"ffn_gate_inp.weight");
            const auto &rm=we(p+"ffn_gate_inp.weight");
            const size_t rb=pk41::packed_row_bytes(rm.type,size_t(rm.cols));
            if(!rt.packed || rt.r0 || rt.nrows!=384 || rm.type!=iq3::Type::F32 ||
               rm.cols!=5120 || rb!=5120*2)throw std::runtime_error("router147 packed layout");
            sample147(5,rt.p,rt.nrows*rb);
            sample147(6,b.router,256*384*4);
        }
#endif
        // (OWN_MT_DSPLIT: the finish after the act pull; prt-1 bit 1: the top-k of this card's tokens)
        shared_done = mt_rfuse && route_shared_m(c, p, bias, !dsp, ru0, ru1 - ru0);
#ifdef OWN_LAB_FFN103
        if(route104 && borrowed95.limit && !dr_step && mt_heads && ((m2_138 && M==2) || (m4_128 && M==4) || M==6 || M==8)){
            if(seg!=PX_ALL || px_run[c] || rsp || dsp || xt[c].on || active36 || mt_rfuse ||
                ru0 || ru1!=unsigned(M) || mt_tg_of(M) || !route_shared_m(c,p,bias,true,0,unsigned(M)))
                throw std::runtime_error("route104 eligibility");
            shared_done=true;
            ++hits103[c].route;
        }
#endif
        if (!shared_done) {
            if (ru1 > ru0)
                launch_wgs<2 * 1024 + 6>(c, (size_t)(ru1 - ru0), 512,
                                         ops41sycl::RoutePM{ops41sycl::RouteP{g.experts, 6}, (size_t)g.experts},
                                         (const float *)b.router + (size_t)ru0 * g.experts, bias, b.ids + (size_t)6 * ru0,
                                         b.prob + (size_t)6 * ru0);
            tok_set(c, 0);
#ifdef OWN_LAB_OWNER146
            if (!dsp) rows_launch(c,finish146(true,p+"hc_ffn_",b.pre_f,b.post_f,b.comb_f));
            reference146(p+"hc_ffn_",b.pre_f,b.post_f,b.comb_f);
#else
            if (!dsp) rows_launch(c, tokr(hc_finish(c, p + "hc_ffn_", b.pre_f, b.post_f, b.comb_f), FS, 4, 4, 16));
#endif
        }
        if (rsp) prt_route_send(c, (unsigned)M); // prt-1 bit 1: this card's ids / weights to every peer
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            launch(c, (size_t)g.h, 64, ops41sycl::HcPostPreP<Act>{g.h}, streams[c], (const act_t *)s.ob,
                   (const float *)s.post_a, (const float *)s.comb_a, (const float *)nullptr, (float *)nullptr,
                   (const float *)s.pre_a, s.x);
            rmsnorm(c, s.x, p + "ffn_norm.weight", g.h, s.xn);
        }
        hc_dots_m(c, p + "hc_ffn_");
        gemv_m(c, p + "ffn_gate_inp.weight", b.xn, H, b.router, (size_t)g.experts);
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            launch_local<2 * 1024 + 6>(c, 512, ops41sycl::RouteP{g.experts, 6}, (const float *)s.router, bias, s.ids, s.prob);
            launch_rows<0>(c, 1, 0, ops41sycl::RowsP<ops41sycl::HcFinishRows>{hc_finish(c, p + "hc_ffn_", s.pre_f, s.post_f, s.comb_f)});
        }
    }
    if (mt_idstat && c == 0) {
        std::vector<uint32_t> hid((size_t)6 * M);
        qs[c].memcpy(hid.data(), b.ids, hid.size() * 4).wait();
        if (mt_iddump) { // OWN_MT_IDDUMP: every token's 6 ids per layer, in token order (u(M) for any block size offline)
            std::fprintf(mt_iddump, "%d %d", L, M);
            for (uint32_t v : hid) std::fprintf(mt_iddump, " %u", v);
            std::fputc('\n', mt_iddump);
        }
        std::sort(hid.begin(), hid.end());
        ids_picks += (long)hid.size();
        ids_unique += (long)(std::unique(hid.begin(), hid.end()) - hid.begin());
        if (L == 0) ++ids_blocks;
    }
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::norm_ffn,b.xn);
        observe180(c,L,trace180::experts,b.ids);
        observe180(c,L,trace180::prob,b.prob);
    }
#endif
    if (active36 && range36.pass==1) {
        if (shared_done || group_run[c].raw || mt_rfuse || rsp || px_run[c] || xt[c].on)
            throw std::runtime_error("E2b routed producer mode");
        produce37(c,L,range36.slot,p);
        return;
    }
    px_sd[c][px_hh[c]] = shared_done; // (OWN_PX: the half's phase 3b reads it)
    } else {
        shared_done = (active36 && range36.pass==2) ? false : px_sd[c][px_hh[c]];
    } // (PX_P3A)
    DownRoute down_route;
    const bool union_ffn=active36 && range36.pass==2;
#ifdef OWN_LAB_FF179
    if(live179())enter179(c,L,b,mixF);
#endif
#ifdef OWN_LAB_BAND166
    const int first_ffn=union_ffn?int(first166(L)):0;
    if(union_ffn && range36.slot==first_ffn) {
        const auto &z=pipe48[c];
        if(z.armed || z.launched || z.next.raw || z.shared_x || z.x4 || z.layer!=-1)
            throw std::runtime_error("166 stale lookahead");
    }
#else
    constexpr int first_ffn=0;
#endif
    if (union_ffn && (seg!=(PX_P3B|PX_P4|PX_P5) || !fixed.enabled || mt_heads ||
                      M!=256 || L<first36() || L>=(o.q4_tail47?40:37) || px_run[c] || mt_rfuse || rsp))
        throw std::runtime_error("E2b FFN mode");
    const bool reuse=!union_ffn && mx_down_mode && L>=q4fixed::Plan::first;
    if (reuse && (seg!=PX_ALL || px_run[c] || xt[c].on || !fixed.enabled || L>=q4fixed::Plan::layers))
        throw std::runtime_error("down reuse needs one full fixed layer");
    if (seg & PX_P3B) {
#ifdef OWN_LAB_FLOW172
        flow172::part(8);
#endif
    if (rsp) prt_route_wait(c); // prt-1 bit 1: every card's ids / weights in place before their first reader
    if (o.q4_groups && ((!mt_heads && (M==256
#ifdef OWN_LAB_TILE220
        || (M==128 && lane195.limit && partial170 && !active36 && valid195(128))
#ifdef OWN_LAB_RAGGED245
        || grouped245(unsigned(M))
#endif
        || grouped272(unsigned(M))
#endif
       )) || (o.q4_groups==2 && mt_heads && (M>=3
#ifdef OWN_LAB_PROFILE141
        || (M==2 && r4_141 && borrowed95.limit && !active36 && tile106)
#endif
        ) && (M<=6 || (o.live66 && M<=8))))) {
        if ((!union_ffn && seg!=PX_ALL) || mt_eu || px_run[c] || xt[c].on || !fixed.enabled ||
            !mx_dedupe || !mx_fixed_pair || mx_down_mode!=2 || group_run[c].raw || !b.ids || !egrp[c])
            throw std::runtime_error("MX22 incompatible layer or stale route");
        const unsigned n=6u*unsigned(M);
        if (union_ffn && o.pipe48 && range36.slot!=first_ffn) {
            auto &z=pipe48[c];
            if (z.layer!=L || z.next.raw!=b.ids || z.next.slots!=n || z.next.calls!=2 || z.launched || z.armed)
                throw std::runtime_error("missing X3 lookahead");
            group_run[c]=z.next;
            z.next={};
            z.layer=-1;
            ++stats[c].consumed48;
        } else {
            group_run[c]={b.ids,n,0};
            if(!replay103)launch_local<ops41sycl::ExpertGroupPM::LM>(c, ops41sycl::ExpertGroupPM::items(n),
                ops41sycl::ExpertGroupPM{n,group_cap()}, static_cast<const uint32_t *>(b.ids),egrp[c]);
        }
        ++stats[c].grouped_layers;
    }
    if (mt_eu && (unsigned)M >= mt_eu_min) { // the slots' expert groups for the expert-major routed rows (gate / up and down share them)
        const bool big = mt_eu_big && (unsigned)M >= mt_eu_big_m;
        unsigned cap = big ? mt_eu_big : mt_eu;
        const auto &eg = we(p + "ffn_gate_exps.weight");
        if (cap > 8 && eg.type == iq3::Type::IQ2_S && eg.cols == 20 * 256) cap = 8; // RoutedU<IQ2_S, 16> spills there
        if (mt_rux && (unsigned)M >= mt_rux_min && mt_rux_cap && cap > mt_rux_cap) cap = mt_rux_cap; // OWN_MT_RUX_CAP
        eu_cap_c[c] = cap;
        if (ops41sycl::pb_on(4) && g.experts <= ops41sycl::ExpertGroupPM::EMAX) { // OWN_PB bit 4 (pb-1): the same groups
            ops41sycl::ExpertGroupPM k{6u * (unsigned)M, cap};
            k.heavy = big && mt_eu_heavy;
            launch_local<ops41sycl::ExpertGroupPM::LM>(c, ops41sycl::ExpertGroupPM::items(6u * (unsigned)M), k,
                                                       (const uint32_t *)b.ids, egrp[c]);
        } else {
            ops41sycl::ExpertGroupM k{6u * (unsigned)M, cap};
            k.heavy = big && mt_eu_heavy;
            launch_local<ops41sycl::ExpertGroupM::LM>(c, ops41sycl::ExpertGroupM::items(6u * (unsigned)M), k,
                                                      (const uint32_t *)b.ids, egrp[c]);
        }
    }
    if (union_ffn && o.pipe49 && range36.slot!=first_ffn) {
        auto &z=pipe48[c];
        if (shared_done || !z.shared_x || z.shared_x!=b.xn || z.x4 || z.launched ||
            b.shg!=scm[c][0].shg || b.shu!=scm[c][0].shu)
            throw std::runtime_error("missing shared expert lookahead");
        z.shared_x=nullptr;
        ++stats[c].consumed49;
    } else if (!shared_done && !replay103) {
        shared_pair56(c,p,b.xn,b.shg,b.shu);
    }
#ifdef OWN_LAB_FFN103
    if(entry){
        if(recording){
            recording->end_recording(qs[c]);
            entry->exec.emplace(recording->finalize());
            ++hits103[c].built;
        }
        qs[c].ext_oneapi_graph(*entry->exec);
        ++hits103[c].submitted;
    }
#endif
    if (px_run[c]) px_fire_pend(c); // OWN_PX_MOVE bit 1: a deferred pull beside the routed gate / up
    if (union_ffn) {
        if (!o.pipe48 || range36.slot==first_ffn) {
            projection37(c,L,range36.slot,0,b.xn,b.expg);
            projection37(c,L,range36.slot,1,b.xn,b.expu);
        }
    } else if (reuse) {
        const auto gate=p+"ffn_gate_exps.weight", up=p+"ffn_up_exps.weight";
        if (we(gate).type!=iq3::Type::MXFP4 || we(p+"ffn_down_exps.weight").type!=iq3::Type::MXFP4 ||
            wgt[c].at(gate).bank!=&fixed.banks[L])
            throw std::runtime_error("wrong bank for down reuse");
        target_mx(c,gate,b.xn,H,b.ids,b.expg,6u*M,false,&up,b.expu,&down_route);
        if (mx_down_mode==2)
            use_down(c,down_route,p+"ffn_down_exps.weight",b.ids,6u*M,nullptr,0,nullptr,true);
    } else routed_m(c, p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", b.xn, H, b.ids, b.expg, b.expu, false);
    if (mt_small) {
        launch(c, (size_t)M * 7 * nm, 64,
               ops41sycl::SwigluBothSM<Act>{6, nm, 10.0f, g.mid, (unsigned)M, (size_t)6 * nm, A7, 6, (size_t)g.mid, A7},
               (const act_t *)b.expg, (const act_t *)b.expu, b.act + tm0[c], (const float *)b.prob, (const act_t *)b.shg,
               (const act_t *)b.shu, b.act + (size_t)6 * g.mid + tm0[c]);
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            launch(c, (size_t)7 * nm, 64, ops41sycl::SwigluBothS<Act>{6, nm, 10.0f, g.mid}, (const act_t *)s.expg,
                   (const act_t *)s.expu, s.act + tm0[c], (const float *)s.prob, (const act_t *)s.shg, (const act_t *)s.shu,
                   s.act + (size_t)6 * g.mid + tm0[c]);
        }
    }
    if (dsp) ds_arm(c, dsF, dF0, dF1); // OWN_MT_DSPLIT: the FFN mix's partials ride the expert-act pull
#ifdef OWN_LAB_SPAN171
    const bool look=union_ffn && o.pipe48 && range36.slot+1<width171();
#else
    const bool look=union_ffn && o.pipe48 && range36.slot+1<o.q4_span46;
#endif
    if (look) {
        auto &z=pipe48[c];
        if (z.armed || z.launched || z.next.raw || dsp || !mt_small || !z.odd || z.odd==egrp[c] ||
            b.expg!=scm[c][0].expg || b.expu!=scm[c][0].expu || group_run[c].calls!=2)
            throw std::runtime_error("X3 slot not ready");
        z.armed=true;
    }
#ifdef OWN_LAB_OWNER146
    arm146(c,true);
#ifdef OWN_LAB_MHC162
    if(carry162)mhc162[c].arm(true);
#endif
#endif
    xsite(c, PX_X3, actM, (unsigned)g.mid, 7u * (unsigned)M, tm0[c], tm1[c], XP_ACT);
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::swiglu,b.act);
        observe180(c,L,trace180::mix_f_pre,mixF);
        observe180(c,L,trace180::mix_f_post,mixF+1024);
        observe180(c,L,trace180::mix_f_comb,mixF+2048);
    }
#endif
    if (look) {
        auto &z=pipe48[c];
        if (!z.launched) throw std::runtime_error("missing X3 rotation");
        z.armed=false;
        // SwiGLU consumed expg/expu on qs. Reuse those two outputs, never act.
        // X4 and the down projections still use the current slot's group table.
        auto &u=un37[c];
        const int next=range36.slot+1;
        z.layer=L;
        z.next={u.ids+1536*next,1536,0};
        launch_local<ops41sycl::ExpertGroupPM::LM>(c,ops41sycl::ExpertGroupPM::items(1536),
            ops41sycl::ExpertGroupPM{1536,group_cap()},z.next.raw,(next&1) ? z.odd : egrp[c]);
        z.sample=o.trace48;
        projection37(c,L,next,0,u.slots[next].xn,b.expg,true);
        projection37(c,L,next,1,u.slots[next].xn,b.expu,true);
        z.sample=false;
#ifdef OWN_LAB_FF179
        if(live179() && early179() && ff179::leave(range36.slot))advance179(c,b,p);
#endif
#ifdef OWN_LAB_BCS115
        if(selected119(false))
            join115(c,false);
        else
#endif
            (void)qs[c].ext_oneapi_submit_barrier({z.done});
#ifdef OWN_LAB_FF179
        if(live179() && ff179::bring(range36.slot))drain179(c,L,b);
#endif
        z.launched=false;
        ++stats[c].issued48;
    }
    } // (PX_P3B)
    // ---- phase 4: routed and shared down, combine (OWN_MT_DSPLIT: + the FFN mix's finish, riding or before)
    if (seg & PX_P4) {
#ifdef OWN_LAB_FLOW172
        flow172::part(9);
#endif
#ifdef OWN_LAB_FF179
    if(live179()){
        // No post may still be reading OB when this slot starts its down phase.
        const auto &v=out179[c];
        const auto &t=v.t;
        if(!t.inside || t.next!=range36.slot || t.pending!=-1 || t.joined || t.copies!=t.posts ||
           t.holds!=t.posts || v.stream || v.pre || v.mix)
            throw std::runtime_error("179 previous post missing before down");
    }
#endif
    if (union_ffn)
        projection37(c,L,range36.slot,2,b.act,b.expd);
    else if (reuse)
        use_down(c,down_route,p+"ffn_down_exps.weight",b.ids,6u*M,b.act,A7,b.expd,false);
    else routed_m(c, p + "ffn_down_exps.weight", std::string(), b.act, A7, b.ids, b.expd, nullptr, true);
    if (group_run[c].raw) {
        if (group_run[c].calls!=3) throw std::runtime_error("MX22 incomplete projection set");
        group_run[c]={};
    }
    if (dsp && fride(p + "ffn_down_shexp.weight"))
        gemv_m(c, p + "ffn_down_shexp.weight", b.act + (size_t)6 * g.mid, A7, b.shd, H, 0, 0,
               fmix(p + "hc_ffn_", dsF, b.pre_f, b.post_f, b.comb_f));
    else {
        if (dsp) rows_launch(c, fmix(p + "hc_ffn_", dsF, b.pre_f, b.post_f, b.comb_f));
        gemv_m(c, p + "ffn_down_shexp.weight", b.act + (size_t)6 * g.mid, A7, b.shd, H);
    }
    if (mt_small) {
        launch(c, (size_t)M * nd, 32, ops41sycl::MoeCombineAM<Act>{6, nd, (unsigned)M, (size_t)6 * nd, H, H},
               (const act_t *)b.expd, (const act_t *)b.shd, b.ob + td0[c]);
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            launch(c, nd, 32, ops41sycl::MoeCombineA<Act>{6, nd}, (const act_t *)s.expd, (const act_t *)s.shd, s.ob + td0[c]);
        }
    }
    // Current SwiGLU has retired both shared projections. Only X4 writes
    // the peer output arena. Join it before phase 5 consumes the FFN rows.
#ifdef OWN_LAB_SPAN171
    const bool look49=union_ffn && o.pipe49 && range36.slot+1<width171();
#else
    const bool look49=union_ffn && o.pipe49 && range36.slot+1<o.q4_span46;
#endif
    if (look49) {
        auto &z=pipe48[c];
        if (z.armed || z.x4 || z.launched || z.shared_x || z.layer!=L || !z.next.raw ||
            b.shg!=scm[c][0].shg || b.shu!=scm[c][0].shu)
            throw std::runtime_error("X4 slot not ready");
        z.armed=z.x4=true;
    }
#ifdef OWN_LAB_FF179
    if(live179() && ff179::leave(range36.slot)){
        if(!look49 || obM!=xobM || !skip_head)throw std::runtime_error("179 delayed direct");
        delay179(c,L,b,mixF,p);
        return;
    }
#endif
    xsite(c, PX_X4, obM, (unsigned)g.h, (unsigned)M, td0[c], td1[c], XP_H);
#ifdef OWN_LAB_FF179
    if(live179() && ff179::bring(range36.slot))out179[c].ob.end(range36.slot-1);
#endif
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::combined,b.ob);
    }
#endif
    if (look49) {
        auto &z=pipe48[c];
        if (!z.launched) throw std::runtime_error("missing X4 rotation");
        z.armed=z.x4=false;
        z.shared_x=un37[c].slots[range36.slot+1].xn;
        shared_pair56(c,p,z.shared_x,b.shg,b.shu);
#ifdef OWN_LAB_BCS115
        if(selected119(true))
            join115(c,true);
        else
#endif
            (void)qs[c].ext_oneapi_submit_barrier({z.done});
        z.launched=false;
        ++stats[c].issued49;
    }
#ifdef OWN_LAB_FF179
    proof179(c,L,range36.slot,b.ob);
    if(live179())out179[c].t.finish(range36.slot);
#endif
    if (o.q4_hash37) check37(c,L,pos,b.ob);
    } // (PX_P4)
    // ---- phase 5: stream post (+ the next attention's collapse)
    if (!(seg & PX_P5)) return;
#ifdef OWN_LAB_FLOW172
        flow172::part(10);
#endif
    const int Ln = L + 1;
    bool pp = post_pre_ok() && Ln != 1 && Ln != 14 && (Ln < o.layer_end || o.head);
#ifdef OWN_LAB_POST181
    auto *next181=send181(c,L,range36.slot,pp,b.x);
#else
    auto *next181=b.x;
#endif
    if (mt_small) {
#ifdef OWN_LAB_OWNER146
        if(mixF){
#ifdef OWN_LAB_MHC162
            if(carry162)post162(c,true,b.pre_f,b.post_f,b.comb_f);
            else
#endif
            {
                ++ow146[c].post[1];
                verify146(c,mixF,b.pre_f,b.post_f,b.comb_f);
            }
            if (pp)
                hcpp_launch(c, ops41sycl::HcPostPrePM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 4, 4, 4, H}, // (OWN_MT_HCPP)
                            strm[c], (const act_t *)b.ob, (const float *)(mixF+1024), (const float *)(mixF+2048),
                            (const float *)(mixF+0), b.cur_pre, (const float *)(mixF+0), next181);
            else
                launch(c, (size_t)M * H, 64, ops41sycl::HcPostPM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 4, 4}, strm[c],
                       (const act_t *)b.ob, (const float *)(mixF+1024), (const float *)(mixF+2048), (const float *)(mixF+0),
                       b.cur_pre);
        }else
#endif
        {
            if (pp)
                hcpp_launch(c, ops41sycl::HcPostPrePM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 4, 4, 4, H}, // (OWN_MT_HCPP)
                            strm[c], (const act_t *)b.ob, (const float *)b.post_f, (const float *)b.comb_f,
                            (const float *)b.pre_f, b.cur_pre, (const float *)b.pre_f, next181);
            else
                launch(c, (size_t)M * H, 64, ops41sycl::HcPostPM<Act>{g.h, (unsigned)M, H4, H, 4, 16, 4, 4}, strm[c],
                       (const act_t *)b.ob, (const float *)b.post_f, (const float *)b.comb_f, (const float *)b.pre_f,
                       b.cur_pre);
        }
    } else {
        for (int t = 0; t < M; ++t) {
            tok_set(c, t);
            auto &s = sc[c];
            if (pp)
                launch(c, (size_t)g.h, 64, ops41sycl::HcPostPreP<Act>{g.h}, streams[c], (const act_t *)s.ob,
                       (const float *)s.post_f, (const float *)s.comb_f, (const float *)s.pre_f, s.cur_pre,
                       (const float *)s.pre_f, s.x);
            else
                hc_post(c, s.post_f, s.comb_f, s.pre_f, s.cur_pre);
        }
    }
    mx_ready[c] = pp;
#ifdef OWN_LAB_TRACE180
    if(on180()){
        observe180(c,L,trace180::stream_out,strm[c]);
        observe180(c,L,trace180::pre_out,b.cur_pre);
    }
#endif
}
// tp_head for every token of the block: collapse (unless phase 5 did) + norm, this card's logits rows, the
// argmax candidates of each token to the host
// defer (OWN_HEAD_CQ, a checked block with the draft): only the launches; head_readback(c) copies the argmax
// candidates to the host on the copy queue after the draft's injection is queued behind them (no idle card while
// the host reads them back; tg87 check timeline: ~59 us per check)
void tpm_head_all(int c, bool defer = false) {
#ifdef OWN_LAB_HEAD236
    rows236(mt_n); high236[c]=std::max(high236[c],int(mt_n));
#endif
    const int M = mt_n;
    const Scratch &b = scm[c][0];
    const size_t H = g.h, H4 = 4 * H;
    if (!mx_ready[c])
        launch(c, (size_t)M * H, 32, ops41sycl::HcPreAM<Act>{g.h, (unsigned)M, H4, 4, H}, (const act_t *)strm[c],
               (const float *)b.cur_pre, b.x);
    if (!skn_norm5(c, b.x, wp<float>(c, "output_norm.weight"), b.xn, H, H)) // (OWN_MT_SKNORM bit 1)
        rows_launch(c, tokr(ops41sycl::NormRows<5120, 4>{b.x, wp<float>(c, "output_norm.weight"), b.xn}, H, H));
    const int nl = tv1[c] - tv0[c], G = (nl + AM_CH - 1) / AM_CH;
    gemv_m(c, "output.weight", b.xn, H, tlogm[c], (size_t)nl);
    if (defer) {
        const ops41sycl::ArgmaxP1OM ak{{nl, AM_CH, tv0[c], g.vocab}, (unsigned)G, (unsigned)M, (size_t)nl};
        const float *lg = tlogm[c];
        float *av = tamvm[c];
        int32_t *ai = tamim[c];
        head_ev[c] = qs[c].submit([&](sycl::handler &hh) {
            hh.parallel_for(sycl::nd_range<1>((size_t)M * G * 32, 32),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { ak(it, lg, av, ai); });
        });
        kev(c, kname<ops41sycl::ArgmaxP1OM>(), head_ev[c]);
        return;
    }
    launch_sg(c, (size_t)M * G, ops41sycl::ArgmaxP1OM{{nl, AM_CH, tv0[c], g.vocab}, (unsigned)G, (unsigned)M, (size_t)nl},
              (const float *)tlogm[c], tamvm[c], tamim[c]);
    qs[c].memcpy(h_amvm[c].data(), tamvm[c], (size_t)M * G * 4);
    qs[c].memcpy(h_amim[c].data(), tamim[c], (size_t)M * G * 4);
    twait(c);
}
void head_readback(int c) {
    const int M = mt_n, G = (tv1[c] - tv0[c] + AM_CH - 1) / AM_CH;
    const sycl::event ea = head_ev[c];
    auto e1 = cqs[c].submit([&](sycl::handler &hh) { hh.depends_on(ea); hh.memcpy(h_amvm[c].data(), tamvm[c], (size_t)M * G * 4); });
    auto e2 = cqs[c].submit([&](sycl::handler &hh) { hh.depends_on(ea); hh.memcpy(h_amim[c].data(), tamim[c], (size_t)M * G * 4); });
    e1.wait();
    e2.wait();
}
// OWN_CK1: a check of the anchor alone (decode_verify_tp with mt = 1: no guesses) as the one-token step --
// tp_card_step's code on the one-token buffers (tp_embed, tp_phase, tp_head's launches), so the logits, the
// target's window row (WindowAppendP, straight into slot pos % 128), compressed rows, the ratio-2 carried state
// and tlen are a plain step's, bit for bit -- plus the check's own work: the draft's features at the inputs of
// layers 37 .. 39 (dr_capture's StreamMeanM at m = 1 on the one-token streams) and the draft's injection of
// this position (dr_inject at n = 1). A one-token check always keeps its token (commit_block(1)), so nothing is
// staged: the draft's rows go straight to slot pos % 128 (DraftKvRows unstaged, the same conversion as staged +
// RingCommitM's copy), and commit_block leaves no commit_pending work. The 12.8 ms check vs the 10.9 ms step
// (tg88): the block forms' fixed costs at M = 1 (the kv launch, the dot rows in the router's launch, the
// finish beside the norms, ExpertGroupM, block exchanges, the M forms) plus the next draft's 43 ring moves.
void tpm_card_step1(int c) {
    sc_keep[c] = sc[c];
    streams_keep[c] = streams[c];
    if (tl_path) tl_begin_ck(c); // OWN_TIMELINE_CHECKS (a check, counted with the others)
    try {
        commit_pending(c);
        x_ready[c] = false;
        fin_attn[c] = false;
        xt[c].on = xt[c].pending = false;
        mx_ready[c] = false;
        auto eng = [&] {
            const auto e0 = std::chrono::steady_clock::now();
            tp_engram_upload(c);
            eng_t[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
            ++eng_n[c];
        };
        if (o.layer_begin != 0) throw std::runtime_error("one-token check needs every layer");
        if (!o.eng_late) eng();
        tp_embed(c, mt_toks[0], !o.eng_late); // late: the rows' copy is later, nothing to wait for (tp_card_step)
        if (!o.eng_late) {
            tp_engram_kv(c);
            prof("engram", c);
        }
        bool eng_done = !o.eng_late;
        const size_t H = g.h;
        for (int L = o.layer_begin; L < o.layer_end; ++L) {
            if (!eng_done && L >= 1) { // after layer 0's launches (tp_card_step)
                eng();
                tp_engram_kv(c);
                prof("engram", c);
                eng_done = true;
            }
            if (o.dspark && L >= 37 && L <= 39) // dr_capture for the one token: its streams at layer L's input
                launch(c, H, 64, ops41draft::StreamMeanM{(unsigned)g.h, 1u, (unsigned)(L - 37), 4 * H, 3 * H},
                       (const float *)streams[c], dfeat[c]);
            for (int ph = 0; ph < 6; ++ph) tp_phase(L, c, ph);
        }
        for (int si = 0; si < 4; ++si) mlen[c][si][0] = tlen[c][si]; // (commit_block(1) keeps them)
        if (!(o.head_cq && o.dspark)) {
            tp_head(c); // (waits: the candidates are on the host)
            if (o.dspark) dr_inject(c, 1, pos); // (the host does not wait for it; this queue runs it before the next step)
        } else { // OWN_HEAD_CQ: tp_head's launches, the candidates' copy on the copy queue, then the injection
            auto &s = sc[c];
            if (!x_ready[c])
                launch(c, g.h, 32, ops41sycl::HcPreA<Act>{g.h}, (const act_t *)streams[c], (const float *)s.cur_pre, s.x);
            x_ready[c] = false;
            rmsnorm(c, s.x, "output_norm.weight", g.h, s.xn);
            gemv_part(c, "output.weight", s.xn, tlog[c]);
            const int nl = tv1[c] - tv0[c], G = (nl + AM_CH - 1) / AM_CH;
            const ops41sycl::ArgmaxP1O ak{nl, AM_CH, tv0[c], g.vocab};
            const float *lg = tlog[c];
            float *av = tam_v[c];
            int32_t *ai = tam_i[c];
            head_ev[c] = qs[c].submit([&](sycl::handler &hh) { // launch_sg's form
                hh.parallel_for(sycl::nd_range<1>((size_t)G * 32, 32),
                                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { ak(it, lg, av, ai); });
            });
            kev(c, kname<ops41sycl::ArgmaxP1O>(), head_ev[c]);
            h_amv[c].resize(G);
            h_ami[c].resize(G);
            const sycl::event ea = head_ev[c];
            auto e1 = cqs[c].submit([&](sycl::handler &hh) { hh.depends_on(ea); hh.memcpy(h_amv[c].data(), av, (size_t)G * 4); });
            auto e2 = cqs[c].submit([&](sycl::handler &hh) { hh.depends_on(ea); hh.memcpy(h_ami[c].data(), ai, (size_t)G * 4); });
            dr_inject(c, 1, pos);
            e1.wait();
            e2.wait();
        }
    } catch (...) {
        tok_end(c);
        throw;
    }
    tok_end(c);
    if (tl_path) tl_end(c);
}
// ---- px-1 (OWN_PX=1, opt-in; /home/steve/dsv41-work/pb256/README-overlap.txt section 3) ------------------------
// A prompt block of B tokens (even, B / 2 >= OWN_PX_MIN; not a check) runs as two halves A (tokens 0 .. B/2 - 1) and
// B (B/2 .. B - 1), layer by layer, each half a block of B/2 tokens at its positions: tpm_layer's own launches, sums
// and order for that block size (px_half: the half's token views, stream rows, regions, expert groups; mt_n and the
// position read the half's on this card thread). The four per-layer pulls (X1 output-a, X2 output-b, X3 expert act,
// X4 FFN rows) are held by xsite and queued by px_fire on the exchange queue xqs[c] where they run beside the other
// half's work in their own register mode (px_layers' order, every card the same); qs[c] waits for one (px_wait)
// only before its consumer. Every exchange of the layer loop (also the pair swaps and the engram rows) is on xqs[c],
// in the host's order, so the numbers are published in order as before. Regions: each half its own token slots.
enum : unsigned {
    PX_P0A = 1,   // engram gate, collapse + pre-norm + the mix's dot rows (the draft's capture)
    PX_P0B = 2,   // q_a, kv, their norms, q_b, rope, publish, index
    PX_P1 = 4,    // attention (window append .. ring commit)
    PX_P1B = 8,   // output-a rows (+ pair swaps); X1 held
    PX_P2A = 16,  // the attention mix's finish (OWN_MT_DSPLIT, when it does not ride output-b)
    PX_P2B = 32,  // output-b rows; X2 held
    PX_P3A = 64,  // post + FFN pre-norm + dots, router (+ shared gate / up with OWN_MT_RFUSE)
    PX_P3B = 128, // expert groups, shared gate / up, routed gate / up, SwiGLU; X3 held
    PX_P4 = 256,  // routed down, the FFN mix's finish, shared down, combine; X4 held
    PX_P5 = 512,  // stream post (+ the next layer's collapse)
    PX_ALL = 1023
};
enum { PX_X1 = 0, PX_X2 = 1, PX_X3 = 2, PX_X4 = 3 };
struct PxX { // a held exchange (xchg_m's arguments and the armed second region)
    bool on = false;
    unsigned off = 0, stride = 0, nslot = 0, r0 = 0, r1 = 0;
    int part = 0;
    XR2 r2;
};
PxX px_x[TILES][4][2];
sycl::event px_xe[TILES][4][2];   // a fired exchange's launch on xqs[c]
uint32_t px_bs[TILES][4][2] = {}; // OWN_PX_BCS: a fired exchange's push number (bcs_push)
bool bcs_eng_pend[TILES] = {};    // OWN_PX_BCS: the block's engram rows pushed, not yet waited for
bool bcs_blk() const { return o.px_bcs && px_blk; } // OWN_PX_BCS: this block's halves push on the copy engines
bool px_blk = false;              // this block runs as halves (decode_block_tp: px_ok)
int px_hn = 0;                    // ... of this many tokens
bool px_run[TILES] = {};          // card c is inside px_layers (tpm_layer holds the four exchanges)
int px_hh[TILES] = {};            // the running half
bool px_mx[TILES][2] = {}, px_sd[TILES][2] = {}; // per half: mx_ready, shared_done (phase 3a -> 3b)
unsigned px_cap[TILES][2] = {};   // per half: eu_cap_c
uint32_t *px_egrp[TILES][2] = {}; // per half: the expert groups (A's are read by its routed down after B's grouping)
act_t *px_strm0[TILES] = {};
float *px_dfeat0[TILES] = {};
long px_blocks = 0, px_bad = 0;
// an exchange site of tpm_layer: today's xchg_m, or (inside px_layers) held for px_fire
void xsite(int c, int site, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1, int part) {
    if (!px_run[c]) {
        xchg_m(c, off, stride, nslot, r0, r1, 0, part);
        return;
    }
    PxX &d = px_x[c][site][px_hh[c]];
    if (d.on) throw std::runtime_error("OWN_PX: an exchange held twice");
    d.on = true, d.off = off, d.stride = stride, d.nslot = nslot, d.r0 = r0, d.r1 = r1, d.part = part, d.r2 = xr2[c];
    xr2[c].on = false;
    if (bcs_blk() && o.px_bcs == 1) bcs_fire(c, site, px_hh[c]); // OWN_PX_BCS=1: pushed right after its producer
}
// OWN_PX_BCS: push the held exchange (the rows + the armed second region) on the copy engine; px_await waits for it
void bcs_fire(int c, int site, int h) {
    PxX &d = px_x[c][site][h];
    unsigned b0[6], b1[6];
    xbounds(d.part, b0, b1);
    if (b0[c] != d.r0 || b1[c] != d.r1) throw std::runtime_error("exchange: rows do not match the part");
    px_bs[c][site][h] = bcs_push(c, d.off, d.stride, d.nslot, d.r0, d.r1, &d.r2);
    if (o.px_serial) bcs_wait(c, px_bs[c][site][h]); // (diagnostic: no overlap)
}
// queue half h's exchange of the site on xqs[c] now, in register mode grf, OWN_PX_WG work-groups
void px_fire(int c, int site, int h, unsigned grf) {
    PxX &d = px_x[c][site][h];
    if (!d.on) throw std::runtime_error("OWN_PX: no exchange held");
    if (xr2[c].on) throw std::runtime_error("OWN_PX: a second region armed outside its exchange");
    d.on = false;
    if (bcs_blk()) { // OWN_PX_BCS: =1 pushed already (xsite), =2 pushed here (the pull's place)
        if (o.px_bcs != 1) bcs_fire(c, site, h);
        return;
    }
    xr2[c] = d.r2;
    px_g[c] = grf, px_n[c] = o.px_wgs[2 * site + h] ? o.px_wgs[2 * site + h] : o.px_wg; // (OWN_PX_WGS)
    xchg_m(c, d.off, d.stride, d.nslot, d.r0, d.r1, 0, d.part);
    px_g[c] = 0, px_n[c] = 0;
    px_xe[c][site][h] = px_last[c];
    if (tl_path) tl_px_mark(c, 'f', site, h, grf); // OWN_TIMELINE_PROMPT
    if (o.px_serial) px_wait(c, px_last[c]); // OWN_PX_SERIAL (diagnostic): no overlap, the same queues and order
}
void px_await(int c, int site, int h) {
    if (bcs_blk()) return bcs_wait(c, px_bs[c][site][h]); // OWN_PX_BCS: the copy flags, right before the reader
    if (tl_path) tl_px_mark(c, 'w', site, h, 0); // OWN_TIMELINE_PROMPT
    px_wait(c, px_xe[c][site][h]);
}
// OWN_PX_MOVE bit 1: queue the pull right before the running half's routed gate / up (tpm_layer, phase 3b; px_layers
// queues it after the phase if the phase did not); without the bit: now
void px_defer(int c, int site, int h, unsigned grf) {
    if (!(o.px_move & 1)) return px_fire(c, site, h, grf);
    if (px_pend[c]) throw std::runtime_error("OWN_PX_MOVE: two pulls deferred");
    px_pend[c] = 2 * site + h + 1, px_pend_g[c] = grf;
}
void px_fire_pend(int c) {
    if (!px_pend[c]) return;
    const int k = px_pend[c] - 1;
    px_pend[c] = 0;
    px_fire(c, k / 2, k % 2, px_pend_g[c]);
}
// the layer's routed-down register mode (tp100 / tp101 builds: the IQ2_XXS / IQ3_XXS down forms 256, the others 128)
unsigned px_down_grf(int L) const {
    const auto t = we("blk." + std::to_string(L) + ".ffn_down_exps.weight").type;
    return t == iq3::Type::IQ2_XXS || t == iq3::Type::IQ3_XXS ? 256u : 128u;
}
// card c's views for half h (saving the other half's per-half values)
void px_half(int c, int h) {
    const int k = px_hh[c];
    px_mx[c][k] = mx_ready[c], px_cap[c][k] = eu_cap_c[c];
    px_hh[c] = h;
    mx_ready[c] = px_mx[c][h], eu_cap_c[c] = px_cap[c][h];
    MtN::half = px_hn;
    px_tok = h * px_hn;
    strm[c] = px_strm0[c] + (size_t)px_tok * 4 * g.h;
    if (px_dfeat0[c]) dfeat[c] = px_dfeat0[c] + (size_t)px_tok * 3 * g.h;
    egrp[c] = px_egrp[c][h];
}
void px_exit(int c) {
    if (px_q[c]) px_wait(c, px_last[c]); // qs[c] after everything on xqs[c]: the head and the draft's rows follow
    for (int h = 0; h < 2; ++h) prt_r[c][h] = prt_q[c][h] = PrtPend{}; // (prt-1: nothing pending past the block)
    px_q[c] = px_run[c] = false;
    px_g[c] = px_n[c] = 0;
    px_pend[c] = 0;
    xr2[c].on = false;
    MtN::half = 0;
    px_tok = 0;
    strm[c] = px_strm0[c];
    if (px_dfeat0[c]) dfeat[c] = px_dfeat0[c];
    egrp[c] = px_egrp[c][0];
}
// the engram rows' pull (the whole block's, once, as tpm_layer's at layers 1 / 14), before half A's gate
// (OWN_PX_BCS: the push's wait at the first of the two layers; the rows stay in place for the second: no new copy)
void px_eng(int c, int MB) {
    if (bcs_blk()) {
        if (bcs_eng_pend[c]) bcs_wait(c, eng_seqm[c]);
        bcs_eng_pend[c] = false;
        return;
    }
    if (!(use_pull(XP_ENG, 2u * (unsigned)MB) || xseq[c] == eng_seqm[c])) return;
    xchg(c, xengM, 5u * (unsigned)g.h, 2u * (unsigned)MB, te0[c], te1[c], 2, eng_seqm[c], XP_ENG);
    px_wait(c, px_last[c]);
}
// whether this block runs as halves (main thread, before the card threads start; the same on every card)
bool px_ok(int mt) {
    if (!o.px || o.tp < 2 || mt_heads || ck1_run || !mt_small || mt % 2 || (unsigned)(mt / 2) < o.px_min) return false;
    if (o.xll || o.dev_index_check || o.idx_cand == 2 || xqs.size() < (size_t)o.tp)
        throw std::runtime_error("OWN_PX: not with OWN_XLL, OWN_DEV_INDEX_CHECK=1 or OWN_IDX_CAND=2");
    const unsigned h = (unsigned)mt / 2;
    if (h > (unsigned)MTX) return false; // (OWN_PX_BIG: halves of at most MTX tokens)
    // every exchange of the halves' layers a pull (xchg's XchgPull / XchgPull2), the engram rows' too
    return use_pull(xp_oa_m(h), h) && use_pull(XP_H, h) && use_pull(XP_ACT, 7u * h) && use_pull(XP_ENG, 2u * (unsigned)mt);
}
// the layer loop of a block as halves (tpm_card_step; late: OWN_ENG_LATE's engram rows before layer 1)
template <typename F> void px_layers(int c, F &&late) {
    const int MB = mt_n, L0 = o.layer_begin, LN = o.layer_end; // (the block's count: no half yet)
    if (MB != 2 * px_hn) throw std::runtime_error("OWN_PX: halves");
    auto gr = [&](int k, int L) { return o.px_grf[k] ? o.px_grf[k] : px_down_grf(L); };
    px_strm0[c] = strm[c];
    px_dfeat0[c] = o.dspark ? dfeat[c] : nullptr;
    px_egrp[c][0] = egrp[c];
    px_mx[c][0] = px_mx[c][1] = mx_ready[c];
    px_cap[c][0] = px_cap[c][1] = eu_cap_c[c];
    px_sd[c][0] = px_sd[c][1] = false;
    px_hh[c] = 0;
    px_pend[c] = 0;
    for (auto &a : px_x[c])
        for (auto &d : a) d.on = false;
    px_q[c] = px_run[c] = true;
    for (int h = 0; h < 2; ++h) prt_r[c][h] = prt_q[c][h] = PrtPend{};
    // prt-1 (OWN_PRT bit 1, without the diagnostic bit 8): phase 3a of both halves before phase 3b of either
    const bool rro = (o.prt & 1u) && !(o.prt & 8u) && prt_on(c, (unsigned)px_hn);
    bool s39d = false; // skip39-1: the last layer ran as its kept rows (none of its exchanges, no post of it)
    try {
        for (int L = L0; L < LN; ++L) {
            if (o.eng_late && L == 1) { // the whole block's engram rows (publish on xqs[c] after the rows' launch)
                MtN::half = 0;
                px_tok = 0;
                late();
            }
            // skip39-1 (OWN_SKIP39): layer L - 1's post of each half (its X4 as always), then layer L's kept rows of
            // that half (s39_layer: the draft's capture + the ring's kept key rows; no exchange); every card the same
            if (s39_skip() && L == LN - 1 && L > L0) {
                px_half(c, 0);
                px_await(c, PX_X4, 0), tpm_layer(L - 1, c, PX_P5);
                s39_layer(L, c);
                px_fire(c, PX_X4, 1, gr(7, L - 1));
                px_half(c, 1);
                px_await(c, PX_X4, 1), tpm_layer(L - 1, c, PX_P5);
                s39_layer(L, c);
                s39d = true;
                break;
            }
            // prt-1 (OWN_PRT bit 2, without the diagnostic bit 4): phase 0a of both halves (each with its share of
            // the q_a + kv rows, pushed) before phase 0b of either, so each half's gather runs beside other work
            if (!(o.prt & 4u) && prt_qkv_on(c, "blk." + std::to_string(L) + ".", (unsigned)px_hn)) {
                px_half(c, 0);
                if (L > L0) px_await(c, PX_X4, 0), tpm_layer(L - 1, c, PX_P5);
                if (L == 1 || L == 14) px_eng(c, MB);
                tpm_layer(L, c, PX_P0A);
                if (L > L0) px_fire(c, PX_X4, 1, gr(7, L - 1));
                px_half(c, 1);
                if (L > L0) px_await(c, PX_X4, 1), tpm_layer(L - 1, c, PX_P5);
                tpm_layer(L, c, PX_P0A);
                px_half(c, 0);
                tpm_layer(L, c, PX_P0B | PX_P1 | PX_P1B);
                px_half(c, 1);
                px_fire(c, PX_X1, 0, gr(0, L));
                tpm_layer(L, c, PX_P0B | PX_P1 | PX_P1B);
            } else {
            // half A: the last layer's post, this layer's rows up to the attention; X4(B, L - 1) beside A's attention
            px_half(c, 0);
            if (L > L0) px_await(c, PX_X4, 0), tpm_layer(L - 1, c, PX_P5);
            if (L == 1 || L == 14) px_eng(c, MB);
            if (L > L0 && (o.px_move & 2)) { // OWN_PX_MOVE bit 2: X4(B, L - 1) beside A's q_a rows
                tpm_layer(L, c, PX_P0A);
                px_fire(c, PX_X4, 1, gr(7, L - 1));
                tpm_layer(L, c, PX_P0B | PX_P1 | PX_P1B);
            } else {
                tpm_layer(L, c, PX_P0A | PX_P0B);
                if (L > L0) px_fire(c, PX_X4, 1, gr(7, L - 1));
                tpm_layer(L, c, PX_P1 | PX_P1B);
            }
            // half B: X1(A) beside B's q_a .. q_b rows
            px_half(c, 1);
            if (L > L0) px_await(c, PX_X4, 1), tpm_layer(L - 1, c, PX_P5);
            tpm_layer(L, c, PX_P0A);
            px_fire(c, PX_X1, 0, gr(0, L));
            tpm_layer(L, c, PX_P0B | PX_P1 | PX_P1B);
            } // (prt-1 bit 2's order)
            // X1(B) beside A's output-b rows, X2(A) beside B's
            px_half(c, 0);
            px_await(c, PX_X1, 0), tpm_layer(L, c, PX_P2A);
            px_fire(c, PX_X1, 1, gr(1, L));
            tpm_layer(L, c, PX_P2B);
            px_half(c, 1);
            px_await(c, PX_X1, 1), tpm_layer(L, c, PX_P2A);
            px_fire(c, PX_X2, 0, gr(2, L));
            tpm_layer(L, c, PX_P2B);
            // X2(B) beside A's routed gate / up, X3(A) beside B's, X3(B) beside A's routed down
            if (rro) { // prt-1 bit 1: A 3a (router share pushed), B 3a, A 3b (router wait first), B 3b
                px_half(c, 0);
                px_await(c, PX_X2, 0), tpm_layer(L, c, PX_P3A);
                px_half(c, 1);
                px_fire(c, PX_X2, 1, gr(3, L));
                px_await(c, PX_X2, 1), tpm_layer(L, c, PX_P3A);
                px_half(c, 0);
                tpm_layer(L, c, PX_P3B);
                px_half(c, 1);
                px_fire(c, PX_X3, 0, gr(4, L));
                tpm_layer(L, c, PX_P3B);
                px_fire(c, PX_X3, 1, gr(5, L));
            } else {
            px_half(c, 0);
            px_await(c, PX_X2, 0), tpm_layer(L, c, PX_P3A);
            px_defer(c, PX_X2, 1, gr(3, L)); // (OWN_PX_MOVE bit 1: right before A's routed gate / up)
            tpm_layer(L, c, PX_P3B);
            px_fire_pend(c);
            px_half(c, 1);
            px_await(c, PX_X2, 1), tpm_layer(L, c, PX_P3A);
            px_defer(c, PX_X3, 0, gr(4, L)); // (OWN_PX_MOVE bit 1: right before B's routed gate / up)
            tpm_layer(L, c, PX_P3B);
            px_fire_pend(c);
            px_fire(c, PX_X3, 1, gr(5, L));
            } // (prt-1 bit 1's order)
            // X4(A) beside B's routed down
            px_half(c, 0);
            px_await(c, PX_X3, 0), tpm_layer(L, c, PX_P4);
            px_fire(c, PX_X4, 0, gr(6, L));
            px_half(c, 1);
            px_await(c, PX_X3, 1), tpm_layer(L, c, PX_P4);
        }
        if (!s39d) {
            px_fire(c, PX_X4, 1, gr(7, LN - 1));
            px_half(c, 0);
            px_await(c, PX_X4, 0), tpm_layer(LN - 1, c, PX_P5);
            px_half(c, 1);
            px_await(c, PX_X4, 1), tpm_layer(LN - 1, c, PX_P5);
        }
    } catch (...) {
        px_exit(c);
        throw;
    }
    px_exit(c); // (mx_ready[c]: half B's, whose last token the head reads)
}
// OWN_PX_CHECK (diagnostic, after a block as halves; every card done): the launches on each card's exchange queue
// published their numbers in increasing order, every card queued the same pulls (number, mode) in the same order,
// and every card's flag word of each peer holds that peer's last number (no lower number stored after a higher one)
// OWN_PX_BCS: the pushes (kind 3, their own numbers bseq) rise on every card and are the same on every card; every
// card's copy flag of each peer holds that peer's last push number; the pull flags hold no number past the last one
// (the pair swaps publish to their partners only, so a pull flag may be older)
void px_check_block() {
    ++px_blocks;
    std::string bad;
    std::vector<uint64_t> pulls0;
    for (int c = 0; c < o.tp; ++c) {
        std::vector<uint64_t> pulls;
        uint32_t last = 0, lastb = 0;
        for (uint64_t v : px_log[c]) {
            const uint32_t seq = (uint32_t)(v >> 8);
            const int kind = (int)(v >> 2) & 63, mode = (int)(v & 3);
            uint32_t &lk = kind == 3 ? lastb : last; // (OWN_PX_BCS: the pushes count on their own)
            if (mode != 2) { // (a wait-only launch, mode 2, publishes nothing: the engram rows' pull, a pair swap's wait)
                if (seq <= lk)
                    bad += " card " + std::to_string(c) + " number " + std::to_string(seq) + " after " + std::to_string(lk) + ";";
                lk = seq;
            }
            if (kind != 2) pulls.push_back(v);
        }
        if (c == 0) pulls0 = pulls;
        else if (pulls != pulls0) bad += " card " + std::to_string(c) + " pulls differ from card 0's;";
        px_log[c].clear();
        std::vector<uint32_t> fl(97);
        qs[c].memcpy(fl.data(), xarena[c], 97 * 4).wait();
        if (o.px_bcs) {
            std::vector<uint32_t> fb(16 * 6);
            qs[c].memcpy(fb.data(), xarena[c] + xbf, 16 * 6 * 4).wait();
            for (int t = 0; t < o.tp; ++t) {
                if (t == c) continue;
                if (fl[16 * t] > xseq[t])
                    bad += " card " + std::to_string(c) + " flag of card " + std::to_string(t) + " " + std::to_string(fl[16 * t]) +
                           " past " + std::to_string(xseq[t]) + ";";
                if (fb[16 * t] != bseq[t])
                    bad += " card " + std::to_string(c) + " copy flag of card " + std::to_string(t) + " " +
                           std::to_string(fb[16 * t]) + " (last push " + std::to_string(bseq[t]) + ");";
            }
        } else
        for (int t = 0; t < o.tp; ++t)
            if (t != c && fl[16 * t] != xseq[t])
                bad += " card " + std::to_string(c) + " flag of card " + std::to_string(t) + " " + std::to_string(fl[16 * t]) +
                       " (last " + std::to_string(xseq[t]) + ");";
        if (fl[96]) bad += " card " + std::to_string(c) + " poisoned;";
    }
    if (!bad.empty()) {
        ++px_bad;
        std::fprintf(stderr, "OWN_PX_CHECK: block %ld BAD:%s\n", px_blocks, bad.c_str());
    } else if ((px_blocks & (px_blocks - 1)) == 0) {
        std::fprintf(stderr, "OWN_PX_CHECK: %ld blocks as halves, %ld bad\n", px_blocks, px_bad);
    }
}
// ---- skip39-1 (OWN_SKIP39=1, opt-in; /home/steve/dsv41-work/skip39/README.md) ----------------------------------------
// A prompt block that does not hold the prompt's last token (decode_block_tp with skip_head; not a check, not a draft
// step; the head on: own_run_v41.cpp's prompt loop) has no reader of the model's last layer Lz's outputs: the head runs
// for the prompt's last token only, the next block starts from its own embed (streams, cur_pre), and the draft's
// features are the streams at the INPUTS of layers 37 .. 39 (dr_capture, before layer Lz touches them). What layer Lz
// leaves behind is its window ring's slots only (Lz is neither a kv source nor an index layer: no compressed rows, no
// index keys, no ratio-2 state, no row counts); of a block of MB tokens the ring keeps the last min(128, MB) rows
// (RingCommitM commits only those; the block area is rewritten before any later read). So such a block's layer Lz
// runs only the draft's capture (every token) and, for the kept tokens, the collapse (if layer Lz - 1's post did not
// run it), the pre-norm, the kv rows, their norm, the rope and the ring slots (RingRowsM: WindowAppendM's store and
// RingCommitM's copy in one launch). Every value is the full layer's: each kernel's per-token sums do not depend on
// the block's token count (the property every block size relies on; prt-1's shares are the same kind of call). No
// exchange of layer Lz runs on any card (the choice is host state, the same on every card), so the exchange numbers
// and push numbers stay matched; the block still ends with every card's twait before the next block starts.
// OWN_SKIP39_CHECK=1 (diagnostic): the full layer runs as without the skip; its phase 0a also runs the skip's kept
// rows into shadow buffers (from the same x, after the collapse), and after the layer loop Skip39CmpM compares the
// shadow ring slots and key rows with the full layer's bitwise on the card (counts in s39_bad[c], read once by
// skip39_report after the prompt: no host wait inside a step).
static constexpr int S39_WIN = 128; // the window ring's slots (WindowAppendM / RingCommitM's win)
bool s39_blk = false;               // this block runs skip39-1 (decode_block_tp, main thread)
bool dr_skip = false;               // drlast-1: this prompt block skips the draft's capture and injection
long dr_skipped = 0;
long s39_skips = 0, s39_checks = 0; // blocks whose last layer was skipped / checked
long s39_rows_n = 0;                // kept rows (per card) over those blocks (card 0's thread counts)
act_t *s39_xn[TILES] = {}, *s39_kv[TILES] = {}, *s39_kvn[TILES] = {}; // OWN_SKIP39_CHECK: shadow rows (S39_WIN + 8 tokens)
uint16_t *s39_ring[TILES] = {};     // ... shadow ring slots
uint32_t *s39_bad[TILES] = {};      // ... differing words: [0] ring slots, [1] key rows
// whether this block qualifies (main thread, before the card threads start; host state only)
bool s39_ok() const {
    const int Lz = o.layer_end - 1;
    return (o.skip39 || o.skip39_check) && o.head && skip_head && !mt_heads && !ck1_run && !dr_step && mt_small &&
           o.layer_begin == 0 && o.layer_end == g.layers && Lz >= 1 && !is_kv_source(Lz) && index_slot(Lz) < 0 &&
           Lz != 1 && Lz != 14 && !mt_idstat; // (mt_idstat: the diagnostic counts every layer)
}
bool s39_skip() const { return s39_blk && !o.skip39_check; } // (OWN_SKIP39_CHECK: the full layer runs)
// the running block's (OWN_PX: half's) kept tokens of layer L: collapse if needed, pre-norm, kv rows, their norm and
// rope, ring slots. shadow (OWN_SKIP39_CHECK): the same launches into the shadow buffers, the block's x read only.
void s39_rows(int c, int L, bool shadow) {
    const int M = mt_n;                                                // (OWN_PX: the half's count)
    const long MB = px_run[c] ? 2L * px_hn : (long)M, tb0 = px_run[c] ? px_tok : 0; // the block's count, the half's first token
    const long k0 = std::max<long>(0, MB - S39_WIN);                   // the block's first token whose ring row stays
    const long a = std::max(k0, tb0), e = tb0 + M;
    if (a >= e) return; // (OWN_PX half A of a block of 2 x 128 tokens or more: no kept rows)
    const unsigned n = (unsigned)(e - a);
    const size_t H = g.h, hd = g.hd, so = (size_t)(a - k0);
    const Scratch &bt = scm[c][a];
    const std::string p = "blk." + std::to_string(L) + ".";
    act_t *x = bt.x, *xn = shadow ? s39_xn[c] + so * H : bt.xn, *kv = shadow ? s39_kv[c] + so * hd : bt.kv,
          *kvn = shadow ? s39_kvn[c] + so * hd : bt.kvn;
    uint16_t *rg = shadow ? s39_ring[c] : ring[c][L];
    if (shadow && (!xn || !rg)) throw std::runtime_error("OWN_SKIP39_CHECK: no shadow buffers");
    const long p0 = pos + a;
    const bool yarn = cr_of(L) > 0;
    const int h0 = MtN::half;
    MtN::half = (int)n; // (tokr, skn_norm5 and the dense forms: n tokens from token a on)
    try {
#ifdef OWN_LAB_SKIP161
        if ((!shadow || Shape161::prove(request115)) && !mx_ready[c])
#else
        if (!shadow && !mx_ready[c]) // the collapse (layer L - 1's post did not run it; tpm_layer's HcPreAM)
#endif
            launch(c, (size_t)n * H, 32, ops41sycl::HcPreAM<Act>{g.h, n, 4 * H, 4, H},
                   (const act_t *)(strm[c] + (size_t)(a - tb0) * 4 * H), (const float *)bt.cur_pre, x);
        const float *wn = wp<float>(c, p + "attn_norm.weight");
        if (!skn_norm5(c, x, wn, xn, H, H)) // (OWN_MT_SKNORM bit 1; else tpm_layer's NormRows rows)
            rows_launch(c, tokr(ops41sycl::NormRows<5120, 4>{x, wn, xn}, H, H));
        gemv_m(c, p + "attn_kv.weight", xn, H, kv, hd, 0, n);
        rows_launch(c, tokr(ops41sycl::NormRows<512, 2>{kv, wp<float>(c, p + "attn_kv_a_norm.weight"), kvn}, hd, hd));
        const float *cb = rope_t(c, yarn, false, p0), *sb = rope_t(c, yarn, true, p0);
        rows_launch(c, tokr(ops41sycl::RopeRows<Act>{kvn, cb, sb, 1u, (unsigned)g.hd, false}, hd, 32));
        launch(c, (size_t)n * hd, 64, ops41sycl::RingRowsM<Act>{S39_WIN, g.hd, (int)p0, (int)n, hd}, rg, (const act_t *)kvn);
    } catch (...) {
        MtN::half = h0;
        throw;
    }
    MtN::half = h0;
    if (c == 0) s39_rows_n += n;
}
// layer L of a skip39-1 block for the running block (OWN_PX: half): the draft's capture, the kept rows
void s39_layer(int L, int c) {
    if (L < 1 || !ring[c][L]) throw std::runtime_error("OWN_SKIP39: layer");
    dr_capture(L, c); // the draft's features at layer L's input (layers 37 .. 39; every token)
    s39_rows(c, L, false);
    mx_ready[c] = false; // (as phase 0a leaves it)
}
// OWN_SKIP39_CHECK, after the block's layer loop (OWN_PX: halves done): the shadow rows of the block's kept tokens
// against the full layer's ring slots and key rows (counts on the card)
void s39_compare(int c) {
    const int MB = mt_n, L = o.layer_end - 1, k0 = std::max(0, MB - S39_WIN), n = MB - k0;
    if (n <= 0 || !s39_bad[c]) return;
    launch(c, (size_t)n * g.hd, 64, ops41sycl::Skip39CmpM<Act>{S39_WIN, g.hd, (int)(pos + k0), n}, (const uint16_t *)ring[c][L],
           (const uint16_t *)s39_ring[c], (const act_t *)scm[c][k0].kvn, (const act_t *)s39_kvn[c], s39_bad[c]);
}
public:
// allocmap-1 (OWN_ALLOC_LOG=1): per card the device bytes allocated so far, by backend source line (lines of 4 MiB or
// more, largest first; a line inside a helper lambda stands for all its callers)
void alloc_report(const char *when) const {
    if (!getenv("OWN_ALLOC_LOG") || atoi(getenv("OWN_ALLOC_LOG")) == 0) return;
    for (int c = 0; c < o.tp; ++c) {
        std::vector<std::pair<size_t, std::string>> v;
        size_t small = 0;
        for (const auto &[ln, e] : dal_line[c]) {
            if (e.first >= ((size_t)4 << 20)) v.push_back({e.first, ln});
            else small += e.first;
        }
        std::sort(v.rbegin(), v.rend());
        std::string r;
        char b[96];
        for (const auto &[by, ln] : v) {
            std::snprintf(b, sizeof b, " %s %.1f(%ld)", ln.c_str(), by / 1048576.0, dal_line[c].at(ln).second);
            r += b;
        }
        std::fprintf(stderr, "alloc %s: card %d: %.3f GiB by dalloc, free %.3f GiB; MiB(count) by line:%s; smaller lines %.1f MiB\n",
                     when, c, dal_all[c] / 1073741824.0, free_bytes(c) / 1073741824.0, r.c_str(), small / 1048576.0);
    }
}
void dr_last_report() const { // drlast-1 (OWN_DR_LAST): after the prompt
    if (o.dr_last) std::fprintf(stderr, "OWN_DR_LAST=1: %ld prompt blocks skipped the draft's capture and injection\n", dr_skipped);
}
// skip39-1: one line after the prompt (OWN_SKIP39_CHECK: the cards' counts, read once with every card idle)
void skip39_report() {
    if (!o.skip39 && !o.skip39_check) return;
    if (!o.skip39_check) {
        std::fprintf(stderr, "OWN_SKIP39: layer %d ran only its kept key rows in %ld prompt blocks (%ld rows per card)\n",
                     o.layer_end - 1, s39_skips, s39_rows_n);
        return;
    }
    unsigned long long tot = 0;
    std::string per;
    for (int c = 0; c < o.tp; ++c) {
        uint32_t h[4] = {};
        if (s39_bad[c]) qs[c].memcpy(h, s39_bad[c], sizeof h).wait();
        tot += (unsigned long long)h[0] + h[1];
        per += " " + std::to_string(h[0]) + "/" + std::to_string(h[1]);
    }
    std::fprintf(stderr, "OWN_SKIP39_CHECK: layer %d, %ld prompt blocks, %ld kept rows per card; differing ring / key-row "
                         "words per card:%s -> %s\n",
                 o.layer_end - 1, s39_checks, s39_rows_n, per.c_str(), tot ? "MISMATCH" : "ALL SAME");
}
private:
#ifdef OWN_LAB_SKIP161
#include "skip161.inc"
#ifdef OWN_LAB_RETAINED168
#include "retained168.inc"
#ifdef OWN_LAB_OWNERS176
#include "owners176.inc"
#endif
#endif
#endif
void tpm_card_step(int c) {
#ifdef OWN_LAB_FLOW172
    flow172::Capture tape(capture172 ? &traces172[c] : nullptr);
#endif
    if (ck1_run) return tpm_card_step1(c); // OWN_CK1: a one-token check
    sc_keep[c] = sc[c];
    streams_keep[c] = streams[c];
    if (tl_path && mt_heads) tl_begin_ck(c); // OWN_TIMELINE_CHECKS
    if (tl_path && !mt_heads && tl_pa > 0) tl_begin_pb(c); // OWN_TIMELINE_PROMPT
    try {
        commit_pending(c);
        x_ready[c] = false;
        fin_attn[c] = false;
        xt[c].on = xt[c].pending = false;
        mx_ready[c] = false;
        // STEVE-110: in a grouped prompt the prefix visit owns L1's Engram rows only; L14's are re-read, projected
        // and exchanged in the slot's own L14 visit (the prefix's xengM half for L14 would be overwritten by the
        // later slots' prefix visits before L14 runs). Same rows, same kernels, same values.
        const bool split110 = o.start110 && active36;
        if (split110 && (px_blk || bcs_blk() || mt_n != 256)) throw std::runtime_error("STEVE-110 Engram split mode");
        const unsigned eng_mask = split110 ? 1u : 3u;
        auto eng = [&](unsigned mask) {
            const auto e0 = std::chrono::steady_clock::now();
            rusage r0{}, r1{};
            getrusage(RUSAGE_THREAD, &r0);
            tpm_engram_upload(c, mask);
            getrusage(RUSAGE_THREAD, &r1);
            eng_ru_add(c, r0, r1);
            eng_t[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
            ++eng_n[c];
            if (o.eng_gate & 1u) eng_gate(c); // eng-gate-1, blocks: every card's rows read before any launches past layer 0
        };
        const bool prefix36 = !active36 || range36.prefix();
        if (prefix36 && !o.eng_late) eng(eng_mask);
        if (o.layer_begin != 0) throw std::runtime_error("multi-token step needs every layer");
#ifdef OWN_LAB_AHEAD152
        if (prefix36) send274(c);
#endif
        if (prefix36) tpm_embed(c, !o.eng_late); // late: the rows' copy comes after layer 0's launches; the step's end waits
        if (prefix36 && !o.eng_late) tpm_engram_kv(c, eng_mask);
        if (px_blk) // OWN_PX: the layers as two halves
            px_layers(c, [&] {
                eng(3u);
                tpm_engram_kv(c);
            });
        else
        for (int L = active36 ? range36.begin : o.layer_begin;
#ifdef OWN_LAB_CONE235
             // A native suffix tile may stop below the top: the rows it leaves out are outside the cone of
             // the last rows of the input (cone235.hpp). Zero means the whole stack.
             L < (active36 ? range36.end : end235 ? end235 : o.layer_end); ++L) {
#else
             L < (active36 ? range36.end : o.layer_end); ++L) {
#endif
#ifdef OWN_LAB_FLOW172
            flow172::layer(L);
#endif
            if (o.eng_late && L == 1) { // the host reads the rows while the card runs the embed and layer 0
                eng(eng_mask);
                tpm_engram_kv(c, eng_mask);
            }
            if (split110 && L == 14 && engram110(range36)) { // STEVE-110: this slot's L14 rows, right before L14's phase 0
                eng(2u);                                         // (pass 1) waits on them; pass 2 is FFN work only
                tpm_engram_kv(c, 2u);
                ++eng110[c];
            }
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_PUBLISH167
            if (active36 && L==20 && publish167(c,L))continue;
#endif
            if (active36 && L==39 && short161(c))continue;
#endif
            if (s39_skip() && L == o.layer_end - 1) { // skip39-1 (OWN_SKIP39): the last layer's kept rows only
                s39_layer(L, c);
                continue;
            }
            if (active36 && range36.pass) {
                if (L<first36() || L>=(o.q4_tail47?40:37) || range36.end!=L+1 || o.q4_split36<3)
                    throw std::runtime_error("E2b layer bounds");
#ifdef OWN_LAB_X1173
                if(phase173.half) {
                    auto &u=un37[c];
                    auto &z=ex173[c];
                    if(!use173() || !active146() || !x1_173::selected(L) || !u.bound || u.live ||
                       range36.pass!=1 || range36.slot!=phase173.slot || group_run[c].raw ||
                       copy115[c].issued!=copy115[c].joined || ow146[c].armed || z.send!=-1 ||
#ifdef OWN_LAB_CAP183
                       !skip_head || pos!=start171(span120)+phase173.slot*256 || o.idx_split ||
#else
                       !skip_head || pos!=long(span120)*4096+phase173.slot*256 || o.idx_split ||
#endif
                       o.mt_dsplit || o.prt || px_tok || packed78 || virtual81>=0 || !qs[c].is_in_order())
                        throw std::runtime_error("173 layer state");
#ifdef OWN_LAB_X2178
                    if(joined178())visit178(c,L);
                    else
#endif
                    {
#ifdef OWN_LAB_CAP183
                    z.count.enter(phase173,ordinal184(),L,u.next);
#else
                    z.count.enter(phase173,span120,L,u.next);
#endif
                    if(phase173.half==x1_173::phaseA){
                        if(phase173.copy()>=0)start173(c,L);
                        tpm_layer(L,c,PX_P0A|PX_P0B|PX_P1|PX_P1B);
                        if(phase173.copy()>=0)join173(c);
                    }else{
                        if(phase173.direct()) {
#ifdef OWN_LAB_CAP183
                            z.count.last(ordinal184(),L);
#else
                            z.count.last(span120,L);
#endif
                            const auto &h=lay_m(256);
                            arm146(c,false);
                            xsite(c,PX_X1,which173(15),g.ototal,256,h.oa0[c],h.oa1[c],xp_oa_m(256));
                        }
                        tpm_layer(L,c,PX_P2A|PX_P2B|PX_P3A);
                    }
                    }
                    if(z.send!=-1 || ow146[c].armed ||
                       (phase173.direct()?(!u.live || u.next!=16):u.live))
                        throw std::runtime_error("173 half retirement");
                }else
#endif
#ifdef OWN_LAB_WAVE275
                if(live275())visit275(c,L);
                else
#endif
                tpm_layer(L,c,range36.pass==1 ?
                    PX_P0A|PX_P0B|PX_P1|PX_P1B|PX_P2A|PX_P2B|PX_P3A :
                    PX_P3B|PX_P4|PX_P5);
            } else tpm_layer(L, c);
#ifdef OWN_LAB_SKIP161
            if (active36 && L==39)compare161(c);
#endif
        }
        if (s39_blk && o.skip39_check) s39_compare(c); // skip39-1 check: the shadow rows against the full layer's
        tpd_lend[c] = now_s(); // tpd-1: every layer launched
        const bool hdefer = !packed78 && o.head_cq && o.dspark && o.head && mt_heads;
        if (o.head && mt_heads) {
            tok_end(c);
            tpm_head_all(c, hdefer);
        } else if (o.head && !skip_head) {
#ifdef OWN_LAB_EDGE175
            if(active36){
                auto plan=edge175::fixture(request115);
                if(!plan.at(pos) || mt_n!=256 || count175[c].head++)
                    throw std::runtime_error("175 head");
                tok_set(c,int(plan.valid)-1);
            }else tok_set(c,mt_n-1);
#else
            tok_set(c, mt_n - 1);
#endif
            x_ready[c] = mx_ready[c];
            tp_head(c);
            x_ready[c] = false;
        } else {
            twait(c);
        }
        if (check110 && active36 && range36.begin <= 14 && range36.end > 14) {
            if (range36.pass != 2) diag110_slot(c);
            if (range36.pass != 1) diag143_post(c);
        }
        if (active36 && !range36.last()) {
            // The no-head branch above drained this range. DSpark features are
            // retained only in the final 256-token block with DR_LAST.
            // For a split tail, only that slot writes the shared feature buffer.
        } else if (packed78 && stride79>1) {
            inject79(c);
        } else if (dr_skip || packed78) { // drlast-1: no draft rows of this block survive the prompt (twait ran above: skip_head)
        } else if (o.dspark && !mt_heads && mt_n > MTX) { // OWN_PX_BIG: in pieces of at most MTX rows, each a plain block's
            const int MB = mt_n;                    // injection (its own feature-row region: no rewrite before peers read)
            for (int t0 = 0; t0 < MB; t0 += MTX) {
                MtN::half = std::min(MTX, MB - t0);
                dr_inject(c, (int)mt_n, pos + t0, false, t0);
            }
            MtN::half = 0;
            twait(c);
        } else if (o.dspark && !mt_heads) { // a prompt block: every position is kept, into the draft's windows now
            dr_inject(c, mt_n, pos);
            twait(c);
        } else if (o.dspark) { // a checked block: staged in the block area, after the head (the host does not wait
            dr_inject(c, mt_n, pos, true); // for it; this queue runs it before the next step's work)
            if (hdefer) head_readback(c);
        }
    } catch (...) {
        tok_end(c);
        throw;
    }
    tok_end(c);
    if (tl_path && (mt_heads || tl_pa > 0)) tl_end(c);
}
// OWN_ENG_AHEAD (prompt reading, with OWN_ENG_EARLY): the engram rows of the tokens after this block (eng_ahead,
// in the engram vocabulary) asked from the disk while the cards run this block; only page-cache hints, so the
// values read later cannot change
// crew: the hints are shared out among these threads; their page faults are added to it
void engram_ask_ahead(crew273::Crew::Faults *crew = nullptr) {
    static const long page = sysconf(_SC_PAGESIZE);
    const size_t engram_stride = eng_fmt.row_bytes;
    const long p0 = (long)comp_ids.size();
    const long p1 = p0 + (long)eng_ahead.size();
    auto ask = [&](int li, long from, long to) {
        const int L = li == 0 ? 1 : 14;
        if (L < o.layer_begin || L >= o.layer_end || !eng_base[li]) return;
        for (long q = from; q < to; ++q) {
            int64_t ids[24];
            engram_hash((int)q, li, ids, -2, &eng_ahead);
            for (int k = 0; k < 24; ++k) {
                const uintptr_t a = (uintptr_t)(eng_base[li] + (size_t)ids[k] * engram_stride), a0 = a & ~(uintptr_t)(page - 1);
                madvise((void *)a0, (size_t)(a + engram_stride - a0), MADV_WILLNEED);
            }
        }
    };
    if (!crew) {
        for (int li = 0; li < 2; ++li) ask(li, p0, p1);
        return;
    }
    constexpr long part = 8;
    const size_t parts = size_t((p1 - p0 + part - 1) / part);
    const auto faults = crew152.run(2 * parts, [&](size_t i) {
        const long from = p0 + long(i % parts) * part;
        ask(int(i / parts), from, std::min(p1, from + part));
    });
    crew->major += faults.major;
    crew->minor += faults.minor;
}
public:
std::vector<int64_t> eng_ahead; // the prompt's tokens after the current block (engram vocabulary; OWN_ENG_AHEAD)
// OWN_PX_BIG: of the next m prompt tokens, the count decode_block_tp runs as one block: m when it fits (at most
// MTX, or an even block of two halves of OWN_PX_MIN .. MTX tokens), else MTX (an odd tail past MTX: MTX, then the
// rest). Without OWN_PX_BIG: m (decode_block_tp refuses more than MTX, as before).
int px_block_take(int m) const {
    if (!o.px_big || m <= MTX) return m;
    return m <= MTB && m % 2 == 0 && (unsigned)(m / 2) >= o.px_min ? m : MTX;
}
// mt tokens in one step (prompt reading); returns the next token after the last one (-1 without the head)
int32_t decode_block_tp(const int32_t *toks, int mt) {
    if (o.cache62_on && active36 && range36.prefix() && !range36.slot)
        for (int c=0;c<o.tp;++c) if (decode62[c].ready) switch62(c,false);
    if (o.tp < 2 || tp_th.empty()) throw std::runtime_error("multi-token step needs OWN_TP > 1 with card threads");
    if (mt < 1 || mt > mtb_n())
        throw std::runtime_error("multi-token step: 1.." + std::to_string(mtb_n()) + " tokens (OWN41_MTX; OWN_PX_BIG: 2 x)");
    if (!packed78 && pos + mt > long(active83())) throw std::runtime_error("position beyond max_seq");
    if (!o.diet || !o.small_fast || o.hc_legacy || !o.hc_ride || !o.rope_out || o.fin_move || o.xtail)
        throw std::runtime_error("multi-token step is written for the default options");
    px_blk = px_ok(mt); // OWN_PX: as two halves
    if (px_blk && o.px_bcs) bcs_block_start(); // OWN_PX_BCS (every card idle here)
    if (mt > MTX && !px_blk) // OWN_PX_BIG
        throw std::runtime_error("OWN_PX_BIG: a block of " + std::to_string(mt) + " tokens runs only as two OWN_PX halves "
                                 "(even, halves of OWN_PX_MIN .. " + std::to_string(MTX) + ")");
    px_hn = px_blk ? mt / 2 : 0;
    mt_n = mt;
    mt_toks = toks;
    s39_blk = s39_ok(); // skip39-1 (OWN_SKIP39 / OWN_SKIP39_CHECK): this block's last layer (host state: every card the same)
    // drlast-1 (OWN_DR_LAST): a prompt block wholly before the draft's kept positions (host state: every card the same)
    dr_skip = o.dspark && o.dr_last && !mt_heads && dr_keep_from >= 0 && pos + mt <= dr_keep_from;
#ifdef OWN_LAB_CONE235
    if(end235 && (!partial170 || !lane195.limit || !dr_skip || s39_blk ||
                  skip_head || mt_heads || active36 || dr_step || !rule235))
        throw std::runtime_error("235 attempted draft capture on shortened tile");
#endif
    if (dr_skip && (!active36 || range36.last())) ++dr_skipped;
    if (s39_blk) ++(o.skip39_check ? s39_checks : s39_skips);
    const bool prefix36 = !active36 || range36.prefix();
    if (prefix36) {
        if (!o.eng_early && !packed78) tpm_engram_prefetch();
        eng_t0 = o.eng_early && eng_anchor_asked ? 1 : 0;
        eng_anchor_asked = false;
    }
    ++tp_stepn;
    tp_abort = false;
    tp_go();
    if (prefix36 && o.eng_early && !eng_ahead.empty() && (long)comp_ids.size() == pos + mt) {
#ifdef OWN_LAB_AHEAD152
        if(active146()) {
            try { next152(); }
            catch(...) { tp_join(); throw; }
        } else
#endif
        engram_ask_ahead();
    }
    tp_join();
    mt_n = 0;
    s39_blk = false;
    dr_skip = false;
    const bool pxb = px_blk;
    px_blk = false;
    if (!tp_err.empty()) throw std::runtime_error("tensor-parallel block: " + tp_err);
    tpd_check(mt_heads ? "checked block" : "block", mt);
    if (!mt_heads) tpd_mem(mt);
    if (tl_path) tl_prompt_done(); // OWN_TIMELINE_PROMPT: clock pairs / the file (every card is done)
    if (pxb && o.px_check) px_check_block(); // OWN_PX_CHECK
    for (int c = 0; c < o.tp; ++c) // OWN_QB_OFF_M's pull first (QbmPull: err[2] = 1 + flag word, err[3] = seq): the
        if (xerr[c][2])            // helpers' exchanges then time out waiting for the heavy card
            throw std::runtime_error("card " + pci[c] + ": query-b offload (OWN_QB_OFF_M) timed out waiting for card " +
                                     std::to_string((int)xerr[c][0] - 1) + "'s flag (arena word " +
                                     std::to_string(xerr[c][2] - 1) + ", seq " + std::to_string(xerr[c][3]) + ")");
    for (int c = 0; c < o.tp; ++c) {
        if (xerr[c][0])
            throw std::runtime_error("card " + pci[c] + ": card-to-card exchange timed out waiting for card " +
                                     std::to_string((int)xerr[c][0] - 1) + " (block at position " + std::to_string(pos) +
                                     " of " + std::to_string(mt) + " tokens, step " + std::to_string(tp_stepn) + "; " +
                                     tpd_report() + ")");
        if (xerr[c][1]) throw std::runtime_error("card " + pci[c] + ": attention (one launch) timed out waiting for its score tiles");
    }
    const int32_t next = o.head && !skip_head ? tp_argmax() : -1;
    if (!active36 && !packed78) pos += mt;
    return next;
}
#include "driver36.inc"
// Draft checking: the block toks[0..mt) at pos .. pos + mt - 1 with the head for every token; next[t] = the
// greedy token after toks[0..t] (each bit for bit the one-token step's). The block stays provisional until
// commit_block(n) keeps its first n tokens (1..mt) and rolls back the rest: compressed rows (tlen), the
// ratio-2 carried state, the position. The block's window key rows stay in the ring's block area until
// commit_block moves the kept ones into the ring (moving a dropped one would overwrite position - 128, which
// the next tokens still read). Needs the block forms (OWN_MT_SMALL, the default).
void decode_verify_tp(const int32_t *toks, int mt, int32_t *next) {
#ifdef OWN_LAB_HEAD236
    rows236(mt);
#endif
    if (!mt_small || !o.head) throw std::runtime_error("draft checking needs OWN_MT_SMALL=1 and the head");
    if (vpos0 >= 0) throw std::runtime_error("draft checking: the previous block is not committed");
    const long p0 = pos;
    const bool sh = skip_head;
    skip_head = true; // decode_block_tp's last-token head is replaced by every token's
    mt_heads = true;
    ck1_run = ck1 && mt == 1 && o.dev_index; // OWN_CK1: the card threads run tpm_card_step1 (the plain step's
                                              // index on the card: the block steps keep no host rows)
    try {
        decode_block_tp(toks, mt);
    } catch (...) {
        ck1_run = false;
        mt_heads = false;
        skip_head = sh;
        throw;
    }
    const bool one = ck1_run;
    ck1_run = false;
    mt_heads = false;
    skip_head = sh;
    const int G = (tv1[0] - tv0[0] + AM_CH - 1) / AM_CH;
    if (one) next[0] = tp_argmax(); // (tp_head's candidates: the same order-free comparison)
    for (int t = 0; t < mt && !one; ++t) { // tp_argmax's order-free comparison, per token
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = 0; c < o.tp; ++c) {
            const int Gc = (tv1[c] - tv0[c] + AM_CH - 1) / AM_CH;
            for (int k = 0; k < Gc; ++k) {
                const float ov = h_amvm[c][(size_t)t * Gc + k];
                const int oi = h_amim[c][(size_t)t * Gc + k];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
        }
        next[t] = bi;
    }
    (void)G;
    vpos0 = p0;
    vck1 = one;
    if (tl_path) tl_check_done(); // OWN_TIMELINE_CHECKS: clock pairs / the file (every card is done)
}
// Keeps the first n tokens (1..mt) of the checked block. The cards' part (the ratio-2 carried state, the kept
// tokens' window rows of the target and of the draft) runs on each card at the start of its next step
// (commit_pending), all cards at once, instead of from this thread card by card.
void commit_block(int n) {
    if (vpos0 < 0) throw std::runtime_error("commit_block without a checked block");
    const int mt = (int)(pos - vpos0);
    if (n < 1 || n > mt) throw std::runtime_error("commit_block: 1..block tokens");
    const long pa = vpos0 + n - 1; // the last kept position
    for (int c = 0; c < o.tp; ++c) {
        for (int si = 0; si < 4; ++si) tlen[c][si] = mlen[c][si][n - 1];
        pend[c] = !vck1; // OWN_CK1's one-token check left nothing staged (its rows are in their slots)
    }
    vck1 = false;
    pend_state = pa % 2 == 0 && n < mt; // its ratio-2 state is the carried one (the block may have carried a later one)
    pend_p0 = vpos0;
    pend_n = n;
    pos = vpos0 + n;
    vpos0 = -1;
}
// reset-1 (2026-11-17, serve-1's new conversations): back to position 0 without reloading. Every value a later step
// reads before writing (positions, kv source lengths, the commit's pending rows, the host index state, the ids the
// engram rows hash) is set to its value after the load, and the cards' per-sequence stores (window rings, the
// draft's rings, the compressors' carried states, the index mirrors, the kv chunks and tails) are cleared as the
// load left them. Not touched: the exchanges' sequence numbers and flag words (monotonic; peers hold the last
// values), tp_stepn, the lens cache, the rope window, weights and tables. Main thread, between requests (no step
// running); a card with a failed exchange refuses (restart the process).
void reset_sequence() {
    if (o.tp < 2 || tp_th.empty()) throw std::runtime_error("reset_sequence: OWN_TP > 1 with card threads");
    if (vpos0 >= 0) throw std::runtime_error("reset_sequence: a checked block is not committed");
    for (int c = 0; c < o.tp; ++c)
        if (xerr[c] && (xerr[c][0] || xerr[c][1] || xerr[c][2]))
            throw std::runtime_error("reset_sequence: card " + pci[c] + " has a failed exchange: restart the process");
    for (int c = 0; c < o.tp; ++c) { // every queue idle
        if (c < (int)xqs.size()) xqs[c].wait();
        if (c < (int)cqs.size()) cqs[c].wait();
        if (c < (int)pfq.size()) pfq[c].wait();
        if (o.px_bcs && bcs_cl[c]) zcheck(zeCommandListHostSynchronize(bcs_cl[c], 5000000000ull), "reset: copy list idle");
        qs[c].wait();
    }
    const size_t hd = g.hd, rows_c2 = size_t(active83()) / 2 + 2, rows_c1 = size_t(active83()) + 2;
    for (int c = 0; c < o.tp; ++c) {
        for (int L = o.layer_begin; L < o.layer_end; ++L)
            if (ring[c][L]) qs[c].memset(ring[c][L], 0, (size_t)(128 + MTX) * hd * 2);
        if (o.dspark)
            for (int s = 0; s < DR_STAGES; ++s)
                if (dring[c][s]) qs[c].memset(dring[c][s], 0, (size_t)(DR_WIN + MTX) * hd * 2);
        qs[c].memset(sc[c].kv_state, 0, (size_t)4 * 2 * hd * 4);
        qs[c].memset(sc[c].score_state, 0, (size_t)4 * 2 * hd * 4);
        for (int s = 0; s < 8; ++s) launch(c, 512, 64, ops41sycl::CidxFill{0, 512}, cidx_mirror[c][s]); // 512 x -1
        for (int s = 0; s < 4; ++s) {
            const size_t rows = s == 3 ? rows_c1 : rows_c2;
            if (ik_mirror[c][s]) qs[c].memset(ik_mirror[c][s], 0, rows * 128 * 2);
            if (ckv_mirror[c][s]) qs[c].memset(ckv_mirror[c][s], 0, rows * hd * 2);
            if (o.kv_shard && kvs_tail[c][s]) qs[c].memset(kvs_tail[c][s], 0, (size_t)o.kv_tail * hd * 2);
        }
        if (o.kv_shard && kvs_chunk[c]) qs[c].memset(kvs_chunk[c], 0, (size_t)(kvs_coff[3] + kvs_nloc[3]) * hd * 2);
    }
    for (int c = 0; c < o.tp; ++c) qs[c].wait();
    pos = 0;
    std::memset(src_len, 0, sizeof src_len);
    std::memset(tlen, 0, sizeof tlen);
    std::memset(synced, 0, sizeof synced);
    std::memset(mlen, 0, sizeof mlen);
    for (int s = 0; s < 4; ++s) h_ckv[s].clear(), h_ik[s].clear();
    for (auto &slot : h_cidx)
        for (auto &v : slot) v.assign(512, -1);
    std::memset(cidx_ver, 0, sizeof cidx_ver);
    std::memset(tile_cidx_ver, 0, sizeof tile_cidx_ver);
    cand_host.clear();
    cand_valid = false;
    for (int c = 0; c < TILES; ++c) {
        pend[c] = false, dcand_ok[c] = false, dcand_n[c] = 0;
        x_ready[c] = fin_attn[c] = mx_ready[c] = false, tokoff[c] = 0, bcs_eng_pend[c] = false;
    }
    vpos0 = -1, pend_p0 = 0, pend_n = 0, pend_state = false, vck1 = ck1_run = false, mt_heads = false;
    eng_t0 = 0, eng_anchor_asked = false;
    px_blk = s39_blk = dr_skip = dr_step = false;
    comp_ids.clear();
    eng_ahead.clear();
    dr_keep_from = -1;
    skip_head = false;
}
private:
