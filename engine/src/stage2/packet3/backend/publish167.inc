#ifndef OWN_LAB_BAND166
#error 167 depends on the final-slot schedule and verifier proofs
#endif
#include "publish167_plan.inc"
unsigned dead167=0;
struct alignas(64) Publish167 {
    unsigned blocks=0;
    std::vector<uint16_t> gold;
} pub167[TILES]{};
bool deep167() const {
#ifdef OWN_LAB_RETAINED168
    return band166();
#else
    return request115==1040 || request115==1080;
#endif
}
unsigned early167(unsigned now) const {
    return deep167()?std::min(now,spans120()-1):0u;
}
unsigned layers167(unsigned now) const {return 2*early167(now);}
bool drop167() {
    const auto &r=range36;
    if(!deep167() || Source167::action(true,span120,spans120(),r.begin,r.pass)!=2)return false;
    if(!skip_head || r.end!=r.begin+1 || pos+256>dr_keep_from)
        throw std::runtime_error("167 invalid omitted layer");
#ifdef OWN_LAB_SPAN171
    const int phase=(r.begin-20)*2+r.pass-2;
    if(phase<0 || phase>2 || dead167!=3*pre171(span120)+unsigned(phase*width171()+r.slot) ||
       pos!=grid171().at(span120,r.slot) || pos+256>grid171().end()-Source167::need)
        throw std::runtime_error("171 omitted publication order");
#else
    Source167::omit(dead167,r.begin,r.pass,r.slot,pos,long(spans120())*4096);
#endif
    ++dead167;
    return true;
}
// Called by the bound rank thread after swap36 for this exact slot.
// For this TP8 fixture the prompt never uses the fused dot/norm kernel.
// The M=256 publication keeps the same compressor, rope and append path.
bool publish167(int c,int L) {
    const auto &r=range36;
    if(!deep167() || Source167::action(true,span120,spans120(),L,r.pass)!=1)return false;
    const auto &u=un37[c];
    if(!active146() || !active36 || !span98.limit || borrowed95.limit || o.kv_shard ||
       !skip_head || !dr_skip || packed78 || virtual81>=0 || mt_heads || !mt_small ||
       px_tok || px_run[c] || mt_n!=256 || mt_eu || mt_skdots!=8 ||
       mt_skdots_min>256 || skn_on(2) || mx_ready[c] || g.h!=5120 || g.hd!=512 ||
       !is_kv_source(20) || src_index(L)!=3 || cr_of(L)!=1 || index_slot(L)!=3 ||
       r.begin!=20 || r.end!=21 || r.slot<0 || r.slot>=16 || !u.bound || u.next ||
       u.live || u.layer!=19 || zdirty167(c) || !qs[c].is_in_order() ||
       !ckv_mirror[c][3] || !ik_mirror[c][3])
        throw std::runtime_error("167 incompatible L20");
    auto &v=pub167[c];
#ifdef OWN_LAB_SPAN171
    if(v.blocks!=pre171(span120)+unsigned(r.slot) || pos!=grid171().at(span120,r.slot) ||
       pos+256>grid171().end()-Source167::need || tlen[c][3]!=pos || r.pass!=1)
        throw std::runtime_error("171 publication order");
#else
    Source167::admit(v.blocks,unsigned(r.slot),span120,pos,long(spans120())*4096,
                     tlen[c][3],r.pass==1);
#endif
    auto &b=scm[c][0];
    if(!b.cur_pre || !strm[c] || b.xn!=u.slots[r.slot].xn || bpos()!=pos)
        throw std::runtime_error("167 publication carry");
    constexpr size_t H=5120;
    launch(c, 256*H, 32, ops41sycl::HcPreAM<Act>{g.h,256,4*H,4,H},
           (const act_t *)strm[c],(const float *)b.cur_pre,b.x);
    const auto *norm=wp<float>(c,"blk.20.attn_norm.weight");
    if(!skn_norm5(c,b.x,norm,b.xn,H,H))
        rows_launch(c,tokr(ops41sycl::NormRows<5120,4>{b.x,norm,b.xn},H,H));
    tpm_publish(20,c,3,true);
    if(tlen[c][3]!=pos+256)throw std::runtime_error("167 missing publication");
    for(int t=0;t<256;++t)if(mlen[c][3][t]!=pos+t+1)
        throw std::runtime_error("167 carried length");
    ++v.blocks;
    return true;
}
bool zdirty167(int c) const {
    const auto &z=pipe48[c];
    return z.armed || z.launched || z.next.raw || z.shared_x || z.x4 || z.layer!=-1 ||
           ow146[c].armed || group_run[c].raw || copy115[c].issued!=copy115[c].joined;
}
void finish167(long rid) {
    const auto early=early167(spans120());
#ifdef OWN_LAB_SPAN171
    if(dead167!=3*old171() || rid!=request115 || src_len[3] || !h_ckv[3].empty() ||
#else
    if(dead167!=48*early || rid!=request115 || src_len[3] || !h_ckv[3].empty() ||
#endif
#ifdef OWN_LAB_SPAN171
       !h_ik[3].empty() || pos!=grid171().end() || !safe76)
#else
       !h_ik[3].empty() || pos!=long(spans120())*4096 || !safe76)
#endif
        throw std::runtime_error("167 source ownership");
    const bool save=rid==1070, compare=rid==1080;
    for(int c=0;c<8;c++) {
        auto &v=pub167[c];
#ifdef OWN_LAB_SPAN171
        if(v.blocks!=old171() || tlen[c][3]!=pos || synced[c][3] ||
#else
        if(v.blocks!=16*early || tlen[c][3]!=pos || synced[c][3] ||
#endif
           un37[c].resident_groups!=(22-first36())*spans120()-layers167(spans120()) || zdirty167(c))
            throw std::runtime_error("167 length or retirement");
        for(int t=0;t<256;t++)if(mlen[c][3][t]!=pos-256L*last262()+t+1)
            throw std::runtime_error("167 final slot-zero mirror");
        if(save || compare) {
#ifdef OWN_LAB_CAP183
            if(pos!=grid171().end() || save!=v.gold.empty())throw std::runtime_error("167 proof order");
#else
            if(pos!=32768 || save!=v.gold.empty())throw std::runtime_error("167 proof order");
#endif
            std::vector<uint16_t> words(size_t(pos)*640);
            qs[c].memcpy(words.data(),ckv_mirror[c][3],size_t(pos)*512*2);
            qs[c].memcpy(words.data()+size_t(pos)*512,ik_mirror[c][3],size_t(pos)*128*2).wait_and_throw();
            if(save)words.swap(v.gold);
            else {
                if(words!=v.gold)throw std::runtime_error("167 key or index words differ");
                std::vector<uint16_t>().swap(v.gold);
            }
        }
        std::fprintf(stderr,"publish167 rid=%ld card=%d blocks=%u omitted=%u length=%ld compared=%ld resident=%zu\n",
            rid,c,v.blocks,dead167,pos,compare?pos*640:0L,size_t(un37[c].resident_groups));
        v.blocks=0;
    }
    dead167=0;
}
