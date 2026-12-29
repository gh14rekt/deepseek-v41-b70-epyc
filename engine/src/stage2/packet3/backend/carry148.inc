// L20 owns a separate mask and block list for every 256-token visit.
// Shard 32 queries per device. The smaller scratch pool can cover all
// 16 visits while leaving score rows reusable between visits.
static constexpr size_t row148=cap183::prompt+64, block148=2048+64;
struct alignas(64) Carry148 {
    long tag[16]{};
    unsigned writes=0, reads=0, limited=0, proofs=0;
    size_t before=0, after=0;
} carry148[TILES]{};
#ifdef OWN_LAB_SCRATCH154
#include "scratch154.inc"
bool proof148() const { return request115==1070; }
#else
bool proof148() const { return request115==830; }
#endif
void setup148() {
    if(mtb_n()!=256 || !share147() || proof147() || o.px || o.idx_filt_bc || o.idx_cand!=1 ||
       o.idx_split || o.idx_dsplit || use148rows!=32 || !mt_small || !active_context148())
        throw std::runtime_error("148 config");
    const size_t ss=size_t(max_seq)+64;
    for(int c=0;c<8;c++) {
        auto &v=carry148[c];
        v=Carry148{};
        std::fill_n(v.tag,16,-1L);
        v.before=256*(5*ss+4*block148);
#ifdef OWN_LAB_SCRATCH154
        v.after=payload154+guard154;
        scratch154[c].rebuilt=0;
#else
        v.after=32*4*ss+16*32*(row148+4*block148);
#endif
        if(proof148())qs[c].memset(xarena[c]+base147+words147,0,words147*4).wait_and_throw();
    }
}
static constexpr unsigned use148rows=32;
bool active_context148() const {
    // Enough native rows for the verifier. All measured prompts fit row148.
    return max_seq>=131072 && size_t(max_seq)+64<=16*row148 && spans120()<=cap183::spans;
}
// A layer index, position and slot check, independent of the score kernel.
void track148(int c,int L,long pos,const int *ln,bool ccm){
    if(L<20)return;
    const unsigned slot=range36.slot;
    auto &v=carry148[c];
#ifdef OWN_LAB_SPAN171
    if(slot>=unsigned(width171()) || pos!=grid171().at(span120,slot) || ccm!=(L>20 && pos>=16384))
#else
    if(slot>=16 || (pos%4096)!=256*slot || ccm!=(L>20 && pos>=16384))
#endif
        throw std::runtime_error("148 schedule");
    for(unsigned t=0;t<256;t++) {
        const long len=pos+t+1;
        if(len>=long(row148) || ln[t]!=(len>512?int(len):0))throw std::runtime_error("148 length");
    }
    if(L==20) {
        if(v.tag[slot]>=pos)throw std::runtime_error("148 duplicate L20");
        v.tag[slot]=pos;
        ++v.writes;
    } else {
#ifdef OWN_LAB_CONE164
        if(Plan164::enabled(request115) && span120+1!=spans120())throw std::runtime_error("164 stale L20 read");
#endif
        if(v.tag[slot]!=pos)throw std::runtime_error("148 wrong L20 owner");
        ++v.reads;
        v.limited+=ccm;
    }
}
// Diagnostic only. Verify each mask bit against the ordered L20 block
// list and check the same per-token fingerprints at every later use.
// Work is serialized per token to keep this proof independent of TopK.
void mask148(int c,int L,unsigned slot,long pos,const uint8_t *cand,const int32_t *bl) {
    auto *err=reinterpret_cast<unsigned*>(xarena[c]+base147+words147);
    const unsigned first=32*c;
    qs[c].parallel_for(sycl::range<1>(32),[=](sycl::id<1> id) {
        unsigned t=id[0], row=slot*32+t;
        unsigned n=unsigned(pos)+first+t+1, nb=(n+7)/8;
        auto list=bl+size_t(t)*block148;
#ifdef OWN_LAB_SCRATCH154
        auto mask=cand+size_t(t)*(pos<16384?short154:row148);
#else
        auto mask=cand+size_t(t)*row148;
#endif
        int count=list[0];
        unsigned bad=0;
        if(count<1 || count>2048 || count>int(nb)) {
            ++err[row];
            return;
        }
        unsigned j=1,hash=2166136261u;
        for(unsigned b=0;b<nb;b++) {
            const bool sel=j<=unsigned(count) && list[j]==int(b);
            j+=sel;
            hash=(hash^unsigned(sel))*16777619u;
            for(unsigned k=8*b;k<8*b+8 && k<n;k++)bad+=mask[k]!=unsigned(sel);
        }
        bad+=(j!=unsigned(count+1) || list[count]!=int(nb-1));
        if(L==20)err[512+row]=hash;
        else bad+=(err[512+row]!=hash);
        err[row]+=bad;
    });
}
// dst is diagnostic scratch until lists147 replaces it with the assembled
// result. The historical slot-15 read never feeds attention.
void compare148(int c,const int32_t *dst,const int32_t *truth,bool stale) {
    auto *err=reinterpret_cast<unsigned*>(xarena[c]+base147+words147);
    const unsigned begin=32*c*512, s=range36.slot;
    qs[c].parallel_for(sycl::range<1>(32),[=](sycl::id<1> id){
        unsigned t=id[0], lo=begin+512*t, n=0;
        for(unsigned k=lo;k<lo+512;k++)n+=dst[k]!=truth[k];
        unsigned i=1024+4*t;
        if(!stale)err[i]+=n;
        else {
            err[i+1]+=n;
            err[i+2]+=(n!=0);
            if(s==15)err[i+3]+=n;
        }
    });
}
void end148(long rid) {
#ifdef OWN_LAB_SCRATCH154
#ifdef OWN_LAB_GUARD156
    end156(rid,false);
#endif
    guard_scratch154(rid,false);
#else
    if(proof148()){qs[0].wait_and_throw();save147();}
#endif
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_SPAN171
    const unsigned count=deep167()?last262()-fills262():blocks171()-(base262()?0u:2u);
#else
    const unsigned count=deep167()?16u:16*spans120()-2;
#endif
#else
    const unsigned count=16*spans120()-2;
#endif
#ifdef OWN_LAB_CONE164
    const bool cut=Plan164::enabled(rid);
#else
    constexpr bool cut=false;
#endif
#ifdef OWN_LAB_SPAN171
    const unsigned late=4u*last262()
#else
    const unsigned late=64u
#endif
#ifdef OWN_LAB_BAND166
        -offset166(24)-offset166(28)-offset166(32)-offset166(36)
#endif
#ifdef OWN_LAB_SPAN171
        -upper276()
#endif
        ;
#ifdef OWN_LAB_SPAN171
    unsigned past=0,over=unsigned(grid171().from(16384));
    for(int l=24;l<=36;l+=4)past+=cut?std::min(over,last262()-offset166(l)):over;
#else
    const unsigned past=cut?(spans120()>4?late:0u):16*(spans120()>4?spans120()-4:0)*4;
#endif
    for(int c=0;c<8;c++){
        const auto &v=carry148[c];
        if(v.writes!=count || v.reads!=(cut?late:4*count) || v.limited!=past ||
           v.proofs!=(proof148()?past:0))throw std::runtime_error("148 coverage");
        size_t mask=0,exact=0,words=0,lists=0,last=0;
        if(proof148()) {
            uint32_t err[1152];
            qs[c].memcpy(err,xarena[c]+base147+words147,sizeof(err)).wait_and_throw();
            for(unsigned i=0;i<512;i++)mask+=err[i];
            for(unsigned i=1024;i<1152;i+=4){
                exact+=err[i];words+=err[i+1];lists+=err[i+2];last+=err[i+3];
            }
        }
        std::fprintf(stderr,"carry148 rid=%ld card=%d l20=%u reads=%u limited=%u checks=%u masks=%zu exact=%zu stale_words=%zu stale_lists=%zu last=%zu before=%zu after=%zu\n",
            rid,c,v.writes,v.reads,v.limited,v.proofs,mask,exact,words,lists,last,v.before,v.after);
        if(mask || exact || last)throw std::runtime_error("148 independent select proof failed");
    }
}
