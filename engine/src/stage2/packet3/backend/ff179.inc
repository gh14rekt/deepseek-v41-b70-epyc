#ifdef OWN_LAB_FF179
// Keep one local FFN output slice alive across a joined visit, then send
// it with the next X3 on the same list. Intervening writes to OB are
// forbidden. The gang join before the next slot drains every post reader.
struct alignas(64) Local179 {
    ff179::Plan t;
    x2_178::ExtraOB ob;
    act_t *stream=nullptr;
    float *pre=nullptr,*mix=nullptr;
    unsigned skipped=0,checked=0,early=0,retired=0,reused=0;
    const float *shared=nullptr;
    uint64_t payload=0;
} out179[TILES]{};
std::vector<uint32_t> ref179[15*16];
#ifdef OWN_LAB_POST181
static_assert(OWN_LAB_CARRY181>=0 && OWN_LAB_CARRY181<=2);
bool use179()const{return (
#ifdef OWN_LAB_JOINT182
matrix165::joint182(request115)
#else
matrix165::candidate177(request115)
#endif
) && OWN_LAB_CARRY181>0;}
bool early179()const{return use179() && OWN_LAB_CARRY181==2;}
#else
bool use179()const{return request115==1080 || request115==1040 || request115==1050;}
bool early179() const{return request115==1080 || request115==1050;}
#endif
bool live179() const {
#ifdef OWN_LAB_CAP183
#ifdef OWN_LAB_WAVE275
    if(use275())return false;                // the same layers in the newer order
#endif
    return use179() && active36 && width171()==16 && range36.pass==2 && ff179::resident(range36.begin);
#else
    return use179() && active36 && range36.pass==2 && ff179::resident(range36.begin);
#endif
}
// The prior X3 and the next X3 touch the same activation range.
// Only the coordinator can retire it, after decode_block_tp returned:
// each no-head worker drained its in-order compute queue in twait(), all
// copy lists joined, all eight ranks returned, and no exchange failed.
// This stamp belongs to a single predecessor, never to a later slot.
void retire179(){
    if(!live179() || !ff179::leave(range36.slot))return;
    if(!skip_head || mt_n || mt_heads)
        throw std::runtime_error("179 prior down active");
    for(int c=0;c<8;++c){
        const auto &v=out179[c];
        const auto &q=copy115[c];
        const auto &a=xp8[c];
        if(v.retired || v.t.inside || v.t.pending!=range36.slot ||
#ifdef OWN_LAB_CAP183
           v.t.span!=int(ordinal184()) || v.t.l!=range36.begin || !v.stream ||
#else
           v.t.span!=int(span120) || v.t.l!=range36.begin || !v.stream ||
#endif
           v.t.next!=range36.slot+1 || v.skipped!=v.reused+1 ||
           pipe48[c].armed || pipe48[c].launched || ow146[c].armed ||
           q.issued!=q.joined || q.x4 || q.op.off!=xactM ||
           !xseq[c] || xseq[c]!=q.op.seq || xseq[c]!=a.last ||
           a.begin!=xactM || a.end!=xactM+1792u*2304)
            throw std::runtime_error("179 missing rank retirement");
    }
    for(int c=0;c<8;++c)out179[c].retired=xseq[c];
}
void prior179(int c,unsigned off,unsigned stride,unsigned nslot,bool &protect){
    auto &v=out179[c];
    if(!v.retired)return;
    const auto &a=xp8[c];
    if(!live179() || !ff179::bring(range36.slot) || !v.t.inside ||
       v.t.pending!=range36.slot-1 || v.retired!=xseq[c] || a.last!=v.retired ||
       !protect || !pipe48[c].armed || pipe48[c].x4 || !selected119(false) ||
       off!=xactM || stride!=2304 || nslot!=1792 || a.begin!=off ||
       a.end!=off+stride*nslot || v.reused+1!=v.skipped)
        throw std::runtime_error("179 retired range mismatch");
    v.retired=0;
    ++v.reused;
    protect=false;
}

void proof179(int c,int l,int s,const act_t *ob){
    if((request115!=1070 && request115!=1080) || !active146() || !ff179::resident(l) ||
#ifdef OWN_LAB_CAP183
       span120!=serve184::sample186(request115) || (request115==1070 && c))return;
#else
       span120!=2 || (request115==1070 && c))return;
#endif
    // Full reference runs L3..14 in its prefix (pass zero). The
    // selected schedule reaches those same layers on union pass two.
    const int expected=request115==1070 && l<15?0:2;
#ifdef OWN_LAB_WAVE275
    const bool wave=live275();
    const unsigned at=wave?ob275(s):xobM;
#else
    constexpr bool wave=false;
    const unsigned at=xobM;
#endif
    if(range36.pass!=expected || (expected==0 && range36.begin!=0) ||
       s<0 || s>=16 || mt_n!=256 || ob!=xarena[c]+at ||
       (wave ? s>range36.slot || s<range36.slot-2 :
               s!=range36.slot-((live179() && ff179::leave(s))?1:0)))
        throw std::runtime_error("179 proof binding");
    auto &dst=ref179[x1_173::layer_index(l)*16+s];
    std::vector<uint32_t> data(256*5120);
    qs[c].wait_and_throw();
    // Stress a slow receiver only in the synthetic reference comparison.
    // The rank varies by layer. This never runs on measured/served inputs.
    if(request115==1080 && s==13 && c==((l+179)%8))
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
    qs[c].memcpy(data.data(),ob,data.size()*4).wait_and_throw();
    if(request115==1070){
        if(!dst.empty())throw std::runtime_error("179 old reference");
        dst=std::move(data);
    }else if(dst!=data){
        if(dst.size()!=data.size())throw std::runtime_error("OB reference size");
        std::vector<uint32_t> again(data.size());
        qs[c].wait_and_throw();
        qs[c].memcpy(again.data(),ob,data.size()*4).wait_and_throw();
        size_t delta=0,changed=0,second=0;
        for(size_t i=0;i<data.size();++i){
            delta+=data[i]!=dst[i];
            changed+=data[i]!=again[i];
            second+=again[i]!=dst[i];
        }
        std::fprintf(stderr,"proof179 drift rank=%d layer=%d slot=%d delta=%zu unstable=%zu second=%zu\n",
                     c,l,s,delta,changed,second);
        throw std::runtime_error("179 FFN output drift");
    }
    ++out179[c].checked;
}
void enter179(int c,int l,const Scratch &b,const float *mix) {
    auto &v=out179[c];
    const int s=range36.slot;
    if(!owned146(true) || !skip_head || mt_heads || !mt_small || !active146() || !o.pipe48 || !o.pipe49 ||
       !span98.limit || !o.resident60 || !un37[c].bound || o.q4_span46!=16 || !use115 || !both119() ||
       !qs[c].is_in_order() || check110 || o.q4_hash37 || range36.begin!=l || range36.end!=l+1 ||
       b.ob!=xarena[c]+xobM || xobM+256u*5120>xactM || b.act!=xarena[c]+xactM ||
       mix!=xarena[c]+off146(true) || g.h!=5120 || g.mid!=2304 || sizeof(act_t)!=4 ||
       ow146[c].armed || v.shared || v.skipped!=v.t.holds || td0[c]!=640*c || td1[c]!=640*(c+1))
        throw std::runtime_error("179 shape or layer");
#ifdef OWN_LAB_CAP183
    v.t.enter(int(ordinal184()),l,s);
#else
    v.t.enter(int(span120),l,s);
#endif
    if(ff179::bring(s)){
        const auto &old=carry36[c][s==1?0:s-2];
        if(!v.stream || !v.pre || v.pre!=old.mix || v.stream!=old.stream ||
           v.mix!=xarena[c]+base146+unsigned(s)*plane146 || v.mix==mix ||
           v.stream==strm[c] || v.pre==b.cur_pre)
            throw std::runtime_error("179 missing saved slot");
    }else if(v.stream || v.pre || v.mix)throw std::runtime_error("179 spurious saved slot");
}
void region179(int c,unsigned dst,const tp8::XchgP8 &op) {
    auto &v=out179[c];
    if(!v.stream || op.off!=xactM || op.rows!=1792 || !v.mix || !v.pre ||
       op.lo!=unsigned(c)*288 || op.hi!=op.lo+288 || op.stride!=2304 ||
       op.protect || !live179() || copy115[c].x4)
        throw std::runtime_error("179 region");
    v.t.push(c,int(dst),range36.slot,op.seq);
    const ze_copy_region_t region={0,0,0,640*4,256,1};
    unsigned off=xobM+640*c;
    check115(zeCommandListAppendMemoryCopyRegion(copy115[c].copy,
        direct.p[c][dst]+off,&region,5120*4,5120*4*256,
        direct.p[c][c]+off,&region,5120*4,5120*4*256,
        nullptr,0,nullptr),"179 FFN slice");
    v.payload+=256*640*4;
}
void drain179(int c,int l,const Scratch &b){
    auto &v=out179[c];
    auto &q=copy115[c];
    const int s=range36.slot;
    if(q.joined!=q.issued || q.x4 || q.op.seq!=xseq[c] || q.op.off!=xactM ||
       ow146[c].armed || !v.pre || !v.mix || !v.stream || l!=v.t.l ||
       !pipe48[c].launched || pipe48[c].x4 || pipe48[c].armed)
        throw std::runtime_error("179 missing combined join");
    v.t.receive(c,s,q.op.seq);
    v.ob.receive(xobM,q.op.seq,s-1);
    xp8[c].bytes+=7ull*640*256*4;
    proof179(c,l,s-1,b.ob);
    // Post uses its original slot's stream, mix, and next-layer pre.
    // X is dead when this layer visit returns. Preserve the same kernel.
    bool pp=post_pre_ok() && l+1!=14 && (l+1<o.layer_end || o.head);
#ifdef OWN_LAB_POST181
    auto *next_x=send181(c,l,s-1,pp,b.x);
#else
    auto *next_x=b.x;
#endif
    ++ow146[c].post[1];
    if(pp)hcpp_launch(c,ops41sycl::HcPostPrePM<Act>{g.h,256,20480,5120,4,16,4,4,4,5120},
                       v.stream,(const act_t*)b.ob,(const float*)(v.mix+1024),(const float*)(v.mix+2048),
                       (const float*)v.mix,v.pre,(const float*)v.mix,next_x);
    else launch(c,256u*5120,64,ops41sycl::HcPostPM<Act>{g.h,256,20480,5120,4,16,4,4},
                v.stream,(const act_t*)b.ob,(const float*)(v.mix+1024),(const float*)(v.mix+2048),
                (const float*)v.mix,v.pre);
    v.stream=nullptr;v.pre=v.mix=nullptr;
    v.t.post(s);
}
void advance179(int c,const Scratch &b,const std::string &p){
    auto &v=out179[c];
    auto &z=pipe48[c];
    const int s=range36.slot;
    auto *x=un37[c].slots[s+1].xn;
    if(v.shared || !x || z.armed || z.x4 || !z.launched || z.shared_x || !ff179::leave(s) ||
       s!=v.t.next || !v.t.inside || copy115[c].issued!=copy115[c].joined+1)
        throw std::runtime_error("179 early shared");
    shared_pair56(c,p,x,b.shg,b.shu);
    v.shared=x;
    ++v.early;
}
void delay179(int c,int l,const Scratch &b,float *mix,const std::string &p){
    auto &v=out179[c];
    auto &z=pipe48[c];
    auto &q=copy115[c];
    const int s=range36.slot;
    if(!ff179::leave(s) || q.joined!=q.issued || q.issued+v.skipped!=index119(true) ||
       !selected119(true) || !z.armed || !z.x4 || z.launched || v.stream || v.pre || v.mix ||
       q.x4 || q.op.seq!=xseq[c] || v.t.l!=l || !live179() || ow146[c].armed || !z.next.raw)
        throw std::runtime_error("179 defer order");
    z.armed=z.x4=false;
    z.shared_x=un37[c].slots[s+1].xn;
    if(early179()){
        if(!v.shared || v.shared!=z.shared_x)throw std::runtime_error("179 shared lifetime");
        v.shared=nullptr;
    }else shared_pair56(c,p,z.shared_x,b.shg,b.shu);
    ++stats[c].issued49;
    v.pre=b.cur_pre;v.stream=strm[c];v.mix=mix;
    if(ff179::bring(s))v.ob.end(s-1);
    v.t.finish(s);
    ++v.skipped;
    mx_ready[c]=false;
}
void finish179(){
    for(int c=0;c<8;++c){
        auto &v=out179[c];
#ifdef OWN_LAB_WAVE275
        finish275(c);
        if(use275()){ v=Local179{}; continue; }
#endif
#ifdef OWN_LAB_CAP183
        v.t.done(use179()?completed184()*15:0);
#else
        v.t.done(use179()?spans120()*15:0);
#endif
        const unsigned expected=request115==1080 || (request115==1070 && !c)?240:0;
        if(v.retired || v.reused!=v.skipped || v.shared || v.early!=(early179()?v.t.holds:0) || v.stream || v.pre || v.mix || v.checked!=expected || v.skipped!=v.t.posts ||
           v.payload!=uint64_t(v.t.peers)*640*256*4)
            throw std::runtime_error("179 incomplete");
        std::fprintf(stderr,"ff179 arm=%ld card=%d groups=%u peers=%u skips=%u joined=%u posts=%u early=%u checked=%u bytes=%llu\n",
                    request115,c,v.t.groups,v.t.peers,v.skipped,v.t.copies,v.t.posts,v.early,v.checked,(unsigned long long)v.payload);
#ifdef OWN_LAB_CAP183
        v.ob.verify(use179()?completed184()*15:0);
#else
        v.ob.verify(use179()?spans120()*15:0);
#endif
        if(v.ob.reads)std::fprintf(stderr,"ob-ready phase=4 card=%d carried=%u waits=%u\n",c,v.ob.reads,v.ob.waits);
        v=Local179{};
    }
    for(auto &b:ref179){
        if((request115==1070 || request115==1080)==b.empty())throw std::runtime_error("179 proof bank");
        if(request115==1080)std::vector<uint32_t>().swap(b);
    }
}
#endif
