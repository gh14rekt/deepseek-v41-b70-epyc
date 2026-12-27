#ifdef OWN_LAB_WAVE275
// Resident expert layers with overlapped exchanges, see wave275.hpp for the
// order and port/test_wave275.cpp for the search for conflicting accesses.
// The second activation buffer lies in the Engram slab, which only the prefix
// visits use. The second output buffer lies in the attention's first region.
static_assert(OWN_LAB_COLLAPSE182==1,"275 leaves the collapse to the next layer");
struct alignas(64) Local275 {
    struct Saved { act_t *stream=nullptr; float *pre=nullptr,*mix=nullptr; int slot=-1; };
    wave275::Count t;
    Saved saved[2];
    unsigned sent=0,carried=0;
} out275[TILES]{};
static bool on275() {
    static const bool on=[]{
        const auto *v=std::getenv("OWN_WAVE275");
        if(v && std::string(v)!="0" && std::string(v)!="1")throw std::runtime_error("OWN_WAVE275 is 0 or 1");
        return !v || *v=='1';
    }();
    return on;
}
bool use275() const { return use179() && early179() && on275(); }
bool live275() const {
    return use275() && active36 && width171()>=2 && range36.pass==2 && ff179::resident(range36.begin);
}
unsigned act275(int s) const { return wave275::act(s)?xengM:xactM; }
unsigned ob275(int s) const { return wave275::out(s,width171())?xoaM:xobM; }
unsigned mix275(int s) const { return base146+(1u+unsigned(s))*plane146; }
unsigned groups275() const {
    unsigned n=0;
    for(unsigned i=0;i<span120;++i)n+=15u*unsigned(grid171().live(int(i))>=2);
    return use275()?n:0;
}
void enter275(int c,int l,const Scratch &b) {
    auto &v=out275[c];
    const auto &z=pipe48[c];
    const auto &q=copy115[c];
    const auto &a=xp8[c];
    const int s=range36.slot,n=width171();
    // Appends run the exact shared and expert kernels (mode 0, modes108.inc), fresh
    // prompts the paired ones (2). The calls below choose by the same settings.
    if(!on176() || !active146() || !owned146(true) || !skip_head || mt_heads || dr_step || packed78 || !mt_small ||
       !o.pipe48 || !o.pipe49 || o.trace48 || (o.shared_mode56 && o.shared_mode56!=2) || !span98.limit || borrowed95.limit || !o.resident60 ||
       o.mt_dsplit || o.prt || o.wire85 || mt_rfuse || px_tok || px_run[c] || xt[c].on || virtual81>=0 ||
       !un37[c].bound || !un37[c].live || un37[c].layer!=l || o.q4_span46!=16 || !use115 || !both119() || check110 ||
       o.q4_hash37 || !qs[c].is_in_order() || range36.begin!=l || range36.end!=l+1 || mt_n!=256 || g.h!=5120 ||
       g.mid!=2304 || sizeof(act_t)!=4 || tm0[c]!=288*c || tm1[c]!=288*(c+1) || td0[c]!=640*c || td1[c]!=640*(c+1) ||
       pos!=start171(span120)+256*s || direct.p[c][c]!=xarena[c] || first166(l)!=0)
        throw std::runtime_error("275 shape or layer");
    // Four disjoint buffers, clear of the mixes that travel with them.
    if(xoaM<tp8::header || xoaM+wave275::out_words>xobM || xobM+wave275::out_words>xactM ||
       xactM+wave275::act_words>xengM || size_t(xengM)+wave275::act_words>base146 || base146>direct.words ||
       (xengM|xoaM)%16 || b.ob!=xarena[c]+xobM || b.act!=xarena[c]+xactM)
        throw std::runtime_error("275 buffers");
    if(z.armed || z.launched || z.x4 || z.shared_x || !z.odd || z.odd==egrp[c] || group_run[c].raw || ow146[c].armed ||
       (s?(!z.next.raw || z.next.raw!=un37[c].ids+1536*s || z.next.slots!=1536 || z.next.calls!=2 || z.layer!=l):
          (z.next.raw!=nullptr || z.layer!=-1)) ||
       q.issued!=q.joined+unsigned(s>0) || a.last!=xseq[c] || (s && (q.x4 || q.op.seq!=xseq[c] || q.op.off!=act275(s))) ||
       (!s && q.issued+out179[c].skipped!=index119(false)))
        throw std::runtime_error("275 stale exchange");
    v.t.enter(int(span120),l,s,n);
    // The coordinator rebinds the slots between visits. A saved slot's own
    // stream must be where its rebinding left it, and never the current one.
    for(const auto &x:v.saved) {
        if(x.slot<0){ if(x.stream || x.pre || x.mix)throw std::runtime_error("275 spurious slot"); continue; }
        const auto &old=carry36[c][(x.slot?x.slot:s)-1];
        if(x.slot>=s || x.slot<s-2 || x.stream!=old.stream || x.pre!=old.mix || x.mix!=xarena[c]+mix275(x.slot) ||
           x.stream==strm[c] || x.pre==b.cur_pre)
            throw std::runtime_error("275 lost slot");
    }
}
void push275(int c,int s,int carried) {
    auto &v=out275[c];
    auto &q=copy115[c];
    auto &a=xp8[c];
    const unsigned off=act275(s),mix=mix275(s),me=unsigned(c);
    v.t.push(s,carried);
    require115(q.copy && q.issued==q.joined && q.issued<count119() && !ow146[c].armed && !pipe48[c].armed &&
               a.end && a.last==xseq[c] && xseq[c]!=UINT32_MAX && (off>=a.end || off+wave275::act_words<=a.begin),
               "275 reuse");
    const uint32_t seq=++xseq[c];
    const tp8::XchgP8 op{me,off,2304,1792,288*me,288*me+288,seq,unsigned(XSPIN),false};
    auto event=q.produced[q.issued];
    auto *local=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    qs[c].fill(local+source115,seq,16);
    auto native=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
    require115(std::holds_alternative<ze_command_list_handle_t>(native) &&
               std::get<ze_command_list_handle_t>(native)==q.compute,"compute list changed");
    check115(zeCommandListAppendBarrier(q.compute,event,0,nullptr),"275 producer");
    check115(zeCommandListAppendWaitOnEvents(q.copy,1,&event),"275 copy wait");
    auto region=[&](unsigned dst,unsigned at,unsigned bytes,unsigned rows,unsigned pitch){
        const ze_copy_region_t r={0,0,0,bytes,rows,1};
        check115(zeCommandListAppendMemoryCopyRegion(q.copy,direct.p[c][dst]+at,&r,pitch,pitch*rows,
                 direct.p[c][c]+at,&r,pitch,pitch*rows,nullptr,0,nullptr),"275 peer copy");
    };
    for(unsigned k=1;k<8;++k){
        const unsigned dst=order265::peer(me,k,order265::copies);
        region(dst,off+288*me,288*4,1792,2304*4);
        region(dst,mix+128*me,512,2,4096);
        check115(zeCommandListAppendMemoryCopy(q.copy,direct.p[c][dst]+mix+2048+512*me,
                 direct.p[c][c]+mix+2048+512*me,2048,nullptr,0,nullptr),"275 combine");
        if(carried>=0)region(dst,ob275(carried)+640*me,640*4,256,5120*4);
    }
    check115(zeCommandListAppendBarrier(q.copy,nullptr,0,nullptr),"275 payload barrier");
    for(unsigned k=1;k<8;++k)
        check115(zeCommandListAppendMemoryCopy(q.copy,
                 direct.p[c][order265::peer(me,k,order265::copies)]+(wave275::act(s)?tagsX4:tags115)+16*me,
                 local+source115,64,nullptr,0,nullptr),"275 arrival tag");
    q.x4=false;
    q.op=op;
    ++q.issued;
    ++v.sent;
    v.carried+=unsigned(carried>=0);
    a.begin=off;a.end=off+wave275::act_words;a.last=seq;
    ++a.n;++a.rotations;++a.families[XP_ACT];++stats[c].exchanges;
    a.bytes+=7*(size_t(4)*1792*288+32*96+(carried>=0?size_t(4)*256*640:0));
    ++ow146[c].sent[1];
    if(s+1<width171())++ow146[c].copy;       // the last mix used to travel on the compute queue
}
void join275(int c,int s) {
    auto &q=copy115[c];
    out275[c].t.join(s);
    require115(q.issued==q.joined+1 && !q.x4 && q.op.off==act275(s) && q.op.seq==xseq[c],"275 join order");
    check115(zeCommandListHostSynchronize(q.copy,5000000000ull),"275 copy timeout");
    auto fence=q.op;
    fence.rows=0;
    tp8::submit(qs[c],fence,direct.p[c],xerr[c]);
    // As in join115. The next exchange may already be marking its own lines.
    auto *words=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    auto *err=xerr[c];
    const unsigned tags=wave275::act(s)?tagsX4:tags115,seq=fence.seq,me=unsigned(c);
    qs[c].single_task([=]{
        for(unsigned d=0;d<8;++d) if(d!=me)
            for(unsigned k=0;k<16;++k) if(words[tags+16*d+k]!=seq){
                tp8::XchgP8::A bad(words[tp8::poison]);
                if(!bad.exchange(1)){
                    err[0]=d+1;
                    err[2]=tags+16*d+k+1;
                    err[3]=seq;
                }
                return;
            }
    });
    check115(zeCommandListAppendBarrier(q.compute,nullptr,0,nullptr),"275 receiver barrier");
    ++q.joined;
}
// One card's steps of a visit. The kernels are those of the ordinary path.
struct Visit275 {
    Backend41 &e;
    const int c,l,n;
    const std::string &p;
    const Scratch &b;
    void gate(int s) {
        auto &z=e.pipe48[c];
        auto &u=e.un37[c];
        const bool ahead=s!=e.range36.slot;
        const ops41sycl::ExpertGroupPM k{1536,e.group_cap()};
        e.launch_local<ops41sycl::ExpertGroupPM::LM>(c,ops41sycl::ExpertGroupPM::items(1536),k,
            static_cast<const uint32_t*>(u.ids+1536*s),(s&1)?z.odd:e.egrp[c]);
        if(ahead){
            z.layer=l;
            z.next={u.ids+1536*s,1536,0};
            z.launched=true;                 // the current slot's exchange is on its way
        }else e.group_run[c]={u.ids+1536*s,1536,0};
        e.projection37(c,l,s,0,u.slots[s].xn,b.expg,ahead);
        e.projection37(c,l,s,1,u.slots[s].xn,b.expu,ahead);
        e.shared_pair56(c,p,u.slots[s].xn,b.shg,b.shu);
        if(ahead){
            z.launched=false;
            ++e.stats[c].issued48;
            ++e.stats[c].issued49;
        }
        ++e.stats[c].grouped_layers;
    }
    void swiglu(int s) {
        const int nm=e.tm1[c]-e.tm0[c];
        const size_t mid=size_t(e.g.mid);
        auto *act=e.xarena[c]+e.act275(s);
        e.launch(c,size_t(256)*7*nm,64,
            ops41sycl::SwigluBothSM<Act>{6,nm,10.0f,e.g.mid,256,size_t(6)*nm,7*mid,6,mid,7*mid},
            (const act_t*)b.expg,(const act_t*)b.expu,act+e.tm0[c],(const float*)e.un37[c].slots[s].prob,
            (const act_t*)b.shg,(const act_t*)b.shu,act+6*mid+e.tm0[c]);
    }
    void push(int s,int carried){ e.push275(c,s,carried); }
    void join(int s){ e.join275(c,s); }
    void down(int s) {
        auto &v=e.out275[c];
        v.t.down(s);
        const int nd=e.td1[c]-e.td0[c];
        const size_t H=e.g.h,mid=size_t(e.g.mid);
        auto *act=e.xarena[c]+e.act275(s);
        e.projection37(c,l,s,2,act,b.expd);
        if(e.group_run[c].calls!=3)throw std::runtime_error("275 projection set");
        e.group_run[c]={};
        e.gemv_m(c,p+"ffn_down_shexp.weight",act+6*mid,7*mid,b.shd,H);
        e.launch(c,size_t(256)*nd,32,ops41sycl::MoeCombineAM<Act>{6,nd,256,size_t(6)*nd,H,H},
            (const act_t*)b.expd,(const act_t*)b.shd,e.xarena[c]+e.ob275(s)+e.td0[c]);
        auto &x=v.saved[s&1];
        if(x.slot>=0)throw std::runtime_error("275 slot still saved");
        x={e.strm[c],b.cur_pre,e.xarena[c]+e.mix275(s),s};
    }
    void direct(int s) {
        e.out275[c].t.direct(s);
        e.xchg_m(c,e.ob275(s),unsigned(e.g.h),256,e.td0[c],e.td1[c],0,XP_H);
    }
    void post(int s) {
        auto &v=e.out275[c];
        v.t.post(s);
        auto &x=v.saved[s&1];
        if(x.slot!=s)throw std::runtime_error("275 missing slot");
        const auto *ob=(const act_t*)(e.xarena[c]+e.ob275(s));
        e.proof179(c,l,s,ob);
        wave275::no_collapse(e,c,l,s,b.x);
        ++e.ow146[c].post[1];
        e.launch(c,size_t(256)*5120,64,ops41sycl::HcPostPM<Act>{e.g.h,256,20480,5120,4,16,4,4},x.stream,ob,
            (const float*)(x.mix+1024),(const float*)(x.mix+2048),(const float*)x.mix,x.pre);
        x={};
    }
};
void visit275(int c,int l) {
    const std::string p="blk."+std::to_string(l)+".";
    const Scratch &b=scm[c][0];
    const int s=range36.slot,n=width171();
    enter275(c,l,b);
    if(s){
        auto &z=pipe48[c];
        group_run[c]=z.next;
        z.next={};
        z.layer=-1;
        ++stats[c].consumed48;
        ++stats[c].consumed49;
    }
    wave275::visit(s,n,Visit275{*this,c,l,n,p,b});
    out275[c].t.leave(s);
    if(s==n-1){
        out179[c].skipped+=wave275::saved(n);
        if(out275[c].saved[0].slot>=0 || out275[c].saved[1].slot>=0)throw std::runtime_error("275 unposted slot");
    }
    mx_ready[c]=false;
}
void finish275(int c) {
    auto &v=out275[c];
    auto &old=out179[c];
    v.t.done(groups275());
    if(use275())old.t.done(0);
    unsigned sent=0,carried=0,skipped=0;
    if(use275())for(unsigned i=0;i<span120;++i){
        const int n=grid171().live(int(i));
        if(n>=2){ sent+=15u*unsigned(n);carried+=15u*unsigned(n-2);skipped+=15u*wave275::saved(n); }
    }
    if(v.sent!=sent || v.carried!=carried || (use275() && (old.skipped!=skipped || old.reused || old.early || old.payload ||
       old.retired || old.shared || old.stream || old.pre || old.mix || old.checked!=(request115==1080?240u:0u))))
        throw std::runtime_error("275 incomplete");
    if(use275())std::fprintf(stderr,"wave275 arm=%ld card=%d layers=%u sent=%u carried=%u checked=%u\n",
                             request115,c,v.t.groups,v.sent,v.carried,old.checked);
    v=Local275{};
}
#endif
