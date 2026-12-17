#ifdef OWN_LAB_OWNERS176
// Only the aligned 169 schedule at S2. Neither the live engine nor
// verifier, draft or partial blocks use this distribution.
struct alignas(64) OwnerState176 {
    owner176::Counts n;
    std::vector<uint32_t> check;
} owners176[TILES];
std::vector<uint32_t> ref176[3];
bool on176()const{
#ifdef OWN_LAB_UNION177
    return active146() && matrix165::candidate177(request115);
#else
    return active146() && (request115==1080 || request115==1040 || request115==1110);
#endif
}
// Allocate and first-touch all proof memory before launching the gang.
// A multi-GiB resize inside rank zero can outlast the other ranks' flag wait.
void start176(long rid) {
    if(rid!=request115)throw std::runtime_error("176 setup order");
    for(int k=0;k<3;++k) {
        auto &v=ref176[k];
#ifdef OWN_LAB_CAP183
        const size_t n=size_t(grid171().end())*(k?20480u:25600u);
#else
        const size_t n=size_t(32768)*(k?20480u:25600u);
#endif
        if(v.size()!=(rid==1080?n:0u))throw std::runtime_error("176 reference continuity");
        if(rid==1070)v.resize(n);
    }
    for(int c=0;c<8;++c) {
        auto &v=owners176[c].check;
        if(!v.empty())throw std::runtime_error("176 prior host scratch");
        if(rid==1070 && c==0)v.resize(size_t(256)*51200);
        if(rid==1080)v.resize(size_t(256)*20480);
    }
}
void proof176(int c,int l,const float *operand,size_t stride,bool post) {
    if(!active146())return;
    if(request115!=1080 && (request115!=1070 || c))return;
#ifdef OWN_LAB_CAP183
    if(!active146() || !operand || l<0 || l>1 || pos<0 || pos%256 || pos+256>grid171().end() ||
#else
    if(!active146() || !operand || l<0 || l>1 || pos<0 || pos%256 || pos+256>32768 ||
#endif
       mt_n!=256 || stride!=(post?20480u:l && split168()?25600u:51200u))
        throw std::runtime_error("176 invalid gate proof");
    auto &v=owners176[c];
    auto &ctr=post?v.n.compared[l]:v.n.before[l];
    if(ctr*256!=unsigned(pos))throw std::runtime_error("176 proof sequence");
    ++ctr;
    if(l && !post) {
        // The L14 comparison has already happened inside proof168.
        if(hold168[c].words!=size_t(pos+256)*owner176::w/(on176()?8u:1u))
            throw std::runtime_error("176 L14 comparison incomplete");
        return;
    }
    const size_t cols=post?20480:25600;
    auto &stored=ref176[post?l+1:0];
    const unsigned begin=!post && on176()?c*32u:0u,n=!post && on176()?32u:256u;
#ifdef OWN_LAB_CAP183
    if(stored.size()!=size_t(grid171().end())*cols)throw std::runtime_error("176 missing reference");
#else
    if(stored.size()!=32768*cols)throw std::runtime_error("176 missing reference");
#endif
    const size_t count=size_t(n)*stride;
    if(v.check.size()<count)throw std::runtime_error("176 proof scratch capacity");
    qs[c].memcpy(v.check.data(),operand+begin*stride,count*4).wait_and_throw();
    for(unsigned t=0;t<n;++t) {
        auto *a=stored.data()+(pos+begin+t)*cols;
        auto *b=v.check.data()+t*stride;
        if(request115==1070)std::memcpy(a,b,cols*4);
        else if(std::memcmp(a,b,cols*4))throw std::runtime_error("176 gate mismatch");
    }
}
void end176(long rid) {
#ifdef OWN_LAB_UNION177
    bool alternate=matrix165::candidate177(rid);
#else
    bool alternate=rid==1080 || rid==1040 || rid==1110;
#endif
    for(int c=0;c<8;++c){
        auto &v=owners176[c];
#ifdef OWN_LAB_CAP183
        unsigned proofs=rid==1080 || (!c && rid==1070)?blocks171():0u;
        v.n.end(alternate?pre171(spans120()):0,proofs,alternate?serve184::active(rid).aligned/256:0,serve184::active(rid).aligned/256);
#else
        unsigned proofs=rid==1080 || (!c && rid==1070)?128u:0u;
        v.n.end(alternate?spans120()*16:0,proofs);
#endif
        if(bool(proofs)==v.check.empty())throw std::runtime_error("176 host proof lifetime");
        std::fprintf(stderr,"owner176 rid=%ld card=%d routed=%u left=%u right=%u rows=%u post=%u routebytes=%llu gatebytes=%llu\n",
            rid,c,v.n.route,v.n.left,v.n.right,proofs*(alternate?32:256)*2,proofs*256*2,
            (unsigned long long)v.n.route*owner176::routebytes,
            (unsigned long long)(v.n.left+v.n.right)*owner176::gatebytes);
        v=OwnerState176{};
    }
    for(auto &v:ref176){
        if(bool(rid==1070 || rid==1080)==v.empty())throw std::runtime_error("176 reference lifetime");
        if(rid==1080)std::vector<uint32_t>().swap(v);
    }
}
#endif
#ifdef OWN_LAB_OWNERS176
uint32_t exchange176(int c,int l) {
    auto &a=xp8[c];
    const bool route=l==-1;
    const unsigned off=route?xengM:xactM;
    const unsigned words=route?owner176::slab:owner176::panel*8;
    if(!on176() || !split168() || first36()!=2 || !o.eng_split || !o.eng_late ||
       o.tp!=8 || o.xchgp8!=3 || g.h!=5120 || te0[c]!=c*3200 || te1[c]!=te0[c]+3200 ||
       !mt_small || !ops41sycl::g_eng_ff || mt_n!=256 || !qs[c].is_in_order() ||
       !a.end || (off<a.end && a.begin<off+words) || a.last!=xseq[c] ||
       xseq[c]==UINT32_MAX || pipe48[c].armed || ow146[c].armed || !xactM ||
       direct.p[c][c]!=xarena[c] || mt_heads || bcs_blk() || px_run[c] ||
       xactM+owner176::panel*8>xengM || size_t(xengM)+owner176::slab>direct.words ||
       base146<xengM+owner176::slab || base147<xengM+owner176::slab ||
       ((l==14)?(range36.pass!=1 || range36.begin!=14 || range36.end!=15):!range36.prefix()))
        throw std::runtime_error("176 exchange overlap");
#ifdef OWN_LAB_CAP183
    owners176[c].n.visit(pos,l,pre171(span120+1));
#else
    owners176[c].n.visit(pos,l);
#endif
    const uint32_t seq=++xseq[c];
    if(route){
        const tp8::XchgP8 x{unsigned(c),off,owner176::w,owner176::pieces*owner176::m,
                            unsigned(te0[c]),unsigned(te1[c]),seq,unsigned(XSPIN),false};
        tp8::route176(qs[c],x,direct.p[c],xerr[c],xengM,direct.words);
        a.bytes+=owner176::routebytes;
    }else{
        const unsigned lo=owner176::panel*c;
        const tp8::XchgP8 x{unsigned(c),off,words,1,lo,lo+owner176::panel,seq,unsigned(XSPIN),false};
        tp8::rotate(qs[c],x,direct.p[c],xerr[c]);
        a.bytes+=owner176::gatebytes;
    }
    ++a.rotations; a.begin=off; a.end=off+words;
    a.last=seq; ++a.n; ++a.families[XP_ENG]; ++stats[c].exchanges;
    return seq;
}
void apply176(int c,int l,float *str,const float *rows,size_t step,const float *gate) {
    if(!on176() || !str || !rows || !gate || step!=(l==1?51200u:25600u))
        throw std::runtime_error("176 gate geometry");
    auto *payload=xarena[c]+xactM;
    auto *mine=payload+owner176::panel*c;
    if(l==1)rows+=step*owner176::r*c;
    launch_wgl<8*16+2>(c,4*owner176::r,512,
        ops41sycl::EngPacket176{ops41sycl::EngramGateP{g.h},step},
        str+owner176::r*4*c*owner176::h,rows,gate,mine);
    exchange176(c,l);
    qs[c].parallel_for(sycl::range<1>(256*4*5120),[=](sycl::id<1> id) {
        const unsigned i=id[0],j=(i/5120)%4,t=i/(4*5120);
        const float *p=payload+t*owner176::packet;
        str[i]=str[i]+p[j]*p[4+i%5120];
    });
}
#endif
