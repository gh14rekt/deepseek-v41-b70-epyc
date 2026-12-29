#ifdef OWN_LAB_X1173
// The A visit writes local OA + its mix plane. At the next A visit send
// that preceding slot on the same independent copy engine used by X3/X4.
// B consumes the gathered slot after the host join and device fence.
x1_173::Step phase173{-1,0};
struct alignas(64) Exchange173 {
    x1_173::Count count;
    tp8::XchgP8 op{};
    int send=-1;
    unsigned checked=0;
    uint64_t payload=0,submit=0,sync=0;
#ifdef OWN_LAB_APPROX276
    bool h276=false;                         // the transfer under way carries output-b as FP16
#endif
} ex173[TILES];
#ifdef OWN_LAB_CAP183
// Rank zero saves one full span in each reference pass. Compare all
// eight ranks at the same consumer boundary in the paired pass.
#else
// References are stored only by rank zero in the full 32K proof. Compare
// all eight ranks in the alternate 32K pass at the same consumer boundary.
#endif
std::vector<uint32_t> reference173[15*16];
#ifdef OWN_LAB_UNION177
bool use173()const{return matrix165::candidate177(request115);}
#else
bool use173()const{return request115==1080 || request115==1040;}
#endif
#ifdef OWN_LAB_CAP183
unsigned events173()const{return count119()+(use173()?groups184()*15*15:0);}
#else
unsigned events173()const{return count119()+(use173()?spans120()*15*15:0);}
#endif
unsigned which173(int slot)const{
    if(slot<0 || slot>=16 || !base146 || xactM+256u*g.ototal>xengM ||
       xoaM+256u*g.ototal>xobM || xobM+256u*5120>xactM)
        throw std::runtime_error("173 peer planes");
    return (slot&1)?xactM:xoaM;
}
#ifdef OWN_LAB_X2178
unsigned mix173(int slot)const{return base146+x2_178::mix(slot,dual178())*plane146;}
#else
unsigned mix173(int slot)const{return base146+x1_173::ao(slot)*plane146;}
#endif
void compare173(int c,int l,const float *oa,const float *mix) {
    if((request115!=1070 && request115!=1080) || !active146() || !x1_173::selected(l) ||
#ifdef OWN_LAB_CAP183
       span120!=serve184::sample186(request115) || (request115==1070 && c))return;
#else
       span120!=2 || (request115==1070 && c))return;
#endif
#ifdef OWN_LAB_X2178
    const int slot=slot178(c);
#ifdef OWN_LAB_CAP183
    if(mt_n!=256 || !oa || !mix || pos178(c)!=start171(span120)+256*slot ||
#else
    if(mt_n!=256 || !oa || !mix || pos178(c)!=8192+256*slot ||
#endif
       (request115==1080 && (slot!=(phase173.direct()?15:phase173.slot-1) ||
          oa!=xarena[c]+which173(slot) || mix!=xarena[c]+mix173(slot))))
        throw std::runtime_error("178 OA comparison");
    auto &ref=reference173[x1_173::layer_index(l)*16+slot];
#else
#ifdef OWN_LAB_CAP183
    if(mt_n!=256 || !oa || !mix || pos!=start171(span120)+256*range36.slot ||
#else
    if(mt_n!=256 || !oa || !mix || pos!=8192+256*range36.slot ||
#endif
       (request115==1080 && (phase173.half!=x1_173::phaseB || phase173.slot!=range36.slot ||
        oa!=xarena[c]+which173(range36.slot) || mix!=xarena[c]+mix173(range36.slot))))
        throw std::runtime_error("173 comparison phase");
    auto &ref=reference173[x1_173::layer_index(l)*16+range36.slot];
#endif
    const size_t words=size_t(256)*g.ototal;
    std::vector<uint32_t> data(words+plane146);
    // Only the excluded proof reads this payload on the host. Drain the
    // consumer queue and finish each read explicitly (also for the control).
    qs[c].wait_and_throw();
    qs[c].memcpy(data.data(),oa,words*4).wait_and_throw();
    qs[c].memcpy(data.data()+words,mix,plane146*4).wait_and_throw();
    if(request115==1070) {
        if(!ref.empty())throw std::runtime_error("173 stale proof");
        ref=std::move(data);
    }else if(data!=ref){
        // No recovery from a mismatch. A second, fenced snapshot distinguishes
        // unstable readback from a repeatable wrong plane. Report no data.
        if(ref.size()!=data.size())throw std::runtime_error("173 reference size");
        std::vector<uint32_t> again(data.size());
        qs[c].wait_and_throw();
        qs[c].memcpy(again.data(),oa,words*4).wait_and_throw();
        qs[c].memcpy(again.data()+words,mix,plane146*4).wait_and_throw();
        size_t delta[4]{}, unstable=0, repeat=0;
        for(size_t i=0;i<data.size();++i){
            const unsigned region=i<words?0:i<words+1024?1:i<words+2048?2:3;
            delta[region]+=(data[i]!=ref[i]);
            unstable+=(data[i]!=again[i]);
            repeat+=(again[i]!=ref[i]);
        }
        const auto *flags=xerr[c];
        std::fprintf(stderr,"proof173 drift rank=%d layer=%d oa=%zu pre=%zu post=%zu comb=%zu changed=%zu second=%zu exchange=%d attention=%d tag=%d\n",
                     c,l,delta[0],delta[1],delta[2],delta[3],unstable,repeat,
                     int(flags[0]!=0),int(flags[1]!=0),int(flags[2]!=0));
        throw std::runtime_error("173 carried OA or mHC drift");
    }
    ++ex173[c].checked;
}
// bytes to one peer: output-a and the owners' mix
size_t wire173() const {
#ifdef OWN_LAB_APPROX276
    if(half276(16))return size_t(256)*(g.ototal/8)*2+32*24*4;
#endif
    return (size_t(256)*(g.ototal/8)+32*24)*4;
}
void finish173() {
    if(phase173.half)throw std::runtime_error("173 half did not close");
    for(unsigned c=0;c<8;++c){
        auto &z=ex173[c];
#ifdef OWN_LAB_CAP183
        z.count.finish(use173()?completed184():0);
        const unsigned proof=request115==1080 || (request115==1070 && !c)?240:0;
        if(z.send!=-1 || z.checked!=proof || z.payload!=uint64_t(z.count.sent)*7*wire173() ||
           bool(z.submit)!=bool(use173() && completed184()) || bool(z.sync)!=bool(use173() && completed184()))
#else
        z.count.finish(use173()?spans120():0);
        const unsigned proof=request115==1080 || (request115==1070 && !c)?240:0;
        if(z.send!=-1 || z.checked!=proof || z.payload!=uint64_t(z.count.sent)*7*wire173() ||
           bool(z.submit)!=use173() || bool(z.sync)!=use173())
#endif
            throw std::runtime_error("173 payload coverage");
        std::fprintf(stderr,"x1173 arm=%ld card=%u halves=%u joined=%u direct=%u checks=%u width=%u bytes=%llu submit_ns=%llu sync_ns=%llu\n",
            request115,c,z.count.halves,z.count.joined,z.count.direct,z.checked,unsigned(g.ototal),
            (unsigned long long)z.payload,(unsigned long long)z.submit,(unsigned long long)z.sync);
        z=Exchange173{};
    }
    for(auto &ref:reference173){
        if((request115==1070 || request115==1080)!=!ref.empty())throw std::runtime_error("173 proof bank");
        if(request115==1080)std::vector<uint32_t>().swap(ref);
    }
}
void start173(int c,int l) {
    auto &z=ex173[c];
    const int j=phase173.copy();
    if(j<0 || !use173() || j+1!=range36.slot || phase173.slot!=j+1 || ow146[c].armed ||
       z.send!=-1 || !active146() || !owned146(false) || un37[c].live || range36.pass!=1 ||
       pipe48[c].armed || group_run[c].raw || copy115[c].issued!=copy115[c].joined)
        throw std::runtime_error("173 transfer order");
#ifdef OWN_LAB_CAP183
    z.count.push(ordinal184(),l,j);
#else
    z.count.push(span120,l,j);
#endif
    z.send=j;
    ow146[c].armed=mix173(j);
    const auto &h=lay_m(256);
    xsite(c,PX_X1,which173(j),g.ototal,256,h.oa0[c],h.oa1[c],xp_oa_m(256));
    if(ow146[c].armed || z.op.seq!=xseq[c])throw std::runtime_error("173 unclaimed transfer");
}
void push173(int c,tp8::XchgP8 op,unsigned mix){
    auto &z=ex173[c];
    auto &v=copy115[c];
    if(!v.copy || !v.pool || !z.count.sent || z.count.sent!=z.count.joined+1 ||
       op.rows!=256 || op.stride!=unsigned(g.ototal) || op.me!=unsigned(c) || op.stride%8 ||
       (op.hi-op.lo)*8!=op.stride || op.lo*8!=op.stride*unsigned(c) || !op.seq ||
       op.off!=which173(z.send) || mix!=mix173(z.send) || op.protect || o.wire85 ||
       count119()+z.count.joined>=events173())
        throw std::runtime_error("173 transfer shape");
    const auto begun=stamp();
    const auto event=v.produced[count119()+z.count.joined];
#ifdef OWN_LAB_APPROX276
    // Before the producer event, so the copies wait for the packed strips.
    const bool wire16=half276(16);
    const unsigned plane=half276_off+half276::oa_at(unsigned(z.send)),planeB=half276_off+half276::out_at(0);
    if(wire16){
        if(op.stride!=8*half276::oa_strip)throw std::runtime_error("276 output-a");
        half276::pack(qs[c],half276::OA,256,half276::oa_strip,op.me,xarena[c]+op.off,xarena[c]+plane,seen276(c,half276::OA,false),seen276(c,half276::OA,true));
        ++out275[c].oa276;
        z.h276=carry178(c);
        if(z.h276){
            half276::pack(qs[c],half276::OUT,256,half276::out_strip,op.me,xarena[c]+xobM,xarena[c]+planeB,seen276(c,half276::OUT,false),seen276(c,half276::OUT,true));
            ++out275[c].h276;
        }
    }
#endif
    auto tag=reinterpret_cast<unsigned*>(direct.p[c][c])+source115;
    qs[c].fill(tag,op.seq,16);
    auto q=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
    require115(std::holds_alternative<ze_command_list_handle_t>(q) &&
               std::get<ze_command_list_handle_t>(q)==v.compute,"173 compute list changed");
    // Use explicit barriers at native compute -> BCS and payload -> tag
    // boundaries. A ready tag must not mask a partially visible payload.
    check115(zeCommandListAppendBarrier(v.compute,event,0,nullptr),"173 producer barrier");
    auto done=event;
    check115(zeCommandListAppendWaitOnEvents(v.copy,1,&done),"173 wait");
    const unsigned pitch=4*op.stride;
    const ze_copy_region_t region={0,0,0,(op.hi-op.lo)*4,256,1}, pair={0,0,0,512,2,1};
    const unsigned pp=mix+128*c,co=mix+2048+512*c;
    auto src=direct.p[c][c];
    for(unsigned k=1;k<8;++k){
        auto dst=direct.p[c][order265::peer(unsigned(c),k,order265::first)];
#ifdef OWN_LAB_APPROX276
        if(wire16){
            const ze_copy_region_t h={0,0,0,half276::oa_strip*2,256,1};
            const unsigned at=plane+half276::oa_strip/2*unsigned(c),line=half276::oa_strip*2*8;
            check115(zeCommandListAppendMemoryCopyRegion(v.copy,dst+at,&h,line,line*256,src+at,&h,line,line*256,nullptr,0,nullptr),"276 OA");
        }else
#endif
        check115(zeCommandListAppendMemoryCopyRegion(v.copy,dst+op.off+op.lo,&region,pitch,pitch*256,
                 src+op.off+op.lo,&region,pitch,pitch*256,nullptr,0,nullptr),"173 OA");
        check115(zeCommandListAppendMemoryCopyRegion(v.copy,dst+pp,&pair,4096,8192,
                 src+pp,&pair,4096,8192,nullptr,0,nullptr),"173 pre/post");
        check115(zeCommandListAppendMemoryCopy(v.copy,dst+co,src+co,2048,nullptr,0,nullptr),"173 combine");
#ifdef OWN_LAB_X2178
        if(carry178(c)){
            const auto &p=ex178[c].t;
            if(p.pending!=z.send-1 || p.submitted!=p.joined+1 || td0[c]!=c*640 ||
               td1[c]!=td0[c]+640 || g.h!=5120 || xobM+256u*5120>xactM ||
               xoaM+256u*8192>xobM || size_t(xobM)+256u*5120>direct.words)
                throw std::runtime_error("178 carried output");
#ifdef OWN_LAB_APPROX276
            if(wire16){
                const ze_copy_region_t h={0,0,0,half276::out_strip*2,256,1};
                const unsigned at=planeB+half276::out_strip/2*unsigned(c),line=half276::out_strip*2*8;
                check115(zeCommandListAppendMemoryCopyRegion(v.copy,dst+at,&h,line,line*256,src+at,&h,line,line*256,nullptr,0,nullptr),"276 OB");
                continue;
            }
#endif
            const unsigned offset=xobM+x2_178::ob(0,0,c);
            const ze_copy_region_t regionB={0,0,0,640*4,256,1};
            check115(zeCommandListAppendMemoryCopyRegion(v.copy,dst+offset,&regionB,5120*4,5120*4*256,
                     src+offset,&regionB,5120*4,5120*4*256,nullptr,0,nullptr),"178 OB");
        }
#endif
    }
    check115(zeCommandListAppendBarrier(v.copy,nullptr,0,nullptr),"173 payload barrier");
    for(unsigned k=1;k<8;++k)
        check115(zeCommandListAppendMemoryCopy(v.copy,direct.p[c][order265::peer(unsigned(c),k,order265::first)]+tags115+16*c,tag,
                 64,nullptr,0,nullptr),"173 arrival tag");
#ifdef OWN_LAB_X2178
    if(carry178(c)){
#ifdef OWN_LAB_APPROX276
        const size_t bytes=7*256*640*(wire16?2:4);
#else
        constexpr size_t bytes=7*256*640*4;
#endif
        ++ex178[c].copies;
        ex178[c].payload+=bytes;
        xp8[c].bytes+=bytes;
    }
#endif
    z.payload+=7*wire173();
    z.op=op;
    z.submit+=stamp()-begun;
}
void join173(int c){
    auto &v=copy115[c];
    auto &z=ex173[c];
    if(z.send!=phase173.copy() || z.send<0 || z.op.seq!=xseq[c] ||
       v.issued!=v.joined || ow146[c].armed)
        throw std::runtime_error("173 sequence overlap");
    const auto t=stamp();
    check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"173 timeout");
    z.sync+=stamp()-t;
    auto fence=z.op;
    fence.rows=0;
    tp8::submit(qs[c],fence,direct.p[c],xerr[c]);
    auto *words=reinterpret_cast<unsigned*>(direct.p[c][c]);
    auto err=xerr[c];
    unsigned seq=fence.seq, me=unsigned(c);
    // The preceding visited slot has retired on every card before
    // this line can be written again, including when X2 shares it.
    qs[c].single_task([=]{
        for(unsigned d=0;d<8;++d)if(d!=me)
            for(unsigned k=0;k<16;++k)if(words[tags115+16*d+k]!=seq){
                tp8::XchgP8::A bad(words[tp8::poison]);
                if(!bad.exchange(1)){
                    err[0]=d+1;
                    err[2]=tags115+16*d+k+1;
                    err[3]=seq;
                }
                return;
            }
    });
    // All incoming tags were checked on the same in-order list. End this
    // cross-engine handoff before either the proof or the real consumers.
    check115(zeCommandListAppendBarrier(v.compute,nullptr,0,nullptr),"173 consumer barrier");
#ifdef OWN_LAB_APPROX276
    if(half276(16)){
        half276::unpack(qs[c],half276::OA,256,half276::oa_strip,xarena[c]+half276_off+half276::oa_at(unsigned(z.send)),xarena[c]+which173(z.send));
        if(z.h276)half276::unpack(qs[c],half276::OUT,256,half276::out_strip,xarena[c]+half276_off+half276::out_at(0),xarena[c]+xobM);
        z.h276=false;
    }
#endif
    z.send=-1;
    z.count.retire();
}
#endif
