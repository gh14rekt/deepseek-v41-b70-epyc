// Q4 TP8 lab. The producer visits retain private FFN inputs. One or more
// readbacks build append-only maps for all four consumers. Only the original exchange
// regions are visible to peers. Slot-local scratch never crosses cards.
struct alignas(64) Union37 {
    struct Slot {
        act_t *xn=nullptr;
        float *prob=nullptr,*pre=nullptr,*post=nullptr,*comb=nullptr;
    } slots[16];
    uint32_t *saved_ids=nullptr,*ids=nullptr,*map=nullptr,*host_ids=nullptr,*host_map=nullptr;
    uint8_t *pool[3]={};
    const uint8_t *hot[3]={};
    sycl::event mapped,ready[3],retired;
    bool previous=false,bound=false,live=false;
    int layer=-1, next=0;
    long base=-1;
    unsigned rows=0;
    union36::Mapping ranks{};
    size_t resident_groups=0;
    size_t batches=0,early_rows=0;
    size_t groups=0,logical_rows=0,copies=0;
} un37[TILES];

void alloc37(int c) {
    if(o.cache62_on && prompt_q4::rows(o.q4_block)!=union36::cold)
        throw std::runtime_error("cache requires full cold pool");
    auto &u=un37[c];
    if (o.tp!=8 || !o.q4_uq || o.prt || o.px || o.idx_split || g.h!=5120 || g.mid!=2304 ||
        mtb_n()!=256 || sizeof(act_t)!=4 || !mx_stage[c])
        throw std::runtime_error("E2b allocation geometry");
    const auto &b=scm[c][0];
    if (o.pipe48) {
        if (!qs[c].is_in_order() || !xqs.at(c).is_in_order() || (o.q4_dpas42 && !o.down85))
            throw std::runtime_error("X3 queues");
        pipe48[c].odd=dalloc<uint32_t>(c,ops41sycl::RUGrp::WORDS);
    }
    u.saved_ids=b.ids;
    u.slots[0]={b.xn,b.prob,b.pre_f,b.post_f,b.comb_f};
#ifndef OWN_LAB_SLOTS157
    for (int s=1;s<o.q4_span46;++s) {
        auto &v=u.slots[s];
        v.xn=dalloc<act_t>(c,mtba_n()*g.h);
        v.prob=dalloc<float>(c,mtba_n()*6);
        v.pre=dalloc<float>(c,mtba_n()*4);
        v.post=dalloc<float>(c,mtba_n()*4);
        v.comb=dalloc<float>(c,mtba_n()*16);
    }
#endif
    const int metadata98=enabled98()?16:o.q4_span46;
    u.ids=dalloc<uint32_t>(c,metadata98*1536);
    u.map=dalloc<uint32_t>(c,metadata98*1536);
    u.host_ids=transfer_buffer<uint32_t>(c,metadata98*1536);
    u.host_map=transfer_buffer<uint32_t>(c,metadata98*1536);
    u.pool[0]=mx_stage[c];
    // After draining the union the native tail gets one contiguous
    // scores/marks window. No peer can access this private allocation.
    if constexpr(cap183::long_enabled){
        u.pool[1]=dalloc<uint8_t>(c,2*union36::cold*cold_bytes);
        u.pool[2]=u.pool[1]+union36::cold*cold_bytes;
    }else for(int k=1;k<3;++k)u.pool[k]=dalloc<uint8_t>(c,union36::cold*cold_bytes);
}

// Main thread only, after joining all workers. The original slot zero
// scratch pointers are restored at the end of every visit.
void bind37(int c,int slot) {
#ifdef OWN_LAB_SLOTS157
    if(!span98.limit || borrowed95.limit || slot<0 || slot>=16 || !un37[c].slots[slot].xn)
        throw std::runtime_error("157 unowned bind");
#endif
    auto &u=un37[c];
    u.bound=!u.bound;
    const auto &v=u.slots[u.bound ? slot : 0];
    auto *ids=u.bound ? u.ids+slot*1536 : u.saved_ids;
    for (int t=0;t<256;++t) {
        auto &b=scm[c][t];
        b.xn=v.xn+size_t(t)*5120;
        b.prob=v.prob+t*6;
        b.pre_f=v.pre+t*4;
        b.post_f=v.post+t*4;
        b.comb_f=v.comb+t*16;
        b.ids=ids+t*6;
    }
}

long virtual81=-1;
void produce37(int c,int L,int slot,const std::string &prefix) {
    auto &u=un37[c];
#ifdef OWN_LAB_X2178
    const long base=virtual81>=0 ? virtual81 : pos178(c)-256*slot;
#else
    const long base=virtual81>=0 ? virtual81 : pos-256*slot;
#endif
#ifdef OWN_LAB_RETAINED168
#ifdef OWN_LAB_SPAN171
    if(split168() && L>=22)hold168[c].t.check171(pre171(span120+1));
#else
    if(split168() && L>=22)hold168[c].t.check(span120+1);
#endif
#endif
    // The resident layers already has all 384 experts on device. Retain the eight
    // raw route lists, but do not touch the previous cold bank's retirement,
    // map, host buffers, counters or copy events.
    if (L<22) {
        if (!o.resident60 || L<first36() || !u.bound || u.live || slot!=u.next ||
#ifdef OWN_LAB_SPAN171
            base<0 || base!=start171(span120) || u.resident_groups!=size_t(span120*(22-first36())+L-first36())
#else
            base<0 || base%(256*o.q4_span46) || u.resident_groups!=size_t(base/(256*o.q4_span46)*(22-first36())+L-first36())
#endif
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_SPAN171
                -layers167(span120)
#else
                -layers167(base/4096)
#endif
#endif
                ||
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_SPAN171
            u.groups!=size_t(span120*18-prior161(span120)) || scm[c][0].ids!=u.ids+slot*1536 ||
#else
            u.groups!=size_t(base/4096*18-prior161(base/4096)) || scm[c][0].ids!=u.ids+slot*1536 ||
#endif
#else
#ifdef OWN_LAB_SPAN171
            u.groups!=size_t(span120*18) || scm[c][0].ids!=u.ids+slot*1536 ||
#else
            u.groups!=size_t(base/(256*o.q4_span46)*18) || scm[c][0].ids!=u.ids+slot*1536 ||
#endif
#endif
            group_run[c].raw || (o.q4_span46!=8 && o.q4_span46!=16 && !(o.start70 && o.q4_span46==1)) || !o.pipe49)
            throw std::runtime_error("resident60 producer order");
        if (!slot) {
            u.base=base;
            u.layer=L;
            const char *names[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
            for (unsigned k=0;k<3;++k) {
                const auto name=prefix+names[k];
                const auto &e=we(name);
                const auto &dp=wgt[c].at(name);
                if (!dp.p || dp.packed || dp.bank || e.experts!=384 || e.type!=iq3::Type::MXFP4 ||
                    e.cols!=(k==2?2304:5120) || e.rows!=(k==2?5120:2304) ||
                    dp.nrows!=(k==2?640:288) || dp.r0!=unsigned(c)*dp.nrows)
                    throw std::runtime_error("resident60 invalid projection "+name);
                u.hot[k]=static_cast<const uint8_t *>(dp.p);
            }
        }
        if (u.base!=base || u.layer!=L) throw std::runtime_error("resident60 mixed slots");
#ifdef OWN_LAB_SPAN171
        if (++u.next==width171()) { u.live=true; ++u.resident_groups; }
#else
        if (++u.next==o.q4_span46) { u.live=true; ++u.resident_groups; }
#endif
        return;
    }
#ifdef OWN_LAB_BAND166
    const int first_live=int(first166(L));
#else
    constexpr int first_live=0;
#endif
#ifdef OWN_LAB_SPAN171
    if (!u.bound || u.live || slot!=u.next+first_live || base<0 || base!=start171(span120) ||
#else
    if (!u.bound || u.live || slot!=u.next+first_live || base<0 || base%(256*o.q4_span46) ||
#endif
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_SPAN171
        u.groups!=size_t(span120*18-prior161(span120)+L-22) || L<22 || L>=40 ||
#else
        u.groups!=size_t(base/4096*18-prior161(base/4096)+L-22) || L<22 || L>=40 ||
#endif
#else
#ifdef OWN_LAB_SPAN171
        u.groups!=size_t(span120*(o.q4_tail47?18:15)+L-22) || L<22 || L>=(o.q4_tail47?40:37) ||
#else
        u.groups!=size_t(base/(256*o.q4_span46)*(o.q4_tail47?18:15)+L-22) || L<22 || L>=(o.q4_tail47?40:37) ||
#endif
#endif
        scm[c][0].ids!=u.ids+slot*1536 || group_run[c].raw)
        throw std::runtime_error("E2b route producer order");
    ++u.next;
    const unsigned batch=o.q4_batch44;
    if((slot+1)%batch)return;
    const unsigned first_slot=slot+1-batch;
    const unsigned start_id=first_slot*1536;
    const unsigned count_id=batch*1536;
    const bool reset=first_slot==unsigned(first_live);
#ifdef OWN_LAB_BAND166
    if(first_slot<unsigned(first_live) || (first_live && batch!=1))
        throw std::runtime_error("166 producer offset");
    if(reset)++edges166[c].reset;
#endif
    if(!reset && (u.base!=base || u.layer!=L))throw std::runtime_error("E2b partial layer");
    if(reset){u.base=base;u.layer=L;u.rows=0;}
    const unsigned old=u.rows;
    auto &v=stats[c];
    const auto start=stamp();
    const auto len=count_id*sizeof(uint32_t);
    auto readback=qs[c].memcpy(u.host_ids+start_id,u.ids+start_id,len);
    readback.wait_and_throw();
    ++v.route_reads;
    const auto begin=stamp();
    v.route+=begin-start;
    rusage before{};
    getrusage(RUSAGE_THREAD,&before);
    auto &m=u.ranks;
    union36::append(m,fixed,L,{u.host_ids+start_id,count_id},reset,o.q4_tail47);
    if(m.rows<old)throw std::runtime_error("E2b lost bank ranks");
    const unsigned added=m.rows-old;
    if (m.rows>union36::cold)throw std::runtime_error("E2b union width");
    for(unsigned i=start_id;i<start_id+count_id;++i) {
        const auto e=u.host_ids[i];
        const int idx=m.index[e];
        if(idx<0 || unsigned(idx)>=fixed.active()+m.rows ||
           (unsigned(idx)>=fixed.active() && m.source[idx-fixed.active()]!=e))
            throw std::runtime_error("E2b invalid slot map");
        u.host_map[i]=unsigned(idx);
    }
    auto &q=upqs[c];
    // Map published even for an all-hot union. The previous retirement
    // includes all three last-slot readers, also covered by the readback.
    // Include tail readers of mx_stage after layer 36 in the explicit edge.
    if(u.previous)(void)q.ext_oneapi_submit_barrier({u.retired,readback});
    else (void)q.ext_oneapi_submit_barrier({readback});
    // Disjoint slices keep prior map transfers immutable. The in-order
    // queue puts this map after earlier transfers but before this gate.
    if(!q.is_in_order())throw std::runtime_error("E2b needs ordered copies");
    u.mapped=q.memcpy(u.map+start_id,u.host_map+start_id,len);
    const char *names[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
    for (unsigned k=0;k<3;++k) {
        const auto name=prefix+names[k];
        const auto &e=we(name);
        const auto &dp=wgt[c].at(name);
        if (!dp.p || dp.packed || dp.bank!=&fixed.banks[L] || !e.ptr || e.experts!=384 ||
            e.type!=iq3::Type::MXFP4 || e.cols!=(k==2?2304:5120) || e.rows!=(k==2?5120:2304) ||
            dp.nrows!=(k==2?640:288) || dp.r0!=unsigned(c)*dp.nrows)
            throw std::runtime_error("E2b projection geometry");
        u.hot[k]=static_cast<const uint8_t *>(dp.p);
        const auto &table=mx_cold[c].at(e.ptr);
        if(!m.rows)u.ready[k]=sycl::event{};
        unsigned count=old;
        for(unsigned j=0;j<m.copies;++j) {
            const auto &r=m.runs[j];
            if(!r.count || r.dst!=count || r.dst+r.count>m.rows || r.src+r.count>union36::cold)
                throw std::runtime_error("E2b invalid span");
            const auto *src=table.row[m.source[r.dst]];
            if(!src)throw std::runtime_error("E2b missing row");
            for(unsigned i=1;i<r.count;++i)
                if(table.row[m.source[r.dst+i]]!=src+i*cold_bytes)
                    throw std::runtime_error("E2b discontiguous span");
            u.ready[k]=q.memcpy(u.pool[k]+r.dst*cold_bytes,src,r.count*cold_bytes);
            ++v.chunks[k];
            ++u.copies;
            count+=r.count;
        }
        if(count!=m.rows)throw std::runtime_error("E2b incomplete spans");
        v.chunk_bytes[k]+=added*cold_bytes;
        v.expert_bytes+=added*cold_bytes;
        mx_staged_bytes[c]+=added*cold_bytes;
    }
    u.rows=m.rows;
    u.logical_rows+=added;
    ++u.batches;
#ifdef OWN_LAB_SPAN171
    if(slot+1!=width171())u.early_rows+=added;
#else
    if(slot+1!=o.q4_span46)u.early_rows+=added;
#endif
    else {u.live=true;++u.groups;}
    record_mx_stage(c,stamp()-begin,before);
}

void projection37(int c,int L,int slot,unsigned k,const float *x,float *out,bool ahead=false) {
    auto &u=un37[c];
    auto &z=pipe48[c];
    auto &run=ahead ? z.next : group_run[c];
#ifdef OWN_LAB_SPAN171
    if (ahead && (!o.pipe48 || !z.launched || k>=2 || slot!=range36.slot+1 || slot>=width171()))
#else
    if (ahead && (!o.pipe48 || !z.launched || k>=2 || slot!=range36.slot+1 || slot>=o.q4_span46))
#endif
        throw std::runtime_error("X3 lookahead order");
    const int current=slot-int(ahead);
#ifdef OWN_LAB_BAND166
    const int first_live=int(first166(L));
#else
    constexpr int first_live=0;
#endif
    if (!u.bound || !u.live || k>2 || run.calls!=k || run.slots!=1536 ||
        run.raw!=u.ids+slot*1536 || u.layer!=L || (virtual81>=0 ? u.base!=virtual81 : u.base+256*current!=pos) ||
#ifdef OWN_LAB_SPAN171
        current<first_live || u.next!=width171()+current-2*first_live || !u.hot[k] || !u.pool[k] || !x || !out)
#else
        current<first_live || u.next!=o.q4_span46+current-2*first_live || !u.hot[k] || !u.pool[k] || !x || !out)
#endif
        throw std::runtime_error("E2b projection order");
    const bool resident=L<22;
    if (resident && (!o.resident60 || L<first36() || (o.q4_dpas42 && !o.down85)))
        throw std::runtime_error("resident60 projection bounds");
    if (!resident && slot==first_live) {
#ifdef OWN_LAB_BAND166
#ifdef OWN_LAB_SPAN171
        if(!u.rows || ahead || u.next!=width171()-first_live)
#else
        if(!u.rows || ahead || u.next!=o.q4_span46-first_live)
#endif
            throw std::runtime_error("166 missing first projection");
        auto &v=edges166[c];
        if(v.consumed!=3*(u.groups-1)+k)
            throw std::runtime_error("166 first slot order");
        ++v.consumed;
        if(!k)++v.map;
        ++v.ready;
#endif
        if(!k)(void)qs[c].ext_oneapi_submit_barrier({u.mapped});
        if(u.rows)(void)qs[c].ext_oneapi_submit_barrier({u.ready[k]});
    }
    const bool down=k==2;
    q4group::RoutedMXFP4G2<8,true,2> gk{
        down?640u:288u,down?2304u:5120u,6u,down?7u*2304u:5120u,down};
    if (resident) {
        gk.nexp=384;
        gk.hot=0;
        gk.cold=nullptr;
        gk.map=nullptr;
    } else {
        gk.hot=fixed.active();
        gk.nexp=gk.hot+u.rows;
        gk.cold=u.pool[k];
        gk.map=u.map+slot*1536;
    }
    if (o.q4_dpas42 && (!down || o.down85))
        project42(c,run,(o.pipe48 && (slot&1)) ? z.odd : egrp[c],down,u.hot[k],x,gk.map,out,gk.cold,gk.hot,gk.nexp);
    else
        launch_rows<0>(c,1536u*gk.rows/2,1024,gk,u.hot[k],x,static_cast<const uint32_t *>(
            o.pipe48 && (slot&1) ? z.odd : egrp[c]),out);
    ++run.calls;
    ++stats[c].grouped_calls;
    if (!o.q4_dpas42 || (down && !o.down85)) ++stats[c].tiled_calls;
    if (!resident) ++stats[c].projections;
#ifdef OWN_LAB_SPAN171
    if (down && ++u.next==2*(width171()-first_live)) {
#else
    if (down && ++u.next==2*(o.q4_span46-first_live)) {
#endif
        if (!resident) {
            u.retired=qs[c].ext_oneapi_submit_barrier();
#ifdef OWN_LAB_BAND166
#ifdef OWN_LAB_SPAN171
            if(slot!=width171()-1 || ++edges166[c].retired!=u.groups)
#else
            if(slot!=o.q4_span46-1 || ++edges166[c].retired!=u.groups)
#endif
                throw std::runtime_error("166 retirement");
#endif
            u.previous=true;
        }
        u.next=0;
        u.live=false;
    }
}

// Debug builds of the first 1024 positions only, excluded from speed reports.
// X4 has assembled identical rows on every card. Read one full local copy.
void check37(int c,int layer,long offset,const act_t *ob) {
    if (c || offset>=1024 || layer<22 || layer>=37 || mt_heads || mt_n!=256) return;
    if (offset<0 || offset%256 || g.h!=5120 || sizeof(act_t)!=4)
        throw std::runtime_error("E2b diagnostic shape");
    std::vector<uint64_t> data(256*5120/2);
    qs[c].memcpy(data.data(),ob,data.size()*8).wait_and_throw();
    uint64_t hash=14695981039346656037ULL;
    for (auto v:data)hash=(hash^v)*1099511628211ULL;
    std::fprintf(stderr,"hash37 layer=%d pos=%ld digest=%016llx\n",
                 layer,offset,static_cast<unsigned long long>(hash));
}
