// Q4 TP8 only. One owner thread. Work ends at a joined, committed
// boundary. The peer arenas, ticket counters and weight cache stay global.
private:
struct Sequence76 {
    long position=0, lengths[TILES][4]{};
    std::vector<int64_t> ids;
    uint16_t *kv[TILES][4]{}, *ik[TILES][4]{}, *win[TILES][40]{}, *dr[TILES][DR_STAGES]{};
    float *key[TILES]{}, *score[TILES]{};
    act_t *stream[TILES]{};
};
std::vector<Sequence76> parked76;
unsigned bound76=0;
bool safe76=false;

void exchange76(Sequence76 &s) {
    using std::swap;
    swap(pos,s.position);
    swap(comp_ids,s.ids);
    swap(tlen,s.lengths);
    swap(ckv_mirror,s.kv);
    swap(ik_mirror,s.ik);
    swap(ring,s.win);
    swap(dring,s.dr);
    swap(streams,s.stream);
    for(int c=0;c<8;++c) {
        swap(sc[c].kv_state,s.key[c]);
        swap(sc[c].score_state,s.score[c]);
    }
}

public:
void init76(unsigned users,bool pool=false) {
    if(!parked76.empty() || !users || users>4 || pos || !comp_ids.empty() ||
       o.tp!=8 || !o.dev_index || o.kv_shard || o.idx_split || o.px || rwin ||
       o.q4_span46!=8 || o.q4_batch44!=1 || !o.start70 || !o.mixed72 ||
       !o.live66 || !o.cache63_on || !o.dspark || o.trace48 || (max_seq>20736 && !(pool && (max_seq==67584 || max_seq==131584 || max_seq==526336) && users==4 && std::getenv("OWN_LIVE86"))))
        throw std::runtime_error("unsupported slots76 profile");
    pooled83=pool;
    if(pool) {
        arena83=kv83::Pool(max_seq==131584 ? 4u*131584u : max_seq);
        for(int c=0;c<8;++c)for(int j=0;j<4;++j) {
            keys83[c][j]=ckv_mirror[c][j];indexes83[c][j]=ik_mirror[c][j];
            if(!keys83[c][j] || !indexes83[c][j])throw std::runtime_error("KV pool base");
        }
    }
    parked76.resize(users);
    for(int c=0;c<8;++c) {
        const size_t hd=g.hd;
        size_t available=free_bytes(c);
        const size_t per=(pool ? 0 : 3200ull*max_seq)+43*(128+MTX)*hd*2+(2u<<20);
        if(available==SIZE_MAX || available<(users-1)*per+(1024ull<<20))
            throw std::runtime_error("slots76 VRAM reserve");
        for(unsigned i=1;i<users;++i) {
            auto &s=parked76[i];
            if(!pool)for(int j=0;j<4;++j) {
                size_t rows=(j==3?max_seq:max_seq/2)+2;
                s.kv[c][j]=dalloc<uint16_t>(c,rows*hd);
                s.ik[c][j]=dalloc<uint16_t>(c,rows*128);
            }
            for(auto &p:s.win[c]) p=dalloc<uint16_t>(c,(128+MTX)*hd);
            for(auto &p:s.dr[c]) p=dalloc<uint16_t>(c,(DR_WIN+MTX)*hd);
            s.stream[c]=dalloc<act_t>(c,4*g.h);
            s.key[c]=dalloc<float>(c,8*hd);
            s.score[c]=dalloc<float>(c,8*hd);
        }
        qs[c].wait_and_throw();
        size_t left=free_bytes(c);
        if(left==SIZE_MAX || left<(1024ull<<20)) throw std::runtime_error("slots76 low free");
        std::fprintf(stderr,"slots76 rank=%d users=%u free_mib=%zu\n",c,users,left>>20);
    }
    safe76=true;
}

// Scratch (including compressor staging, mlen, draft features and logits)
// is fully consumed before return. No bind after a failed fence.
void drain76() {
    if(safe76 || mt_n || mt_heads || dr_step || active36 || vpos0>=0 || tp_abort ||
       !tp_err.empty() || comp_ids.size()!=size_t(pos))
        throw std::runtime_error("slots76 incomplete step");
    for(int c=0;c<8;++c) commit_pending(c);
    for(auto *queues:{&qs,&upqs,&xqs,&cqs,&pfq})
        for(auto &q:*queues) q.wait_and_throw();
    for(int c=0;c<8;++c) {
        const auto &u=un37[c];
        const auto &z=pipe48[c];
        if(pend[c] || u.bound || u.live || u.next || z.armed || z.launched || z.next.raw ||
           z.shared_x || z.x4 || z.layer!=-1 || xseq[c]!=xseq[0] || xerr[c][0] || xerr[c][1] ||
           xerr[c][2] || stats[c].issued48!=stats[c].consumed48 ||
           stats[c].issued49!=stats[c].consumed49)
            throw std::runtime_error("slots76 unsafe handoff");
        for(int j=0;j<4;++j) if(tlen[c][j]!=tlen[0][j]) throw std::runtime_error("slots76 KV skew");
    }
    pend_p0=0; pend_n=0; pend_state=false;
    mt_toks=nullptr;
    dr_keep_from=-1;
    eng_ahead.clear();
    safe76=true;
}

void bind76(unsigned user,bool fresh,bool prefill,unsigned quantum,unsigned input=0,unsigned output=0) {
    if(borrowed95.limit && (prefill || fresh || user!=borrowed95.owner || !arena83.holds(borrowed95)))
        throw std::runtime_error("cache95 unsafe rebind");
    if(!safe76 || user>=parked76.size() || (fresh && !prefill) ||
       (span98.limit ? (quantum!=4096 || user || !prefill || !arena83.holds(span98)) :
          (quantum!=2048 && quantum!=256)))
        throw std::runtime_error("slots76 bad bind");
    safe76=false;
    if(user!=bound76) {
        exchange76(parked76[bound76]);
        exchange76(parked76[user]);
        bound76=user;
        for(int c=0;c<8;++c) {
            for(auto &s:scm[c]) {
                s.kv_state=sc[c].kv_state;
                s.score_state=sc[c].score_state;
            }
            sc_keep[c]=sc[c];
            streams_keep[c]=streams[c];
            dcand_ok[c]=false;
            dcand_n[c]=0;
        }
        cand_valid=false;
        std::memset(mlen,0,sizeof mlen);
    }
    if(pooled83 && fresh)assign83(user,input,output);
    if(pooled83 && !arena83.get(user).limit)throw std::runtime_error("missing KV lease");
    if(pooled83) {
        const auto lease=arena83.get(user);
        for(int c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
            const auto row=kv83::Pool::row(lease.begin,j);
            if(ckv_mirror[c][j]!=keys83[c][j]+row*g.hd || ik_mirror[c][j]!=indexes83[c][j]+row*128)
                throw std::runtime_error("invalid KV owner binding");
        }
    }
    if(fresh) reset_sequence();
#ifdef OWN_LAB_CONE164
#ifdef OWN_LAB_CAP183
    // The first span of an append enters over a live sequence.
    if(prefill && span98.limit)fresh164(fresh || (serve184::active(request115).joined && pos==base262() && !span120));
#else
    if(prefill)fresh164(fresh);
#endif
#endif

#ifdef OWN_LAB_SPAN171
#ifdef OWN_LAB_CAP183
    if(comp_ids.size()!=size_t(pos) || (prefill && span98.limit && (quantum!=4096 || pos%256 || grid171().cursor(pos)!=int(span120))))
#else
    if(comp_ids.size()!=size_t(pos) || (prefill && (quantum!=4096 || pos%256 || grid171().cursor(pos)!=int(span120))))
#endif
#else
    if(comp_ids.size()!=size_t(pos) || (prefill && pos%quantum))
#endif
        throw std::runtime_error("slots76 history mismatch");
    o.q4_span46=quantum/256; // full eight-slot scratch was allocated at load
    for(int c=0;c<8;++c) {
        if(decode62[c].ready==prefill) switch62(c,!prefill);
#ifdef OWN_LAB_CAP183
        if(prefill && span98.limit) {
#else
        if(prefill) {
#endif
            // Visit-order invariants are relative to the bound sequence.
            auto &u=un37[c];
#ifdef OWN_LAB_SPAN171
            u.groups=size_t(span120)*18;
#else
            u.groups=size_t(pos/quantum)*18;
#endif
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_SPAN171
            if(pos && Shape161::trim(request115))u.groups-=prior161(span120);
#else
            if(pos && Shape161::trim(request115))u.groups-=prior161(pos/quantum);
#endif
#endif
#ifdef OWN_LAB_SPAN171
            u.resident_groups=size_t(span120)*(22-first36());
#else
            u.resident_groups=size_t(pos/quantum)*(22-first36());
#endif
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_SPAN171
            u.resident_groups-=layers167(span120);
#else
            u.resident_groups-=layers167(pos/quantum);
#endif
#endif
            stats[c].capture47=stats[c].inject47=0;
        }
    }
}

std::vector<float> logits76() {
    if(!safe76) throw std::runtime_error("slots76 logits before fence");
    std::vector<float> v(g.vocab);
    for(int c=0;c<8;++c)
        qs[c].memcpy(v.data()+tv0[c],tlog[c],size_t(tv1[c]-tv0[c])*4).wait_and_throw();
    return v;
}
void finish76() {
    if(!safe76) throw std::runtime_error("slots76 incomplete");
    verify_direct("slots76");
}
private:
