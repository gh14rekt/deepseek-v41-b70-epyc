// Contiguous equal-width segments. Commit independently after validating
// each prefix against target predictions. Carry buffers need one extra row
// per segment. They remain disjoint even for rejected speculative tails.
private:
unsigned owner79[4]{0,1,2,3};
void offset79(int c,std::ptrdiff_t n) {
    for(int j=0;j<3;++j) {
        pkv[c][j]+=n;
        psc[c][j]+=n;
    }
}
void inject79(int c) {
    if(!o.dspark || px_tok || MtN::half || !mt_heads) throw std::runtime_error("spec79 injection");
    MtN::half=stride79;
    for(int i=0,u=0;i<packed78;i+=stride79,++u) {
        auto &s=parked76[owner79[u]];
        if(owner79[u]!=bound76)std::swap(dring[c],s.dr[c]);
        dr_inject(c,stride79,position78[i],true,i);
        if(owner79[u]!=bound76)std::swap(dring[c],s.dr[c]);
    }
    MtN::half=0;
    twait(c);
}
public:
bool grouped86=false, partial86=false;
#ifdef OWN_LAB_SAMPLE231
private:
// Every rank owns a disjoint vocabulary interval. Wait for all asynchronous
// copies (including on failure) before reusing or freeing the host storage.
// Only sampled owners read back logits, and no extra memory is allocated on GPU.
std::vector<float> staging231, target231;
void fetch231(bool single, unsigned first, unsigned rows) {
    if (!rows || rows>8 || first+rows>MTX || (single && (first || rows!=1)) ||
        o.tp!=8 || g.vocab!=129280)
        throw std::runtime_error("231 row shape");
    const size_t vocab=g.vocab;
    staging231.resize(rows*vocab);
    target231.resize(rows*vocab);
    for (int c=0;c<8;++c) {
        if (tv0[c]!=(c?tv1[c-1]:0) || tv1[c]<=tv0[c] || tv1[c]>g.vocab ||
            (c==7 && tv1[c]!=g.vocab))
            throw std::runtime_error("231 target partition");
    }
    try {
        for(int c=0;c<8;++c) {
            const size_t cols=tv1[c]-tv0[c];
            const float *from=single ? tlog[c] : tlogm[c]+first*cols;
            qs[c].memcpy(staging231.data()+size_t(tv0[c])*rows,from,cols*rows*sizeof(float));
        }
        for(int c=0;c<8;++c) {
            qs[c].wait_and_throw();
            const size_t cols=tv1[c]-tv0[c];
            const float *base=staging231.data()+size_t(tv0[c])*rows;
            for(unsigned j=0;j<rows;++j)
                std::copy_n(base+j*cols,cols,target231.data()+j*vocab+tv0[c]);
        }
    } catch (...) {
        for(int c=0;c<8;++c) try { qs[c].wait(); } catch (...) {}
        throw;
    }
}
public:
int prompt231(sample231::Stream &sampler, int verifier_rows, int greedy) {
    if(!safe76 || !sampler.enabled() || verifier_rows<0 || verifier_rows>8)
        throw std::runtime_error("231 prompt fence");
    // Aligned/retired wide prompts and CK1 produce a single head. A forced
    // tail uses the last of the checked rows, not the last full block's head.
    const bool single=!verifier_rows || (verifier_rows==1 && ck1 && o.dev_index);
    fetch231(single,single?0:verifier_rows-1,1);
    return sampler.sample(target231.data(),g.vocab,greedy);
}
#endif
struct Round79 {
    int32_t tokens[8]{}, predictions[8]{};
    float confidence[8]{};
    int keep[4]{};
    int verified_width=0;
    uint64_t bytes=0, bypass=0, draft_ns=0;
};
Round79 spec79(int n,int width,const int *anchors,const std::vector<int32_t>& map,int eos,const unsigned *owners=nullptr,const int *limits=nullptr,bool solo57=false
#ifdef OWN_LAB_SAMPLE231
    ,sample231::Stream *const *streams=nullptr
#endif
#ifdef OWN_LAB_COPY277
    ,copy277::Draft *draft277=nullptr
#endif
    ) {
    if(solo57 && (n!=1 || width!=8 || !limits || !o.live66))
        throw std::runtime_error("invalid solo57 shape");
    if(!safe76 || !o.dspark || (n<1 || n>4) || n>int(parked76.size()) ||
       (width!=2 && width!=4 && !(n==1 && (width==6 || width==8))) || n*width>8 || n*(width+1)>MTX+1 ||
       active36 || packed78 || mt_n || mt_heads || dr_step || ixr_on || rwin ||
       !o.cache62_on || !mt_small || !o.head || o.dev_index_check || o.mt_dsplit ||
       !eng_ahead.empty() || eng_anchor_asked)throw std::runtime_error("spec79 profile");
    unsigned seen=0;
    for(int u=0;u<n;++u) {
        unsigned owner=owners?owners[u]:(n==1?bound76:unsigned(u));
        if(owner>=parked76.size() || (seen & (1u<<owner)) || (limits && limits[u]<1))
            throw std::runtime_error("spec79 duplicate or invalid owner");
        seen|=1u<<owner;
        owner79[u]=owner;
    }
    Round79 r;
    const auto tick86=stamp();
    if(grouped86 && n>1) {
        if(n*DR_BLOCK>MTX || n*(width-1)>7 || dvn[0] || vpos0>=0)
            throw std::runtime_error("grouped86 unsupported shape");
        bind76(owner79[n-1],false,false,2048);
        for(int u=0;u<n;++u) {
            unsigned owner=owner79[u];
            const auto &slot=parked76[owner];
            start86[u]=owner==bound76?pos:slot.position;
            auto size=owner==bound76?comp_ids.size():slot.ids.size();
            if(unsigned(anchors[u])>=map.size() || anchors[u]==eos ||
               start86[u]+8>long(capacity83(owner)) || long(size)!=start86[u])
                throw std::runtime_error("grouped86 anchor");
            dr_toks[u*DR_BLOCK]=anchors[u];
            for(int j=1;j<DR_BLOCK;++j)dr_toks[u*DR_BLOCK+j]=DR_MASK;
        }
        count86=n;
        mt_n=n*DR_BLOCK;
        dr_rows=width-1;
        mt_toks=dr_toks;
        dr_step=true;
        tp_abort=false;
        tp_go();
        tp_join();
        count86=1;
        mt_n=0;
        dr_step=false;
        if(!tp_err.empty()) throw std::runtime_error("grouped86 "+tp_err);
        drain76();
        for(int u=0;u<n;++u) {
            r.tokens[u*width]=anchors[u];
            for(int j=1;j<width;++j) {
                int a=u*(width-1)+j;
                r.tokens[u*width+j]=h_dprev[a];
                r.confidence[u*width+j]=h_dconf[a-1];
            }
        }
    } else for(int u=0;u<n;++u) {
        bind76(owner79[u],false,false,2048);
        int i=u*width;
        int32_t raw[8]{};
        float score[8]{};
        if(unsigned(anchors[u])>=map.size() || anchors[u]==eos ||
           pos+8>long(capacity83(owner79[u])) || long(comp_ids.size())!=pos)throw std::runtime_error("spec79 anchor");
        // Choose the target shape before writing history, verifying or committing.
        int guesses=solo57 && limits[0]<7 ? 5 : width-1;
#ifdef OWN_LAB_MODES108
        if(solo57 && lab108() && depth108==5)guesses=5;
#endif
#ifdef OWN_LAB_COPY277
        // The copy needs a full block. The anchor check above leaves room for it, the solo arenas also bound it below.
        if(!solo57 || limits[0]<copy277::width)draft277=nullptr;
        if(draft277 && copy277::take(*draft277,false))draft277->used=true;
        else
#endif
        draft_tp(anchors[u],raw,guesses,score);
        if(solo57)width=guesses==5 ? 6 : solo_width88(score,limits[0]);
#ifdef OWN_LAB_MODES108
        if(solo57 && lab108() && depth108){
            width=6;
            if(depth108==7 && limits[0]>=7){
                bool valid=true;
                for(int j=0;j<6;++j)valid=valid && score[j]>=0.f && score[j]<=1.f;
                if(valid)width=8;
            }
        }
#endif
#ifdef OWN_LAB_DRAFT128
#ifdef OWN_LAB_SHORT138
#ifdef OWN_LAB_BORROW217
        if(width217) {
            if(!solo57 || owner79[0] || borrowed95.limit || request115)
                throw std::runtime_error("217 adaptive owner");
            width=narrow138(width,score,serve184::fast);
            width=serve184::bounded185(width,pos,cap183::large(arena83.get(0).limit)?cap183::whole:cap183::lease);
        }
#endif
        if(solo57 && borrowed95.limit && lab108()){
            width=narrow138(width,score,request115);
#ifdef OWN_LAB_SERVE184
            width=serve184::bounded185(width,pos,cap183::large(borrowed95.limit)?cap183::whole:cap183::lease);
#endif
        }
#else
        if(solo57 && lab108())width=narrow128(width,score,request115);
#endif
#endif
#ifdef OWN_LAB_COPY277
        if(draft277) {
            auto &d=*draft277;
            d.asked=!d.used;
            if(d.asked) {
                d.dwidth=width;
                std::copy_n(raw,copy277::rows,d.guess);
                std::copy_n(score,copy277::rows,d.score);
                while(d.match && d.agree<guesses && d.copy[d.agree]==raw[d.agree])++d.agree;
                d.used=copy277::take(d,true);
            }
            if(d.used) {
                width=copy277::width;
#ifdef OWN_LAB_SERVE184
                unsigned limit277=lab108() ? borrowed95.limit : 0;
#ifdef OWN_LAB_BORROW217
                if(width217)limit277=arena83.get(0).limit;
#endif
                if(limit277)width=serve184::bounded185(width,pos,cap183::large(limit277)?cap183::whole:cap183::lease);
#endif
                std::copy_n(d.copy,copy277::rows,raw);
                std::fill_n(score,copy277::rows,1.f);
            }
        }
#endif
        r.tokens[i]=anchors[u];
        for(int j=1;j<width;++j) {
            r.tokens[i+j]=raw[j-1];
            r.confidence[i+j]=score[j-1];
        }
        drain76();
    }
    r.verified_width=width;
    r.draft_ns=stamp()-tick86;
    uint64_t before[8]{}, bypass[8]{}, reads[8]{};
    for(int c=0;c<8;++c) {
        before[c]=stats[c].expert_bytes;
        bypass[c]=decode62[c].bypass;
        reads[c]=stats[c].route_reads;
    }
    safe76=false;
    for(int u=0;u<n;++u) {
        bool bound=owner79[u]==bound76;
        auto &ids=bound?comp_ids:parked76[owner79[u]].ids;
        long p=bound?pos:parked76[owner79[u]].position;
        for(int j=0;j<width;++j) {
            int i=u*width+j;
            history78[i]=&ids;
            position78[i]=p+j;
            ids.push_back(map.at(r.tokens[i]));
        }
    }
    if(n>1) {
        stride79=width;
        packed78=n*width;
    }
#ifdef OWN_LAB_ROWS250
    {
        // Only the single owner target. Keep the packed, draft and prefill paths intact.
        struct Guard250 {
            std::atomic<unsigned>& scope;
            bool active;
            ~Guard250(){if(active)scope.store(0,std::memory_order_relaxed);}
        } guard{verify250,n==1 && enable250};
        if(guard.active)verify250.store(width,std::memory_order_relaxed);
#endif
    decode_verify_tp(r.tokens,n*width,r.predictions);
#ifdef OWN_LAB_ROWS250
    }
#endif
    packed78=0;
    stride79=1;
    for(int u=0;u<n;++u) {
        int base=u*width;
#ifdef OWN_LAB_SAMPLE231
        auto *sampler=streams ? streams[u] : nullptr;
        if(sampler) fetch231(false,base,width);
#endif
        for(int j=0;j<width;++j) {
            int i=base+j;
#ifdef OWN_LAB_SAMPLE231
            // A draft token can be kept only if the independent target draw
            // agrees. The first disagreement is emitted as the next anchor.
            // Never draw from a row conditioned on a rejected token.
            if(sampler) {
                const float *row=target231.data()+size_t(j)*g.vocab;
                r.predictions[i]=sampler->sample(row,g.vocab,r.predictions[i]);
            }
#endif
            auto id=r.predictions[i];
            if(unsigned(id)>=map.size())throw std::runtime_error("spec79 invalid target");
            ++r.keep[u];
            if(id==eos || (limits && j+1==limits[u]) || j+1==width || id!=r.tokens[i+1])break;
        }
        int k=r.keep[u];
        if(n==1) {
            commit_block(k);
            comp_ids.resize(pos);
            break;
        }
        // Every rank is joined. Temporarily bind the owner's state for
        // commit_pending. Do not clear the remaining owners' mlen rows.
        bool parked=owner79[u]!=bound76;
        if(parked)exchange76(parked76[owner79[u]]);
        if(pos!=position78[base])throw std::runtime_error("spec79 commit position");
        pend_p0=pos;
        pend_n=k;
        pend_state=k<width && ((pos+k-1)%2==0);
        const auto delta=std::ptrdiff_t(base+u)*g.hd;
        for(int c=0;c<8;++c) {
            for(int j=0;j<4;++j) {
                tlen[c][j]=mlen[c][j][base+k-1];
                if(tlen[c][j]!=tlen[0][j])throw std::runtime_error("spec79 KV mismatch");
            }
            pend[c]=true;
            offset79(c,delta);
            commit_pending(c);
            offset79(c,-delta);
        }
        pos+=k;
        comp_ids.resize(pos);
        if(parked)exchange76(parked76[owner79[u]]);
    }
    vpos0=-1;
    if(n>1) { pend_p0=0;pend_n=0;pend_state=false; }
    drain76();
    for(auto &p:history78)p=nullptr;
    for(int c=0;c<8;++c) {
        auto bytes=stats[c].expert_bytes-before[c],skip=decode62[c].bypass-bypass[c];
        if(stats[c].route_reads-reads[c]!=18 || (c && (r.bytes!=bytes || r.bypass!=skip)))
            throw std::runtime_error("spec79 traffic");
        r.bytes=bytes;r.bypass=skip;
    }
    return r;
}
private:
