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
struct Round79 {
    int32_t tokens[8]{}, predictions[8]{};
    float confidence[8]{};
    int keep[4]{};
    int verified_width=0;
    uint64_t bytes=0, bypass=0, draft_ns=0;
};
Round79 spec79(int n,int width,const int *anchors,const std::vector<int32_t>& map,int eos,const unsigned *owners=nullptr,const int *limits=nullptr,bool solo57=false) {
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
        if(solo57 && borrowed95.limit && lab108()){
            width=narrow138(width,score,request115);
#ifdef OWN_LAB_SERVE184
            width=serve184::bounded185(width,pos);
#endif
        }
#else
        if(solo57 && lab108())width=narrow128(width,score,request115);
#endif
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
    decode_verify_tp(r.tokens,n*width,r.predictions);
    packed78=0;
    stride79=1;
    for(int u=0;u<n;++u) {
        int base=u*width;
        for(int j=0;j<width;++j) {
            int i=base+j;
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
