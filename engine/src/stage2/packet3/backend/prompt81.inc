// Four equal prompts over eight physical 256-row tiles. Use a virtual
// position only for group order checks. RoPE, KV and history stay local.
// Keep independent DSpark features across layer-major producer visits.
private:
float *features81[4][TILES]{};
public:
void prompt81(const std::vector<int> *input,const std::vector<int32_t>& map,
              int *first,const std::vector<float> *expected) {
    if(!safe76 || parked76.size()!=4 || active36 || packed78 || mt_n || mt_heads ||
       !o.start70 || !o.q4_tail47 || !o.dr_last || !o.dspark || o.q4_span46!=8 ||
       o.q4_hash37 || o.q4_split36!=4 || o.q4_block!=256 || o.idx_split || o.kv_shard ||
       o.px || o.mt_dsplit || mt_rfuse || mt_eu || o.prt || o.skip39 || o.skip39_check)
        throw std::runtime_error("prompt81 profile");
    for(int u=0;u<4;++u) {
        if(input[u].size()!=2048 || expected[u].size()!=map.size())throw std::runtime_error("prompt81 fixture");
        bind76(u,true,true,2048,input[u].size(),64);
        drain76();
    }
    for(int c=0;c<8;++c) {
        size_t rows=mtba_n()*3*g.h;
        if(features81[0][c] || free_bytes(c)<(1024ull<<20)+3*rows*sizeof(float))
            throw std::runtime_error("prompt81 reserve");
        features81[0][c]=dfeat[c];
        for(int u=1;u<4;++u)features81[u][c]=dalloc<float>(c,rows,false);
        qs[c].wait_and_throw();
        if(free_bytes(c)<(1024ull<<20))throw std::runtime_error("prompt81 low VRAM");
    }
    safe76=false;
    active36=true;
    dr_keep_from=2048-128;
    unsigned heads=0;
    uint64_t before[8]{};
    unsigned capture[4][8]{},inject[4][8]{};
    for(int c=0;c<8;++c)before[c]=stats[c].expert_bytes;
    const auto start=stamp();
    for(int group=0;group<4;++group) {
        virtual81=group*2048;
        split36::schedule(virtual81,[&](split36::Range r) {
            range36=r;
            unsigned u=r.slot/2;
            if(u!=bound76) {
                exchange76(parked76[bound76]);
                exchange76(parked76[u]);
                bound76=u;
                for(int c=0;c<8;++c) {
                    for(auto &s:scm[c]) {
                        s.kv_state=sc[c].kv_state;
                        s.score_state=sc[c].score_state;
                    }
                    dcand_ok[c]=false;dcand_n[c]=0;
                }
                cand_valid=false;
            }
            pos=group*512+(r.slot%2)*256;
            if(r.prefix()) {
                if(long(comp_ids.size())!=pos)throw std::runtime_error("prompt81 history");
                for(long i=pos;i<pos+256;++i)comp_ids.push_back(map.at(input[u][i]));
            } else if(long(comp_ids.size())!=(group+1)*512)throw std::runtime_error("prompt81 prefix");
            for(int c=0;c<8;++c) {
                stats[c].capture47=capture[u][c];stats[c].inject47=inject[u][c];
                dfeat[c]=features81[u][c];
            }
            skip_head=!(r.last() && pos==1792);
            swap36(r.slot);
            int next=decode_block_tp(input[u].data()+pos,256);
            swap36(r.slot);
            for(int c=0;c<8;++c) {
                capture[u][c]=stats[c].capture47;inject[u][c]=stats[c].inject47;
            }
            if(!skip_head) {
                if(heads++!=u || first[u]!=next) throw std::runtime_error("prompt81 first");
                std::vector<float> got(map.size());
                for(int c=0;c<8;++c)qs[c].memcpy(got.data()+tv0[c],tlog[c],size_t(tv1[c]-tv0[c])*4).wait_and_throw();
                if(std::memcmp(got.data(),expected[u].data(),got.size()*4))
                    throw std::runtime_error("prompt81 logits");
            }
            if(r.last())pos+=256;
        },false,true,8,true,true,true);
        std::fprintf(stderr,"span81 group=%d elapsed_ms=%.3f heads=%u\n",group,double(stamp()-start)/1e6,heads);
    }
    if(heads!=4)throw std::runtime_error("prompt81 heads");
    for(int c=0;c<8;++c) {
        dfeat[c]=features81[0][c];
        if(un37[c].groups!=72 || un37[c].resident_groups!=28 ||
           stats[c].expert_bytes-before[c]!=stats[0].expert_bytes-before[0])
            throw std::runtime_error("prompt81 traffic");
        for(unsigned u=0;u<4;++u)if(capture[u][c]!=3 || inject[u][c]!=1 ||
                (u==bound76?pos:parked76[u].position)!=2048)
            throw std::runtime_error("prompt81 incomplete tail");
    }
    virtual81=-1;active36=false;range36={0,0,40};skip_head=false;
    drain76();
    std::fprintf(stderr,"pass81 bytes=%llu\n",(unsigned long long)(stats[0].expert_bytes-before[0]));
}
private:
