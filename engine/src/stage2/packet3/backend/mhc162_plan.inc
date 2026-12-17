// Decode-only: all TP8 ranks keep all norms and carry 24 floats per owner
// in the existing attention output and routed activation exchanges.
struct alignas(64) Mhc162 {
    static bool proof(long r){ return r==1070; }
#ifdef OWN_LAB_MATRIX165
    static bool enabled(long r){ return matrix165::accelerated(r); }
#else
    static bool enabled(long r){ return proof(r) || r==1040 || r==1050; }
#endif
    static bool width(unsigned m){return m==4 || m==6 || m==8;}
    unsigned phase=0, layer=0, m=0, last=0;
    unsigned rounds[3]{}, norms=0, local=0, sends=0, keeps=0, checks=0;
    bool ff=false;
    void start(int c, int L, unsigned w, bool f) {
        if(c<0 || c>=8 || !width(w) || phase || layer!=unsigned(L) || f!=ff ||
           (m && m!=w))throw std::runtime_error("162 norm order");
        if(!m){ m=w; ++rounds[w/2-2]; }
        ++norms;
        local+=unsigned(c)<m;
        phase=1;
    }
    void finish(bool f) {
        if(phase!=1 || f!=ff)throw std::runtime_error("162 finish order");
        phase=2;
    }
    void arm(bool f) {
        if(phase!=2 || f!=ff)throw std::runtime_error("162 arm order");
        phase=3;
    }
    void send(bool f,unsigned id) {
        if(phase!=3 || f!=ff || !id || id<=last)
            throw std::runtime_error("162 peer order");
        phase=4;last=id;++sends;
    }
    void consume(bool f, bool check) {
        if(phase!=4 || f!=ff)throw std::runtime_error("162 post order");
        ++keeps;
        if(check)checks+=m*24;
        if(f && ++layer==40) {layer=0;m=0;}
        ff=!f;
        phase=0;
    }
    void audit(int c,long r,const unsigned *ref) const {
        if(c<0 || c>=8 || !ref || phase || layer || m || ff)throw std::runtime_error("162 retirement");
        unsigned count=0,tokens=0,assigned=0;
        for(unsigned j=0;j<3;++j) {
            if(rounds[j]!=(enabled(r)?ref[j+1]:0u))throw std::runtime_error("162 widths");
            const unsigned n=rounds[j],w=4+j*2;
            count+=n;
            tokens+=w*n;
            if(unsigned(c)<w)assigned+=n;
        }
#ifdef OWN_LAB_CAP183
        if((count && !enabled(r)) || norms!=80*count || local!=80*assigned ||
#else
        if(bool(count)!=enabled(r) || norms!=80*count || local!=80*assigned ||
#endif
           sends!=norms || keeps!=norms || checks!=(proof(r)?80u*tokens*24:0u))
            throw std::runtime_error("162 coverage");
    }
};
