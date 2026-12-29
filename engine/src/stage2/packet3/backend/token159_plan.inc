// Decode-only fixed token ownership. All ranks visit the same eight layers.
// The owning rank changes with token offset, never with index layer.
struct alignas(64) Token159 {
    unsigned next=0, width=0, lists=0, owned=0, limited=0, writes=0, reads=0, checked=0;
    unsigned rounds[4]{};
    unsigned brief[4]{}, step=0;   // rounds below 4096: every rank keeps the ordinary lists
    unsigned attn=0;
    long pos=-1;
    int rows[8]{};
#ifdef OWN_LAB_CONE164
    static bool proof(long rid) { return rid==1010 || rid==1070 || rid==1080; }
#else
    static bool proof(long rid) { return rid==1010 || rid==1070; }
#endif
#ifdef OWN_LAB_SKIP161
    // All timed 161 arms use the same validated verifier.
#endif
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_MATRIX165
    static bool selected(long rid) { (void)matrix165::get(rid);return true; }
#else
    static bool selected(long rid) { return proof(rid) || (rid>=1030 && rid<=1060); }
#endif
#else
    static bool selected(long rid) { return proof(rid) || rid==1040 || rid==1090; }
#endif
    // Below 4096 positions no token owns a list. The round still counts for
    // the checks of the borrowed cache and of the finish exchange.
    void below(int c, int L, int slot, unsigned m, long p) {
        constexpr int layers[]={2,8,14,20,24,28,32,36};
        if(c<0 || c>=8 || slot<0 || slot>=8 || unsigned(slot)!=step || layers[slot]!=L ||
           m<2 || m>8 || m%2 || p<0 || p>=4096 || lists || next || (slot ? p!=pos || m!=width : p<=pos))
            throw std::runtime_error("159 short round order");
        if(!slot){pos=p;width=m;++brief[m/2-1];}
        step=(step+1)%8;
    }
    unsigned total(unsigned j) const { return rounds[j]+brief[j]; }
    void visit(int c, int L, int slot, unsigned m, long p, const int *lens, long lmax,
               bool ccm, unsigned oa) {
        constexpr int layers[]={2,8,14,20,24,28,32,36};
        if(c<0 || c>=8 || slot<0 || slot>=8 || unsigned(slot)!=next || layers[slot]!=L ||
#ifdef OWN_LAB_CAP183
           m<2 || m>8 || m%2 || p<4096 || p>long(cap183::verify) || p+long(m)>long(cap183::verify) ||
#else
           m<2 || m>8 || m%2 || p<4096 || p>132096 || p+long(m)>132096 ||
#endif
           !lens || !oa || step || (lists && oa<=attn))
            throw std::runtime_error("159 index order");
        if(!slot) {
            if(p<=pos)throw std::runtime_error("159 repeated round");
            pos=p;
            width=m;
            ++rounds[m/2-1];
        }
        if(p!=pos || m!=width || lens[m-1]!=lmax)
            throw std::runtime_error("159 changed round");
        bool limited_layer=L>20;
        for(unsigned t=0;t<m;t++) {
            if(lens[t]!=(p+t+1)/(L<20?2:1))
                throw std::runtime_error("159 index length");
            if(L==20)rows[t]=lens[t];
            if(L>20 && rows[t]!=lens[t])throw std::runtime_error("159 candidate state");
            limited_layer&=lens[t]>16384;
        }
        if(limited_layer!=ccm)throw std::runtime_error("159 candidate mode");
        attn=oa;
        next=(next+1)%8;
        ++lists;
        if(unsigned(c)<m){
            ++owned;
            writes+=L==20;
            reads+=L>20;
            limited+=ccm;
        }
    }
};
