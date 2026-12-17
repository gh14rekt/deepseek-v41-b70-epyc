// Final answer only. Source 3 publishes every early token at L20, even
// when no upper local output or per-token routing is retained there.
struct Source167 {
    static constexpr unsigned win=128, first=20, early=4096, depth=20;
    static constexpr unsigned need=win+depth*(win-1);
    static unsigned action(bool cut,unsigned now,unsigned spans,int L,int pass) {
#ifdef OWN_LAB_CAP183
        if(!spans || spans>cap183::spans || now>=spans || L<0 || L>=40)
#else
        if(!spans || spans>32 || now>=spans || L<0 || L>=40)
#endif
            throw std::runtime_error("167 invalid range");
        if(!cut || now+1==spans || L<20 || L>21)return 0;
        if(pass!=1 && pass!=2)throw std::runtime_error("167 invalid visit");
        return L==20 && pass==1 ? 1u : 2u;
    }
    static void admit(unsigned seen,unsigned slot,unsigned now,long at,long len,long pub,bool firstPass) {
        if(slot>=16 || seen!=now*16+slot || at<0 || at!=long(seen)*256 ||
#ifdef OWN_LAB_CAP183
           at+256>len-need || len%4096 || len>long(cap183::prompt) || pub!=at || !firstPass)
#else
           at+256>len-need || len%4096 || len>131072 || pub!=at || !firstPass)
#endif
            throw std::runtime_error("167 L20 publication order");
    }
    static void omit(unsigned seen,int L,int pass,int slot,long at,long n) {
        unsigned b=seen/48,seq=seen%48;
        if(L!=int(20+(seq>=16)) || pass!=(seq<16?2:seq<32?1:2) ||
           slot!=int(seq%16) || at!=long(4096*b+256*(seq%16)) || at+256>n-need)
            throw std::runtime_error("167 skipped live site");
    }
};
static_assert(Source167::need==2668 && Source167::need<4096);
