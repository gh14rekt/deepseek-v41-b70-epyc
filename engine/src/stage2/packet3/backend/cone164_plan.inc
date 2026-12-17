// Inputs consumed above L21 are either pointwise, local-window rows,
// or compressed by a source at or below L20. Starting from the last
// 128 draft/window rows, each backward step adds at most 127 older rows.
// 4096 > 128+18*127. Reuse at an earlier endpoint is not covered.
struct Plan164 {
    static constexpr unsigned first=22, depth=40-first, span=4096, win=128;
    static constexpr unsigned history=win+depth*(win-1);
#ifdef OWN_LAB_MATRIX165
    static bool enabled(long rid) {return matrix165::get(rid).short_prompt;}
#else
    static bool enabled(long rid) {return rid==1080 || rid==1040;}
#endif
    static unsigned old(long rid,unsigned n) {
#ifdef OWN_LAB_CAP183
        if(!n || n>cap183::spans)throw std::runtime_error("164 spans");
#else
        if(!n || n>32 || (enabled(rid) && n<2))throw std::runtime_error("164 spans");
#endif
        return enabled(rid)?n-1:0;
    }
    static unsigned prior(long rid,unsigned n,unsigned now) {
        if(now>n)throw std::runtime_error("164 span cursor");
        auto omit=old(rid,n);
        return depth*(now<omit?now:omit);
    }
    static void block(unsigned now,unsigned n,long pos,long length,long keep,bool fresh) {
#ifdef OWN_LAB_CAP183
        if(!n || n>cap183::spans || now>=n || pos!=long(now)*span || length!=long(n)*span ||
#else
        if(!n || n>32 || now>=n || pos!=long(now)*span || length!=long(n)*span ||
#endif
           keep!=length-win || fresh!=(now==0))throw std::runtime_error("164 range or reuse");
    }
    static void gap(unsigned sequence,int layer,int end,int pass,int slot,long at,
                    long keep,bool headOff) {
        if(sequence>=depth*32 || layer!=int(first+sequence/32) || end!=layer+1 ||
           pass!=1+int(sequence/16%2) || slot!=int(sequence%16) ||
           at<0 || at%span!=slot*256 || at+256>keep-long(depth)*(win-1) || !headOff)
            throw std::runtime_error("164 unsafe elision");
    }
};
static_assert(Plan164::history==2414 && Plan164::span>=Plan164::history);
