// Final-span local window only. All L22..39 input rows used by the head,
// retained KV and draft are covered by this backward recurrence. Only
// the last output of L39 feeds the head. This cannot produce prompt logits.
struct Band166 {
    static constexpr unsigned columns=16, width=256, win=128;
    static constexpr unsigned first=22, end=40;
    static constexpr unsigned need(unsigned l) {
        return win+(end-1-l)*(win-1);
    }
    static constexpr unsigned start(unsigned l) {
#ifdef OWN_LAB_EDGE175
        return edge175::start(l);
#else
        return l<first ? 0u : (columns*width-need(l))/width/2*2;
#endif
    }
    static constexpr unsigned prior(unsigned l) {
        unsigned n=0;
        for(unsigned k=first;k<l;k++)n+=start(k);
        return n;
    }
    static void validate(unsigned l,unsigned s,unsigned batch) {
#ifdef OWN_LAB_EDGE175
        if(s*width+edge175::need(l)+255>columns*width)throw std::runtime_error("175 band");
#endif
#ifdef OWN_LAB_EDGE175
        static_assert(Band166::prior(40)==172 && Band166::start(39)==14);
#else
        static_assert(Band166::prior(40)==188 && Band166::start(39)==14);
#endif
        if(l<first || l>=end || s%2 || s>=columns || s!=start(l) ||
           s!=start(l^1) || batch!=1 || s*width+need(l)>columns*width)
            throw std::runtime_error("166 unsafe first slot");
    }
    static void omit(unsigned seq,int l,int pass,int slot,long at,long len) {
        if(l<int(first) || l>=int(end) || (pass!=1 && pass!=2) ||
           slot<0 || unsigned(slot)>=start(l) ||
           seq!=2*prior(l)+(pass-1)*start(l)+slot ||
           at!=len-4096+long(slot)*width || at+width>len-need(l))
            throw std::runtime_error("166 live visit dropped");
    }
};
