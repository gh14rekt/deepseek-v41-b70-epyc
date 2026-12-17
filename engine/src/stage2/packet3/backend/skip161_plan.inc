// The last staged layer has no index or compressed key publication.
// Keep its window in non-final spans. The final 16 slots run in full.
struct Shape161 {
#ifdef OWN_LAB_CONE164
    static bool trim(long rid) { return Plan164::enabled(rid); }
#else
    static bool trim(long rid) { return rid==1040 || rid==1050; }
#endif
    static bool prove(long rid) { return rid==1070; }
#ifdef OWN_LAB_CAP183
    // Only non-final spans can issue a dual L39 visit. Do not retain
    // shadow pointers across the two arms when the proof has zero visits.
    static bool shadow(long rid,unsigned spans) {
        return prove(rid) && spans>1;
    }
    static unsigned dropped(long rid,unsigned spans) {
        if(!spans || spans>cap183::spans)throw std::runtime_error("161 span count");
#else
    static unsigned dropped(long rid,unsigned spans) {
        if(!spans || spans>32)throw std::runtime_error("161 span count");
#endif
        return trim(rid)?spans-1:0;
    }
    static unsigned prior(long rid,unsigned spans,unsigned now) {
        if(now>spans)throw std::runtime_error("161 span cursor");
        const auto n=dropped(rid,spans);
        return now<n?now:n;
    }
    static unsigned early(long rid,unsigned spans,unsigned now,unsigned slot,unsigned pass,
                          long at,long keep,bool dr,bool headOff) {
#ifdef OWN_LAB_CAP183
        if(now>=spans || !spans || spans>cap183::spans || slot>=16 || (pass!=1 && pass!=2) ||
#else
        if(now>=spans || !spans || spans>32 || slot>=16 || (pass!=1 && pass!=2) ||
#endif
           at!=4096L*now+256L*slot || keep!=4096L*spans-128 ||
           dr!=(at+256<=keep) || headOff!=(pass==1 || dr))
            throw std::runtime_error("161 last block mismatch");
        if(now+1>=spans)return 0;
        if(!dr || !headOff)throw std::runtime_error("161 retained features");
        return trim(rid)?pass:(prove(rid) && pass==1?3u:0u);
    }
};
