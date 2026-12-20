// Re-enter only the verifier after a joined exact extension. In particular
// the former native tile and the auxiliary DPAS views must never coexist.
#if !defined(OWN_LAB_CARRY216) || !defined(OWN_LAB_CACHE163) || !defined(OWN_LAB_MHC162)
#error 217 requires the validated served 1214 profile
#endif
bool can217(unsigned cap) const {
    if(!serve184::booted || !joined198() || cap217 || width217 || bound76 || parked98() ||
       begin195 || partial170 || dr_step || skip_head || vpos0>=0 || !eng_ahead.empty() ||
       use115 || !lab108() || !route104 || !tile106 || !pair101 || !cone164.passed ||
       active36 || !cache93 || !partial86 || depth108 || fixed.active()!=150)return false;
    const auto lease=arena83.get(0);
    return !lease.begin && !lease.owner && arena83.holds(lease) &&
           lease.limit==cap+kv83::Pool::page && (cap<=cap183::lease || cap==cap183::whole);
}
void resume217(unsigned cap,unsigned mode) {
    if(!can217(cap) || !mode || mode>2)
        throw std::runtime_error("217 joined boundary");
    if(mode==1){
        width217=true;
        return;
    }
    geometry108(cap);
    for(int c=0;c<8;++c){
        if(!decode62[c].ready)throw std::runtime_error("217 native tail absent");
        switch62(c,false);
    }
    cap217=cap;
    request115=serve184::fast;
    scratch108();
    borrow95(serve184::fast);
    check184();
}
void release217(unsigned mode) {
    if(!safe76 || bound76 || !mode || mode>2 || (mode==1)!=width217 ||
       (mode==2)!=bool(cap217) || (mode==2)!=bool(borrowed95.limit))
        throw std::runtime_error("217 verifier boundary");
    if(mode==1){
        width217=false;
        return;
    }
    if(request115!=serve184::fast || arena83.get(0)!=borrowed95)
        throw std::runtime_error("217 stale owner");
    retire95(serve184::fast);
    snapshot93(serve184::fast,"end");
    clean184();
    cap217=0;
}
