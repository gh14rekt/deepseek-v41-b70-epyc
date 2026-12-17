// At a fresh exclusive boundary all queues have drained and the old tag
// tables have been discarded. No data or pointers move during the switch.
static constexpr unsigned width153(long rid) {
#ifdef OWN_LAB_KEEP150
    // Selected TP8 solo profile. Do not spend the extra rows on a
    // different cache size. The host allocation and C32 stay unchanged.
    (void)rid;
    return q4fixed::Plan::uploaded;
#else
    return rid==1020 || rid==1040 || rid==1050 || rid==1070 || rid==1100 ? 150u : 144u;
#endif
}
void arm153(long rid) {
    using Plan=q4fixed::Plan;
    static_assert(Plan::keep==144 && Plan::uploaded==150 && union36::cold==240 && cold_bytes==783360);
    if(!safe76 || !o.q4_host_bank || !o.cache63_on || !partial86 || !cache93 ||
       borrowed95.limit || span98.limit || active36 || mt_heads || mt_n || o.tp!=8 || !fixed.enabled)
        throw std::runtime_error("153 invalid boundary");
    for(int c=0;c<8;c++) {
        const auto &d=decode62[c];
        if(d.ready || d.batches || un37[c].live || un37[c].bound || un37[c].next)
            throw std::runtime_error("153 active cache");
    }
    // Both arms share the same 150-row device slab. In the excluded first
    // prime read back the extension and compare each row to its USM twin.
    size_t checked=0;
    if(rid==1010) {
        std::vector<uint8_t> v(6*cold_bytes);
        const char *names[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
        for(int c=0;c<8;c++)for(unsigned l=22;l<40;l++)for(unsigned k=0;k<3;k++){
            const auto &dp=wgt[c].at("blk."+std::to_string(l)+"."+names[k]);
            const auto *host=cold63[c][l-22][k];
            if(!host || dp.bank!=&fixed.banks[l] || !dp.p || dp.bytes!=Plan::uploaded*cold_bytes ||
               dp.tile!=c || dp.packed || dp.bank->active()!=Plan::keep)
                throw std::runtime_error("153 geometry");
            qs[c].memcpy(v.data(),static_cast<const uint8_t*>(dp.p)+Plan::keep*cold_bytes,v.size()).wait_and_throw();
            for(unsigned j=0;j<6;j++){
                auto src=host->row[dp.bank->source[Plan::keep+j]];
                if(!src || std::memcmp(v.data()+j*cold_bytes,src,cold_bytes))
                    throw std::runtime_error("153 resident mismatch");
                checked+=cold_bytes;
            }
        }
        if(checked!=8ull*18*3*6*cold_bytes)throw std::runtime_error("153 readback");
    }
    fixed.select153(width153(rid));
    std::fprintf(stderr,"resident153 rid=%ld keep=%u checked=%zu\n",rid,fixed.active(),checked);
}
void counters153(long rid) {
#ifdef OWN_LAB_SCRATCH154
#ifdef OWN_LAB_GUARD156
    end156(rid,true);
#endif
    guard_scratch154(rid,true);
#endif
    if(fixed.active()!=width153(rid))throw std::runtime_error("153 residency changed");
    for(int c=0;c<8;c++){
        const auto &d=decode62[c];
#ifdef OWN_LAB_CAP183
        if(d.ready!=bool(d.batches) || d.batches%18 || d.unique<d.hits || d.bypass>d.batches)
#else
        if(!d.ready || !d.batches || d.batches%18 || d.unique<d.hits || d.bypass>d.batches)
#endif
            throw std::runtime_error("153 cache coverage");
        std::fprintf(stderr,"traffic153 rid=%ld card=%d batches=%zu cold=%zu hits=%zu bypass=%zu\n",
            rid,c,size_t(d.batches),size_t(d.unique),size_t(d.hits),size_t(d.bypass));
    }
}
