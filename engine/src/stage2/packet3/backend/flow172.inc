#ifdef OWN_LAB_FLOW172
struct Raw172 {
    unsigned group;
    int slot,pass,base,layer,rank,part;
    unsigned long long joined,host,start,end;
    const char *tag;
};
flow172::Tape traces172[TILES];
std::vector<Raw172> raw172;
bool capture172=false;
bool sample172() const {
    if(!profile141())return false;
    const int slot=range36.slot;
    return (slot==1 || slot==7 || slot==9 || slot==14 || slot==15) &&
           (span120==0 || span120==2 || span120==3 || span120==7 || span120==15 ||
            span120==23 || span120==30 || span120==31);
}
void arm172() {
    if(capture172)throw std::runtime_error("172 unjoined visit");
    capture172=sample172();
    if(!capture172)return;
    for(int c=0;c<8;c++) {
        if(!qs[c].is_in_order() || !qs[c].has_property<sycl::property::queue::enable_profiling>() ||
           !traces172[c].samples.empty())throw std::runtime_error("172 profiling queue");
        traces172[c].samples.reserve(4096);
        traces172[c].part=0;
        traces172[c].layer=-1;
    }
}
void read172(uint64_t before,uint64_t joined) {
    if(!capture172)return;
    if(!before || !joined || !active36 || !sample172())throw std::runtime_error("172 capture epoch");
    capture172=false;
    for(int c=0;c<8;c++){
        auto &v=traces172[c].samples;
        if(v.empty())throw std::runtime_error("172 no commands");
        if(raw172.size()+v.size()>2000000u)throw std::runtime_error("172 row bound");
        for(const auto &item:v){
            const auto &ev=item.event;
            const auto a=ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto b=ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            raw172.push_back({span120,range36.slot,range36.pass,range36.begin,item.layer,c,item.part,joined,
                              uint64_t(item.submit)-before,a,b,item.tag});
        }
        v.clear();
    }
}
void flush172(long rid) {
    if(capture172 || raw172.empty()==profile141() || rid!=request115)
        throw std::runtime_error("172 incomplete capture");
    if(!profile141())return;
    std::ofstream out(std::string("/out/events-")+std::to_string(rid)+".tsv");
    for(const auto &r:raw172)
        out<<r.group<<'\t'<<r.slot<<'\t'<<r.pass<<'\t'<<r.base<<'\t'<<r.layer<<'\t'
           <<r.rank<<'\t'<<r.part<<'\t'<<r.joined<<'\t'<<r.host<<'\t'<<r.start<<'\t'
           <<r.end<<'\t'<<r.tag<<'\n';
    out.close();
    if(!out)throw std::runtime_error("172 event write");
    std::fprintf(stderr,"flow172 request=%ld rows=%zu\n",rid,raw172.size());
    raw172.clear();
}
#endif
