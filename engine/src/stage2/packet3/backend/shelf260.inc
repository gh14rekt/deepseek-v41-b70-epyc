// Host chunks for park198 and the scheduler's shelf of conversations, and two
// pinned chunks per card that every transfer goes through. If the host cannot
// hold the request, keep what was obtained: a smaller shelf only means more misses.
pool260::Pool park260;
uint8_t *staging260[TILES][2]{};
// Host copy threads are born on the scheduler's one CPU. Let them use every CPU
// of the process that no rank or scheduler thread is pinned to.
void unpin260() const {
    cpu_set_t set;
    CPU_ZERO(&set);
    const int n=std::min<int>(CPU_SETSIZE,int(sysconf(_SC_NPROCESSORS_ONLN)));
    for(int i=0;i<n;++i)if(std::find(std::begin(o.tp_pin),std::end(o.tp_pin),i)==std::end(o.tp_pin))CPU_SET(i,&set);
    (void)pthread_setaffinity_np(pthread_self(),sizeof set,&set);       // the kernel keeps it inside the cpuset
}
static size_t spare260() {
    std::ifstream in("/proc/meminfo");
    std::string key,unit;
    size_t kib=0;
    while(in>>key>>kib && std::getline(in,unit))if(key=="MemAvailable:")return kib<<10;
    return 0;
}
size_t init260(size_t bytes) {
    boundary198();
    if(park260.total)throw std::runtime_error("260 pool exists");
    constexpr size_t slab=pool260::slab/pool260::chunk;
    // Leave room for the page cache behind the mapped weights.
    constexpr size_t reserve=size_t(64)<<30;
    const size_t spare=spare260();
    const size_t want=std::min(bytes,spare>reserve?spare-reserve:0)/TILES/pool260::slab*slab;
    std::exception_ptr errors[TILES]{};
    std::vector<std::thread> threads;
    for(int c=0;c<TILES;++c)threads.emplace_back([&,c]{
        try {
            unpin260();
            auto &v=park260.free[c];
            v.reserve(want);
            for(auto &p:staging260[c])p=stage260(c,pool260::chunk);
            for(size_t i=0;i<want;i+=slab) {
                uint8_t *p=nullptr;
                try { p=grab260(pool260::slab); }
                catch(const std::bad_alloc &) { break; }
                for(size_t j=0;j<slab;++j)v.push_back(p+j*pool260::chunk);
            }
        } catch(...) { errors[c]=std::current_exception(); }
    });
    for(auto &t:threads)t.join();
    for(auto &e:errors)if(e)std::rethrow_exception(e);
    size_t n=want;
    for(auto &v:park260.free)n=std::min(n,v.size());
    // Uneven leftovers stay unused, so every card always has the same count.
    for(auto &v:park260.free)v.resize(n);
    park260.total=n;
    return n*TILES*pool260::chunk;
}
bool fits260(size_t bytes) const {
    return bytes && bytes<=budget198 && pool260::Pool::need((bytes+TILES-1)/TILES)<=park260.left();
}
#ifdef OWN_LAB_SHARE261
// What one more snapshot takes from the pool, in whole chunks on every card.
size_t charge261(size_t bytes) const { return pool260::Pool::need((bytes+TILES-1)/TILES)*TILES*pool260::chunk; }
#endif
size_t free260() const { return park260.left()*TILES*pool260::chunk; }
// A sole warm lease at offset zero may have been restored into any lane. The
// borrowed verifier cache needs lane zero. Rename the lane: the lease keeps its
// place, generation and guard, and every device pointer travels with it.
bool relabel260(unsigned u) {
    if(!joined198() || !u || u>=4 || bound76>=4)return false;
    const auto lease=arena83.get(u);
    if(!lease.limit || lease.begin || !arena83.holds(lease))return false;
    for(unsigned i=0;i<4;++i)if(i!=u && arena83.get(i).limit)return false;
    guard83(lease,false);
    if(!arena83.rename260(u,0))return false;
    std::swap(parked76[0],parked76[u]);
    if(bound76==u)bound76=0;
    else if(!bound76)bound76=u;
    guard83(arena83.get(0),false);
    return true;
}
