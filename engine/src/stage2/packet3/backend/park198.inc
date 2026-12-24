// Request-thread only. A parked snapshot belongs to the external owner, even
// if a later exclusive prompt remaps its lane. No pointers leave this backend.
// Device fences and canaries bracket every transition. Exceptions are fatal,
// as for a failed bind76. Never advertise reuse before the final fence.
public:
struct Store198 {
#ifdef OWN_LAB_SHELF260
    pool260::Blob data;
#else
    std::vector<unsigned char> data;
#endif
    std::vector<int64_t> ids;
    uint64_t generation=0;
    unsigned owner=4,cap=0;
    explicit operator bool() const { return generation!=0; }
    size_t size198() const { return data.size()+ids.size()*sizeof(int64_t); }
};
#ifdef OWN_LAB_SHELF260
#include "shelf260.inc"
#endif
private:
static constexpr size_t budget198=14ull<<30; // per owner, four owners at most
bool joined198() const {
    return safe76 && pooled83 && max_seq==cap183::logical && parked76.size()==4 &&
           !span98.limit && !borrowed95.limit && !active36 && !packed78 && !mt_n &&
           !mt_heads && !pend_state && !lane195.limit && !request115 &&
           g.hd==512 && g.h>0 && g.h<=16384;
}
void boundary198() const {
    if(!joined198())throw std::runtime_error("198 unsafe boundary");
}
static size_t rows198(unsigned n,unsigned j){
    return j==3 ? n : n/2;
}
size_t bytes198(unsigned n) const {
    if(!n || n>524288)throw std::runtime_error("198 positions");
    const size_t mirrors=(size_t(n)+3*(n/2)+8)*640*sizeof(uint16_t);
    const size_t rings=(40ull*(128+MTX)+DR_STAGES*(DR_WIN+MTX))*512*sizeof(uint16_t);
    const size_t total=TILES*(mirrors+rings+4ull*g.h*sizeof(act_t)+2*8*512*sizeof(float));
    return total;
}
// Serialize the Sequence76 state in a fixed order. Only published mirror
// rows and two lookahead rows are part of the transfer. Never copy a guard.
#ifdef OWN_LAB_SHELF260
// One thread per card. A record's chunk crosses the bus as one pinned chunk;
// while the card moves one, the thread copies the other.
void rank260(Store198 &s,unsigned n,bool upload,int c){
    struct Piece{uint8_t *p;size_t bytes;};
    std::vector<Piece> all;
    size_t total=0;
    auto move=[&](auto *p,size_t units){
        if(!p)throw std::runtime_error("198 transfer extent");
        all.push_back({reinterpret_cast<uint8_t*>(p),units*sizeof(*p)});
        total+=all.back().bytes;
    };
    for(unsigned j=0;j<4;++j) {
        const size_t rows=rows198(n,j);
        if(upload)tlen[c][j]=long(rows);
        else if(tlen[c][j]!=long(rows))throw std::runtime_error("198 publication");
        move(ckv_mirror[c][j],(rows+2)*512);
        move(ik_mirror[c][j],(rows+2)*128);
    }
    for(int j=0;j<40;++j)move(ring[c][j],(128+MTX)*512);
    for(int j=0;j<DR_STAGES;++j)move(dring[c][j],(DR_WIN+MTX)*512);
    move(streams[c],4ull*g.h);
    move(sc[c].kv_state,8*512);
    move(sc[c].score_state,8*512);
    if(total!=s.data.rank() || !staging260[c][0] || !staging260[c][1])
        throw std::runtime_error("198 snapshot extent");
    using Event=decltype(qs[c].memcpy(all[0].p,all[0].p,size_t(1)));
    Event last[2];
    size_t piece=0,inside=0;
    // Queue the device side of one chunk. The queue is in order.
    auto submit=[&](uint8_t *pinned,size_t left,Event &ev){
        while(left){
            auto &x=all.at(piece);
            const size_t k=std::min(left,x.bytes-inside);
            ev=upload?qs[c].memcpy(x.p+inside,pinned,k):qs[c].memcpy(pinned,x.p+inside,k);
            pinned+=k;left-=k;inside+=k;
            if(inside==x.bytes){++piece;inside=0;}
        }
    };
    auto store=[&](size_t k){
        size_t run=0;
        auto *to=s.data.at(unsigned(c),k*pool260::chunk,run);
        last[k%2].wait_and_throw();
        std::memcpy(to,staging260[c][k%2],run);
    };
    const size_t chunks=pool260::Pool::need(total);
    for(size_t k=0;k<chunks;++k){
        size_t run=0;
        auto *host=s.data.at(unsigned(c),k*pool260::chunk,run);
        if(upload){
            if(k>1)last[k%2].wait_and_throw();
            std::memcpy(staging260[c][k%2],host,run);
            submit(staging260[c][k%2],run,last[k%2]);
        }else{
            submit(staging260[c][k%2],run,last[k%2]);
            if(k)store(k-1);
        }
    }
    if(!upload)store(chunks-1);
    if(piece!=all.size() || inside)throw std::runtime_error("198 snapshot extent");
}
void copy198(Store198 &s,unsigned n,bool upload){
    if(s.data.rank()*TILES!=s.data.size())throw std::runtime_error("198 snapshot extent");
    std::exception_ptr errors[TILES]{};
    std::vector<std::thread> threads;
    threads.reserve(TILES);
    try {
        for(int c=0;c<TILES;++c)threads.emplace_back([&,c]{
            try { unpin260();rank260(s,n,upload,c); } catch(...) { errors[c]=std::current_exception(); }
        });
    } catch(...) {
        for(auto &t:threads)t.join();
        for(int c=0;c<TILES;++c)try {qs[c].wait();}catch(...){}
        throw;
    }
    for(auto &t:threads)t.join();
    for(auto &e:errors)if(e){
        // The staging must outlive every submitted DMA, even after an error.
        for(int c=0;c<TILES;++c)try {qs[c].wait();}catch(...){}
        std::rethrow_exception(e);
    }
    for(int c=0;c<TILES;++c)qs[c].wait_and_throw();
}
#else
void copy198(Store198 &s,unsigned n,bool upload){
    size_t off=0;
    try {
        for(int c=0;c<TILES;++c) {
            auto move=[&](auto *p,size_t units){
                if(!p || units>(s.data.size()-off)/sizeof(*p))
                    throw std::runtime_error("198 transfer extent");
                const size_t bytes=units*sizeof(*p);
                auto *base=s.data.data()+off;
                if(upload) qs[c].memcpy(p,base,bytes);
                else qs[c].memcpy(base,p,bytes);
                off+=bytes;
            };
            for(unsigned j=0;j<4;++j) {
                const size_t rows=rows198(n,j);
                if(upload)tlen[c][j]=long(rows);
                else if(tlen[c][j]!=long(rows))throw std::runtime_error("198 publication");
                move(ckv_mirror[c][j],(rows+2)*512);
                move(ik_mirror[c][j],(rows+2)*128);
            }
            for(int j=0;j<40;++j)move(ring[c][j],(128+MTX)*512);
            for(int j=0;j<DR_STAGES;++j)move(dring[c][j],(DR_WIN+MTX)*512);
            move(streams[c],4ull*g.h);
            move(sc[c].kv_state,8*512);
            move(sc[c].score_state,8*512);
        }
        for(int c=0;c<TILES;++c)qs[c].wait_and_throw();
    } catch(...) {
        // Keep host storage alive through every submitted DMA, even on a
        // later rank's submission error. Fail the worker at this boundary.
        for(int c=0;c<TILES;++c)try {qs[c].wait();}catch(...){}
        throw;
    }
    if(off!=s.data.size())throw std::runtime_error("198 snapshot extent");
}
#endif
public:
// An idle sequence with an inconsistent logical extent is a cache miss.
// Check before rebinding it, allocating host pages or submitting any DMA.
// A failed canary or device operation is still a fatal backend error.
size_t candidate198(unsigned u,unsigned cap,const std::vector<int> &held,
                    const std::vector<int32_t> &map) const {
    if(!joined198() || u>=4 || bound76>=4 || !cap || cap>524288 ||
       held.empty() || held.size()>cap)return 0;
    const auto lease=arena83.get(u);
    if(!arena83.holds(lease) || lease.limit!=cap+kv83::Pool::page || lease.owner!=u ||
       !lease.generation)return 0;
    const unsigned n=unsigned(held.size());
    const auto &p=parked76[u];
    const auto &ids=u==bound76?comp_ids:p.ids;
    if((u==bound76?pos:p.position)!=long(n) || ids.size()!=n)return 0;
    for(unsigned i=0;i<n;++i)
        if(unsigned(held[i])>=map.size() || ids[i]!=map[held[i]])return 0;
    for(int c=0;c<TILES;c++)for(unsigned j=0;j<4;j++){
        const long length=u==bound76?tlen[c][j]:p.lengths[c][j];
        if(length!=long(rows198(n,j)))return 0;
    }
    const size_t bytes=bytes198(n)+n*sizeof(int64_t);
    return bytes<=budget198 ? bytes : 0;
}
#ifdef OWN_LAB_PROMOTE234
// A parked snapshot holds positions, rings, draft rings, stream and odd-row state: nothing in it depends on
// the size or the offset of the lease it was taken from. Promotion restores it into the whole lease of the
// same owner. Scheduler only, on an idle owner, at a joined boundary. The restore itself is transfer198.
bool retarget198(Store198 &s,unsigned cap) const {
    if(!joined198() || !s || s.owner>=4 || !s.cap || cap!=cap183::whole || s.cap>=cap || s.ids.empty() ||
       s.ids.size()>s.cap || s.data.size()!=bytes198(unsigned(s.ids.size())))return false;
    if(s.cap!=serve184::shared234 && s.cap!=cap183::lease)return false;
    s.cap=cap;
    return true;
}
// Only the synthetic boot proof may overwrite this captured, inactive lane.
// Every copy is bounded by the committed row count and fenced on all ranks.
void spoil239(unsigned u,unsigned n) {
    boundary198();
    const auto old=arena83.get(u);
    if(u!=1 || !n || n>20001 || !old.begin ||
       (old.limit!=serve184::shared234+kv83::Pool::page && old.limit!=cap183::lease+kv83::Pool::page) ||
       bound76!=u || pos!=long(n))throw std::runtime_error("239 poison extent");
    guard83(old,false);
    for(int c=0;c<8;c++)for(unsigned j=0;j<4;j++) {
        const auto count=rows198(n,j);
        if(tlen[c][j]!=long(count))throw std::runtime_error("239 publication");
        qs[c].memset(ckv_mirror[c][j],0xa6,count*512*sizeof(uint16_t));
        qs[c].memset(ik_mirror[c][j],0x57,count*128*sizeof(uint16_t));
    }
    for(int c=0;c<8;c++)qs[c].wait_and_throw();
    guard83(old,false);
}
#endif
int preview198(unsigned u,unsigned cap,unsigned busy) const {
    boundary198();
    auto trial=arena83;
    return trial.admit(u,cap,busy);
}
bool transfer198(Store198 &s,unsigned owner,unsigned u,unsigned cap,
                 const std::vector<int> &held,const std::vector<int32_t> &map,bool upload){
    boundary198();
    const auto t=std::chrono::steady_clock::now();
    if(owner>=4 || u>=4 || !cap || cap>524288 || held.empty() ||
       held.size()>cap || bool(s)!=upload)
        throw std::runtime_error("198 snapshot state");
    const unsigned n=unsigned(held.size());
    const size_t bytes=bytes198(n);
    if(!upload && !candidate198(u,cap,held,map))return false;
    const auto lease=arena83.get(u);
    if(!arena83.holds(lease) || lease.limit!=cap+kv83::Pool::page ||
       lease.owner!=u || !lease.generation)
        throw std::runtime_error("198 lease");
    long long alloc_ns=0;
    guard83(lease,false);
    if(upload){
        if(s.owner!=owner || s.cap!=cap || lease.generation<=s.generation ||
           s.ids.size()!=n || s.data.size()!=bytes)
            throw std::runtime_error("198 stale snapshot");
    }else{
        if(!s.ids.empty() || !s.data.empty())throw std::runtime_error("198 dirty snapshot");
        const auto start=std::chrono::steady_clock::now();
        try{
#ifdef OWN_LAB_SHELF260
            if(!s.data.take(park260,bytes)){s=Store198{};return false;}
#else
            s.data.resize(bytes);
#endif
            s.ids.resize(n);
        }catch(const std::bad_alloc &){
            s=Store198{};
            return false;
        }
        alloc_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now()-start).count();
        bind76(u,false,false,2048);
        drain76();
        if(bound76!=u || pos!=long(n) || comp_ids.size()!=n)
            throw std::runtime_error("198 position");
    }
    const auto &ids=upload?s.ids:comp_ids;
    for(unsigned i=0;i<n;++i)if(ids[i]!=map.at(held[i]))
        throw std::runtime_error("198 compressed history");
    if(upload){
        // Recreate this owner's views on a newly reserved and cleared lane.
        // Every other active lease remains pinned through the admission.
        bind76(u,true,true,2048,cap-1,1);
        if(bound76!=u || pos || !comp_ids.empty())throw std::runtime_error("198 reset");
    }else{
        std::copy(comp_ids.begin(),comp_ids.end(),s.ids.begin());
    }
    copy198(s,n,upload);
    if(upload){
        comp_ids=std::move(s.ids);
        pos=n;
        drain76();
    }
    boundary198();
    guard83(lease,false);
    if(upload)s=Store198{};
    else{
        s.owner=owner;
        s.cap=cap;
        s.generation=lease.generation;
    }
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-t).count();
    std::fprintf(stderr,"park198 %s positions=%u bytes=%zu ns=%lld alloc_ns=%lld\n",
                 upload?"restore":"save",n,bytes,(long long)ns,alloc_ns);
    return true;
}
private:
