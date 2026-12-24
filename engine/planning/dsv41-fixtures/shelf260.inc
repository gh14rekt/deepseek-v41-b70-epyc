// Conversations that lost their lane. Each entry is one complete snapshot with
// the exact tokens behind it. It returns only for a longer request of the same
// workspace and context class that starts with all of those tokens. Entries are
// never truncated, never shared between workspaces and never keyed by a lane.
struct Shelf260 {
    typename Model::Store198 host;
    std::vector<int> held;
    int cap=0,client=0;
    uint64_t space=0,stamp=0;
    bool stale=false;          // a later version of the same conversation replaced it
    std::chrono::steady_clock::time_point used{};
};
std::vector<Shelf260> shelf260;
uint64_t spaces260[4]{};
bool proofing260=false;
bool stale260=false;         // applies to the next displacement only
static constexpr size_t floor260=4096;                 // below this a fresh prompt is about as fast
static constexpr std::chrono::hours keep260{6};
// Native suffix rows cost about three to five times a cold row. Prefer the
// kept prefix while the addition is at most a fifth of it.
static bool near260(size_t held,size_t n){return n-held<=held/5;}
// The lane is about to be overwritten. Only an idle lane at a joined boundary.
void stash260(unsigned u){
    auto &s=slots[u];
    check(!s.rid && !s.wide98 && !s.tail95,"260 active displacement");
    if(s.space260 && s.held.size()>=floor260){
        if(!s.host198){
            const size_t need=be.candidate198(u,s.cap,s.held,map);
            if(need && room198(need,u))
                (void)be.transfer198(s.host198,owner198(u),u,s.cap,s.held,map,false);
        }
        if(s.host198){
            Shelf260 item;
            item.host=std::move(s.host198);
            item.held=std::move(s.held);
            item.cap=s.cap;item.client=s.client185;
            item.space=s.space260;item.stamp=s.stamp198;item.stale=stale260;
            item.used=std::chrono::steady_clock::now();
            const size_t n=item.held.size();
            shelf260.push_back(std::move(item));
            if(!checking195)std::fprintf(stderr,"shelf260 put positions=%zu entries=%zu free_mib=%zu\n",
                n,shelf260.size(),be.free260()>>20);
        }
    }
    s=Slot{};
    stale260=false;
}
// The longest kept prefix of this request, if it beats what the lane holds now.
// Reads only: the request may still have to wait, or be refused or cancelled.
static constexpr size_t none264=size_t(-1);
size_t pick264(unsigned u,const Slot &q)const{
    if(!q.space260)return none264;
    const auto now=std::chrono::steady_clock::now();
    auto prefix=[&](const std::vector<int> &held,int client,uint64_t space){
        return space==q.space260 && client==q.client185 && !held.empty() && held.size()<q.input.size() &&
               std::equal(held.begin(),held.end(),q.input.begin());
    };
    const auto &s=slots[u];
    size_t best=prefix(s.held,s.client185,s.space260)?s.held.size():0;
    size_t pick=none264;
    for(size_t i=0;i<shelf260.size();++i){
        const auto &v=shelf260[i];
        if(now-v.used<=keep260 && v.held.size()>best && prefix(v.held,v.client,v.space)){best=v.held.size();pick=i;}
    }
    return pick;
}
// The request is admitted. Bring its pick back into the lane. From here on it
// is an ordinary parked lane. Call only with the pick of this same request.
void adopt260(unsigned u,const Slot &q,size_t pick){
    const auto now=std::chrono::steady_clock::now();
    {
        // An edited, regenerated or compacted history leaves its predecessor
        // behind. Keep it for a fork, but let it go before anything else.
        const auto &r=slots[u];
        const size_t n=std::min(r.held.size(),q.input.size());
        const size_t common=size_t(std::mismatch(r.held.begin(),r.held.begin()+long(n),q.input.begin()).first-r.held.begin());
        stale260=q.space260 && r.space260==q.space260 && r.client185==q.client185 && common>=floor260 && common>=r.held.size()/2;
    }
    Shelf260 item;
    if(pick!=none264){
        check(pick<shelf260.size(),"264 shelf pick");
        item=std::move(shelf260[pick]);
        shelf260.erase(shelf260.begin()+long(pick));
    }
    std::erase_if(shelf260,[&](const Shelf260 &v){return now-v.used>keep260;});
    if(pick==none264)return;
    // The present occupant may still live on the cards. Copy it out first.
    if(slots[0].tail95)release184(slots[0]);
    stash260(u);
    auto &s=slots[u];
    s.host198=std::move(item.host);
    s.host198.owner=owner198(u);
    s.held=std::move(item.held);
    s.cap=item.cap;s.client185=item.client;
    s.space260=item.space;s.stamp198=item.stamp;
    if(!checking195)std::fprintf(stderr,"shelf260 take positions=%zu entries=%zu\n",s.held.size(),shelf260.size());
}
#ifdef OWN_LAB_SHARE261
// The borrowed verifier cache needs the arena to itself. When only this request
// runs, copy idle conversations out and close the gap below its own lease. They
// come back like any parked lane. Conversations used moments ago keep their
// place: two that alternate would only pay for copies. Never drop a record or a
// kept prefix for this, and leave everything as it is when RAM is short.
static constexpr std::chrono::seconds idle261{15};
void alone261(unsigned u){
    const auto start=std::chrono::steady_clock::now();
    const auto leases=be.layout195();
    if(!leases[u].limit)return;
    unsigned mask=0;
    size_t need=0;
    for(unsigned i=0;i<4;++i)if(i!=u && leases[i].limit){
        const auto &s=slots[i];
        check(!s.rid && !s.tail95 && !s.wide98,"261 active neighbour");
        mask|=1u<<i;
        if(s.held.empty() || s.host198)continue;
        const size_t bytes=be.candidate198(i,s.cap,s.held,map);
        if(!bytes || (!proofing260 && start-s.last261<idle261))return;
        need+=be.charge261(bytes);
    }
    if(!mask && !leases[u].begin)return;
    size_t used=0;
    for(const auto &s:slots)used+=s.host198.size198();
    for(const auto &v:shelf260)used+=v.host.size198();
    if(need && (need>be.free260() || used+need>total198))return;
    for(unsigned i=0;i<4;++i)if(mask&(1u<<i))save198(i,u);
    check(be.alone261(u),"261 lease move");
    if(!checking195)std::fprintf(stderr,"alone261 parked=%d moved=%d us=%lld\n",__builtin_popcount(mask),
        int(leases[u].begin!=0),(long long)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-start).count());
}
#endif
