// External owners outlive the internal lane permutation. Only the scheduler
// can reach a snapshot. All IO below runs at a joined, committed boundary.
unsigned owner198(unsigned lane) const {
    unsigned owner=4,mask=0;
    for(unsigned i=0;i<4;i++){
        const unsigned u=lane184[i];
        check(u<4 && !(mask & (1u<<u)),"198 invalid mapping");
        mask|=1u<<u;
        if(u==lane)owner=i;
    }
    check(owner<4 && mask==15,"198 unmapped lane");
    return owner;
}
uint64_t clock198=0;
#ifdef OWN_LAB_ELASTIC234
// Up to four idle snapshots, each bounded by budget198. This is a ceiling
// for host storage on the 512 GiB host. There is no advance allocation.
static constexpr size_t total198=4ull*(14ull<<30);
#else
static constexpr size_t total198=32ull<<30;
#endif
bool room198(size_t need,unsigned protect){
    // Retire cold records first. The exact prefix being restored is pinned
    // while book87 makes room for it. Never displace an active lane.
    if(!need || need>total198)return false;
    for(;;){
        size_t used=0;
        unsigned victim=4;
        for(unsigned j=0;j<4;j++)if(slots[j].host198){
            const auto &s=slots[j];
            check(!s.rid && s.host198.size198()<=total198-used,"198 RAM accounting");
            used+=s.host198.size198();
            if(j!=protect && (victim==4 || s.stamp198<slots[victim].stamp198))victim=j;
        }
        if(need<=total198-used)return true;
        if(victim==4)return false;
        slots[victim]=Slot{};
        std::fprintf(stderr,"park198 evicted cold host record at RAM limit\n");
    }
}
void save198(unsigned u,unsigned protect){
    auto &s=slots[u];
    check(!s.rid && !s.wide98 && !s.tail95,"198 active displacement");
    if(s.host198)return;
    if(s.held.empty()){s=Slot{};return;}
    const size_t need=be.candidate198(u,s.cap,s.held,map);
    if(!room198(need,protect) ||
       !be.transfer198(s.host198,owner198(u),u,s.cap,s.held,map,false)){
        std::fprintf(stderr,"park198 missed idle snapshot ready=%d\n",int(need!=0));
        s=Slot{};
        return;
    }
    check(s.host198 && s.host198.size198()==need,"198 incomplete snapshot");
}
int admit198(unsigned u,unsigned cap,unsigned busy,bool restore){
    // A failed admission must leave every lease and every host entry valid.
    const int mask=be.preview198(u,cap,busy);
    if(mask<0)return mask;
    check(!(unsigned(mask)&(busy|(1u<<u))) && mask<16,"198 victim mask");
    // Only an accepted fresh request may discard its old host prefix.
    // Free its budget before selecting any victims. A rejected request
    // leaves that prefix and the exact-extension path intact.
    if(!restore && slots[u].host198)slots[u]=Slot{};
    for(unsigned i=0;i<4;++i)if(mask&(1<<i))save198(i,u);
    check(be.book87(u,cap,busy)==mask,"198 admission changed");
    return mask;
}
