#ifdef OWN_LAB_ROWS250
#if defined(OWN_LAB_TUNE233) || defined(OWN_LAB_PROJ237) || defined(OWN_LAB_SMALL250) || !defined(OWN_LAB_SERVICE238) || !defined(OWN_LAB_SAMPLE231)
#error 250 requires the fixed TP8 serving path
#endif
static constexpr unsigned selection250=OWN_LAB_ROWS250;
static_assert(selection250 && !(selection250 & ~0x8fffu));
std::atomic<unsigned> verify250{0};
bool enable250=false;
bool test250=false;
bool shadow250=false;
struct alignas(64) Tally250 {
    struct Count { unsigned long long all=0,bare=0,base=0,used=0,seen=0; };
    Count use[4][8]{};
};
struct Copies250 {
    unsigned group,width;
    std::vector<float> prior,candidate;
};
struct alignas(64) Proof250 { std::vector<Copies250> comparisons; };
Proof250 proof250s[8];
Tally250 counts250[8]{};
private:
template<class DK>
static constexpr int rank250(){
    using namespace ops41sycl;
    if constexpr(std::is_same_v<DK,GemvQ8P<256,ActF32>>)return 0;
    if constexpr(std::is_same_v<DK,GemvQ8P<72,ActF32>>)return 1;
    if constexpr(std::is_same_v<DK,GemvQ8P<128,ActF32>>)return 2;
    if constexpr(std::is_same_v<DK,GemvQ8P<40,ActF32>>)return 3;
    return -1;
}
template<class DK,class RD>
bool measured250(int c,DK dk,size_t xs,size_t ys,unsigned mt){
    constexpr int g=rank250<DK>();
    if constexpr(g>=0){
        constexpr unsigned rows[]={640,640,1024,4096},xn[]={0,0,1024,0};
        constexpr unsigned xp[]={8192,16128,32768,1280},yp[]={5120,5120,8192,32768};
        if(!mt_heads || active36 || partial170 || dr_step || !mt || mt>8 ||
           verify250.load(std::memory_order_relaxed)!=mt || o.tp!=8 || dk.rows!=rows[g] || dk.xn!=xn[g] || xs!=xp[g] || ys!=yp[g])
            return false;
        auto& m=counts250[c].use[g][mt-1];
        ++m.all;
        if(!std::is_same_v<RD,ops41sycl::NoRows> || xt[c].on || packed78)return false;
        ++m.bare;
        return true;
    }else return false;
}
template<class DK>
bool switch250(int c,const ops41sycl::DenseRowsM<DK,16>& d){
    constexpr int g=rank250<DK>();
    static_assert(g>=0);
    using namespace ops41sycl;
    const unsigned mt=d.mt;
    auto& count=counts250[c].use[g][mt-1];
    ++count.base;
    if(mt%2 || (g==3 && mt!=8) || !(selection250 & (1u<<(g*4+mt/2-1))))return false;
    if(!qs[c].is_in_order() || d.x==d.y || !d.w || !d.y || !d.x)
        throw std::runtime_error("250 queue or input");
    ++count.used;
    const bool shadow=shadow250;
    const unsigned width=d.k.rows;
    auto copy=[&](std::vector<float>& dst) {
        dst.resize(width*mt);
        for(unsigned j=0;j<mt;++j)
            qs[c].memcpy(dst.data()+size_t(j)*width,d.y+size_t(j)*d.ys,width*sizeof(float));
    };
    auto& pairs=proof250s[c].comparisons;
    if(shadow) {
        pairs.push_back({unsigned(g),mt,{},{}});
        using Old=std::decay_t<decltype(d)>;
        launch_rows<0>(c,d.n(),0,RowsP<Old>{d});
        copy(pairs.back().prior);
    }
    constexpr unsigned cols=ops41sycl::dense_cols_v<DK>/32;
    static_assert(cols==(g==0?256:g==1?72:g==2?128:40));
    auto ws=[&]<unsigned T,unsigned R,unsigned X,unsigned PF=0>(){
        using K=DenseRowsWS<WsQ8<cols>,T,R,X,0,PF>;
        if(mt%T || width%R || d.k.xn%R)throw std::runtime_error("250 tile extent");
        const K k{{d.k.rows,d.k.xn},d.w,d.x,d.xs,d.y,d.ys,mt,mt/T};
        launch_rows<0>(c,k.n(),0,RowsP<K>{k});
    };
    if constexpr(g==0) {
        if(mt==2)ws.template operator()<1,1,1>();
        else if(mt==4 || mt==6)ws.template operator()<2,1,2,5>();
        else ws.template operator()<2,2,2,5>();
    } else if constexpr(g==1)ws.template operator()<2,2,2,5>();
    else if constexpr(g==2) {
        if(mt==2)ws.template operator()<1,1,1>();
        else if(mt==4)ws.template operator()<2,1,1>();
        else ws.template operator()<2,2,2,5>();
    } else ws.template operator()<4,4,2>();
    if(shadow)copy(pairs.back().candidate);
    return true;
}
public:
void begin250(int arm){
    if(verify250.load() || enable250 || test250!=bool(arm) || shadow250)
        throw std::runtime_error("250 repeated proof");
    test250=true;
    shadow250=enable250=bool(arm);
}
void collect250(unsigned width,std::vector<float> &all){
    if(!test250 || verify250.load() || target231.size()!=width*129280ull)
        throw std::runtime_error("250 incomplete readback");
    for(float a:target231)if(!std::isfinite(a))throw std::runtime_error("250 nonfinite target");
    all.insert(all.end(),target231.begin(),target231.end());
}
void confirm250(){
    if(!test250 || !enable250 || !shadow250 || verify250.load())
        throw std::runtime_error("250 proof state");
    unsigned mask=0;
    for(int c=0;c<8;++c){
        qs[c].wait_and_throw();
        for(const auto& v:proof250s[c].comparisons){
            if(v.prior.empty() || v.prior.size()!=v.candidate.size() ||
               std::memcmp(v.prior.data(),v.candidate.data(),v.prior.size()*sizeof(float)))
                throw std::runtime_error("250 real activation disagreement");
            for(float f:v.prior)if(!std::isfinite(f))
                throw std::runtime_error("250 nonfinite");
            ++counts250[c].use[v.group][v.width-1].seen;
        }
        proof250s[c].comparisons.clear();
        unsigned rankmask=0;
        for(unsigned g=0;g<4;++g)for(unsigned w=1;w<=8;++w){
            const auto& m=counts250[c].use[g][w-1];
            const auto& first=counts250[0].use[g][w-1];
            if(m.bare>m.all || m.base>m.bare || m.used>m.base ||
               m.used!=first.used || m.seen!=m.used)
                throw std::runtime_error("250 incomplete coverage");
            if(m.used){
                if((w&1u) || m.used!=m.base)throw std::runtime_error("250 ineligible rows");
                rankmask|=1u<<(4*g+w/2-1);
            }
        }
        if(rankmask!=selection250)throw std::runtime_error("250 missing shape");
        mask|=rankmask;
    }
    shadow250=test250=false;
    std::fprintf(stderr,"proof250 mask=%u ranks=8 widths=4 logits=2585600 shadow=1 sampled=1 parity=1\n",mask);
    for(auto &rank:counts250)rank=Tally250{};
}
// Aggregate counters since boot. Called only at a request boundary on the worker
// thread, outside any parallel rank dispatch. No request or token identifiers.
void usage250() const {
    if(!enable250 || test250)return;
    for(unsigned c=0;c<8;++c){
        unsigned long long all=0,bare=0,base=0,used=0;
        unsigned active=0;
        for(unsigned g=0;g<4;++g)for(unsigned w=1;w<=8;++w){
            const auto &m=counts250[c].use[g][w-1];
            all+=m.all;
            bare+=m.bare;
            base+=m.base;
            used+=m.used;
            if(m.used && !(w&1u))active|=1u<<(4*g+w/2-1);
        }
        std::fprintf(stderr,"usage250 rank=%u all=%llu bare=%llu base=%llu used=%llu mask=%u\n",
                     c,all,bare,base,used,active);
    }
}
#endif
