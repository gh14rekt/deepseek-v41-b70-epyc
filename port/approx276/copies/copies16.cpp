// Card-to-card and host-to-card copies on the copy engines. Same mapping of peer memory as the engine (xchgp8.hpp). Prints GB/s (1e9).
#include "xchgp8.hpp"
#include <sched.h>
#include <cstdlib>
#include <algorithm>
#include <thread>
#include <atomic>
#include <array>
#include <chrono>
#include <functional>
#include <string>
#include <vector>
using namespace std;
static size_t AW=(9u*(128u<<20))/4;
struct Card { sycl::queue q; string bdf; ze_command_list_handle_t l[2]{}; float *host=nullptr; };
static void ze(ze_result_t r,const char *w){if(r)throw runtime_error(string(w)+" "+to_string(unsigned(r)));}
int main(int n,char **v){
    if(n>2)AW=strtoull(v[2],nullptr,10);const size_t MB=1u<<20,B=128*MB;const int reps=n>1?atoi(v[1]):7;
    vector<Card> c;
    for(auto &d:sycl::device::get_devices(sycl::info::device_type::gpu)){
        Card k{sycl::queue(sycl::context(d),d,sycl::property::queue::in_order()),d.get_info<sycl::ext::intel::info::device::pci_address>()};c.push_back(k);}
    {const string o="83 87 a3 23 27 c3 c7 e3";sort(c.begin(),c.end(),[&](auto &a,auto &b){return o.find(a.bdf.substr(5,2))<o.find(b.bdf.substr(5,2));});}if(c.size()!=8)throw runtime_error("need 8 cards, have "+to_string(c.size()));
    for(int i=0;i<8;i++){
        auto x=sycl::get_native<tp8::l0>(c[i].q.get_context());auto d=sycl::get_native<tp8::l0>(c[i].q.get_device());
        uint32_t m=0;ze(zeDeviceGetCommandQueueGroupProperties(d,&m,nullptr),"groups");vector<ze_command_queue_group_properties_t> g(m,{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
        ze(zeDeviceGetCommandQueueGroupProperties(d,&m,g.data()),"groups");int o=-1;for(uint32_t j=0;j<m;j++)if((g[j].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)&&!(g[j].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)){o=j;break;}
        if(o<0)throw runtime_error("no copy engine");
        for(int s=0;s<2;s++){ze_command_queue_desc_t q{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};q.ordinal=o;q.index=0;q.flags=ZE_COMMAND_QUEUE_FLAG_IN_ORDER;q.mode=ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;ze(zeCommandListCreateImmediate(x,d,&q,&c[i].l[s]),"list");}
        ze_host_mem_alloc_desc_t h{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};void *p=nullptr;ze(zeMemAllocHost(x,&h,B,65536,&p),"host");c[i].host=(float*)p;fill_n(c[i].host,B/4,1.f);
        printf("tile %d %s copy group %d engines %u\n",i,c[i].bdf.c_str(),o,g[o].numQueues);
    }
    vector<sycl::queue> qs;for(auto &k:c)qs.push_back(k.q);
    static tp8::Arenas A;A.allocate(qs,AW);                 // slot j of a card receives from card j, slot 8 is its own source
    struct T{int from,to;};                                     // to: a card, 8 = upload from the host, 9 = download to it
    auto run=[&](const vector<T> &t){vector<double> s;for(int r=0;r<reps+1;r++){auto a=chrono::steady_clock::now();
            for(auto &x:t){float *dst,*src;if(x.to==8){dst=A.p[x.from][x.from]+8*B/4;src=c[x.from].host;}else if(x.to==9){dst=c[x.from].host;src=A.p[x.from][x.from]+8*B/4;}
                else{dst=A.p[x.from][x.to]+x.from*(B/4);src=A.p[x.from][x.from]+8*B/4;}
                ze(zeCommandListAppendMemoryCopy(c[x.from].l[0],dst,src,B,nullptr,0,nullptr),"copy");}
            for(auto &x:t)ze(zeCommandListHostSynchronize(c[x.from].l[0],UINT64_MAX),"sync");
            double e=chrono::duration<double>(chrono::steady_clock::now()-a).count();if(r)s.push_back(e);}
        sort(s.begin(),s.end());return double(B)*t.size()/s[s.size()/2]/1e9;};

    // The engine's X3: every card holds a 1792 x 2304 float plane, owns 288 columns and writes them into the same place on seven peers.
    const uint32_t W=288*4,P=2304*4,R=1792;const size_t S=size_t(P)*R;
    vector<array<ze_command_list_handle_t,8>> xl(8);                 // one more in-order list per card on the same engine is not needed; list 0 is used
    typedef vector<vector<int>> Sch;                                 // round -> partner of every card
    auto xr=[](vector<int> k){Sch s;for(int x:k){vector<int> p;for(int i=0;i<8;i++)p.push_back(i^x);s.push_back(p);}return s;};
    auto ring=[]{Sch s;for(int k=1;k<8;k++){vector<int> p;for(int i=0;i<8;i++)p.push_back((i+k)&7);s.push_back(p);}return s;};
    // round robin tournament with a first round given: 1-factorisations by search
    auto table=[&](vector<array<int,2>> firstpairs){Sch s;vector<vector<char>> used(8,vector<char>(8,0));auto add=[&](vector<array<int,2>> q){vector<int> p(8);for(auto &e:q){p[e[0]]=e[1];p[e[1]]=e[0];used[e[0]][e[1]]=used[e[1]][e[0]]=1;}s.push_back(p);};add(firstpairs);
        function<bool()> go=[&]{if(s.size()==7)return true;vector<int> p(8,-1);function<bool()> f=[&]{int i=0;while(i<8&&p[i]>=0)i++;if(i==8){s.push_back(p);if(go())return true;s.pop_back();return false;}for(int j=i+1;j<8;j++)if(p[j]<0&&!used[i][j]){p[i]=j;p[j]=i;used[i][j]=used[j][i]=1;if(f())return true;p[i]=p[j]=-1;used[i][j]=used[j][i]=0;}return false;};return f();};
        if(!go())throw runtime_error("no table");return s;};

    // the engine's payload: strip of the activation plane + (carry) a slice of the previous FFN output, tags left out
    const uint32_t CW=640*4,CP=5120*4,CR=256;const size_t OB=S+4096;
    vector<ze_event_pool_handle_t> pool(8);vector<ze_event_handle_t> gate(8);vector<float*> load(8);const size_t LN=(256*MB)/4;
    for(int i=0;i<8;i++){auto x=sycl::get_native<tp8::l0>(c[i].q.get_context());auto d=sycl::get_native<tp8::l0>(c[i].q.get_device());
        ze_event_pool_desc_t p{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,ZE_EVENT_POOL_FLAG_HOST_VISIBLE,1};ze(zeEventPoolCreate(x,&p,1,&d,&pool[i]),"pool");
        ze_event_desc_t e{ZE_STRUCTURE_TYPE_EVENT_DESC,nullptr,0,ZE_EVENT_SCOPE_FLAG_HOST,ZE_EVENT_SCOPE_FLAG_HOST};ze(zeEventCreate(pool[i],&e,&gate[i]),"event");
        load[i]=sycl::malloc_device<float>(LN,c[i].q);c[i].q.fill(load[i],1.f,LN).wait();}
    typedef array<vector<int>,8> Ord;                                // per card: list of peers; every peer appears `parts` times
    struct Res{double all;array<double,8> end;};
    array<double,8> lag{};bool small=false,tags=false;double jitter=0;unsigned js=7;
    auto shot=[&](const Ord &o,int parts,int carry,int chain,bool busy){Res r{};
        array<array<int,8>,8> done{};
        for(int i=0;i<8;i++){ze(zeCommandListAppendWaitOnEvents(c[i].l[0],1,&gate[i]),"wait");
            for(int q=0;q<chain;q++){done={};
            auto car=[&](int j){auto *src=(char*)A.p[i][i]+OB,*dst=(char*)A.p[i][j]+OB;ze_copy_region_t g{0,0,0,CW,CR,1};ze(zeCommandListAppendMemoryCopyRegion(c[i].l[0],dst+i*CW,&g,CP,CP*CR,src+i*CW,&g,CP,CP*CR,nullptr,0,nullptr),"carry");};
            for(int j:o[i]){auto *src=(char*)A.p[i][i],*dst=(char*)A.p[i][j];uint32_t rows=R/parts,at=done[i][j]++*rows;
                ze_copy_region_t g{0,0,0,W,rows,1};ze(zeCommandListAppendMemoryCopyRegion(c[i].l[0],dst+i*W+size_t(at)*P,&g,P,P*rows,src+i*W+size_t(at)*P,&g,P,P*rows,nullptr,0,nullptr),"strip");
                if(small){auto *a=(char*)A.p[i][i]+OB+CP*CR+4096,*b=(char*)A.p[i][j]+OB+CP*CR+4096;ze_copy_region_t m{0,0,0,512,2,1};ze(zeCommandListAppendMemoryCopyRegion(c[i].l[0],b+512*i,&m,4096,8192,a+512*i,&m,4096,8192,nullptr,0,nullptr),"mix");ze(zeCommandListAppendMemoryCopy(c[i].l[0],b+8192+2048*i,a+8192+2048*i,2048,nullptr,0,nullptr),"comb");}
                if(carry==1&&done[i][j]==parts)car(j);}
            if(tags){ze(zeCommandListAppendBarrier(c[i].l[0],nullptr,0,nullptr),"barrier");for(int j:o[i])ze(zeCommandListAppendMemoryCopy(c[i].l[0],(char*)A.p[i][j]+OB+CP*CR+65536+64*i,(char*)A.p[i][i]+OB+CP*CR+69632,64,nullptr,0,nullptr),"tag");}
            if(carry==2)for(int j:o[i])if(done[i][j]>0){car(j);done[i][j]=-99;}}}
        vector<sycl::event> ev;
        if(busy)for(int i=0;i<8;i++){float *l=load[i];ev.push_back(c[i].q.parallel_for(sycl::nd_range<1>(1<<20,64),[=](sycl::nd_item<1> it){size_t g=it.get_global_id(0);float a=0;for(size_t k=0;k<LN*4;k+=1<<20)a+=l[(k+g)&(LN-1)];if(a<0)l[g]=a;}));}
        auto a=chrono::steady_clock::now();{array<double,8> w=lag;if(jitter>0)for(auto &x:w){js=js*1664525u+1013904223u;x+=jitter*((js>>8)%1000)/1000.;}unsigned todo=255;while(todo){double n=chrono::duration<double,milli>(chrono::steady_clock::now()-a).count();for(int i=0;i<8;i++)if(todo>>i&1&&n>=w[i]){zeEventHostSignal(gate[i]);todo&=~(1u<<i);}}}
        unsigned left=255;while(left)for(int i=0;i<8;i++)if(left>>i&1&&zeCommandListHostSynchronize(c[i].l[0],0)==ZE_RESULT_SUCCESS){r.end[i]=chrono::duration<double,milli>(chrono::steady_clock::now()-a).count();left&=~(1u<<i);}
        r.all=*max_element(r.end.begin(),r.end.end());for(int i=0;i<8;i++)zeEventHostReset(gate[i]);for(auto &e:ev)e.wait();return r;};
    auto med=[&](const Ord &o,int parts,int carry,int chain,bool busy,int n){vector<Res> v;for(int k=0;k<n;k++)v.push_back(shot(o,parts,carry,chain,busy));sort(v.begin(),v.end(),[](auto &a,auto &b){return a.all<b.all;});Res m=v[n/2];for(int i=0;i<8;i++){vector<double> e;for(auto &q:v)e.push_back(q.end[i]);sort(e.begin(),e.end());m.end[i]=e[n/2];}return m;};
    auto show=[&](const char *n,Res r,int chain=1){printf("%-44s %6.3f  end by card",n,r.all/chain);for(double e:r.end)printf(" %5.2f",e/chain);puts("");fflush(stdout);};
    auto xo=[&](vector<int> k,int parts=1){Ord o;for(int i=0;i<8;i++)for(int p=0;p<parts;p++)for(int x:k)o[i].push_back(i^x);return o;};
    const vector<int> now{3,7,6,1,2,5,4};auto E=xo(now);shot(E,1,1,1,false);
    {auto e=c[0].q.parallel_for(sycl::range<1>(1),[](sycl::id<1>){});e.wait();auto a=chrono::steady_clock::now();shot(E,1,0,1,true);for(auto &k:c)k.q.wait();printf("busy kernel + exchange %.2f ms\n",chrono::duration<double,milli>(chrono::steady_clock::now()-a).count());}
    puts("ms per exchange");


    // the engine's way: a thread per card, a short kernel, a barrier that signals an event, copies appended behind a wait on it
    const int NE=4000;vector<ze_event_pool_handle_t> P2(8);vector<vector<ze_event_handle_t>> ev2(8);vector<ze_command_list_handle_t> cl(8);
    for(int i=0;i<8;i++){auto x=sycl::get_native<tp8::l0>(c[i].q.get_context());auto d=sycl::get_native<tp8::l0>(c[i].q.get_device());
        ze_event_pool_desc_t p{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,0,(uint32_t)NE};ze(zeEventPoolCreate(x,&p,1,&d,&P2[i]),"pool2");ev2[i].resize(NE);
        for(int k=0;k<NE;k++){ze_event_desc_t e{ZE_STRUCTURE_TYPE_EVENT_DESC,nullptr,(uint32_t)k,ZE_EVENT_SCOPE_FLAG_DEVICE,ZE_EVENT_SCOPE_FLAG_DEVICE};ze(zeEventCreate(P2[i],&e,&ev2[i][k]),"event2");}
        auto n=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(c[i].q);cl[i]=std::get<ze_command_list_handle_t>(n);}
    struct Mode{const char *n;int gated,carry,small,load,cross;double slow;int half=0,pack=0,unpack=0;};const size_t HA=32*MB,HC=48*MB;int used=0;
    auto threads=[&](Mode m,int reps2){
        atomic<int> at{0},go{-1};vector<array<double,8>> E2(reps2);vector<array<double,8>> A2(reps2);vector<thread> th;int base=used;used+=reps2;if(used>NE)throw runtime_error("events");
        chrono::steady_clock::time_point t0;
        for(int i=0;i<8;i++)th.emplace_back([&,i]{cpu_set_t cs;CPU_ZERO(&cs);CPU_SET(sched_getcpu()/16*16+2*i,&cs);sched_setaffinity(0,sizeof cs,&cs);
          for(int r=0;r<reps2;r++){at++;while(go.load()<r)__builtin_ia32_pause();
            auto us=[&]{return chrono::duration<double,milli>(chrono::steady_clock::now()-t0).count();};
            auto L=c[i].l[0];auto e=ev2[i][base+r];
            float *src0=A.p[i][i]+size_t(0);int ii=i;
            if(m.gated)ze(zeCommandListAppendWaitOnEvents(L,1,&gate[i]),"g");
            else{c[i].q.parallel_for(sycl::range<1>(1792*W/4),[=](sycl::id<1> k){src0[(k[0]/(W/4))*(P/4)+ii*(W/4)+k[0]%(W/4)]=float(k[0]);});
            if(m.pack){auto *h=(sycl::half*)((char*)A.p[i][i]+HA),*hc=(sycl::half*)((char*)A.p[i][i]+HC);const float *f=src0,*fc=(const float*)((char*)A.p[i][i]+OB);const bool lin=m.half==2;
                c[i].q.parallel_for(sycl::nd_range<1>(size_t(1792)*288,32),[=](sycl::nd_item<1> it){size_t k=it.get_global_id(0),y=k/288,x=k%288;h[lin?size_t(ii)*1792*288+k:y*2304+ii*288+x]=sycl::half(f[y*2304+ii*288+x]);});
                if(m.carry)c[i].q.parallel_for(sycl::nd_range<1>(size_t(256)*640,32),[=](sycl::nd_item<1> it){size_t k=it.get_global_id(0),y=k/640,x=k%640;hc[lin?size_t(ii)*256*640+k:y*5120+ii*640+x]=sycl::half(fc[y*5120+ii*640+x]);});}
            ze(zeCommandListAppendBarrier(cl[i],e,0,nullptr),"sig");ze(zeCommandListAppendWaitOnEvents(L,1,&e),"w");}
            const int seq[7]={3,7,6,1,2,5,4};
            for(int x:seq){int j=i^x;char *D=(char*)A.p[i][j],*Q=(char*)A.p[i][i];
                if(m.half==1){ze_copy_region_t g{0,0,0,W/2,R,1};ze(zeCommandListAppendMemoryCopyRegion(L,D+HA+i*W/2,&g,P/2,P/2*R,Q+HA+i*W/2,&g,P/2,P/2*R,nullptr,0,nullptr),"half strip");}
                else if(m.half==2)ze(zeCommandListAppendMemoryCopy(L,D+HA+size_t(i)*W/2*R,Q+HA+size_t(i)*W/2*R,size_t(W/2)*R,nullptr,0,nullptr),"half block");
                else{ze_copy_region_t g{0,0,0,W,R,1};ze(zeCommandListAppendMemoryCopyRegion(L,D+i*W,&g,P,P*R,Q+i*W,&g,P,P*R,nullptr,0,nullptr),"strip");}
                if(m.small){auto *a=(char*)A.p[i][i]+OB+CP*CR+4096,*b=(char*)A.p[i][j]+OB+CP*CR+4096;ze_copy_region_t q{0,0,0,512,2,1};ze(zeCommandListAppendMemoryCopyRegion(L,b+512*i,&q,4096,8192,a+512*i,&q,4096,8192,nullptr,0,nullptr),"mix");ze(zeCommandListAppendMemoryCopy(L,b+8192+2048*i,a+8192+2048*i,2048,nullptr,0,nullptr),"comb");}
                if(m.carry&&m.half==1){ze_copy_region_t q{0,0,0,CW/2,CR,1};ze(zeCommandListAppendMemoryCopyRegion(L,D+HC+i*CW/2,&q,CP/2,CP/2*CR,Q+HC+i*CW/2,&q,CP/2,CP/2*CR,nullptr,0,nullptr),"half carry");}
                else if(m.carry&&m.half==2)ze(zeCommandListAppendMemoryCopy(L,D+HC+size_t(i)*CW/2*CR,Q+HC+size_t(i)*CW/2*CR,size_t(CW/2)*CR,nullptr,0,nullptr),"half carry block");
                else if(m.carry){ze_copy_region_t q{0,0,0,CW,CR,1};ze(zeCommandListAppendMemoryCopyRegion(L,(char*)A.p[i][j]+OB+i*CW,&q,CP,CP*CR,(char*)A.p[i][i]+OB+i*CW,&q,CP,CP*CR,nullptr,0,nullptr),"carry");}
                if(m.slow>0){double q=us()+m.slow;while(us()<q);}}
            if(m.load){float *l=load[i];size_t n=LN;int w=m.load;c[i].q.parallel_for(sycl::nd_range<1>(1<<20,64),[=](sycl::nd_item<1> it){size_t g=it.get_global_id(0);float a=0;for(size_t k=0;k<n*w/2;k+=1<<20)a+=l[(k+g)&(n-1)];if(a<0)l[g]=a;});}
            A2[r][i]=us();ze(zeCommandListHostSynchronize(L,UINT64_MAX),"sync");
            if(m.unpack){float *f=A.p[i][i]+size_t(0),*fc=(float*)((char*)A.p[i][i]+OB);const auto *h=(const sycl::half*)((char*)A.p[i][i]+HA),*hc=(const sycl::half*)((char*)A.p[i][i]+HC);const bool lin=m.half==2;
                c[i].q.parallel_for(sycl::nd_range<1>(size_t(1792)*2304,32),[=](sycl::nd_item<1> it){size_t k=it.get_global_id(0),y=k/2304,x=k%2304;f[k]=lin?h[(x/288)*1792*288+y*288+x%288]:h[k];});
                if(m.carry)c[i].q.parallel_for(sycl::nd_range<1>(size_t(256)*5120,32),[=](sycl::nd_item<1> it){size_t k=it.get_global_id(0),y=k/5120,x=k%5120;fc[k]=lin?hc[(x/640)*256*640+y*640+x%640]:hc[k];});
                c[i].q.wait();}
            E2[r][i]=us();
            if(m.cross){float *a=A.p[i][i];array<float*,8> pr;for(int j=0;j<8;j++)pr[j]=A.p[i][j];c[i].q.parallel_for(sycl::range<1>(8),[=](sycl::id<1> k){if(int(k[0])!=ii)pr[k[0]][(1u<<26)+16*ii]=a[k[0]];});}
            c[i].q.wait();at++;}});
        for(int r=0;r<reps2;r++){while(at.load()<16*r+8)__builtin_ia32_pause();t0=chrono::steady_clock::now();go=r;
            if(m.gated){this_thread::sleep_for(chrono::microseconds(400));t0=chrono::steady_clock::now();for(int i=0;i<8;i++)zeEventHostSignal(gate[i]);}
            while(at.load()<16*r+16)__builtin_ia32_pause();if(m.gated)for(int i=0;i<8;i++)zeEventHostReset(gate[i]);}
        for(auto &t:th)t.join();Res z{};double all=0,ap=0;vector<double> w;
        for(int i=0;i<8;i++){vector<double> e,q;for(auto &x:E2)e.push_back(x[i]);for(auto &x:A2)q.push_back(x[i]);sort(e.begin(),e.end());sort(q.begin(),q.end());z.end[i]=e[reps2/2];ap=max(ap,q[reps2/2]);}
        for(auto &x:E2)w.push_back(*max_element(x.begin(),x.end()));sort(w.begin(),w.end());z.all=w[reps2/2];char b[120];snprintf(b,120,"%s [app %.2f]",m.n,ap);show(b,z);};

    printf("arena words %zu\n",A.words);
    auto shift=[&](size_t b){for(auto &r:A.p)for(auto &x:r)x+=b/4;};
    for(int rep=0;rep<3;rep++){
        threads({"FP32",0,1,1,0,0,0},61);threads({"FP32 no carry",0,0,1,0,0,0},61);
        threads({"FP16 plane",0,1,1,0,0,0,1,0,0},61);threads({"FP16 plane no carry",0,0,1,0,0,0,1,0,0},61);
        threads({"FP16 blocks",0,1,1,0,0,0,2,0,0},61);threads({"FP16 blocks no carry",0,0,1,0,0,0,2,0,0},61);
        threads({"FP16 plane + pack",0,1,1,0,0,0,1,1,0},61);threads({"FP16 blocks + pack",0,1,1,0,0,0,2,1,0},61);
        threads({"FP16 plane + pack + unpack",0,1,1,0,0,0,1,1,1},61);threads({"FP16 blocks + pack + unpack",0,1,1,0,0,0,2,1,1},61);}
    A.close(qs);puts("END");
}
