// CPU test of the host crew: every piece once, errors reach the caller, reuse, close.
#include "stage2/packet3/backend/crew273.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#define NEED(x) do{ if(!(x)){std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x);std::exit(1);} }while(0)
int main() {
    crew273::Crew none;                          // no threads: the caller does everything
    size_t sum=0;none.run(10,[&](size_t i){sum+=i;});NEED(sum==45);
    crew273::Crew crew;std::atomic<int> entered{0};
    crew.open(8,[&]{++entered;});crew.open(8,[&]{++entered;});NEED(crew.size()==8);
    for(int round=0;round<20000;++round) {
        const size_t n=round%67;std::vector<int> hits(n);
        crew.run(n,[&](size_t i){++hits[i];});   // each piece belongs to one thread
        for(int h:hits)NEED(h==1);
    }
    NEED(entered==8);
    for(int round=0;round<2000;++round) {
        bool caught=false;std::atomic<int> ran{0};
        try { crew.run(64,[&](size_t i){++ran;if(i==size_t(round%64))throw std::runtime_error("piece");}); }
        catch(const std::runtime_error &e){caught=std::string(e.what())=="piece";}
        NEED(caught && ran>=1 && ran<=64);
        std::atomic<int> after{0};crew.run(64,[&](size_t){++after;});NEED(after==64);
    }
    crew.close();NEED(crew.size()==0);crew.open(3,[]{});std::atomic<int> k{0};crew.run(100,[&](size_t){++k;});NEED(k==100);
    std::puts("crew273 PASS");
}
