#pragma once
#include <cstddef>
#include <stdexcept>
namespace cache163 {
constexpr unsigned tag=40;
constexpr unsigned capacity(unsigned layer) {
    if(layer<22 || layer>=40)throw std::invalid_argument("163 layer");
    return layer<31?36:40;
}
struct Location {unsigned pool,row;};
// Layout for the exclusive verifier lease. Pool zero leaves 48 rows
// for serial bypass. No region may straddle a noncontiguous allocation.
constexpr Location at(unsigned i){
    if(i<2)return {0,168+36*i};
    if(i<20)return {3+(i-2)/6,40+36*((i-2)%6)};
    if(i<26)return {6,120+36*(i-20)};
    if(i==26)return {7,0};
    if(i<30)return {0,48+40*(i-27)};
    if(i<42)return {1+(i-30)/6,40*((i-30)%6)};
    if(i<45)return {3+i-42,0};
    if(i<48)return {6,40*(i-45)};
    if(i<51)return {8+i-48,0};
    if(i<54)return {11,40*(i-51)};
    throw std::invalid_argument("163 region");
}
constexpr unsigned rows(unsigned p) {
    if(p<3)return 240;
    if(p<6)return 256;
    if(p==6)return 336;
    if(p==7)return 36;
    if(p<11)return 40;
    if(p==11)return 120;
    throw std::invalid_argument("163 pool");
}
constexpr bool valid() {
    unsigned used[12]={48};
    for(unsigned i=0;i<54;++i){
        auto a=at(i);
        auto n=capacity(22+i/3);
        if(a.row+n>rows(a.pool) || (a.pool==0 && a.row<48))return false;
        used[a.pool]+=n;
        for(unsigned j=0;j<i;++j){
            auto b=at(j);
            if(a.pool==b.pool && a.row<b.row+capacity(22+j/3) && b.row<a.row+n)return false;
        }
    }
    for(unsigned j=0;j<12;++j)if(used[j]!=rows(j))return false;
    return true;
}
static_assert(valid());
}
