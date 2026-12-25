#pragma once
#include "limits183.hpp"
#ifdef OWN_LAB_SPAN171
#include "geometry171.hpp"
#endif
#include "order165.hpp"
#include <stdexcept>
#include <cstddef>
namespace tail170 {using std::size_t;}
namespace tail170 {
inline unsigned rows(long request) {
#ifdef OWN_LAB_CAP183
    auto &s=serve184::active(request);
    return s.tokens-s.aligned;
#else
#ifdef OWN_LAB_TRACE180
    if(trace180::trial(request).enabled)return trace180::trial(request).valid;
#endif
    switch(request) {
      case 1010:return 0;
      case 1070:case 1080:case 1050:case 1060:return 127;
      case 1030:case 1040:return 1;
      case 1090:case 1100:return 128;
      case 1110:case 1120:return 255;
      default:throw std::runtime_error("170 unknown endpoint");
    }
#endif
}
inline unsigned core(long request) {
#ifdef OWN_LAB_SPAN171
#ifdef OWN_LAB_EDGE175
    return unsigned(edge175::fixture(request).last())+(request==1010 ? 256u:0u);
#else
    return unsigned(span171::fixture(request).end());
#endif
#else
    return unsigned(matrix165::get(request).spans)*4096;
#endif
}
inline bool valid(long request,long n,long budget) {
    for (auto v:matrix165::table) if(v.request==request)
        return n==long(core(request)+rows(request)) && n>0 && n<=long(cap183::prompt) &&
            budget==96 && n+budget<=long(cap183::lease);
    return false;
}
inline unsigned keeps(long split,long n) {
#ifdef OWN_LAB_SPAN171
    if(split<4096 || split%256 || split>n || n-split>=256 || n>long(cap183::prompt))
#else
    if(split<4096 || split%4096 || split>n || n-split>=256 || n>long(cap183::prompt))
#endif
        throw std::runtime_error("170 block boundary");
    return n-split<128 ? unsigned(128-(n-split)):0;
}
inline long published(int source,long n) {
    if(source<0 || source>3 || n<1 || n>long(cap183::prompt))throw std::runtime_error("170 publication");
    return source==3 ? n:n/2;
}
}
namespace tail170 {
inline constexpr size_t ss=long(cap183::prompt)+64,page=4096;
struct Space {size_t mid,total;};
#ifdef OWN_LAB_SUFFIX218
inline Space extra218(unsigned r,size_t stride) {
    if(r!=256 || stride%64 || stride>ss || stride<=64)
        throw std::runtime_error("218 extended scratch");
    return {page+4*stride*r,3*page+5*stride*r};
}
#ifdef OWN_LAB_SPLIT260
// Scores of one half, marks of the whole tile.
inline Space halves260(unsigned r,size_t stride) {
    if(r!=256 || stride%64 || stride>ss || stride<=64)
        throw std::runtime_error("260 split scratch");
    return {page+4*stride*(r/2),3*page+(4*(r/2)+r)*stride};
}
#endif
#endif
#ifdef OWN_LAB_SHARE261
#ifdef OWN_LAB_HEAD267
constexpr unsigned least261=OWN_LAB_HEAD267;
#else
constexpr unsigned least261=96;
#endif
static_assert(least261>=8 && least261<=96 && least261%8==0);
// Scores and marks of the rows of one rank, at the full stride.
inline Space share261(unsigned r) {
    if(r<least261 || r>256 || r%8)throw std::runtime_error("261 shared scratch");
    return {page+4*ss*(r/8),3*page+5*ss*(r/8)};
}
#endif
inline Space scratch(unsigned r) {
    if(!r || r>255)throw std::runtime_error("170 scratch rows");
    return {page+4*ss*r,3*page+5*ss*r};
}
}
