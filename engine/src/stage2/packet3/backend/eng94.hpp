#pragma once
#include "stage2/packet2/kernels/math.hpp"

// MXFP8 uses a shared scale byte for each group of 32 codes. Precompute
// the scalar reference for every (scale,code) pair once on the CPU.
namespace eng94 {
struct alignas(64) Table {
    float value[256][256];
    Table() {
        for(unsigned s=0;s<256;++s)for(unsigned k=0;k<256;++k){
            const uint8_t group[33]={uint8_t(s),uint8_t(k)};
            value[s][k]=iq3::decode(iq3::Type::MXFP8,group,0);
        }
    }
    void unpack(const uint8_t* src,float* dst) const {
        for(int j=0;j<8;++j,src+=33,dst+=32){
            const auto *p=value[src[0]];
            for(int i=0;i<32;++i)dst[i]=p[src[i+1]];
        }
    }
};
inline const Table& table() {
    static const Table t;
    return t;
}
}
