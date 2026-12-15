#pragma once
#include <cstdint>
#include <istream>
#include <stdexcept>

namespace q4fixed {
// 128K serving profile, 22*384 + 18*144 resident.
// The list is immutable from upload to exit. There is no replacement policy.
struct Plan {
    static constexpr int first=22, layers=40, keep=144, total=384;
    struct Bank {
        uint16_t source[keep]={};
        int16_t local[total]={};
    } banks[layers];
    bool enabled=false;
    void read(std::istream &in) {
        enabled=false;
        for (int l=first;l<layers;++l) {
            int id;
            if (!(in>>id) || id!=l) throw std::invalid_argument("invalid fixed layer");
            auto &b=banks[l];
            for (auto &v:b.local) v=-1;
            for (int j=0;j<keep;++j) {
                if (!(in>>id) || id<0 || id>=total || b.local[id]>=0)
                    throw std::invalid_argument("invalid fixed expert");
                b.local[id]=int16_t(j);
                b.source[j]=uint16_t(id);
            }
        }
        in>>std::ws;
        if (!in.eof() || in.bad()) throw std::invalid_argument("trailing fixed plan data");
        enabled=true;
    }
};
}
