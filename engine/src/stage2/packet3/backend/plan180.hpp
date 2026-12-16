#pragma once
#include <cstdint>
#include <stdexcept>
namespace trace180 {
struct Trial {
    unsigned valid=0,index=0;
    bool enabled=false;
    constexpr bool alternate()const{return index>=2;}
    constexpr bool selected()const{return index==1 || index==2;}
};
constexpr Trial trial(long key){
    switch(key){
        case 1010:case 1070:case 1080:return {};
        case 1030:case 1040:case 1050:case 1060:return {1,unsigned((key-1030)/10),true};
        case 1090:case 1100:case 1110:case 1120:return {2,unsigned((key-1090)/10),true};
        default:throw std::runtime_error("180 unexpected trial");
    }
}
enum Site : unsigned { stream_in, pre_in, norm_att, projection_a, projection_b, mix_a_pre, mix_a_post,
    mix_a_comb, norm_ffn, experts, prob, swiglu, mix_f_pre, mix_f_post, mix_f_comb, combined, stream_out, pre_out, count };
constexpr unsigned stride[count]={20480,4,5120,8192,5120,4,4,16,5120,6,6,7*2304,4,4,16,5120,20480,4};
constexpr unsigned expected_words(){
    unsigned n=0;
    for(unsigned s:stride)n+=s;
    return 40*n;
}
struct Track {
    unsigned seen[40]{},words=0;
    unsigned capture(int layer,Site kind,unsigned rows){
        unsigned i=unsigned(kind);
        if(layer<0 || layer>=40 || i>=count || !rows || rows>2 ||
           seen[layer]!=(1u<<i)-1u)throw std::runtime_error("180 site order");
        seen[layer]|=1u<<i;
        const unsigned n=stride[i]*rows;
        words+=n;
        return n;
    }
    void check(unsigned rows)const{
        if(rows>2 || words!=rows*expected_words())throw std::runtime_error("180 row count");
        for(unsigned v:seen)if(v!=(rows?(1u<<count)-1:0))throw std::runtime_error("180 missing site");
    }
};
}
