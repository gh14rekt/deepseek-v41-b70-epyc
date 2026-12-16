#pragma once
#include "fixed_experts.hpp"
#include <array>
#include <span>

// Host prototype only. A source rank indexes the ascending complement of
// the fixed mask, as packed by host_q4.inc. Hot indices keep the file order.
namespace union36 {
using Plan=q4fixed::Plan;
constexpr unsigned cold=Plan::total-Plan::keep;
constexpr unsigned slots=4*256*6;
struct Run { unsigned src, dst, count; };
struct Mapping {
    std::array<int,Plan::total> index;
    std::array<unsigned,cold> source{};
    std::array<Run,cold> runs{};
    unsigned rows=0, copies=0;
};
// Keep established local ranks, emitting only contiguous runs of newly
// requested rows. The caller retains m across increments of one layer.
inline void append(Mapping &m,const Plan &plan,int layer,std::span<const unsigned> ids,bool first,bool tail47=false) {
    if(!plan.enabled || layer<22 || layer>=(tail47?40:37) ||
       (ids.size()!=slots && ids.size()!=slots/2 && ids.size()!=slots/4))
        throw std::invalid_argument("invalid route batch");
    if(first){m.index.fill(-1);m.rows=0;}
    m.copies=0;
    const auto &bank=plan.banks[layer];
    std::array<bool,Plan::total> used{};
    for (auto e:ids) {
        if (e>=Plan::total) throw std::invalid_argument("invalid route");
        used[e]=true;
    }
    unsigned rank=0;
    for (unsigned j=0;j<Plan::total;++j) {
        const unsigned e=bank.visit(j);
        const int hot=bank.local[e];
        if (hot>=0) {
            if (unsigned(hot)>=bank.active() || bank.source[hot]!=e) throw std::logic_error("hot rank");
            m.index[e]=hot;
            continue;
        }
        if (rank>=cold) throw std::logic_error("cold rank");
        if (used[e] && m.index[e]<0) {
            if(m.rows>=cold)throw std::logic_error("overflow cold rows");
            if (!m.copies || m.runs[m.copies-1].src+m.runs[m.copies-1].count!=rank)
                m.runs[m.copies++]={rank,m.rows,0};
            ++m.runs[m.copies-1].count;
            m.index[e]=bank.active()+m.rows;
            m.source[m.rows++]=e;
        }
        ++rank;
    }
    if (rank+bank.active()!=Plan::total) throw std::logic_error("bank size");
}
inline Mapping make(const Plan &plan,int layer,std::span<const unsigned> ids) {
    if(ids.size()!=slots)throw std::invalid_argument("expected all four routes for a middle layer");
    Mapping m{};
    append(m,plan,layer,ids,true);
    return m;
}
}
