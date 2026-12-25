#pragma once
// Host reference for global TP sampling. The caller provides one independent
// uniform per *kept* position. Rows after the first draft mismatch are ignored.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace sample231 {
// min_p keeps the tokens whose probability, after temperature, is at least that
// share of the most likely token's. top_p is taken over the whole distribution.
// Both keep a prefix of the same order, so together they keep the shorter one.
inline bool valid(float t, float p, float m=0.f) {
    return t >= 0.f && t <= 2.f && p > 0.f && p <= 1.f && m >= 0.f && m <= 1.f;
}

// Negative infinity masks a token. The same lower-ID tie break as tp_argmax
// also orders tied candidates at the edge of a nucleus.
inline int maximum(const float *x, std::size_t n) {
    if (!x || !n || n > std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid vocabulary");
    float best = -std::numeric_limits<float>::infinity();
    int id = -1;
    for (int i = 0; i < int(n); ++i) {
        if (!(x[i] < std::numeric_limits<float>::infinity()))
            throw std::invalid_argument("nonfinite target");
        if (x[i] > best) { best = x[i]; id = i; }
    }
    if (id < 0) throw std::invalid_argument("masked vocabulary");
    return id;
}

inline int draw(const float *x, std::size_t n, float t, float p, double unit, const int *expected=nullptr, float m=0.f) {
    if (!valid(t,p,m) || !(unit >= 0. && unit < 1.))
        throw std::invalid_argument("invalid sampling parameters");
    const int best = maximum(x,n);
    if (expected && best != *expected) throw std::runtime_error("231 target head mismatch");
    if (t == 0.f) return best;
    const double hi = x[best];
    // Chunk sums keep the low-probability tail when the peak is very sharp.
    std::vector<double> weight(n);
    double total = 0.;
    std::array<double,64> buckets{};
    const auto bucket = [](double z) { return z >= 63. ? 63 : int(z); };
    for (std::size_t base=0; base<n; base+=256) {
        double chunk = 0.;
        const std::size_t end = std::min(n,base+256);
        for (std::size_t i=base; i<end; ++i) {
            const double gap = (hi-double(x[i]))/double(t);
            const double w = std::exp(-gap);
            weight[i]=w;
            chunk+=w;
            if (p < 1.f) buckets[bucket(gap)]+=w;
        }
        total+=chunk;
    }
    if (p == 1.f && m > 0.f) {
        // Weights are relative to the best token. One running sum in token
        // order, so that the shortcut below adds the same terms.
        double kept=0.;
        for (std::size_t i=0; i<n; ++i) if (weight[i]>=double(m)) kept+=weight[i];
        const double cut=unit*kept;
        int last=best;
        double cdf=0.;
        for (int i=0; i<int(n); ++i) if (weight[i]>=double(m)) {
            last=i; cdf+=weight[i];
            if (cut<cdf) return i;
        }
        return last;
    }
    if (p == 1.f) {
        const double cut = unit*total;
        int last=best;
        double cdf=0.;
        for (int i=0; i<int(n); ++i) {
            const double w=weight[i];
            if (w>0.) {
                last=i; cdf+=w;
                if (cut < cdf) return i;
            }
        }
        return last;
    }
    const double target = double(p)*total;
    if (target <= 1.) return best;
    // Buckets only bound the candidate list. The cutoff and draw use exact
    // descending logits, over the complete vocabulary across all cards.
    int edge=0;
    double mass=buckets[0];
    while (edge<63 && mass<target) mass+=buckets[++edge];
    std::vector<int> ids;
    ids.reserve(std::min(n,std::size_t(1024)));
    for (;;) {
        ids.clear();
        for (int i=0; i<int(n); ++i) {
            if (weight[i]>0. && (edge==63 || (hi-double(x[i]))/double(t)<edge+1.))
                ids.push_back(i);
        }
        std::sort(ids.begin(),ids.end(),[&](int a,int b) {
            return x[a]>x[b] || (x[a]==x[b] && a<b);
        });
        double prefix=0.;
        std::size_t count=0;
        bool low=false;
        while (count<ids.size() && prefix<target && !(low=weight[ids[count]]<double(m))) prefix+=weight[ids[count++]];
        if (prefix<target && !low && edge<63) { edge=63; continue; }
        const double cut=unit*prefix;
        double cdf=0.;
        for (std::size_t j=0; j<count; ++j) {
            cdf+=weight[ids[j]];
            if (cut<cdf) return ids[j];
        }
        return ids[count-1];
    }
}

// Fast path for a peaked TP8 target. A result is accepted only if every
// completion of the unknown tail mass gives the same choice. Otherwise we
// use the full reference above, with the original uniform (no second draw).
inline int bounded(const float *x, std::size_t n, float t, float p, double unit, int head, bool *dense=nullptr, float m=0.f) {
    if (!x || n!=129280 || head<0 || std::size_t(head)>=n || !std::isfinite(x[head]) ||
        !valid(t,p,m) || !(t>0.f && unit>=0. && unit<1.))
        return -1;
    struct Candidate { int id; double weight; };
    std::array<Candidate,2048> a;
    int k=0;
    const double hi=x[head];
    // Round outwards. Even near a float32 boundary no omitted term can
    // have a gap below 16*T. exp(-16) < 1.13e-7.
    const float floor=std::nextafter(float(hi-16.*double(t)),-std::numeric_limits<float>::infinity());
    const float lower=std::nextafter(float(hi-20.*double(t)),-std::numeric_limits<float>::infinity());
    if(!std::isfinite(lower) || !std::isfinite(floor))return -1;
    unsigned near=0;
    double sum=0.;
    for(int i=0;i<int(n);++i) {
        const float v=x[i];
        if(v<floor) {
            near+=unsigned(v>=lower);
            continue;
        }
        if(!(v<=hi) || (v==hi && i<head))return -1;
        if(k==int(a.size())){
            if(dense)*dense=true;
            return -1;
        }
        const double gap=(hi-double(v))/double(t);
        const double w=std::exp(-gap);
        sum+=w;
        a[k++]={i,w};
    }
    if(p==1.f && m>0.f) {
        // Every omitted weight is below exp(-16). Above that the kept set is
        // complete, and the result is the reference's, sum for sum.
        if(double(m)<1.2e-7)return -1;
        double kept=0.;
        for(int i=0;i<k;++i)if(a[i].weight>=double(m))kept+=a[i].weight;
        const double cut=unit*kept;
        int last=head;
        double cdf=0.;
        for(int i=0;i<k;++i)if(a[i].weight>=double(m)) {
            last=a[i].id; cdf+=a[i].weight;
            if(cut<cdf)return last;
        }
        return last;
    }
    // A second outer bound tightens the interval on spread-out rows.
    // The remaining omissions have gap >= 20*T, exp(-20) < 2.07e-9.
    const double tail=double(near)*1.13e-7+double(n-k-near)*2.07e-9;
    // Allow substantially more rounding error than 129280 additions in
    // binary64, including the guard comparisons and reference CDF.
    const double slack=1.e-8*(sum+tail);
    if(p==1.f) {
        const double lo=unit*sum-slack, limit=unit*(sum+tail)+slack;
        double before=0.;
        for(int i=0;i<k;++i) {
            if(before+tail>=lo)return -1;
            const double after=before+a[i].weight;
            if(after>limit)return a[i].id;
            before=after;
        }
        return -1;
    }
    // All candidates precede every omitted term in descending logit order.
    // Certify both sides of the minimal prefix, then use exactly the
    // reference weights, ordering and lower-ID tie break within the prefix.
    const double lo=double(p)*sum-slack, limit=double(p)*(sum+tail)+slack;
    if(limit<1.)return head;
    if(limit>=sum && !(double(m)>=1.2e-7))return -1;
    std::sort(a.begin(),a.begin()+k,[&](const Candidate& l,const Candidate& r){
        return x[l.id]>x[r.id] || (x[l.id]==x[r.id] && l.id<r.id);
    });
    double prefix=0.;
    for(int i=0;i<k;++i) {
        if(prefix>=lo)return -1;
        // The nucleus certainly goes on here. min_p ends the list first.
        const bool low=a[i].weight<double(m);
        if(!low)prefix+=a[i].weight;
        if(low || prefix>limit) {
            const int end=low?i:i+1;
            const double cut=unit*prefix;
            double cdf=0.;
            for(int j=0;j<end;++j) {
                cdf+=a[j].weight;
                if(cut<cdf)return a[j].id;
            }
            return a[end-1].id;
        }
    }
    // Everything not in the list is below min_p, so the list ends here too.
    if(double(m)>=1.2e-7 && prefix<lo) {
        const double cut=unit*prefix;
        double cdf=0.;
        for(int j=0;j<k;++j) {
            cdf+=a[j].weight;
            if(cut<cdf)return a[j].id;
        }
        return a[k-1].id;
    }
    return -1;
}
struct Counts {
    unsigned certified=0, dense=0, uncertain=0;
};
inline int checked(const float *x,std::size_t n,float t,float p,double unit,int head,Counts *counts=nullptr,float m=0.f) {
    bool dense=false;
    const int id=bounded(x,n,t,p,unit,head,&dense,m);
    if(id>=0){
        if(counts)++counts->certified;
        return id;
    }
    if(counts){
        if(dense)++counts->dense;
        else ++counts->uncertain;
    }
    return draw(x,n,t,p,unit,&head,m);
}

// One independently seeded stream travels with the logical request. Switching
// owners, speculative widths, or physical KV lanes cannot consume its draws.
struct Stream {
    float temperature=0.f, top_p=1.f, min_p=0.f;
    Counts counts;
    std::mt19937_64 rng;
    bool enabled() const { return temperature>0.f; }
    void start(float t, float p, float m=0.f) {
        if (!valid(t,p,m)) throw std::invalid_argument("invalid sampling parameters");
        temperature=t; top_p=p; min_p=m; counts={};
        if (!enabled()) return;
        std::random_device rd;
        std::seed_seq seed{rd(),rd(),rd(),rd()};
        rng.seed(seed);
    }
    int sample(const float *x,std::size_t n,int head) {
        return checked(x,n,temperature,top_p,double(rng() >> 11)*0x1p-53,head,&counts,min_p);
    }
    int sample(const float *x,std::size_t n) {
        return draw(x,n,temperature,top_p,double(rng() >> 11)*0x1p-53,nullptr,min_p);
    }
};
}
