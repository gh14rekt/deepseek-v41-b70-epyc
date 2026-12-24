#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>
// Host storage for parked conversations. Fixed chunks per card, ordinary memory
// touched once at boot and recycled for the life of the process. A
// record owns whole chunks and returns them when it is dropped. One scheduler
// thread uses it, always between joined device steps.
namespace pool260 {
constexpr unsigned ranks=8;
constexpr std::size_t chunk=std::size_t(32)<<20, slab=std::size_t(512)<<20;
struct Pool {
    std::vector<std::uint8_t*> free[ranks];
    std::size_t total=0;                         // chunks per card
    static constexpr std::size_t need(std::size_t rank_bytes) { return (rank_bytes+chunk-1)/chunk; }
    std::size_t left() const {
        std::size_t n=total;
        for(const auto &f:free)if(f.size()<n)n=f.size();
        return n;
    }
};
class Blob {
    Pool *pool=nullptr;
    std::size_t rank_bytes=0,length=0;
    std::vector<std::uint8_t*> parts[ranks];
    void drop() noexcept {
        if(pool)for(unsigned c=0;c<ranks;++c)
            for(auto *p:parts[c])pool->free[c].push_back(p);      // capacity reserved by Pool's owner
        for(auto &v:parts)v.clear();
        pool=nullptr;rank_bytes=length=0;
    }
public:
    Blob()=default;
    Blob(const Blob&)=delete;
    Blob& operator=(const Blob&)=delete;
    Blob(Blob &&o) noexcept { *this=std::move(o); }
    Blob& operator=(Blob &&o) noexcept {
        if(this==&o)return *this;
        drop();
        pool=std::exchange(o.pool,nullptr);
        rank_bytes=std::exchange(o.rank_bytes,0);
        length=std::exchange(o.length,0);
        for(unsigned c=0;c<ranks;++c){parts[c].swap(o.parts[c]);o.parts[c].clear();}
        return *this;
    }
    ~Blob() { drop(); }
    std::size_t size() const { return length; }
    bool empty() const { return !length; }
    // All cards or none. False leaves the pool and this record unchanged.
    bool take(Pool &from,std::size_t bytes) {
        if(pool || !bytes || bytes%ranks)throw std::runtime_error("260 record state");
        const std::size_t each=bytes/ranks,n=Pool::need(each);
        if(from.left()<n)return false;
        for(auto &v:parts)v.reserve(n);
        pool=&from;rank_bytes=each;length=bytes;
        for(unsigned c=0;c<ranks;++c)for(std::size_t i=0;i<n;++i){
            parts[c].push_back(from.free[c].back());
            from.free[c].pop_back();
        }
        return true;
    }
    std::uint8_t *at(unsigned c,std::size_t off,std::size_t &run) const {
        if(c>=ranks || off>=rank_bytes)throw std::runtime_error("260 record extent");
        run=std::min(rank_bytes-off,chunk-off%chunk);
        return parts[c].at(off/chunk)+off%chunk;
    }
    std::size_t rank() const { return rank_bytes; }
    // Boot proof and CPU checks only: make the recorded length disagree.
    void misreport(int delta) { length=std::size_t(long(length)+delta); }
};
}
