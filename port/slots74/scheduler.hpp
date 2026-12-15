#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

// CPU reference for the future native dispatch boundary. Single owner thread.
// Principal comes from the authenticated gateway, never from prompt metadata.
namespace slots74 {
using Id=std::uint64_t;
struct Request { Id id; unsigned prompt, limit; };
struct Handle { unsigned owner; Id generation; bool operator==(const Handle&) const=default; };
enum class Phase { prefill, decode };
struct Work {
    Handle h;
    Id id, ticket;
    Phase phase;
    unsigned count;
    bool operator==(const Work&) const=default;
};
struct Fence {
    bool verified, all_commits_drained, dma_idle, pools_released;
};
struct Event { Handle h; Id id; unsigned emitted; bool terminal, cancelled; };

class Scheduler {
    struct Active { Request q; Id generation; unsigned read=0, sent=0; bool cancel=false; };
    static constexpr unsigned users=4;
    std::array<std::deque<Request>,users> queue{};
    std::array<std::optional<Active>,users> slots{};
    Id next=0, dispatch=0;
    unsigned cursor=0, prompt_cursor=0, quantum, since_prompt=0;
    std::optional<Work> busy;
    unsigned target_ms=0, decoded_ms=0;
    bool stopped=false;
    std::deque<Event> retired;
    void flush_cancelled() {
        for(unsigned i=0;i<users;++i) if(slots[i] && slots[i]->cancel) {
            retired.push_back({{i,slots[i]->generation},slots[i]->q.id,0,true,true});
            slots[i].reset();
        }
    }
    static constexpr unsigned max_input=131072, max_output=4096;
    static void require(bool ok) { if(!ok) throw std::logic_error("invalid slot transition"); }
public:
    // Sub-2048 slices are simulation inputs only. The current lab chain
    // uses span8 throughout. A smaller span needs independent GPU validation.
    explicit Scheduler(unsigned span=2048,unsigned decode_ms=0):quantum(span),target_ms(decode_ms) {
        require(decode_ms<=2000);
        require(span==2048 || span==1024 || span==512 || span==256 || span==64);
    }
    bool submit(unsigned u, Request r) {
        if (stopped || u>=users || !r.id || !r.prompt || r.prompt>max_input || r.prompt%2048 ||
            !r.limit || r.limit>max_output || queue[u].size()>=8) return false;
        if(slots[u] && slots[u]->q.id==r.id) return false;
        for(auto q:queue[u]) if(q.id==r.id) return false;
        queue[u].push_back(r);
        return true;
    }
    bool cancel(Handle h) {
        if (h.owner>=users) return false;
        auto &s=slots[h.owner];
        if(!s || s->generation!=h.generation || s->cancel) return false;
        s->cancel=true;
        return true;
    }
    // Before sending work to a device, process retired events to release
    // previous generations. Even a cancel immediately before pick is safe.
    std::optional<Event> retire() {
        if(!busy && !stopped) flush_cancelled();
        if(retired.empty()) return {};
        auto e=retired.front();
        retired.pop_front();
        return e;
    }
    std::optional<Work> pick() {
        require(!busy && !stopped);
        flush_cancelled();
        unsigned decoding=0;
        for(unsigned i=0;i<users;++i) {
            auto &s=slots[i];
            if(!s && !queue[i].empty()) {
                s=Active{queue[i].front(),++next};
                queue[i].pop_front();
            }
            if(s) { require(!s->cancel); decoding+=s->read==s->q.prompt; }
        }
        // At most one prefill span per sweep over ready decoders. Do not
        // put three large prefill spans back-to-back while somebody streams.
        for(int pass=0;pass<2;++pass) {
            bool pre=pass==0;
            if(pre && decoding && (since_prompt<decoding || decoded_ms<target_ms)) continue;
            unsigned &from=pre?prompt_cursor:cursor;
            for(unsigned k=0;k<users;++k) {
                unsigned i=(from+k)%users;
                auto &s=slots[i];
                if(!s || pre!=(s->read<s->q.prompt)) continue;
                from=(i+1)%users;
                if(pre) decoded_ms=0;
                since_prompt=pre?0:std::min(since_prompt+1,users);
                busy=Work{{i,s->generation},s->q.id,++dispatch,pre?Phase::prefill:Phase::decode,
                          pre?quantum:std::min(8u,s->q.limit-s->sent)};
                return busy;
            }
        }
        return {};
    }
    Event finish(const Work &w, unsigned emitted, bool eos, Fence f,unsigned elapsed_ms=0) {
        require(!stopped && busy && w==*busy);
        if(!f.verified || !f.all_commits_drained || !f.dma_idle || !f.pools_released) {
            stopped=true;
            throw std::runtime_error("engine not safe to rebind");
        }
        auto &s=slots[w.h.owner];
        require(s && s->generation==w.h.generation);
        if(w.phase==Phase::prefill) {
            bool last=s->read+w.count==s->q.prompt;
            require(emitted==unsigned(last) && (!eos || last));
            s->read+=w.count;
        } else {
            require(emitted && emitted<=w.count && (!target_ms || elapsed_ms));
            decoded_ms=std::min(target_ms,decoded_ms+std::min(elapsed_ms,target_ms));
        }
        s->sent+=emitted;
        Event e{w.h,w.id,s->cancel?0u:emitted,eos || s->cancel || s->sent==s->q.limit,s->cancel};
        if(e.terminal) s.reset();
        busy.reset();
        return e;
    }
};
}
