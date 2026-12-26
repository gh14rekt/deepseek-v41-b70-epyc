#pragma once
// The copies of one card's Engram rows, from the first submission to the wait.
// Every copy counts from the moment the queue took it, so a failure between two
// submissions leaves nothing that the drain does not know.
#include <exception>
#include <stdexcept>
#include <utility>
namespace sent275 {
template<class Event> class Rows {
    Event done[2]{};
    unsigned count=0;
    bool open=false;             // sent ahead, layer 1 does not wait for them yet
public:
    bool idle()const { return !count; }
    bool ahead()const { return open; }
    const Event &event(unsigned i)const { return done[i]; }
    // submit() returns the event of one copy. When it throws, nothing was queued.
    template<class F> void send(unsigned i,F &&submit) {
        if(i!=count || i>=2)throw std::runtime_error("275 copy order");
        done[i]=std::forward<F>(submit)();
        ++count;
    }
    template<class F> void send_ahead(F &&submit) {
        if(!idle() || open)throw std::runtime_error("274 stale rows");
        open=true;
        for(unsigned i=0;i<2;++i)send(i,[&]{ return submit(i); });
    }
    // barrier() makes the reader's queue wait for both copies.
    template<class F> void join(F &&barrier) {
        if(!open || count!=2)throw std::runtime_error("274 unread rows");
        std::forward<F>(barrier)(done[0],done[1]);
        open=false;
    }
    // Waits for every queued copy, also after one of them failed.
    void drain() {
        std::exception_ptr first;
        for(unsigned i=0;i<count;++i)
            try { done[i].wait_and_throw(); }
            catch(...) { if(!first)first=std::current_exception(); }
        if(first)std::rethrow_exception(first);      // still counted, so nobody reuses the rows
        count=0;
        open=false;
    }
};
}
