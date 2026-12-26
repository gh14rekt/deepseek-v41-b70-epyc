#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/resource.h>
// A few sleeping host threads for work the scheduler thread would otherwise do
// alone. run() calls fn(0..n-1) once each on the crew and the caller, returns
// when all are done and rethrows the first error. One caller at a time.
namespace crew273 {
class Crew {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable start,done;
    const std::function<void(size_t)> *job=nullptr;
    std::atomic<size_t> next{0};
    size_t count=0,active=0;
    unsigned long round=0;
    bool quit=false;
    std::exception_ptr error;
    long major=0,minor=0;            // page faults of the crew, under mutex
    void work() {
        try {
            for(size_t i;(i=next.fetch_add(1,std::memory_order_relaxed))<count;)(*job)(i);
        } catch(...) {
            next.store(count,std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if(!error)error=std::current_exception();
        }
    }
    void loop(const std::function<void()> &enter,unsigned long seen) {
        enter();
        for(;;) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                start.wait(lock,[&]{return quit || round!=seen;});
                if(quit)return;
                seen=round;
            }
            rusage a{},b{};
            (void)getrusage(RUSAGE_THREAD,&a);
            work();
            (void)getrusage(RUSAGE_THREAD,&b);
            std::lock_guard<std::mutex> lock(mutex);
            major+=b.ru_majflt-a.ru_majflt;
            minor+=b.ru_minflt-a.ru_minflt;
            if(!--active)done.notify_one();
        }
    }
public:
    struct Faults { long major,minor; };
    Crew()=default;
    Crew(const Crew &)=delete;
    // enter: run once by every new thread, before its first job. It must not throw.
    void open(unsigned n,std::function<void()> enter) {
        if(!threads.empty())return;
        try { for(unsigned i=0;i<n;++i)threads.emplace_back([this,enter,now=round]{loop(enter,now);}); }
        catch(...) { close();throw; }
    }
    void close() {
        { std::lock_guard<std::mutex> lock(mutex);quit=true; }
        start.notify_all();
        for(auto &t:threads)t.join();
        threads.clear();
        quit=false;
    }
    ~Crew(){close();}
    size_t size() const { return threads.size(); }
    // Returns the page faults of the crew's own threads. The caller counts its own.
    Faults run(size_t n,const std::function<void(size_t)> &fn) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(active)throw std::runtime_error("273 crew is busy");
            job=&fn;count=n;next.store(0,std::memory_order_relaxed);
            active=threads.size();error=nullptr;major=minor=0;
            ++round;
        }
        start.notify_all();
        work();
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock,[&]{return active==0;});
        job=nullptr;
        if(error)std::rethrow_exception(error);
        return {major,minor};
    }
};
}
