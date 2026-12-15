#pragma once
#include "../../../port/slots74/scheduler.hpp"

// Offline multi-request adapter. A single thread owns the model. The lab
// runner supplies arrivals and cancellation, and collects private evidence.
namespace native76 {
using namespace slots74;
struct Job {
    unsigned owner, limit;
    std::vector<int> input;
    unsigned arrive_after=0, cancel_round=0;
    Id generation=0;
    unsigned read=0, rounds=0;
    std::vector<int> output;
    std::vector<float> logits;
    std::vector<uint32_t> draft;
    bool terminal=false, cancelled=false;
};
using Model=own41::Backend41;
static void check(bool valid,const char *reason) {
    if(!valid) throw std::runtime_error(std::string("native76: ")+reason);
}

static std::vector<int> step(Model &be,Job &j,const std::vector<int32_t>& map,
                             int eos,const Work &w) {
    std::vector<int> emitted;
    if(w.phase==Phase::prefill) {
        check(be.pos==long(j.read) && j.read+w.count<=j.input.size(),"prefill position");
        be.dr_keep_from=long(j.input.size())-128;
        int first=be.chunk36(j.input,map,256);
        j.read+=w.count;
        check(be.pos==long(j.read),"incomplete span");
        if(j.read==j.input.size()) {
            check(unsigned(first)<map.size(),"invalid first");
            emitted.push_back(first);
        } else check(first==-1,"early head");
    } else {
        check(!j.output.empty() && j.read==j.input.size() &&
              be.pos==long(j.read+j.output.size()-1),"decode position");
        int32_t tokens[8]={j.output.back()}, next[8]{};
        float conf[7]{};
        const int proposals=std::min(7u,w.count);
        be.draft_tp(tokens[0],tokens+1,proposals,conf,map.at(tokens[0]));
        int k=proposals;
        if(k>5 && (k<7 || *std::min_element(conf,conf+5)<0.80f || conf[5]<0.70f)) k=5;
        j.draft.push_back(k);
        j.draft.push_back(proposals);
        for(int i=0;i<proposals;++i) {
            uint32_t bits;
            std::memcpy(&bits,&conf[i],4);
            j.draft.push_back(tokens[i+1]);
            j.draft.push_back(bits);
        }
        for(int i=0;i<=k;++i) be.comp_ids.push_back(map.at(tokens[i]));
        be.decode_verify_tp(tokens,k+1,next);
        for(int i=0;i<=k;++i) {
            check(unsigned(next[i])<map.size(),"invalid verified id");
            emitted.push_back(next[i]);
            if(next[i]==eos || emitted.size()==w.count || i==k || next[i]!=tokens[i+1]) break;
        }
        be.commit_block(int(emitted.size()));
        be.comp_ids.resize(be.pos);
        ++j.rounds;
    }
    be.drain76();
    if(w.phase==Phase::prefill && !emitted.empty()) j.logits=be.logits76();
    return emitted;
}

template<class Emit>
void run(Model &be,const std::vector<int32_t> &map,int eos,int context,
         unsigned users,unsigned quantum,unsigned budget,std::vector<Job> &jobs,Emit emit) {
    Scheduler policy(quantum,budget);
    for(const auto &j:jobs) {
        check(j.owner<users && !j.input.empty() && j.input.size()%2048==0 &&
              j.limit && j.limit<=4096 && j.input.size()+j.limit+8<=size_t(context) &&
              !j.generation && j.output.empty(),"request bounds");
        for(int token:j.input) check(unsigned(token)<map.size(),"prompt id");
    }
    unsigned completed=0, turns=0;
    std::vector<bool> submitted(jobs.size());
    while(completed<jobs.size()) {
        for(size_t i=0;i<jobs.size();++i) if(!submitted[i] && jobs[i].arrive_after<=turns) {
            auto &j=jobs[i];
            check(policy.submit(j.owner,{i+1,unsigned(j.input.size()),j.limit}),"admission");
            submitted[i]=true;
        }
        auto choice=policy.pick();
        check(choice.has_value(),"no progress");
        const auto w=*choice;
        auto &j=jobs.at(w.id-1);
        bool fresh=!j.generation;
        if(fresh) j.generation=w.h.generation;
        check(!j.terminal && j.owner==w.h.owner && j.generation==w.h.generation,"stale dispatch");
        double t=now();
        be.bind76(j.owner,fresh,w.phase==Phase::prefill,quantum);
        auto ids=step(be,j,map,eos,w);
        double ms=(now()-t)*1000;
        if(w.phase==Phase::decode) {
            ++turns;
            if(j.cancel_round==j.rounds) check(policy.cancel(w.h),"cancel");
        }
        auto e=policy.finish(w,ids.size(),!ids.empty() && ids.back()==eos,
                             {true,true,true,true},std::max(1u,unsigned(ms)));
        check(e.h==w.h && e.id==w.id,"stale completion");
        if(e.cancelled) ids.clear();
        check(ids.size()==e.emitted,"emission");
        j.output.insert(j.output.end(),ids.begin(),ids.end());
        j.terminal=e.terminal;
        j.cancelled=e.cancelled;
        completed+=e.terminal;
        emit(w,e,ids,ms);
    }
    be.finish76();
}

// One model load. Solo references precede every interleaved comparison.
// No fixture text, token ids or draft data are logged.
static int trial(Model &be,const std::vector<int32_t>& map,int eos,int context) {
    using V=std::vector<Job>;
    V ref;
    for(unsigned u=0;u<4;++u) {
        std::ifstream src("/src/build/prompt76-"+std::to_string(u));
        std::vector<int> input;
        int id;
        while(src>>id) input.push_back(id);
        check(src.eof() && input.size()==2048,"fixture");
        ref.push_back({u,u?64u:192u,std::move(input)});
    }
    auto job=[&](unsigned u,unsigned owner,unsigned after=0,unsigned cancel=0) {
        return Job{owner,ref[u].limit,ref[u].input,after,cancel};
    };
    be.trace_on=false;
    be.init76(4);
    auto execute=[&](const std::string &name,unsigned q,V tasks,std::vector<unsigned> sources) {
        double base=now();
        run(be,map,eos,context,4,q,100,tasks,[&](Work w,Event e,const std::vector<int>&,double ms) {
            std::fprintf(stderr,"step76 %s %u %llu %llu %c %u %.3f %.3f %u %d %d\n",
                 name.c_str(),e.h.owner,(unsigned long long)e.id,(unsigned long long)e.h.generation,
                 w.phase==Phase::decode?'D':'P',w.count,ms,(now()-base)*1e3,e.emitted,e.terminal,e.cancelled);
        });
        for(size_t i=0;i<tasks.size();++i) {
            auto &a=tasks[i];
            auto &b=ref.at(sources.at(i));
            if(name.starts_with("solo")) {
                check(a.rounds>=4 && a.output.size()>16,"fixture too short");
                b=a;
            }
            check(a.terminal && a.cancelled==bool(a.cancel_round) && a.logits.size()==map.size() &&
                  std::memcmp(a.logits.data(),b.logits.data(),map.size()*4)==0,"prompt logits");
            if(a.cancelled) {
                check(a.rounds==a.cancel_round && !a.output.empty() && a.output.size()<b.output.size() &&
                      std::equal(a.output.begin(),a.output.end(),b.output.begin()) &&
                      a.draft.size()<=b.draft.size() && std::equal(a.draft.begin(),a.draft.end(),b.draft.begin()),"cancel prefix");
            } else check(a.output==b.output && a.draft==b.draft,"solo parity");
            std::fprintf(stderr,"pass76 %s %zu %u %zu %u %d\n",name.c_str(),i+1,a.owner,
                         a.output.size(),a.rounds,a.cancelled);
        }
    };
    for(unsigned i=0;i<4;++i) execute("solo"+std::to_string(i),2048,{job(i,i)},{i});
    execute("pair",2048,{job(0,0),job(1,1,3)},{0,1});
    execute("short",256,{job(0,0),job(1,1,3)},{0,1});
    execute("four",256,{job(0,0),job(1,1,3),job(2,2,3),job(3,3,3)},{0,1,2,3});
    execute("reuse",256,{job(2,0,0,3),job(1,1),job(3,0)},{2,1,3});
    std::fprintf(stderr,"native76 complete\n");
    return 0;
}
}
