// What happens to the Engram copies when a step fails: every queued copy is waited for, and the rows are not reused before.
#include "sent275.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Card { bool queued[2]{},waited[2]{},bad[2]{}; };
struct Event {
    Card *card=nullptr;unsigned i=0;
    void wait_and_throw(){ card->waited[i]=true; if(card->bad[i])throw std::runtime_error("copy"); }
};
static int checks=0;
static void ok(bool good,const char *what){ ++checks; if(!good){ std::fprintf(stderr,"FAIL %s\n",what); std::exit(1); } }
template<class F> static bool throws(F &&f){ try{ f(); }catch(const std::exception&){ return true; } return false; }
int main(){
    auto put=[](Card &c,unsigned i){ c.queued[i]=true; return Event{&c,i}; };
    { // the usual way, twice, and the same with copies on the reader's own queue
        Card c;sent275::Rows<Event> r;int barriers=0;
        for(int n=0;n<2;++n){
            c={};r.send_ahead([&](unsigned i){ return put(c,i); });
            ok(r.ahead()&&!r.idle(),"ahead");
            r.join([&](const Event &a,const Event &b){ ok(a.i==0&&b.i==1,"both events"); ++barriers; });
            ok(!r.ahead()&&!r.idle(),"joined, still counted");
            r.drain();ok(r.idle()&&c.waited[0]&&c.waited[1],"drained");
        }
        ok(barriers==2,"barriers");c={};
        r.send(0,[&]{ return put(c,0); });r.send(1,[&]{ return put(c,1); });
        ok(!r.ahead(),"not ahead");r.drain();ok(c.waited[0]&&c.waited[1]&&r.idle(),"direct drained");
    }
    for(unsigned fail=0;fail<2;++fail){ // a submission fails: what was queued before it is waited for
        Card c;sent275::Rows<Event> r;
        ok(throws([&]{ r.send_ahead([&](unsigned i){ if(i==fail)throw std::runtime_error("submit"); return put(c,i); }); }),"submit fails");
        ok(throws([&]{ r.join([](const Event&,const Event&){}); }),"no barrier for half the rows");
        ok(throws([&]{ r.send_ahead([&](unsigned i){ return put(c,i); }); }),"no reuse before the drain");
        r.drain();
        for(unsigned i=0;i<2;++i)ok(c.queued[i]==c.waited[i],"every queued copy waited for");
        ok(r.idle()&&!r.ahead(),"ready again");
        c={};r.send_ahead([&](unsigned i){ return put(c,i); });r.drain();ok(c.waited[1],"works again");
    }
    { // the barrier, or anything in layer 0 before it, fails
        Card c;sent275::Rows<Event> r;r.send_ahead([&](unsigned i){ return put(c,i); });
        ok(throws([&]{ r.join([](const Event&,const Event&){ throw std::runtime_error("barrier"); }); }),"barrier fails");
        ok(r.ahead(),"still unread");r.drain();ok(c.waited[0]&&c.waited[1]&&r.idle(),"drained without a barrier");
    }
    for(unsigned bad=0;bad<2;++bad){ // a copy itself fails: the other one is waited for, the rows stay taken
        Card c;c.bad[bad]=true;sent275::Rows<Event> r;r.send_ahead([&](unsigned i){ return put(c,i); });
        r.join([](const Event&,const Event&){});
        ok(throws([&]{ r.drain(); }),"error comes out");ok(c.waited[0]&&c.waited[1],"both waited for");
        ok(!r.idle(),"not reusable");
    }
    { // wrong order
        Card c;sent275::Rows<Event> r;ok(throws([&]{ r.send(1,[&]{ return put(c,1); }); }),"second first");
        ok(!c.queued[1]&&r.idle(),"nothing queued");
        r.send(0,[&]{ return put(c,0); });ok(throws([&]{ r.send(0,[&]{ return put(c,0); }); }),"first twice");r.drain();
    }
    std::printf("sent275 PASS %d checks\n",checks);
}
