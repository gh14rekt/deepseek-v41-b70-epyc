#pragma once
// Draft tokens copied from the conversation itself (prompt and answer so far), as an
// alternative to the DSpark guesses for one client. The target checks every copied token
// the same way, so a bad copy costs time only and never changes a kept token.
//
// The longest earlier occurrence of the last tokens is found and the text after it is
// proposed. build/copy277 holds "<mode> <min>": 0 off, 1 only log what a copy would have
// given, 2 a match of <min> tokens replaces the draft step, 3 as 2, and shorter matches
// also replace a narrow draft that agrees with the first two copied tokens. An optional
// third number, 1, gives answers behind short prompts the verifier cache of long ones.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace copy277 {
constexpr int gram=4, width=8, rows=width-1, tries=32, reach=256;
struct Draft {
    int mode=0;          // of this round, 0 for no copy at all
    int match=0;         // tokens before the copy that agree, the anchor included
    int need=0;          // matches of this length are used without asking the draft
    int32_t copy[rows]{};
    // Filled by the round.
    bool used=false, asked=false;
    int agree=0, dwidth=0;       // copied tokens equal to the draft's guesses, the draft's own width
    int32_t guess[rows]{};
    float score[rows]{};
};
class Index {
    std::vector<int32_t> text;
    std::vector<uint32_t> heads, prev;   // position+1 of the last token of a gram, 0 for none
    uint32_t slot(size_t end) const {
        uint64_t h=0;
        for(int j=0;j<gram;++j)h=(h^uint32_t(text[end-j]))*0x9e3779b97f4a7c15ull;
        return uint32_t(h>>32)&uint32_t(heads.size()-1);
    }
    void link(size_t end) {
        if(end+1<size_t(gram))return;
        auto &head=heads[slot(end)];
        prev[end]=head;
        head=uint32_t(end+1);
    }
    void push(int32_t id) {
        text.push_back(id);
        prev.push_back(0);
        if(text.size()>heads.size()) {
            heads.assign(std::max<size_t>(1u<<16,heads.size()*2),0);
            for(size_t i=0;i<text.size();++i)link(i);
        } else link(text.size()-1);
    }
public:
    size_t size() const { return text.size(); }
    // The text becomes held+anchor. Only new tokens are indexed while it grows.
    void sync(const std::vector<int> &held,int anchor) {
        const size_t common=std::min(text.size(),held.size());
        const bool grows=text.size()<=held.size()+1 && std::equal(text.begin(),text.begin()+common,held.begin()) &&
                         (text.size()<=held.size() || text.back()==anchor);
        if(!grows) {
            text.clear();prev.clear();
            std::fill(heads.begin(),heads.end(),0);
        }
        for(size_t i=text.size();i<held.size();++i)push(held[i]);
        if(text.size()==held.size())push(anchor);
    }
    // Length of the longest match among the latest candidates (the latest one wins a tie), 0 for none.
    int find(int32_t *out) const {
        const size_t n=text.size();
        if(n<=size_t(gram))return 0;
        int best=0,left=tries;
        size_t from=0;
        for(uint32_t at=prev[n-1];at && left--;at=prev[at-1]) {
            const size_t end=at-1;
            int k=0;
            while(k<reach && size_t(k)<=end && text[end-k]==text[n-1-k])++k;
            if(k>best){best=k;from=end+1;}
        }
        if(best<gram)return 0;
        // A source that reaches the end of the text continues with the copy itself.
        for(int j=0;j<rows;++j)out[j]=from+j<n?text[from+j]:out[from+j-n];
        return best;
    }
};
struct Settings {
    int mode=0,least=8;
    bool cache=false;
    static Settings read(const char *file) {
        Settings s;
        if(FILE *f=std::fopen(file,"r")) {
            int m=0,k=8,c=0;
            if(std::fscanf(f,"%d %d %d",&m,&k,&c)>=1 && m>=0 && m<=3 && k>=gram && k<=reach && c>=0 && c<=1)
                s={m,k,c==1};
            std::fclose(f);
        }
        return s;
    }
};
struct State {
    Index index;
    int mode=0,least=8,need=8;
    long rid=0;
    uint64_t rounds=0,copied=0,kept_copied=0,kept_other=0,skipped=0;
    void start(long id,const char *file) {
        rid=id;
        const auto s=Settings::read(file);
        mode=s.mode;least=s.least;
        need=least;
        rounds=copied=kept_copied=kept_other=skipped=0;
    }
    Draft ask(const std::vector<int> &held,int anchor) {
        Draft d;
        index.sync(held,anchor);
        d.match=index.find(d.copy);
        d.mode=mode;d.need=need;
        return d;
    }
    // A copy that stops early asks for a longer match next time, a complete one for a shorter one.
    void done(const Draft &d,int kept) {
        ++rounds;
        if(!d.used){kept_other+=kept;return;}
        ++copied;kept_copied+=kept;skipped+=!d.asked;
        if(kept<=2)need=std::max(need,std::min(need*2,64));
        else if(kept==width)need=std::max(least,need/2);
    }
};
// Whether this round checks the copy. asked: the draft has run and dwidth, agree are known.
inline bool take(const Draft &d,bool asked) {
    if(d.mode<2 || d.match<gram)return false;
    if(d.match>=d.need)return true;
    return asked && d.mode==3 && d.dwidth<width && d.agree>=2;
}
}
