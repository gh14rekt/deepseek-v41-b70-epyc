#pragma once
// "83 87 a3 ..." -> index of each named bus in the driver's list. Every name must match exactly one card.
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace cards273 {
inline std::vector<int> order(const std::string &list,const std::vector<std::string> &have,int need) {
    std::vector<int> out;
    std::istringstream in(list);
    for(std::string bus;in>>bus;) {
        int found=-1;
        for(int i=0;i<int(have.size());++i)
            if(have[i].size()>=7 && have[i].compare(5,2,bus)==0) {
                if(found>=0)throw std::invalid_argument("OWN_CARDS: two cards on bus "+bus);
                found=i;
            }
        if(found<0)throw std::invalid_argument("OWN_CARDS: no card on bus "+bus);
        for(int i:out)if(i==found)throw std::invalid_argument("OWN_CARDS: bus "+bus+" named twice");
        out.push_back(found);
    }
    if(int(out.size())!=need)throw std::invalid_argument("OWN_CARDS: names "+std::to_string(out.size())+" cards, need "+std::to_string(need));
    return out;
}
}
