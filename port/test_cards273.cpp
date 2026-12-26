#include "stage2/packet3/backend/cards273.hpp"
#include <cstdio>
int main() {
    const std::vector<std::string> have{"0000:23:00.0","0000:27:00.0","0000:83:00.0","0000:87:00.0",
                                        "0000:a3:00.0","0000:c3:00.0","0000:c7:00.0","0000:e3:00.0"};
    const std::vector<int> want{2,3,4,0,1,5,6,7};
    if(cards273::order("83 87 a3 23 27 c3 c7 e3",have,8)!=want)return 1;
    int bad=0;
    for(const char *x:{"83 87","83 83 a3 23 27 c3 c7 e3","83 87 a3 23 27 c3 c7 ff","83 87 a3 23 27 c3 c7 e3 e3"})
        try { (void)cards273::order(x,have,8); } catch(const std::invalid_argument &) { ++bad; }
    if(bad!=4)return 2;
    std::puts("cards273 PASS");
}
