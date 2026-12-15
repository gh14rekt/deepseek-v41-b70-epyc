// Scripted continuous-batch stress, after four verified rounds. Cancel
// owner zero during the first round, then admit a different prompt on
// the same slot while the other sessions keep generating. The dispatch
// order rotates and the surviving contexts need not be consecutive.
{
    int cursor[4]={4,4,4,4}, source[4]={0,1,2,3}, left[4]{};
    for(int u=0;u<4;++u) {
        const int stop[]={15,8,11,15};
        for(int t=4;t<stop[u];++t)left[u]+=ref[u][t].keep[0];
    }
    int seen=0,staged=0;
    double begin=now();
    for(int round=0;round<13;++round) {
        if(round>=1 && staged<2048) {
            check(!left[0],"collision with cancelled owner");
            be.bind76(0,staged==0,true,256,input[2].size(),384);
            be.dr_keep_from=2048-128;
            int id=be.chunk36(input[2],map,256);
            be.drain76();
            staged+=256;
            if(staged==2048) {
                auto v=be.logits76();
                check(id==expected82 && !std::memcmp(v.data(),logits[2].data(),v.size()*4),"replacement prompt");
                first[0]=id;source[0]=2;cursor[0]=0;
                for(int t=0;t<4;++t)left[0]+=ref[2][t].keep[0];
                ++left[0]; // stop at an exact token cap
            } else check(id==-1,"partial prefill");
        }
        unsigned owners[4]{};
        int anchors[4]{},limits[4]{},live=0;
        for(int i=0;i<4;++i) {
            unsigned u=(i+round+2)%4;
            if(!left[u])continue;
            owners[live]=u;anchors[live]=first[u];limits[live]=left[u];
            ++live;
        }
        check(live>0,"empty live set");
        seen|=1<<live;
        auto r=be.spec79(live,2,anchors,map,eos,owners,limits);
        int delivered=0;
        for(int i=0;i<live;++i) {
            unsigned u=owners[i];
            check(cursor[u]<15,"missing reference");
            auto &a=ref[source[u]][cursor[u]++];
            int k=r.keep[i];
            check(k==std::min(left[u],a.keep[0]) &&
                  !std::memcmp(a.tokens,r.tokens+2*i,2*sizeof(int32_t)) &&
                  !std::memcmp(a.predictions,r.predictions+2*i,2*sizeof(int32_t)) &&
                  !std::memcmp(a.confidence,r.confidence+2*i,2*sizeof(float)),"continuous parity");
            if(round==0 && !u) {left[u]=0;continue;}
            delivered+=k;
            first[u]=r.predictions[2*i+k-1];
            left[u]-=k;
        }
        std::fprintf(stderr,"tick82 round=%d live=%d staged=%d delivered=%d end_ms=%.3f\n",
                     round,live,staged,delivered,(now()-begin)*1000);
    }
    check(seen==30 && staged==2048 && !(left[0]|left[1]|left[2]|left[3]),"completion coverage");
    be.finish76();
    std::fprintf(stderr,"pass82 rotate cancel reuse cap\n");
}
