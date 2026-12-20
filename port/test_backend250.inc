    unsigned completions=0;
    void usage250(){++completions;}
    unsigned samples=0;
    // Run the baseline and the candidate. Inject a defect in the second arm only.
    int arm=0,defect=0;
    unsigned covered=0;
    bool ok=false;
    void begin250(int n){assert(arm==n);++arm;}
    void collect250(unsigned width,std::vector<float> &all){
        assert(arm && (width==2||width==4||width==6||width==8));
        covered+=width;
        all.insert(all.end(),width*129280u,1.f);
        if(arm==2 && defect==1)all.back()=2.f;
    }
    void confirm250(){assert(arm==2 && covered==40);ok=true;}
    std::vector<float> row231=std::vector<float>(129280,0.f);
    int prompt231(sample231::Stream &st,int,int greedy){++samples;st.rng();return greedy;}
    Spec spec79(int n,int width,const int *a,const std::vector<int32_t>&,int,unsigned const *owners,
                const int *limits,bool solo,sample231::Stream *const *streams){
        assert(safe && n>0 && n<=4 && n*width<=8);
        if(arm)assert(!solo && n==1);
        else assert((n==1)==solo);
        unsigned mask=0;
        Spec s{};s.verified_width=width;
        for(int j=0;j<n;++j) {
            unsigned k=owners[j];
            assert(k<4 && !(mask>>k &1u) && limits[j]>0);
            mask|=1u<<k;
            bind76(k,false,false,2048);
            comp_ids.push_back(a[j]);
            drain76();
            if(streams[j]){++samples;streams[j]->rng();if(arm==2 && defect==2)streams[j]->rng();}
            s.keep[j]=1;
            s.predictions[j*width]=int(25+k);if(arm==2 && defect==3)++s.predictions[j*width];
        }
        return s;
    }
