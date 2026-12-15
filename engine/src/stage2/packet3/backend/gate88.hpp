#pragma once
// DSpark scores are zero based. Width includes the target anchor.
// Six guesses are never used. Missing or invalid scores fail closed.
inline int solo_width88(const float *score, int left) {
    if (left < 7) return 6;
    for (int j=0; j<6; ++j) {
        const float minimum = j<5 ? 0.80f : 0.70f;
        if (!(score[j]>=minimum && score[j]<=1.0f)) return 6;
    }
    return 8;
}

#ifdef OWN_LAB_DRAFT128
// Only the isolated BCS worker can request narrowing. Draft cost stays fixed.
inline int narrow128(int width, const float *score, long rid) {
    if(rid==10)return 4;
    if(rid!=30 || width!=6)return width;
    for(int j=0;j<4;++j)if(!(score[j]>=0.f && score[j]<=1.f))return width;
    for(int j=0;j<4;++j)if(score[j]<0.5f)return 4;
    return width;
}
#endif
