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
