// The copy lookup against a plain search, and the copies as drafts of a known answer.
#include "copy277.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
using namespace copy277;

static int plain(const std::vector<int32_t> &t, int32_t *out) {
    const int n = int(t.size());
    int best = 0, from = 0, seen = 0;
    for (int e = n - 2; e >= gram - 1 && seen < tries; --e) {
        int k = 0;
        while (k < reach && k <= e && t[e - k] == t[n - 1 - k]) ++k;
        seen += k >= gram;
        if (k > best) best = k, from = e + 1;
    }
    if (best < gram) return 0;
    for (int j = 0; j < rows; ++j) out[j] = from + j < n ? t[from + j] : out[from + j - n];
    return best;
}

int main() {
    std::mt19937 rng(277);
    unsigned found = 0, overlap = 0;
    // Small alphabets give many candidates and overlapping sources.
    for (int run = 0; run < 60; ++run) {
        const int letters = run % 3 ? 2 + run % 7 : 129280;
        Index x;
        std::vector<int> held;
        std::vector<int32_t> text;
        int anchor = int(rng() % letters);
        for (int step = 0; step < 500; ++step) {
            text.assign(held.begin(), held.end());
            text.push_back(anchor);
            x.sync(held, anchor);
            assert(x.size() == text.size());
            int32_t a[rows]{}, b[rows]{};
            const int m = x.find(a), w = plain(text, b);
            assert(m == w && !std::memcmp(a, b, sizeof a));
            found += m > 0;
            // Now and then a different conversation, a cut one, or the same call again.
            const int turn = int(rng() % 100);
            if (turn == 0) { held.resize(rng() % (held.size() + 1)); if (rng() % 2) for (auto &v : held) v = int(rng() % letters); }
            else if (turn == 1) continue;
            else if (turn == 2) anchor = int(rng() % letters);          // same length, other last token
            else if (turn == 3) { held.push_back(anchor); held[rng() % held.size()] = int(rng() % letters); held.push_back(1); }   // longer, but other text
            else {
                held.push_back(anchor);
                if (rng() % 8 == 0 && held.size() > 40) {               // a repeated piece
                    const size_t at = rng() % (held.size() - 30);
                    for (int j = 0; j < 20; ++j) held.push_back(held[at + j]);
                }
                anchor = int(rng() % letters);
            }
        }
    }
    {   // One token over and over: the source runs into the end of the text.
        Index x;
        std::vector<int> held(10, 7);
        x.sync(held, 7);
        int32_t a[rows]{};
        assert(x.find(a) == 10);
        for (int v : a) overlap += v == 7;
        assert(overlap == unsigned(rows));
    }
    {   // The index grows past its first table.
        Index x;
        std::vector<int> held(200000);
        for (size_t i = 0; i < held.size(); ++i) held[i] = int(rng() % 129280);
        for (int j = 0; j < 50; ++j) held.push_back(held[1000 + j]);
        x.sync(held, held[1050]);
        int32_t a[rows]{};
        const int m = x.find(a);
        assert(m >= 51);
        for (int j = 0; j < rows; ++j) assert(a[j] == held[1051 + j]);
    }
    char name[] = "/tmp/copy277-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0 && !close(fd));
    auto file = [&](const char *s) { FILE *f = std::fopen(name, "w"); assert(f); std::fputs(s, f); std::fclose(f); };
    State s;
    s.start(1, "/nonexistent/copy277"); assert(!s.mode);
    for (const char *bad : {"", "x", "4 8", "-1 8", "2 3", "2 999"}) { file(bad); s.start(1, name); assert(!s.mode); }
    file("2"); s.start(1, name); assert(s.mode == 2 && s.least == 8);
    file("2 6"); s.start(1, name); assert(s.mode == 2 && s.need == 6);
    assert(!Settings::read(name).cache && !Settings::read("/nonexistent/copy277").cache);
    file("0 8 1"); assert(Settings::read(name).cache && !Settings::read(name).mode);
    file("3 16 1"); assert(Settings::read(name).cache && Settings::read(name).mode == 3 && Settings::read(name).least == 16);
    file("3 16 2"); assert(!Settings::read(name).cache && !Settings::read(name).mode);
    file("2 6");

    // Modes: when a copy is taken, with and without the draft's guesses.
    Draft d;
    d.need = 8; d.match = 12;
    for (int m : {0, 1}) { d.mode = m; assert(!take(d, false) && !take(d, true)); }
    d.mode = 2; assert(take(d, false));
    d.match = 5; d.dwidth = 4; d.agree = 3; assert(!take(d, false) && !take(d, true));
    d.mode = 3; assert(!take(d, false) && take(d, true));
    d.agree = 1; assert(!take(d, true));
    d.agree = 3; d.dwidth = 8; assert(!take(d, true));
    d.match = 0; d.dwidth = 4; assert(!take(d, true));

    // An answer that repeats its prompt with one change: every copy is checked against it.
    std::vector<int> prompt(3000);
    for (auto &v : prompt) v = int(rng() % 129280);
    std::vector<int> answer(prompt.begin() + 1000, prompt.begin() + 2000);
    answer[500] = (answer[500] + 1) % 129280;
    std::vector<int> held = prompt;
    size_t at = 0;
    unsigned rounds = 0;
    s.start(2, name);
    while (at + width < answer.size()) {
        Draft x = s.ask(held, answer[at]);
        x.used = take(x, false);
        int keep = 1;                                 // without a copy the target's own token
        if (x.used) while (keep < width && x.copy[keep - 1] == answer[at + keep]) ++keep;
        s.done(x, keep);
        for (int j = 0; j < keep; ++j) held.push_back(answer[at + j]);
        at += keep;
        ++rounds;
    }
    assert(rounds < 160 && s.copied > 120 && s.kept_copied + s.kept_other == at);
    assert(std::equal(answer.begin(), answer.begin() + at, held.begin() + prompt.size()));
    // Copies that fail ask for longer matches, good ones return to the setting.
    s.start(3, name);
    Draft bad; bad.used = true;
    for (int j = 0; j < 9; ++j) s.done(bad, 1);
    assert(s.need == 64);
    for (int j = 0; j < 9; ++j) s.done(bad, width);
    assert(s.need == 6);
    // The setting is a floor: no order of poor and good copies goes below it, also above 64.
    for (int least : {4, 16, 33, 63, 64, 65, 128, 256}) {
        file(("2 " + std::to_string(least)).c_str());
        s.start(4, name);
        assert(s.least == least && s.need == least);
        for (int j = 0; j < 400; ++j) {
            const int kept = 1 + int(rng() % width), was = s.need;
            s.done(bad, kept);
            assert(s.need >= least && s.need <= std::max(least, 64));
            assert(kept > 2 || s.need == std::max(was, std::min(was * 2, 64)));
            assert(kept < width || s.need == std::max(least, was / 2));
            assert(kept <= 2 || kept == width || s.need == was);
        }
    }
    unlink(name);
    std::printf("copy277 PASS, %u matches\n", found);
}
