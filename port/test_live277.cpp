// Copied drafts in the real scheduler: the same answer in every mode, fewer rounds with copies.
#include "test_live_model.hpp"
#include <sstream>
#include <unistd.h>
using namespace native76;

int main() {
    (void)&native76::live86;
    std::vector<int32_t> map(129280);
    for (int i = 0; i < 129280; i++) map[i] = i;
    Model be{};
    Live86 w{524288, {}, be, map, 123456};
    w.solo57 = true;
    w.boot184();
    w.quick263();
    w.on233 = w.on245 = be.rule235 = true;
    char name[] = "/tmp/copy277-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0 && !close(fd));
    w.file277 = name;
    w.file276 = "/nonexistent/mode276";

    char *text = nullptr;
    size_t size = 0;
    FILE *const console = stdout;
    stdout = open_memstream(&text, &size);
    // The prompt holds 5 6 8 24 followed by a list. The first token of the double is 24, then the answer repeats the list with one change.
    std::vector<int> prompt(6001, 7);
    prompt[1000] = 5; prompt[1001] = 6; prompt[1002] = 8; prompt[1003] = 24;
    for (int i = 0; i < 400; ++i) prompt[1004 + i] = 30 + i;
    prompt[5998] = 5; prompt[5999] = 6; prompt[6000] = 8;
    std::vector<int> script = prompt;
    script.push_back(24);
    for (int i = 0; i < 400; ++i) script.push_back(i == 200 ? 99999 : 30 + i);
    be.script277 = script;

    long rid = 100;
    auto run = [&](const char *mode, unsigned left, const std::string &op = "D ", const std::string &more = "") {
        FILE *f = std::fopen(name, "w"); assert(f); std::fputs(mode, f); std::fclose(f);
        for (auto &s : w.slots) if (s.rid) w.request("C " + std::to_string(s.rid));
        be.discard184();
        for (int i = 0; i < 4; i++) { w.slots[i] = Live86::Slot{}; w.lane184[i] = i; }
        w.shelf260.clear();
        be.copied277 = be.drafted277 = 0;
        std::string line = op + std::to_string(++rid) + " " + more + "131072 0 " + std::to_string(left) + " 0 " + std::to_string(prompt.size());
        for (int v : prompt) line += " " + std::to_string(v);
        w.request(line);
        for (int i = 0; w.slots[0].rid; ++i) {
            assert(i < 100000);
            w.admit_queued();
            unsigned active = 0;
            for (auto &s : w.slots) active += s.rid != 0;
            if (w.slots[0].anchor < 0) w.prefill_turn86(active); else w.decode_turn86("solo57");
        }
        std::fflush(stdout);
        std::istringstream in(std::string(text, size));
        std::vector<int> out;
        std::string end;
        for (std::string l; std::getline(in, l);) {
            std::istringstream x(l);
            std::string kind; long id = 0;
            x >> kind >> id;
            if (id != rid) continue;
            if (kind == "@@T") for (int v; x >> v;) out.push_back(v);
            if (kind == "@@END") std::getline(x, end);
        }
        assert(end == " length" && out.size() == left && std::equal(out.begin(), out.end(), script.begin() + prompt.size()));
        assert(w.slots[0].held.size() == prompt.size() + left - 1 && std::equal(w.slots[0].held.begin(), w.slots[0].held.end(), script.begin()));
        assert(!w.copier277.rid);
        return be.copied277 + be.drafted277;
    };
    const unsigned left = 380;
    assert(run("1 4", left) == left - 1 && !be.copied277);       // only watched
    const unsigned rounds = run("2 4", left);
    assert(be.copied277 > 45 && rounds < 75);
    assert(run("2 4", left, "S ", "0.9 0.95 ") == rounds);       // sampling checks copies the same way
    assert(run("2 64", left) > rounds && be.copied277);          // a longer match is needed first
    for (unsigned n : {1u, 2u, 7u, 8u, 9u, 10u}) run("2 4", n);  // short limits
    run("3 4", left);
    // The verifier cache behind short prompts: only with the third number, alone on the cards, and for 128 tokens or more.
    be.script277.clear();
    auto put = [&](const char *t) { FILE *f = std::fopen(name, "w"); assert(f); std::fputs(t, f); std::fclose(f); };
    auto clear = [&] {
        for (auto &s : w.slots) if (s.rid) w.request("C " + std::to_string(s.rid));
        be.discard184();
        for (int i = 0; i < 4; i++) { w.slots[i] = Live86::Slot{}; w.lane184[i] = i; }
        w.shelf260.clear();
        be.starts217 = be.ends217 = 0;
    };
    auto ask = [&](unsigned owner, unsigned n, unsigned out) {
        std::string line = "D " + std::to_string(++rid) + " 131072 " + std::to_string(owner) + " " + std::to_string(out) + " 0 " + std::to_string(n);
        for (unsigned i = 0; i < n; ++i) line += " " + std::to_string(40 + owner);
        w.request(line);
        return rid;
    };
    auto step = [&] {
        w.admit_queued();
        unsigned active = 0;
        bool reading = false;
        for (auto &s : w.slots) { active += s.rid != 0; reading |= s.rid && s.anchor < 0; }
        if (reading) w.prefill_turn86(active); else if (active) w.decode_turn86("solo57");
        return active;
    };
    auto finish = [&] { for (int i = 0; step(); ++i) assert(i < 100000); };
    for (unsigned n : {1u, 130u, 700u, 1280u, 2000u, 4095u})
        for (const char *mode : {"0", "2 4 0", "0 8 1", "3 16 1"}) {
            const bool on = std::string(mode).size() > 3 && std::string(mode).back() == '1';
            clear(); put(mode); ask(0, n, 200); finish();
            assert(be.starts217 == unsigned(on) && be.ends217 == be.starts217 && !be.resumed217);
            ask(0, n, 100); finish();                                   // too short an answer to pay for it
            assert(be.starts217 == unsigned(on));
        }
    clear(); put("3 16 1");
    ask(0, 600, 400); while (!be.starts217) step();
    ask(1, 600, 200); finish();                                         // a second client joins the running answer
    assert(be.starts217 == be.ends217 && !be.resumed217);
    clear(); ask(1, 300, 1); finish(); const unsigned before = be.starts217;
    ask(0, 300, 200); finish(); assert(be.starts217 >= before && be.starts217 == be.ends217);
    clear(); ask(0, 300, 300); while (!be.starts217) step();
    w.request("C " + std::to_string(rid)); assert(be.starts217 == 1 && be.ends217 == 1 && !be.resumed217);
    std::fclose(stdout);
    stdout = console;
    std::free(text);
    unlink(name);
    std::printf("live277 PASS, %u rounds instead of %u\n", rounds, left - 1);
}
