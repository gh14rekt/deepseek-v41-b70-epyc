// A value outside FP16 while a prompt is read: the real scheduler reads that prompt again on the exact kernels and answers once.
#include "test_live_model.hpp"
#include <map>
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
    assert(be.mode276 == 0 && !be.taken276);

    char name[] = "/tmp/mode276-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0 && !close(fd));
    w.file276 = name;
    auto mode = [&](const char *m) { FILE *f = std::fopen(name, "w"); assert(f); std::fputs(m, f); std::fclose(f); };
    mode("31");

    // Everything the adapter would receive.
    char *text = nullptr;
    size_t size = 0;
    FILE *const console = stdout;
    stdout = open_memstream(&text, &size);
    struct Seen { unsigned starts = 0, ends = 0, tokens = 0, full = 0; std::string end; bool order = true; };
    std::map<long, long> total;             // prompt tokens of each request
    auto frames = [&] {
        std::fflush(stdout);
        std::map<long, Seen> v;
        std::istringstream in(std::string(text, size));
        for (std::string line; std::getline(in, line);) {
            std::istringstream x(line);
            std::string kind;
            long rid = 0;
            x >> kind >> rid;
            auto &s = v[rid];
            if (s.ends) s.order = false;
            if (kind == "@@P") { ++s.starts; if (s.tokens) s.order = false; }
            if (kind == "@@T") { ++s.tokens; if (!s.starts) s.order = false; }
            if (kind == "@@J") { long done = 0; x >> done; s.full += done == total[rid]; if (s.tokens) s.order = false; }
            if (kind == "@@END") { ++s.ends; std::getline(x, s.end); }
        }
        return v;
    };
    auto lane = [&](unsigned i) -> Live86::Slot & { return w.slots[w.lane184[i]]; };
    long rid = 100;
    auto ask = [&](unsigned i, unsigned n, unsigned left, const std::string &op = "D", const std::string &more = "", int cap = 131072, int token = 0) {
        std::string line = op + " " + std::to_string(++rid) + " " + more + std::to_string(cap) + " " + std::to_string(i) + " " + std::to_string(left) + " 0 " + std::to_string(n);
        for (unsigned j = 0; j < n; ++j) line += " " + std::to_string(token ? token : int(7 + i));
        total[rid] = n;
        w.request(line);
        return rid;
    };
    // The loop of run() without decoding.
    auto turn = [&] {
        w.admit_queued();
        unsigned active = 0;
        for (auto &s : w.slots) active += s.rid != 0;
        w.prefill_turn86(active);
    };
    auto reading = [&] { for (auto &s : w.slots) if (s.rid && s.anchor < 0) return true; return !w.deferred184.empty() && !w.wait203; };
    auto drive = [&] { for (int i = 0; reading(); ++i) { assert(i < 100000); turn(); } };
    auto reset = [&] {
        for (auto &s : w.slots) if (s.rid) w.request("C " + std::to_string(s.rid));
        be.discard184();
        for (int i = 0; i < 4; i++) { w.slots[i] = Live86::Slot{}; w.lane184[i] = i; }
        w.shelf260.clear();
        be.read276.clear();
        be.overflow276 = be.taken276 = be.cleaned276 = be.closed262 = 0;
        w.repeats276 = 0;
        mode("31");
    };
    auto once = [&](long id, const char *end = " length") {
        const auto s = frames()[id];
        assert(s.starts == 1 && s.ends == 1 && s.end == end && s.order && s.tokens == 1);
    };
    using Modes = std::vector<int>;
    auto rows = [&](unsigned i, unsigned n) { assert(lane(i).held == std::vector<int>(n, 7 + i) && be.comp_ids == lane(i).held && lane(i).line276.empty()); };

    // Without an overflow nothing is read twice.
    reset(); ask(0, 6001, 1); drive(); once(rid); rows(0, 6001);
    assert(be.read276 == Modes{31} && !w.repeats276);
    // Fresh prompts: complete spans, one short span, a prompt that ends on the grid. The next request is on FP16 again.
    for (unsigned n : {4096u, 6001u, 40000u, 1281u, 2000u, 4095u})
        for (unsigned owner : {0u, 2u}) {
            reset(); be.overflow276 = 1;
            ask(owner, n, 1); drive(); once(rid); rows(owner, n);
            assert((be.read276 == Modes{31, 0}) && w.repeats276 == 1 && be.cleaned276 == 1 && be.taken276 == 1 && be.mode276 == 0 && !w.again276);
            ask(owner, n + 5000, 1); drive(); once(rid); rows(owner, n + 5000);
            assert(be.mode276 == 31 && w.repeats276 == 1 && !w.exact276);
        }
    // Every way to ask: sampling, progress, and a conditional continuation whose prefix is gone afterwards.
    for (const auto &[op, more] : {std::pair<std::string, std::string>{"D+", ""}, {"S", "0.9 0.95 "}, {"S+", "0.9 0.95 "}, {"N", "0.9 0.95 0.1 "}, {"N+", "0.9 0.95 0.1 "}}) {
        reset(); const unsigned draws = be.samples; be.overflow276 = 1; ask(0, 6001, 1, op, more, 65536); drive(); once(rid); rows(0, 6001);
        assert(w.repeats276 == 1 && be.samples == draws + (op[0] != 'D') && frames()[rid].full == (op.back() == '+'));
    }
    for (const auto &[op, more] : {std::pair<std::string, std::string>{"D!", ""}, {"S!", "0.9 0.95 "}, {"N!", "0.9 0.95 0.1 "}}) {
        reset(); ask(0, 5001, 1); drive();
        be.overflow276 = 1; ask(0, 15001, 1, op, more + "5001 "); assert(lane(0).used == 5001); drive(); once(rid); rows(0, 15001);
        assert((be.read276 == Modes{31, 31, 0}) && w.repeats276 == 1);
    }
    // Appends: in the first pass, and in the second after the first was kept.
    for (unsigned pass : {1u, 2u}) {
        reset(); ask(0, 5001, 1); drive(); be.closed262 = 0;
        ask(0, 40001, 1);
        while (be.closed262 + 1 < pass) turn();
        be.overflow276 = 1; drive(); once(rid); rows(0, 40001);
        assert(w.repeats276 == 1 && be.read276.back() == 0 && be.read276.size() == pass + 2);
    }
    // Requests that wait keep their order behind the repeated prompt and run on FP16 after it.
    reset(); be.overflow276 = 1;
    {
        const long a = ask(0, 9000, 1), b = ask(1, 7000, 1), c = ask(2, 5000, 1);
        assert(w.deferred184.size() == 2);
        drive();
        for (long id : {a, b, c}) once(id);
        assert((be.read276 == Modes{31, 0, 31, 31}) && w.repeats276 == 1 && !w.exact276);
        const std::string all(text, size);
        assert(all.find("@@END " + std::to_string(a)) < all.find("@@P " + std::to_string(b)) &&
               all.find("@@END " + std::to_string(b)) < all.find("@@P " + std::to_string(c)));
    }
    // Clients beside the repeated one stay on the exact kernels until all of them have ended.
    reset(); be.overflow276 = 1;
    {
        const long a = ask(0, 9000, 400); drive(); assert(lane(0).rid == a && be.mode276 == 0 && w.exact276);
        const long b = ask(1, 600, 400); drive(); assert(lane(1).rid == b && be.mode276 == 0);
        w.request("C " + std::to_string(a)); once(a, " cancelled");
        const long c = ask(2, 300, 1); drive(); once(c); assert(be.mode276 == 0 && w.exact276);
        w.request("C " + std::to_string(b));
        const long d = ask(3, 300, 1); drive(); once(d); assert(be.mode276 == 31 && !w.exact276);
    }
    // The old rule holds without a repeat: the mode never changes beside a running client.
    reset();
    {
        ask(0, 600, 400); drive(); mode("0");
        const long b = ask(1, 300, 1); drive();
        const auto s = frames()[b]; assert(!s.starts && s.end == " error badreq");
    }
    // Cancelled while the first reading runs, with an overflow in the counters, and while the second one runs.
    reset(); be.overflow276 = 1;
    {
        const long a = ask(0, 60000, 1); turn(); w.request("C " + std::to_string(a));
        auto s = frames()[a]; assert(s.starts == 1 && s.ends == 1 && s.end == " cancelled" && !w.repeats276 && be.over276);
        ask(0, 6001, 1); drive(); once(rid); assert(!w.repeats276 && be.read276 == (Modes{31, 31}));
        be.overflow276 = 1;
        const long b = ask(0, 60000, 1);
        for (int i = 0; !w.repeats276; ++i) { assert(i < 1000); turn(); }
        turn(); w.request("C " + std::to_string(b));
        s = frames()[b]; assert(s.starts == 1 && s.ends == 1 && s.end == " cancelled" && lane(0).held.empty() && !lane(0).rid);
        ask(0, 6001, 1); drive(); once(rid); rows(0, 6001); assert(be.mode276 == 31);
    }
    // An idle conversation parked in RAM comes back unchanged, also one of the workspace that was read twice.
    reset();
    {
        ask(1, 6001, 1); drive();
        be.overflow276 = 1; ask(0, 9000, 1); drive(); once(rid); assert(w.repeats276 == 1 && lane(1).host198);
        ask(1, 6101, 1); assert(lane(1).used == 6001); drive(); once(rid); rows(1, 6101);
        ask(0, 9100, 1); assert(lane(0).used == 9000); drive(); once(rid); rows(0, 9100);
    }
    // A shorter copy of the same conversation on the shelf is not used for the repeat, and still serves the next request.
    reset();
    {
        for (int i : {0, 1}) w.request("W " + std::to_string(rid + 1) + " " + std::to_string(i) + " 5");
        ask(0, 5001, 1, "D", "", 131072, 9); drive();
        ask(1, 9000, 1, "D", "", 131072, 9); drive();
        ask(0, 4500, 1, "D", "", 131072, 11); drive();
        assert(w.shelf260.size() == 1 && w.shelf260[0].held == std::vector<int>(5001, 9));
        for (auto &s : w.slots) s.last261 = {};              // idle long enough to make room
        be.overflow276 = 1; ask(1, 30001, 400, "D", "", 131072, 9); assert(lane(1).used == 9000 && lane(1).wide262);
        for (int i = 0; !w.repeats276; ++i) { assert(i < 1000); turn(); }
        assert(!lane(1).used && w.shelf260.size() == 1);
        drive(); assert(lane(1).held == std::vector<int>(30001, 9) && be.comp_ids == lane(1).held);
        w.request("C " + std::to_string(rid)); once(rid, " cancelled");
        ask(2, 5100, 1); drive(); w.request("W " + std::to_string(rid + 1) + " 3 5");
        ask(3, 5200, 1, "D", "", 131072, 9); assert(lane(3).used == 5001 && w.shelf260.empty()); drive(); once(rid);
        for (int i : {0, 1, 3}) w.request("W " + std::to_string(rid + 1) + " " + std::to_string(i) + " 0");
    }
    // Two in a row, and mode 1, where nothing travels as FP16.
    reset(); be.overflow276 = 2; ask(0, 6001, 1); drive(); once(rid); ask(1, 6001, 1); drive(); once(rid);
    assert((be.read276 == Modes{31, 0, 31, 0}) && w.repeats276 == 2 && be.cleaned276 == 2);
    reset(); mode("1"); be.overflow276 = 1; ask(0, 6001, 1); assert(lane(0).line276.empty()); drive(); once(rid); assert(!w.repeats276);
    reset();
    std::fclose(stdout);
    stdout = console;
    std::free(text);
    unlink(name);
    std::fprintf(stderr, "276 repeat pass\n");
}
