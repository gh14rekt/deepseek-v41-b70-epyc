#pragma once
// Strict OWN_TP_PIN for the Q4_XL host-exchange port (host only, no SYCL):
//   OWN_TP_PIN="c0,...,c{tp-1}[;m]"  exactly tp card CPUs, optionally ';' and the main thread's CPU.
// Cards go to pin[0..tp), the main thread to pin[TILES]; every other slot stays -1. Validation rejects CPUs outside
// the process mask, duplicates, two CPUs on one physical core (SMT siblings) and ids at or past CPU_SETSIZE.
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace tpaff {

// one decimal CPU id, the whole token, 0 <= id < CPU_SETSIZE
inline bool parse_cpu(const std::string &tok, int &out) {
    if (tok.empty() || tok.size() > 6) return false;
    for (char ch : tok)
        if (ch < '0' || ch > '9') return false;
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    if (errno || !end || *end || v < 0 || v >= CPU_SETSIZE) return false;
    out = (int)v;
    return true;
}

// fills pin[0..tiles] (tiles + 1 entries); returns "" or the error
inline std::string parse(const char *spec, int tp, int tiles, int *pin) {
    if (!spec) return "OWN_TP_PIN: missing";
    if (tp < 1 || tp > tiles) return "OWN_TP_PIN: OWN_TP out of range";
    for (int i = 0; i <= tiles; ++i) pin[i] = -1;
    std::string s = spec, cards = s, main;
    const size_t semi = s.find(';');
    if (semi != std::string::npos) {
        cards = s.substr(0, semi);
        main = s.substr(semi + 1);
        if (main.find(';') != std::string::npos) return "OWN_TP_PIN: more than one ';'";
        int m;
        if (!parse_cpu(main, m)) return "OWN_TP_PIN: bad main CPU '" + main + "'";
        pin[tiles] = m;
    }
    std::vector<int> v;
    size_t a = 0;
    for (;;) {
        const size_t b = cards.find(',', a);
        const std::string tok = cards.substr(a, b == std::string::npos ? std::string::npos : b - a);
        int c;
        if (!parse_cpu(tok, c)) return "OWN_TP_PIN: bad card CPU '" + tok + "'";
        v.push_back(c);
        if ((int)v.size() > tp) return "OWN_TP_PIN: needs exactly " + std::to_string(tp) + " card CPUs";
        if (b == std::string::npos) break;
        a = b + 1;
    }
    if ((int)v.size() != tp) return "OWN_TP_PIN: needs exactly " + std::to_string(tp) + " card CPUs";
    for (int i = 0; i < tp; ++i) pin[i] = v[i];
    return "";
}

// physical-core key of a CPU (its sibling list); default reads sysfs
using CoreOf = std::function<std::string(int)>;
inline std::string sysfs_core(int cpu) {
    const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
    FILE *f = std::fopen(p.c_str(), "r");
    if (!f) return ""; // unknown topology: validate() refuses an explicit map
    char buf[128] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    const bool more = std::fgetc(f) != EOF; // a longer list than the buffer: truncated, also refused
    const bool err = std::ferror(f) != 0;    // a read error part way: refused as well
    std::fclose(f);
    if (more || err) return "";
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

inline std::string validate(const int *pin, int tp, int tiles, const cpu_set_t &allowed, const CoreOf &core = sysfs_core) {
    std::vector<int> all;
    for (int i = 0; i < tp; ++i) all.push_back(pin[i]);
    if (pin[tiles] >= 0) all.push_back(pin[tiles]);
    std::vector<std::string> cores;
    for (size_t i = 0; i < all.size(); ++i) {
        const int c = all[i];
        if (c < 0 || c >= CPU_SETSIZE) return "OWN_TP_PIN: CPU " + std::to_string(c) + " out of range";
        if (!CPU_ISSET(c, &allowed)) return "OWN_TP_PIN: CPU " + std::to_string(c) + " is not in the process mask";
        for (size_t j = 0; j < i; ++j)
            if (all[j] == c) return "OWN_TP_PIN: CPU " + std::to_string(c) + " listed twice";
        const std::string k = core(c);
        if (k.empty()) return "OWN_TP_PIN: cannot read the core topology of CPU " + std::to_string(c);
        for (size_t j = 0; j < i; ++j)
            if (cores[j] == k)
                return "OWN_TP_PIN: CPUs " + std::to_string(all[j]) + " and " + std::to_string(c) +
                       " share a physical core (" + k + ")";
        cores.push_back(k);
    }
    return "";
}

// pin, then read the mask back: exactly {cpu}
inline std::string apply(pthread_t t, int cpu) {
    if (cpu < 0) return "";
    if (cpu >= CPU_SETSIZE) return "OWN_TP_PIN: CPU out of range";
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    if (pthread_setaffinity_np(t, sizeof cs, &cs) != 0) return "OWN_TP_PIN: cannot pin to CPU " + std::to_string(cpu);
    cpu_set_t got;
    CPU_ZERO(&got);
    if (pthread_getaffinity_np(t, sizeof got, &got) != 0) return "OWN_TP_PIN: cannot read back CPU " + std::to_string(cpu);
    if (CPU_COUNT(&got) != 1 || !CPU_ISSET(cpu, &got)) return "OWN_TP_PIN: mask after pinning is not {" + std::to_string(cpu) + "}";
    return "";
}

// Start n workers (body(c) returns each thread's function), then pin worker c to pin[c] (-1: left alone) through
// apply_fn with read-back. On ANY failure, including a thread that fails to start part way, stop() is called (it
// must make every started worker return), every joinable worker is joined and th is cleared before rethrowing:
// a constructor that throws must not leave joinable std::threads behind (std::terminate on their destruction).
template <class Th, class Body, class Stop, class Apply>
void start_and_pin(Th &th, int n, const int *pin, Body body, Stop stop, Apply apply_fn) {
    try {
        for (int c = 0; c < n; ++c) th.emplace_back(body(c));
        for (int c = 0; c < (int)th.size(); ++c) {
            if (pin[c] < 0) continue;
            const std::string err = apply_fn(th[c].native_handle(), pin[c]);
            if (!err.empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + err);
            std::fprintf(stderr, "pin card=%d cpu=%d core=%s\n", c, pin[c], sysfs_core(pin[c]).c_str());
        }
    } catch (...) {
        stop();
        for (auto &x : th)
            if (x.joinable()) x.join();
        th.clear();
        throw;
    }
}
template <class Th, class Body, class Stop> void start_and_pin(Th &th, int n, const int *pin, Body body, Stop stop) {
    start_and_pin(th, n, pin, body, stop, [](pthread_t t, int cpu) { return apply(t, cpu); });
}

} // namespace tpaff
