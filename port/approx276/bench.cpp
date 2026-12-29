// One card, made-up data: dense276 (XMX, not bit-exact) against dense269 (the engine). bench BDF REPS
#include "stage2/packet3/kernels/dense269.hpp"
#include "stage2/packet3/kernels/dense276.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
struct Rng { uint64_t s; uint64_t next() { uint64_t z = (s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); } };
struct Shape { const char *name; unsigned rows, cols; size_t xs; };
constexpr Shape shapes[] = {{"qa", 160, 5120, 5120}, {"kv", 64, 5120, 5120}, {"gate", 288, 5120, 5120}, {"oa", 1024, 4096, 4096}, {"ob", 640, 8192, 8192}, {"qb", 4096, 1280, 1280}, {"down", 640, 2304, 7 * 2304}};
struct Err { double rel, worst; };
static float half_of(uint32_t h) { const uint32_t s = h >> 15, e = h >> 10 & 31, m = h & 1023; const float a = e ? sycl::bit_cast<float>((e + 112) << 23 | m << 13) : float(m) * 0x1p-24f; return s ? -a : a; }
template <unsigned C> void run(sycl::queue &q, const Shape &s, unsigned T, int reps) {
    using namespace sycl::info::event_profiling;
    const unsigned cols = C * 32, rb = dense269::row_bytes(C); const size_t ys = size_t(8) * s.rows, wb = size_t(rb) * s.rows, nx = s.xs * (T + 8);
    std::vector<uint8_t> hw(wb, 0); std::vector<float> hx(nx);
    Rng g{s.cols * 31ull + s.rows + T};
    for (unsigned r = 0; r < s.rows; ++r) {
        uint8_t *p = hw.data() + size_t(r) * rb;
        for (unsigned i = 0; i < cols; ++i) { const uint64_t u = g.next(); p[i] = uint8_t(int8_t(std::clamp((int(u & 127) + int(u >> 8 & 127) + int(u >> 16 & 127) - 190) * 3 / 4, -127, 127))); }
        for (unsigned c = 0; c < C; ++c) { const uint32_t h = 0x1000u + uint32_t(g.next() >> 8) % 0x0c00u; p[cols + 2 * c] = uint8_t(h); p[cols + 2 * c + 1] = uint8_t(h >> 8); }
    }
    for (auto &v : hx) { const uint64_t u = g.next(); const float f = float(int64_t(u) >> 40) / float(1 << 23); v = f * f * f * 3.0f * ((u & 7) ? 1.f : 9.f); }
    auto *w = sycl::aligned_alloc_device<uint8_t>(64, wb, q); auto *x = sycl::aligned_alloc_device<float>(64, nx, q); auto *y = sycl::malloc_device<float>(ys * T, q);
    auto *b = sycl::aligned_alloc_device<sycl::half>(64, dense276::packed(C, T, 2), q); constexpr size_t COLD = size_t(96) << 18; auto *cold = sycl::malloc_device<uint32_t>(COLD, q);
    if (!w || !x || !y || !b || !cold) throw std::runtime_error("allocation");
    q.memcpy(w, hw.data(), wb); q.memcpy(x, hx.data(), nx * 4).wait();
    // exact sums of 24 rows x 24 tokens on the host
    std::vector<double> ref, mag; std::vector<std::pair<unsigned, unsigned>> at;
    for (unsigned i = 0; i < 24; ++i) for (unsigned j = 0; j < 24; ++j) {
        const unsigned r = unsigned(size_t(i) * (s.rows - 1) / 23), t = unsigned(size_t(j) * (T - 1) / 23); const uint8_t *p = hw.data() + size_t(r) * rb; double a = 0, m = 0;
        for (unsigned c = 0; c < C; ++c) { const double sc = half_of(p[cols + 2 * c] | uint32_t(p[cols + 2 * c + 1]) << 8); for (unsigned l = 0; l < 32; ++l) { const double v = sc * int8_t(p[(c / 4) * 128 + l * 4 + c % 4]) * double(hx[t * s.xs + c * 32 + l]); a += v; m += std::fabs(v); } }
        ref.push_back(a); mag.push_back(m); at.push_back({r, t});
    }
    auto arm = [&](const char *name, const std::function<void(double &)> &go) {
        std::vector<double> all, first;
        for (int k = 0; k < reps; ++k) {
            q.fill(y, -7.0f, ys * T); q.parallel_for(sycl::range<1>(COLD), [=](sycl::id<1> i) { cold[i] += 1; });
            auto before = q.parallel_for(sycl::range<1>(nx), [=](sycl::id<1> i) { x[i] = x[i] * 1.0f; });
            double part = 0; go(part); auto after = q.single_task([] {}); q.wait_and_throw();
            all.push_back(double(after.template get_profiling_info<command_start>() - before.template get_profiling_info<command_end>()) / 1e3); first.push_back(part);
        }
        std::vector<float> o(ys * T); q.memcpy(o.data(), y, ys * T * 4).wait(); size_t stray = 0;
        for (size_t i = 0; i < o.size(); ++i) stray += (i % ys < s.rows) == (o[i] == -7.0f);
        double e2 = 0, r2 = 0, wm = 0; for (size_t i = 0; i < ref.size(); ++i) { const double d = o[size_t(at[i].second) * ys + at[i].first] - ref[i]; e2 += d * d; r2 += ref[i] * ref[i]; wm = std::max(wm, std::fabs(d) / mag[i]); }
        std::sort(all.begin(), all.end());
        std::printf("%-5s T%-3u %-14s %8.1f us (min %.1f)  rel error %.2e  worst/|sum| %.2e  stray %zu\n", s.name, T, name, all[all.size() / 2], all[0], std::sqrt(e2 / r2), wm, stray); std::fflush(stdout);
    };
    const unsigned rows = s.rows; const size_t xs = s.xs;
    arm("269 engine", [&](double &) { dense269::launch<C>(q, rows, T, w, x, xs, y, ys); });
    arm("R16 S1 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 1, 0>(q, rows, T, w, b, y, ys); });
    arm("R16 S1 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 1, 1>(q, rows, T, w, b, y, ys); });
    arm("R16 S1 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 1, 3>(q, rows, T, w, b, y, ys); });
    arm("R16 S2 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 2, 0>(q, rows, T, w, b, y, ys); });
    arm("R16 S2 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 2, 1>(q, rows, T, w, b, y, ys); });
    arm("R16 S2 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 2, 3>(q, rows, T, w, b, y, ys); });
    arm("R16 S4 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 4, 0>(q, rows, T, w, b, y, ys); });
    arm("R16 S4 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 4, 1>(q, rows, T, w, b, y, ys); });
    arm("R16 S4 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 4, 3>(q, rows, T, w, b, y, ys); });
    arm("R16 S8 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 8, 0>(q, rows, T, w, b, y, ys); });
    arm("R16 S8 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 8, 1>(q, rows, T, w, b, y, ys); });
    arm("R16 S8 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 16, 1, 8, 3>(q, rows, T, w, b, y, ys); });
    arm("R32 S1 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 1, 0>(q, rows, T, w, b, y, ys); });
    arm("R32 S1 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 1, 1>(q, rows, T, w, b, y, ys); });
    arm("R32 S1 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 1, 3>(q, rows, T, w, b, y, ys); });
    arm("R32 S2 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 2, 0>(q, rows, T, w, b, y, ys); });
    arm("R32 S2 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 2, 1>(q, rows, T, w, b, y, ys); });
    arm("R32 S2 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 2, 3>(q, rows, T, w, b, y, ys); });
    arm("R32 S4 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 4, 0>(q, rows, T, w, b, y, ys); });
    arm("R32 S4 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 4, 1>(q, rows, T, w, b, y, ys); });
    arm("R32 S4 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 4, 3>(q, rows, T, w, b, y, ys); });
    arm("R32 S8 P1 F0", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 8, 0>(q, rows, T, w, b, y, ys); });
    arm("R32 S8 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 8, 1>(q, rows, T, w, b, y, ys); });
    arm("R32 S8 P1 F3", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 32, 1, 8, 3>(q, rows, T, w, b, y, ys); });
    arm("R8 S8 P1 F1", [&](double &) { dense276::pack<C, 1>(q, T, x, xs, b); dense276::mul<C, 8, 1, 8, 1>(q, rows, T, w, b, y, ys); });
    arm("pack P1", [&](double &) { q.fill(y, 0.0f, 1); dense276::pack<C, 1>(q, T, x, xs, b); });
    for (void *p : {(void *)w, (void *)x, (void *)y, (void *)b, (void *)cold}) sycl::free(p, q);
}
int main(int c, char **v) try {
    if (c != 3) throw std::runtime_error("bench BDF REPS");
    const auto all = sycl::device::get_devices(sycl::info::device_type::gpu); if (all.size() != 1) throw std::runtime_error("one card expected");
    if (all[0].get_info<sycl::ext::intel::info::device::pci_address>() != v[1]) throw std::runtime_error("wrong card");
    sycl::queue q{all[0], [](sycl::exception_list l) { for (auto &e : l) std::rethrow_exception(e); }, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    for (unsigned T : {256u, 100u}) for (const auto &s : shapes) switch (s.cols) {
#define X(N) case N: run<N / 32>(q, s, T, std::atoi(v[2])); break;
        X(1280) X(2304) X(4096) X(5120) X(8192)
#undef X
    }
    return 0;
} catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
