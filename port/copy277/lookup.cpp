// Host cost of the copy lookup on long conversations: first round (whole index), later rounds, return after a cut.
#include "copy277.hpp"
#include <chrono>
#include <random>
using namespace copy277;
int main() {
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    std::mt19937 r(1);
    for (size_t n : {8000u, 16000u, 128000u, 400000u, 510000u})
        for (int kind : {0, 1}) {                       // 0: ordinary text, 1: one short pattern over and over
            std::vector<int> held(n);
            for (size_t i = 0; i < n; ++i) held[i] = kind ? int(i % 7) : int(std::min<unsigned>(r() % 60000, r() % 60000));
            Index x;
            int anchor = 5;
            int32_t out[rows];
            const auto a = now();
            x.sync(held, anchor);
            volatile int m = x.find(out);
            const auto b = now();
            std::vector<double> v;
            for (int i = 0; i < 400; ++i) {
                held.push_back(anchor);                 // the emitted anchor becomes history, as in emit()
                for (int j = 0; j < 3; ++j) held.push_back(int(r() % 60000));
                anchor = int(r() % 60000);
                const auto c = now();
                x.sync(held, anchor);
                m = x.find(out);
                v.push_back(us(c, now()));
            }
            std::sort(v.begin(), v.end());
            held.resize(n / 2);
            const auto c = now();
            x.sync(held, 9);
            m = x.find(out);
            std::printf("%7zu tokens kind %d: first %8.0f us, later rounds median %6.1f us, slowest %7.1f us, after a cut %8.0f us\n", n, kind, us(a, b), v[200], v.back(), us(c, now()));
        }
}
