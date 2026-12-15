// CPU-only tests for engram1214 (Q8_0 host Engram rows). Build: see docs/profile1214/README.md.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xmmintrin.h>
#include <pmmintrin.h>
#include "stage2/packet3/backend/engram1214.hpp"

struct ActF32 { using T = float; static T wr(float f) { return f; } };
static unsigned bits(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

// Independent reference, ggml dequantize_row_q8_0: y = GGML_FP16_TO_FP32(d) * q, here via the compiler's
// _Float16 -> float conversion (IEEE exact; keeps NaN payloads like F16C).
static float ref_q8(uint16_t d, int8_t q) {
    _Float16 h; std::memcpy(&h, &d, 2);
    return float(h) * float(q);
}

static void exhaustive(const char *tag) {
    // all 65536 fp16 scales x all 256 int8 codes; every code at each of the 32 lanes of a block (lane = code % 32)
    long n = 0, nan_payload = 0;
    uint8_t row[272]; float out[256];
    for (unsigned d = 0; d < 65536; ++d) {
        for (int pass = 0; pass < 8; ++pass) { // 8 passes x 32 lanes = the 256 codes, each code once per d
            std::memset(row, 0, sizeof row);
            for (int b = 0; b < 8; ++b) { row[b * 34] = d & 255; row[b * 34 + 1] = d >> 8; }
            for (int i = 0; i < 256; ++i) row[(i / 32) * 34 + 2 + i % 32] = uint8_t((pass * 32 + i) & 255);
            eng1214::unpack_q8_0_row<ActF32>(row, out);
            eng1214::Format f{iq3::Type::Q8_0, 272};
            for (int i = 0; i < 256; ++i) {
                const uint8_t code = row[(i / 32) * 34 + 2 + i % 32];
                const float a = out[i], b = eng1214::decode_row(f, row, (uint32_t)i);
                const float c = iq3::decode(iq3::Type::Q8_0, row + (i / 32) * 34, (uint32_t)(i % 32));
                const float r = ref_q8(uint16_t(d), int8_t(code));
                ++n;
                CHECK(bits(a) == bits(b) && bits(a) == bits(c), "%s unpack/decode_row/decode d=%04x q=%d", tag, d, int8_t(code));
                if (bits(a) != bits(r)) {
                    if (std::isnan(a) && std::isnan(r)) ++nan_payload; // engine canonicalizes NaN (iq3::half)
                    else CHECK(false, "%s vs ggml ref d=%04x q=%d %08x %08x", tag, d, int8_t(code), bits(a), bits(r));
                }
            }
        }
    }
    std::printf("%s exhaustive: %ld values, NaN-payload-only differences vs ggml ref: %ld (all with d = NaN)\n", tag, n, nan_payload);
}

static void mxfp8_regression() {
    // decode_row(MXFP8) must equal the old iq3::decode(MXFP8,row,i) for every i (old path unchanged)
    std::mt19937_64 rng(1214);
    uint8_t row[264]; long n = 0;
    eng1214::Format f{iq3::Type::MXFP8, 264};
    for (int r = 0; r < 200000; ++r) {
        for (auto &x : row) x = uint8_t(rng());
        for (uint32_t i = 0; i < 256; ++i, ++n) {
            const float a = eng1214::decode_row(f, row, i), b = iq3::decode(iq3::Type::MXFP8, row, i);
            CHECK(bits(a) == bits(b) || (std::isnan(a) && std::isnan(b) && bits(a) == bits(b)), "mxfp8 row %d i %u", r, i);
        }
    }
    std::printf("mxfp8 regression: %ld values identical\n", n);
}

static void random_rows() {
    std::mt19937_64 rng(8);
    std::vector<uint8_t> tab(4096 * 272);
    for (auto &x : tab) x = uint8_t(rng());
    // realistic scales on half the rows (finite, ~1e-4..1)
    for (int r = 0; r < 4096; r += 2)
        for (int b = 0; b < 8; ++b) { _Float16 h = _Float16(std::ldexp(1.0f + (rng() % 1000) / 1000.0f, -int(rng() % 14))); std::memcpy(&tab[r * 272 + b * 34], &h, 2); }
    float out[256]; long n = 0;
    for (int r = 0; r < 4096; ++r) {
        const uint8_t *row = tab.data() + (size_t)r * 272;
        eng1214::unpack_q8_0_row<ActF32>(row, out);
        for (int i = 0; i < 256; ++i, ++n) {
            const float c = iq3::decode(iq3::Type::Q8_0, row + (i / 32) * 34, (uint32_t)(i % 32));
            CHECK(bits(out[i]) == bits(c), "random row %d i %d", r, i);
        }
    }
    std::printf("random rows: %ld values identical\n", n);
}

static void ftz() {
    // the result must not depend on FTZ/DAZ (eng94 concern): rerun one exhaustive slice with both set
    const unsigned old = _mm_getcsr();
    std::vector<float> a(65536 * 32), b(65536 * 32);
    uint8_t row[272];
    for (int mode = 0; mode < 2; ++mode) {
        if (mode) _mm_setcsr(old | 0x8040); // FTZ | DAZ
        auto &v = mode ? b : a;
        for (unsigned d = 0; d < 65536; ++d) {
            for (int bl = 0; bl < 8; ++bl) { row[bl * 34] = d & 255; row[bl * 34 + 1] = d >> 8; for (int i = 0; i < 32; ++i) row[bl * 34 + 2 + i] = uint8_t(bl * 32 + i); }
            float out[256];
            eng1214::unpack_q8_0_row<ActF32>(row, out);
            for (int i = 0; i < 32; ++i) v[d * 32 + i] = out[(d % 8) * 32 + i];
        }
        _mm_setcsr(old);
    }
    long diff = 0;
    for (size_t i = 0; i < a.size(); ++i) if (bits(a[i]) != bits(b[i])) ++diff;
    CHECK(diff == 0, "FTZ/DAZ changed %ld values", diff);
    std::printf("FTZ/DAZ immunity: %zu values, %ld differ\n", a.size(), diff);
}

static void guards() {
    auto f = eng1214::format_of(43, 256); CHECK(f.t == iq3::Type::MXFP8 && f.row_bytes == 264, "mxfp8 fmt");
    f = eng1214::format_of(8, 256); CHECK(f.t == iq3::Type::Q8_0 && f.row_bytes == 272, "q8 fmt");
    int thrown = 0;
    for (auto [t, c] : {std::pair<uint32_t, uint64_t>{12, 256}, {13, 256}, {39, 256}, {0, 256}, {8, 255}, {43, 512}, {8, 0}}) {
        try { eng1214::format_of(t, c); } catch (const std::runtime_error &) { ++thrown; }
    }
    CHECK(thrown == 7, "guards threw %d of 7", thrown);
    // row offsets and file size arithmetic (size_t, no overflow)
    const uint64_t rows = 768022850, split = 384006168, ds = 192;
    for (uint32_t rb : {264u, 272u}) {
        const uint64_t size = ds + rows * rb, l1 = ds + split * rb, last_end = l1 + (rows - split) * rb;
        CHECK(last_end == size, "row arithmetic rb=%u", rb);
        std::printf("row_bytes=%u: file %llu B (%.3f GB), layer-14 base offset %llu\n", rb, (unsigned long long)size, size / 1e9, (unsigned long long)l1);
    }
    std::printf("guards: %d/7 refused\n", thrown);
}

// Read-only check of a real shard-8 GGUF (the table is its only tensor): header -> type, size, rows.
static void real_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { std::printf("real file: %s absent, skipped\n", path); return; }
    struct stat st; fstat(fd, &st);
    const uint8_t *m = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { CHECK(false, "mmap %s", path); return; }
    size_t p = 24; uint64_t nkv; std::memcpy(&nkv, m + 16, 8);
    auto u32 = [&] { uint32_t v; std::memcpy(&v, m + p, 4); p += 4; return v; };
    auto u64 = [&] { uint64_t v; std::memcpy(&v, m + p, 8); p += 8; return v; };
    auto str = [&] { uint64_t n = u64(); p += n; };
    for (uint64_t i = 0; i < nkv; ++i) {
        str(); uint32_t vt = u32();
        switch (vt) { case 0: case 1: case 7: p += 1; break; case 2: case 3: p += 2; break; case 4: case 5: case 6: p += 4; break;
        case 8: str(); break; case 10: case 11: case 12: p += 8; break;
        case 9: { uint32_t et = u32(); uint64_t n = u64(); if (et == 8) for (uint64_t j = 0; j < n; ++j) str(); else p += n * (et <= 1 || et == 7 ? 1 : (et <= 3 ? 2 : (et >= 10 ? 8 : 4))); break; }
        default: CHECK(false, "kv type"); return; }
    }
    str(); uint32_t nd = u32(); uint64_t s0 = u64(), s1 = u64(); uint32_t type = u32(); uint64_t toff = u64();
    const size_t ds = (p + 31) / 32 * 32;
    eng1214::Format f = eng1214::format_of(type, s0);
    std::printf("real file: type=%u rows=%llu nd=%u toff=%llu ds=%zu row_bytes=%u size=%lld expected=%llu\n", type,
                (unsigned long long)s1, nd, (unsigned long long)toff, ds, f.row_bytes, (long long)st.st_size,
                (unsigned long long)(ds + s1 * f.row_bytes));
    CHECK(ds == 192 && (uint64_t)st.st_size == ds + s1 * f.row_bytes && s1 == 768022850 && toff == 0, "real geometry");
    // a few rows (first, layer-14 base, last, random): decode sanity and, for Q8_0, scale range
    std::mt19937_64 rng(5);
    uint64_t pick[8] = {0, 384006167, 384006168, 768022849};
    for (int i = 4; i < 8; ++i) pick[i] = rng() % s1;
    int bad = 0; float dmax = 0;
    for (uint64_t r : pick) {
        const uint8_t *row = m + ds + r * f.row_bytes;
        for (uint32_t i = 0; i < 256; ++i) { float v = eng1214::decode_row(f, row, i); if (!std::isfinite(v)) ++bad; }
        if (f.t == iq3::Type::Q8_0) for (int b = 0; b < 8; ++b) dmax = std::max(dmax, std::fabs(iq3::half(iq3::u16(row + b * 34))));
    }
    std::printf("real file: 8 rows decoded, non-finite %d, max |d| %g\n", bad, dmax);
    CHECK(bad == 0, "non-finite values in real rows");
    munmap((void *)m, st.st_size);
}

int main(int argc, char **argv) {
    guards();
    exhaustive("q8_0");
    random_rows();
    mxfp8_regression();
    ftz();
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) != "--rows") { real_file(argv[i]); continue; }
        uint8_t bytes[272];
        float got[256];
        unsigned count=0;
        for(;;) {
            size_t n=fread(bytes,1,sizeof(bytes),stdin);
            if(!n && feof(stdin))break;
            if(n!=sizeof(bytes))return 2;
            eng1214::unpack_q8_0_row<ActF32>(bytes,got);
            for(unsigned k=0;k<256;k++) {
                const auto *b=bytes+(k/32)*34;
                const auto ref=ref_q8(iq3::u16(b),int8_t(b[2+k%32]));
                CHECK(std::isfinite(got[k]) && bits(got[k])==bits(ref),"real Q8 row %u col %u",count,k);
            }
            count++;
        }
        CHECK(count>0,"empty input");
        std::printf("checked %u real Q8 rows\n",count);
    }
    std::printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
