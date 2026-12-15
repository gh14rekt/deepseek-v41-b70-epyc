#pragma once
#include <cstdint>
#include <stdexcept>
#include "stage2/packet2/kernels/math.hpp"

// engram1214: the per_layer_token_embd table's storage format, chosen once at load from the GGUF tensor type.
// 1017 stores it as MXFP8 (GGUF type 43, one 264-byte block of 256 values per row). 1214 stores the same
// [256 x 768022850] table as Q8_0 (GGUF type 8, eight 34-byte blocks per row: fp16 d, 32 int8 q; value = d * q).
// Any other type, or any row width but 256, is refused (fail closed); nothing is guessed.
namespace eng1214 {
struct Format {
    iq3::Type t = iq3::Type::MXFP8;
    uint32_t row_bytes = 264; // MXFP8 default: the pre-1214 engine's constant
};
inline Format format_of(uint32_t gguf_type, uint64_t cols) {
    if (cols != 256) throw std::runtime_error("engram row width must be 256");
    if (gguf_type == 43) return {iq3::Type::MXFP8, 264};
    if (gguf_type == 8) return {iq3::Type::Q8_0, 8u * 34u};
    throw std::runtime_error("engram table type unsupported (only MXFP8 43 or Q8_0 8)");
}
// Value i (0..255) of one row: the engine's scalar decode, per block. For MXFP8 this is exactly the old
// iq3::decode(MXFP8,row,i) (one 256-value block); for Q8_0 the block of value i and its offset.
inline float decode_row(const Format &f, const uint8_t *row, uint32_t i) {
    const auto l = iq3::layout(f.t);
    return iq3::decode(f.t, row + (size_t)(i / l.elements) * l.bytes, i % l.elements);
}
// A whole Q8_0 row: d decoded once per block by the same iq3::half, then d * q in f32 (the build has no FMA
// contraction or fast math). Bit for bit iq3::decode(Q8_0, block, i) for every i: same two f32 operands, same
// single rounded multiply. FTZ/DAZ cannot change it: a nonzero half is a normal f32 (>= 2^-24) and |q| >= 1, so
// no subnormal input or result exists (q = 0 or d = +-0 gives +-0 either way).
template <typename Wr, typename T>
inline void unpack_q8_0_row(const uint8_t *row, T *dst) {
    for (int b = 0; b < 8; ++b, row += 34, dst += 32) {
        const float d = iq3::half(iq3::u16(row));
        for (int i = 0; i < 32; ++i) dst[i] = Wr::wr(d * float(iq3::signed8(row[2 + i])));
    }
}
} // namespace eng1214
