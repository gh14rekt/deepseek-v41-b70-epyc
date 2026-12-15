#pragma once
#include <stdexcept>
#include <string_view>

namespace prompt_q4 {
constexpr unsigned max_block=256;
constexpr unsigned max_slots=6*max_block;
constexpr unsigned cold=384-144;

inline unsigned parse(const char *s) {
    if (!s) return 0;
    const std::string_view text(s);
    if (text.size()==1 && text[0]>='0' && text[0]<='8') return text[0]-'0';
    if (text=="16") return 16;
    if (text=="32") return 32;
    if (text=="64") return 64;
    if (text=="128") return 128;
    if (text=="256") return 256;
    throw std::invalid_argument("unsupported Q4 test mode: OWN_PROMPT_BLOCK");
}
constexpr unsigned slots(unsigned block) {
    return 6*(block<=8 ? 8 : block);
}
// For wide blocks every spilled layer is a fixed bank. Deduplication
// leaves at most the complement of the resident set to upload.
constexpr unsigned rows(unsigned block) {
    return slots(block)<cold ? slots(block) : cold;
}
} // namespace prompt_q4
