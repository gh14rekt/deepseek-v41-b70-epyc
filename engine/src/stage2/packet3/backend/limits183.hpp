#pragma once
#include <cstddef>
namespace cap183 {
// The logical allocator, rotary positions, and native verifier keep the
// existing total. Only the eight mirror slabs get the physical extension.
constexpr unsigned logical=526336, legacy=131072, slack=1024, allowances=2048;
#ifdef OWN_LAB_CAP183
constexpr unsigned prompt=262144;
#else
constexpr unsigned prompt=legacy;
#endif
constexpr unsigned extra=prompt-legacy, spans=prompt/4096, lease=prompt+slack;
constexpr unsigned prefix=prompt+allowances, physical=logical+extra;
constexpr unsigned borrowed=physical-prefix;
constexpr std::size_t per_position=3*(512+128)+(1024+256);
static_assert(lease+512<=prefix && prompt%4096==0 && prefix%4096==2048);
static_assert(prefix<logical && borrowed==393216 && 2*(prefix-allowances)+2048<=logical);
static_assert(per_position==3200 && extra*per_position<=400ull*1024*1024);
static_assert(spans<=64 && physical<=0x7fffffff/1024);
}
