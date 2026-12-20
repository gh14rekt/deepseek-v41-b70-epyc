#pragma once
#include <cstddef>
namespace cap183 {
// The logical allocator, rotary positions, and native verifier keep the
// existing total. Only the eight mirror slabs get the physical extension.
constexpr unsigned logical=526336, legacy=131072, slack=1024, allowances=2048;
#ifdef OWN_LAB_CAP183
constexpr unsigned short_prompt=262144;
#else
constexpr unsigned short_prompt=legacy;
#endif
#ifdef OWN_LAB_LONG215
#if !defined(OWN_LAB_CAP183) || !defined(OWN_LAB_SERVE184) || !defined(OWN_LAB_SLOTS157) || !defined(OWN_LAB_CACHE163)
#error 215 needs the pooled serving layout with slots157 and cache163
#endif
constexpr bool long_enabled=true;
#else
constexpr bool long_enabled=false;
#endif
// A long lease still occupies the original logical pool. Only the fourth
// key slab grows. The short leases retain the original split and cache.
constexpr unsigned extra=short_prompt-legacy, lease=short_prompt+slack;
constexpr unsigned prefix=short_prompt+allowances, physical=logical+extra;
constexpr unsigned whole=logical-allowances, prompt=long_enabled?whole:short_prompt;
constexpr unsigned spans=prompt/4096, verify=long_enabled?whole:lease;
constexpr unsigned tail_pools=long_enabled?2:1;
constexpr bool large(unsigned limit) {return long_enabled && limit>prefix;}
constexpr unsigned scratch_start(unsigned limit) {return large(limit)?logical:prefix;}
constexpr unsigned k3_rows=long_enabled?190*1024:0;
constexpr unsigned mirror_end(unsigned j,bool index) {
    return j==3 ? physical+(index?0:k3_rows) :
           long_enabled && index ? logical : physical;
}
constexpr unsigned borrowed=physical-prefix;
constexpr std::size_t per_position=3*(512+128)+(1024+256);
static_assert(lease+512<=prefix && prompt%4096==0 && prefix%4096==2048);
static_assert(prefix<logical && borrowed==393216 && 2*(prefix-allowances)+2048<=logical);
static_assert(per_position==3200 && extra*per_position<=400ull*1024*1024);
static_assert(spans<=(long_enabled?128:64) && physical<=0x7fffffff/1024);
}
