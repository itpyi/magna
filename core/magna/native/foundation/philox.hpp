#pragma once
#include <cstdint>

namespace magic_native {
// Philox4x32-10 addressed by (draw index, block counter), as in noise_sampling.cu.
struct Philox {
    uint64_t shot, seed, block = 0, saved = 0;
    bool has_saved = false;
    Philox(uint64_t s, uint64_t k) : shot(s), seed(k) {}
    uint64_t operator()() {
        if(has_saved) { has_saved = false; return saved; }
        uint32_t a = uint32_t(shot), b = uint32_t(shot >> 32);
        uint32_t c = uint32_t(block), d = uint32_t(block >> 32);
        uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
        block++;
        for(unsigned round = 0; round < 10; round++) {
            uint64_t p0 = uint64_t(0xd2511f53U) * a, p1 = uint64_t(0xcd9e8d57U) * c;
            a = uint32_t(p1 >> 32) ^ b ^ k0;
            b = uint32_t(p1);
            c = uint32_t(p0 >> 32) ^ d ^ k1;
            d = uint32_t(p0);
            k0 += 0x9e3779b9U;
            k1 += 0xbb67ae85U;
        }
        saved = uint64_t(c) | (uint64_t(d) << 32);
        has_saved = true;
        return uint64_t(a) | (uint64_t(b) << 32);
    }
};
} // namespace magic_native
