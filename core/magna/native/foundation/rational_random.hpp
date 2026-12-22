// Fixed-resolution noise probabilities prepared from the circuit's rational input.
#pragma once
#include "scalar.hpp"

namespace magic_native {
// The std::mt19937_64 sequence of a seed. Each draw seeds a new generator and reads few words,
// so the state is seeded only as far as the words read need, and regenerated eight words at a time
// without the per-word index arithmetic of the incremental form.
class Mt19937_64 {
    static constexpr size_t n = 312, m = 156, chunk = 8;
    std::array<uint64_t, n> x;
    std::array<uint64_t, chunk> out;
    size_t next = 0, read = chunk, seeded = 1;
    void refill() {
        // Word a reads words a + 1 and a + m of the previous pass, so seed past both.
        for(size_t end = std::min(n, next + chunk + m + 1); seeded < end; seeded++)
            x[seeded] = 6364136223846793005ULL * (x[seeded - 1] ^ (x[seeded - 1] >> 62)) + seeded;
        for(size_t c = 0; c < chunk; c++) {
            size_t a = next + c, j = a + 1 == n ? 0 : a + 1, k = a >= m ? a - m : a + m;
            uint64_t y = (x[a] & 0xFFFFFFFF80000000ULL) | (x[j] & 0x7FFFFFFFULL);
            uint64_t z = x[a] = x[k] ^ (y >> 1) ^ ((y & 1) ? 0xB5026F5AA96619E9ULL : 0);
            z ^= (z >> 29) & 0x5555555555555555ULL;
            z ^= (z << 17) & 0x71D67FFFEDA60000ULL;
            z ^= (z << 37) & 0xFFF7EEE000000000ULL;
            out[c] = z ^ (z >> 43);
        }
        next = next + chunk == n ? 0 : next + chunk;
        read = 0;
    }

public:
    using result_type = uint64_t;
    explicit Mt19937_64(uint64_t seed) { x[0] = seed; }
    uint64_t operator()() {
        if(read == chunk) refill();
        return out[read++];
    }
};
struct RationalCoin {
    uint64_t threshold = 0;
    bool certain = false;
    RationalCoin(Integer numerator, Integer denominator) {
        if(numerator.neg || denominator.neg || denominator.zero() || Integer::cmp(numerator, denominator) > 0)
            throw std::invalid_argument("invalid rational Bernoulli probability");
        certain = numerator == denominator;
        if(numerator.zero() || certain) return;
        // Keep floor(p*2^64). The discarded remainder is below one random
        // word's resolution; there is no arbitrary-precision sampling tail.
        if(denominator.d.size() <= 2) {
            auto word = [](const Integer& v) {
                return v.zero() ? uint64_t(0) : uint64_t(v.d[0]) | (v.d.size() == 2 ? uint64_t(v.d[1]) << 32 : 0);
            };
            auto small_d = word(denominator), small_r = word(numerator);
            for(size_t bit = 0; bit < 64; bit++) {
                threshold <<= 1;
                auto complement = small_d - small_r;
                if(small_r >= complement) {
                    threshold |= 1;
                    small_r -= complement;
                } else small_r += small_r;
            }
        } else {
            auto remainder = std::move(numerator);
            for(size_t bit = 0; bit < 64; bit++) {
                threshold <<= 1;
                remainder = remainder.shift(1);
                if(Integer::cmp(remainder, denominator) >= 0) {
                    threshold |= 1;
                    remainder = remainder - denominator;
                }
            }
        }
    }
    template <class Rng> bool draw(Rng& rng) const { return certain || (threshold && rng() < threshold); }
    // Compare up to 64 independent random words with the same threshold,
    // transposed into random bit planes. Resolved lanes need no further bits.
    // This is exactly the scalar fixed-resolution law, including its endpoints.
    template <class Rng> uint64_t draw_bits(Rng& rng, uint64_t live) const {
        if(certain) return live;
        uint64_t result = 0, pending = live, remaining = threshold;
        while(pending && remaining) {
            auto bits = rng();
            if(remaining & (uint64_t(1) << 63)) {
                result |= pending & ~bits;
                pending &= bits;
            } else pending &= ~bits;
            remaining <<= 1;
        }
        return result;
    }
};

template <class Rng> size_t uniform_index(size_t count, Rng& rng) {
    if(!count) throw std::invalid_argument("empty categorical distribution");
    if(count == 1) return 0;
    uint64_t n = count, reject = (uint64_t(0) - n) % n, value;
    do { value = rng(); } while(value < reject);
    return size_t(value % n);
}
} // namespace magic_native
