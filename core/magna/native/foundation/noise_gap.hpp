// Invert the geometric CDF for a bounded window of independent RationalCoins.
#pragma once
#include "rational_random.hpp"

namespace magic_native {
class NoiseGap {
    using Wide = __uint128_t;
    static constexpr Wide unit = Wide(1) << 64;
    static constexpr unsigned prefix_bits = 24, suffix_bits = 64 - prefix_bits;
    static constexpr uint16_t multiple = UINT16_MAX;
    // A bucket of 4096 prefixes normally contains at most one CDF boundary.
    // 'before' boundaries are already behind us. 'cut' locates the possible
    // boundary, or is 4096 for an empty bucket and multiple for a crowded one.
    struct Bucket { uint16_t before, cut; };
    std::vector<Bucket> guide;
    std::vector<uint64_t> lower;
    uint64_t threshold;

    // Compare the same uniform fraction to F(k) = 1 - (1 - threshold/2^64)^k.
    // Its first word has already been drawn. F(k) terminates after k words.
    template<class Rng>
    bool below(size_t k, std::vector<uint64_t>& words, Rng& rng) const {
        Integer miss;
        uint64_t q = uint64_t(0) - threshold;
        miss.d = {uint32_t(q), uint32_t(q >> 32)};
        miss.trim();
        Integer power(1);
        for(size_t i = 0; i < k; ++i) power = power * miss;
        Integer boundary = Integer(1).shift(64 * k) - power;
        auto limb = [&](size_t i) { return i < boundary.d.size() ? uint64_t(boundary.d[i]) : 0; };
        for(size_t i = 0; i < k; ++i) {
            size_t j = 2 * (k - i - 1);
            uint64_t digit = (limb(j + 1) << 32) | limb(j);
            if(i == words.size()) words.push_back(rng());
            if(words[i] != digit) return words[i] < digit;
        }
        return false;
    }

    template<class Rng>
    size_t resolve(size_t start, uint32_t prefix, Rng& rng) const {
        uint64_t word = (uint64_t(prefix) << suffix_bits) | (rng() >> prefix_bits);
        std::vector<uint64_t> words;
        size_t end = lower.size();
        while(start < end) {
            size_t mid = (start + end) / 2;
            uint64_t lo = lower[mid];
            bool hit = word < lo;
            if(!hit && word - lo < mid + 1) {
                if(words.empty()) words.push_back(word);
                hit = below(mid + 1, words, rng);
            }
            if(hit) end = mid;
            else start = mid + 1;
        }
        return start;
    }

public:
    // Bound both the per-group index and the cost of exact refinement.
    // At the end of a window, start again by independence.
    static constexpr size_t window = 1408;
    NoiseGap(const RationalCoin& coin, size_t count) : threshold(coin.threshold) {
        if(!threshold || coin.certain || !count || count > window)
            throw std::invalid_argument("a gap table needs a nontrivial coin and a bounded window");
        // Multiplying the survival probability by (1-p) contracts errors.
        // After k steps, lower[k-1] <= 2^64 F(k) < lower[k-1] + k.
        uint64_t x = 0;
        lower.reserve(count);
        for(size_t k = 1; k <= count; ++k) {
            x += uint64_t(((unit - x) * threshold) >> 64);
            lower.push_back(x);
        }
        auto upper = [&](size_t i) { return Wide(lower[i]) + i + 1; };
        size_t buckets = size_t(std::min(unit - 1, upper(count - 1)) >> 52) + 1;
        guide.reserve(buckets);
        size_t i = 0;
        for(size_t j = 0; j < buckets; ++j) {
            Wide left = Wide(j) << 52, right = Wide(j + 1) << 52;
            while(i < count && upper(i) <= left) ++i;
            uint16_t cut = 4096;
            if(i < count && lower[i] < right) {
                auto cell = lower[i] >> suffix_bits;
                if(lower[i] < left || cell != (upper(i) >> suffix_bits) ||
                        (i + 1 < count && lower[i + 1] < right))
                    cut = multiple;
                else cut = uint16_t(cell & 4095);
            }
            guide.push_back({uint16_t(i), cut});
        }
    }

    // Number of misses, capped at the window length. Never round a boundary
    // to the 24-bit prefix: on overlap, append bits to that same prefix.
    template<class Rng>
    size_t draw(uint32_t prefix, Rng& rng) const {
        auto index = prefix >> 12;
        if(index >= guide.size()) return lower.size();
        auto bucket = guide[index];
        auto offset = prefix & 4095;
        if(offset == bucket.cut || bucket.cut == multiple) return resolve(bucket.before, prefix, rng);
        return bucket.before + (offset > bucket.cut);
    }
};
} // namespace magic_native
