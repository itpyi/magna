// Check finite noise thresholds and shared scalar conversion independently of Python.
#include "foundation/rational_random.hpp"
#include "runtime/noise_block.hpp"
#include "foundation/numeric.hpp"
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <random>

using namespace magic_native;
struct ScriptedRng {
    std::vector<uint64_t> values;
    size_t position = 0;
    ScriptedRng(std::initializer_list<uint64_t> v) : values(v) {}
    uint64_t operator()() {
        assert(position < values.size());
        return values[position++];
    }
};
static void check_mixed_scans() {
    FileNoisePlan plan;
    auto add = [&](size_t sites, int numerator, int denominator) {
        auto cat = std::make_shared<FileNoiseCategory>(std::vector<FileFraction>{{numerator, denominator}});
        plan.categories.insert(plan.categories.end(), sites, cat);
    };
    add(8, 1, 1000);
    // One bit plane covers all 64 fair coins.
    add(64, 1, 2);
    plan.prepare_weights();
    NoiseBlocks short_scan(plan, NoiseSampler::Auto);
    assert(short_scan.sparse.size() == 1 && !short_scan.long_scan);
    // Fewer sites across short groups can need many more random words.
    plan.categories.resize(8);
    for(int i = 0; i < 9; ++i) add(7, 250, 1001 + i);
    plan.prepare_weights();
    NoiseBlocks long_scan(plan, NoiseSampler::Auto);
    assert(long_scan.sparse.size() == 1 && long_scan.scanned.size() == 9 && long_scan.long_scan);

    // One fired site can take up to fourteen conditional comparisons.
    auto skew = [&](size_t n, int weight, size_t heavy) {
        std::vector<FileFraction> probabilities(15, {1, 1000});
        probabilities[heavy] = {weight, 1000};
        auto cat = std::make_shared<FileNoiseCategory>(std::move(probabilities));
        plan.categories.resize(8);
        plan.categories.insert(plan.categories.end(), n, cat);
        plan.prepare_weights();
        return NoiseBlocks(plan, NoiseSampler::Auto).long_scan;
    };
    assert(skew(167, 236, 14) && skew(168, 236, 14));
    assert(skew(47, 986, 14));  // Certain occurrence still needs a choice.
    assert(!skew(16, 236, 0) && skew(16, 236, 14));
}

static void check_skip_choices() {
    // Both channels fire at 9.6%. Only the uniform one can use the spare byte.
    auto channel = [](int small, int last) {
        std::vector<FileFraction> p(15, {small, 10000});
        p.back() = {last, 10000};
        return std::make_shared<FileNoiseCategory>(std::move(p));
    };
    auto uniform = channel(64, 64), skew = channel(60, 120);
    FileNoisePlan plan;
    auto skips = [&](size_t n) {
        plan.categories.assign(1024, uniform);
        std::fill_n(plan.categories.begin(), n, skew);
        plan.prepare_weights();
        assert(plan.occurrences.size() == 1);
        return !NoiseBlocks(plan, NoiseSampler::Auto).sparse.empty();
    };
    assert(skips(0) && skips(1));
    assert(!skips(1024));
    assert(!NoiseBlocks(plan, NoiseSampler::Skip).sparse.empty());
    plan.categories.assign(1024, channel(1, 2));
    plan.prepare_weights();
    assert(!NoiseBlocks(plan, NoiseSampler::Auto).sparse.empty());
}

static void check_block_key() {
    FileNoisePlan plan;
    plan.categories.push_back(std::make_shared<FileNoiseCategory>(std::vector<FileFraction>{{1, 16}}));
    plan.prepare_weights();
    auto blocks = std::make_shared<const NoiseBlocks>(plan, NoiseSampler::Skip);
    auto fires = [&](NoiseBlock& block, uint64_t key) {
        bool hit = false;
        block.sample(plan, blocks, 0, key, [&](size_t, int64_t) { hit = true; });
        return hit;
    };
    NoiseBlock reused, fresh;
    assert(fires(reused, 0) && !fires(fresh, 1));
    assert(fires(reused, 1) == fires(fresh, 1));
}

// Disjoint pairs within each check give binomial counts. The last
// histogram bin collects all draws with eleven or more physical faults.
static void check_noise_blocks() {
    constexpr size_t shots = 1 << 20, first = 1024, second = 128;
    FileNoisePlan plan;
    double rate[2];
    for(int g = 0; g < 2; ++g) {
        auto cat = std::make_shared<FileNoiseCategory>(std::vector<FileFraction>{{1, g ? 100 : 1000}});
        rate[g] = std::ldexp(double(cat->occurrence.threshold), -64);
        plan.categories.insert(plan.categories.end(), g ? second : first, cat);
    }
    plan.prepare_weights();
    auto blocks = std::make_shared<const NoiseBlocks>(plan, NoiseSampler::Auto);
    assert(blocks->sparse.size() == 2);
    NoiseBlock block;
    std::array<size_t, first + second> last{};
    size_t hist[12]{}, hits[2]{}, pairs[2]{}, consecutive[2]{}, boundary[2]{}, cross = 0;
    for(size_t s = 1; s <= shots; ++s) {
        size_t count = 0;
        block.sample(plan, blocks, s - 1, 470047, [&](size_t j, int64_t choice) {
            assert(choice == 0 && j < last.size() && last[j] != s);
            int g = j >= first;
            ++hits[g];
            ++count;
            if(j % 2 && last[j - 1] == s) ++pairs[g];
            if(g && last[j - first] == s) ++cross;
            if(s % 2 == 0 && last[j] == s - 1) ++consecutive[g];
            if(s > 1 && (s - 1) % 64 == 0 && last[j] == s - 1) ++boundary[g];
            last[j] = s;
        });
        ++hist[std::min(size_t(11), count)];
    }
    auto check = [](size_t actual, size_t n, double p) {
        assert(std::abs(actual - n * p) < 5 * std::sqrt(n * p * (1 - p)));
    };
    double pmf[12] = {1};
    for(int g = 0; g < 2; ++g) {
        auto n = g ? second : first;
        auto p = rate[g];
        check(hits[g], shots * n, p);
        check(pairs[g], shots * n / 2, p * p);
        check(consecutive[g], shots * n / 2, p * p);
        check(boundary[g], (shots / 64 - 1) * n, p * p);
        for(size_t j = 0; j < n; ++j) {
            for(int k = 11; k > 0; --k) pmf[k] = pmf[k] * (k == 11 ? 1 : 1 - p) + pmf[k - 1] * p;
            pmf[0] *= 1 - p;
        }
    }
    check(cross, shots * second, rate[0] * rate[1]);
    for(size_t k = 0; k < 12; ++k) check(hist[k], shots, pmf[k]);
}

int main() {
    check_mixed_scans();
    check_skip_choices();
    check_block_key();
    check_noise_blocks();
    RationalCoin third(Integer(1), Integer(3));
    assert(third.threshold == 0x5555555555555555ULL);
    ScriptedRng below{third.threshold - 1}, above{third.threshold + 1};
    assert(third.draw(below));
    assert(!third.draw(above));
    ScriptedRng boundary{third.threshold};
    assert(!third.draw(boundary));
    assert(boundary.position == 1);
    RationalCoin half(Integer(1), Integer(2));
    ScriptedRng at_half{uint64_t(1) << 63};
    assert(!half.draw(at_half));
    ScriptedRng no_bits{};
    assert(!RationalCoin(Integer(0), Integer(1)).draw(no_bits));
    assert(RationalCoin(Integer(1), Integer(1)).draw(no_bits));
    auto resolution = Integer(1).shift(64);
    RationalCoin one_bucket(Integer(1), resolution), sub_bucket(Integer(1), resolution.shift(1));
    assert(one_bucket.threshold == 1);
    assert(sub_bucket.threshold == 0);
    ScriptedRng first_bucket{0}, second_bucket{1};
    assert(one_bucket.draw(first_bucket));
    assert(!one_bucket.draw(second_bucket));
    assert(!sub_bucket.draw(no_bits));
    RationalCoin near_one(resolution - Integer(1), resolution);
    ScriptedRng last_bucket{~uint64_t(0)};
    assert(!near_one.draw(last_bucket));
    assert(last_bucket.position == 1);
    Integer maximum;
    maximum.d = {0xffffffff, 0xffffffff};
    RationalCoin wide(maximum - Integer(1), maximum);
    assert(wide.threshold == ~uint64_t(0) - 1);
    ScriptedRng wide_yes{wide.threshold - 1}, wide_no{wide.threshold};
    assert(wide.draw(wide_yes));
    assert(!wide.draw(wide_no));
    // Ordinary fault-tolerance rates: threshold = (2^64 - (2^64 mod d))/d.
    for(uint64_t d : {1000ULL, 10000ULL}) {
        RationalCoin physical(Integer(1), Integer(int64_t(d)));
        assert(physical.threshold == UINT64_MAX / d);
        ScriptedRng just_below{physical.threshold - 1}, at_cutoff{physical.threshold};
        assert(physical.draw(just_below));
        assert(!physical.draw(at_cutoff));
    }
    ScriptedRng uniform{0, 1};
    assert(uniform_index(15, uniform) == 1);
    assert(uniform.position == 2); // Reject the incomplete modulo bucket.
    assert(uniform_index(1, no_bits) == 0);

    // The 24-bit guide must refine the same fraction, including at the
    // exact 128-bit boundary F(2) = 2/2^64 - 1/2^128.
    NoiseGap tiny(one_bucket, 2);
    ScriptedRng just_inside{1ULL << 24, UINT64_MAX - 1}, on_edge{1ULL << 24, UINT64_MAX};
    assert(tiny.draw(0, just_inside) == 1 && just_inside.position == 2);
    assert(tiny.draw(0, on_edge) == 2 && on_edge.position == 2);
    NoiseGap almost(near_one, 2);
    ScriptedRng last_hit{UINT64_MAX, UINT64_MAX - 1}, last_miss{UINT64_MAX, UINT64_MAX};
    assert(almost.draw(0xffffff, last_hit) == 1);
    assert(almost.draw(0xffffff, last_miss) == 2);
    for(size_t n : {1, 7, 63, 64, 65, 129}) {
        NoiseGap gap(half, n);
        for(size_t misses = 0; misses <= n; ++misses) {
            // Binary .111...1000... is exactly F(misses). Force the
            // comparison to use the same suffix for overlapping boundaries.
            ScriptedRng tail{};
            auto word = [&](size_t pos) -> uint64_t {
                if(misses <= pos) return 0;
                return UINT64_MAX << (64 - std::min(size_t(64), misses - pos));
            };
            tail.values = {word(24), word(64), word(128)};
            tail.values.resize(n + 2, 0);
            assert(gap.draw(uint32_t(word(0) >> 40), tail) == misses);
        }
    }
    for(uint8_t n : {1, 3, 15}) {
        FileNoiseCategory cat(std::vector<FileFraction>(n, FileFraction(1, 30)));
        std::vector<int> counts(n);
        for(int byte = 1; byte <= 255; ++byte) ++counts.at(NoiseBlock::choose(cat, n, uint8_t(byte), no_bits));
        for(auto count : counts) assert(count == 255 / n);
        ScriptedRng retry{0, 1};
        assert(NoiseBlock::choose(cat, n, 0, retry) == (n == 1 ? 0 : 1));
    }
    FileNoiseCategory skew({{0, 1}, {1, 8}, {1, 4}});
    ScriptedRng first{third.threshold - 1}, second{third.threshold};
    assert(NoiseBlock::choose(skew, 0, 127, first) == 1);
    assert(NoiseBlock::choose(skew, 0, 127, second) == 2);

    // Hardware-division route agrees bit for bit with the general exact route.
    std::mt19937_64 rng(20260927);
    // Independent oracle: supply 64 ordinary words as transposed bit planes,
    // then compare each original word with the threshold using scalar '<'.
    for(const auto& coin : {RationalCoin(Integer(0), Integer(1)), half, third, one_bucket, sub_bucket, near_one,
                RationalCoin(Integer(1), Integer(1))}) {
        for(size_t trial = 0; trial < 80; trial++) {
            std::array<uint64_t, 64> words;
            for(auto& word : words) word = rng();
            words[0] = coin.threshold;
            words[1] = coin.threshold - 1;
            words[2] = 0;
            words[3] = UINT64_MAX;
            ScriptedRng planes{};
            planes.values.assign(64, 0);
            for(size_t lane = 0; lane < 64; lane++)
                for(size_t bit = 0; bit < 64; bit++) planes.values[bit] |= ((words[lane] >> (63 - bit)) & 1) << lane;
            uint64_t live = trial == 0 ? UINT64_MAX : rng(), expected = 0;
            for(size_t lane = 0; lane < 64; lane++)
                if(coin.certain || words[lane] < coin.threshold) expected |= uint64_t(1) << lane;
            assert(coin.draw_bits(planes, live) == (expected & live));
        }
    }
    for(size_t i = 0; i < 512; i++) {
        Scalar n(int64_t((rng() >> 11) | 1), int64_t(i) - 1000);
        Scalar d(int64_t((rng() >> 11) | 1), 1000 - int64_t(i));
        assert(scaled_real_ratio(n, d) == numeric_detail::exact_ratio(n, d));
    }
    // A non-nearest process rounding mode must not enter hardware division.
    int saved = std::fegetround();
    assert(std::fesetround(FE_UPWARD) == 0);
    assert(scaled_real_ratio(Scalar(1), Scalar(3)) == numeric_detail::exact_ratio(Scalar(1), Scalar(3)));
    assert(std::fesetround(saved) == 0);
    // The draw generator reproduces std::mt19937_64 across its chunk, lazy-seeding and wrap boundaries.
    for(uint64_t seed : {uint64_t(0), uint64_t(1), uint64_t(20260927), ~uint64_t(0), rng()}) {
        std::mt19937_64 reference(seed);
        Mt19937_64 generator(seed);
        for(size_t j = 0; j < 3000; j++) assert(generator() == reference());
    }
    for(size_t length : {1, 7, 8, 9, 155, 156, 157, 311, 312, 313}) {
        std::mt19937_64 reference(length);
        Mt19937_64 generator(length);
        for(size_t j = 0; j < length; j++) assert(generator() == reference());
    }
}
