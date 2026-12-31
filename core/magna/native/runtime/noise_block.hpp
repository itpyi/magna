// CPU run only. The fixed noise block is independent of execution batches.
#pragma once
#include "noise.hpp"
#include "../foundation/noise_gap.hpp"
#include "../foundation/philox.hpp"

namespace magic_native {
struct NoiseBlocks {
    static constexpr size_t width = 64;
    struct Group {
        size_t index;
        NoiseGap gap;
    };
    std::vector<Group> sparse;
    std::vector<size_t> scanned;
    std::vector<uint8_t> uniform;
    bool long_scan = false;

    // Estimate random words in units of 2^-64 so fractional costs add
    // across sites without rounding the sampler decision per site.
    using Wide = __uint128_t;
    static constexpr Wide word = Wide(1) << 64;
    static Wide choice_words(const FileNoiseCategory& category) {
        if(category.nonzero.size() < 2) return 0;
        Wide reach = category.occurrence.certain ? word : category.occurrence.threshold;
        if(category.uniform) return reach;
        // draw_present tests each choice only if the site fired and
        // every preceding conditional coin missed.
        Wide cost = 0;
        for(const auto& coin : category.conditional) {
            if(coin.certain) break;
            if(!coin.threshold) continue;
            cost += reach;
            reach -= (reach * coin.threshold) >> 64;
        }
        return cost;
    }

    static Wide scan_words(const FileNoisePlan::Occurrences& group) {
        if(group.coin.certain) return 0;
        // A short tail scans one site at a time. For 64 lanes about one
        // is unresolved after six planes, fewer for short binary coins.
        size_t planes = std::min(7, 64 - __builtin_ctzll(group.coin.threshold));
        size_t n = group.sites.size(), tail = n % 64;
        return word * (n / 64 * planes + (tail < 8 ? tail : planes));
    }

    static bool use_gap(const FileNoisePlan::Occurrences& group, Wide extra, size_t sites) {
        // A 64-site scan gets cheaper for short binary expansions.
        uint64_t t = group.coin.threshold;
        uint64_t limit = (t << 4) == 0 ? uint64_t(1) << 61 : UINT64_MAX / 20 * 3;
        if(t >= limit) return false;
        // Each extra Philox word for choices costs two 32-bit gap draws.
        // Allow about 32 words for starting a scan, shared across groups.
        return extra < group.sites.size() * ((limit - t) / 2 + 32 * word / sites);
    }

    NoiseBlocks(const FileNoisePlan& plan, NoiseSampler method) {
        if(method == NoiseSampler::Scan || plan.guarded) return;
        std::vector<size_t> skipped;
        size_t sparse_sites = 0;
        Wide words = 0;
        uniform.resize(plan.categories.size());
        for(size_t i = 0; i < plan.occurrences.size(); ++i) {
            const auto& group = plan.occurrences[i];
            Wide choices = 0, extra = 0;
            for(auto j : group.sites) {
                const auto& category = *plan.categories[j];
                auto n = category.size;
                if(category.uniform && n == category.nonzero.size() && (n == 1 || n == 3 || n == 15))
                    uniform[j] = uint8_t(n);
                auto cost = choice_words(category);
                choices += cost;
                // The uniform fast path normally uses the spare byte.
                if(!uniform[j]) extra += cost;
            }
            if(group.coin.certain || (method == NoiseSampler::Auto && !use_gap(group, extra, plan.categories.size()))) {
                scanned.push_back(i);
                words += scan_words(group) + choices;
            } else {
                skipped.push_back(i);
                sparse_sites += group.sites.size();
            }
        }
        // Apply the setup cutoff to the whole sparse workload.
        if(method == NoiseSampler::Auto && sparse_sites < 8) return;
        for(auto i : skipped) {
            const auto& group = plan.occurrences[i];
            size_t length = std::min(NoiseGap::window, group.sites.size() * width);
            sparse.push_back({i, NoiseGap(group.coin, length)});
        }
        // The residual scans share one generator per shot.
        long_scan = words >= 48 * word;
    }
};

class NoiseBlock {
    struct Hit { size_t site; int64_t choice; };
    std::array<std::vector<Hit>, NoiseBlocks::width> rows;
    std::shared_ptr<const NoiseBlocks> owner;
    uint64_t cached = UINT64_MAX, cached_key = 0;

    void fill(const FileNoisePlan& plan, const NoiseBlocks& blocks, uint64_t block, uint64_t key) {
        for(auto& row : rows) row.clear();
        // Separate Philox keys for history, block gaps and per-shot scans.
        Philox rng(block, key ^ 0x4710c64ULL);
        uint32_t spare = 0;
        bool ready = false;
        for(const auto& group : blocks.sparse) {
            const auto& sites = plan.occurrences[group.index].sites;
            const size_t size = sites.size() * NoiseBlocks::width;
            for(size_t pos = 0; pos < size;) {
                uint32_t word = spare;
                if(!ready) {
                    auto pair = rng();
                    word = uint32_t(pair);
                    spare = uint32_t(pair >> 32);
                }
                ready = !ready;
                size_t gap = group.gap.draw(word >> 8, rng);
                pos += gap;
                if(pos >= size) break;
                if(gap == NoiseGap::window) continue;
                // Site-major order: consecutive positions visit the same
                // site in different shots. The low byte is independent of
                // the gap, even when the gap needed additional random bits.
                size_t site = sites[pos / NoiseBlocks::width];
                auto n = blocks.uniform[site];
                auto choice = choose(*plan.categories[site], n, uint8_t(word), rng);
                rows[pos % NoiseBlocks::width].push_back({site, choice});
                ++pos;
            }
        }
        cached = block;
        cached_key = key;
    }

public:
    template<class Rng>
    static int64_t choose(const FileNoiseCategory& category, uint8_t n, uint8_t byte, Rng& rng) {
        // For 3 and 15 the 255 nonzero bytes split evenly. Redraw on
        // zero, and use the original conditional law for other channels.
        if(n == 1) return 0;
        if(n && byte) return (unsigned(byte) * n) >> 8;
        return category.draw_present(rng);
    }

    template<class Receive>
    NoiseCounts sample(const FileNoisePlan& plan, const std::shared_ptr<const NoiseBlocks>& blocks, uint64_t shot,
            uint64_t key, Receive receive) {
        auto block = shot / NoiseBlocks::width;
        if(cached != block || cached_key != key || owner != blocks) {
            fill(plan, *blocks, block, key);
            owner = blocks;
        }
        return count_categories(plan, true, receive, [&](auto select) {
            for(const auto& hit : rows[shot % NoiseBlocks::width]) select(hit.site, hit.choice);
            if(blocks->scanned.empty()) return;
            auto scan = [&](auto& rng) {
                for(auto index : blocks->scanned) {
                    scan_group(plan.occurrences[index], rng, true, [&](size_t site) {
                        select(site, plan.categories[site]->draw_present(rng));
                    });
                }
            };
            // Keep scans independent of gaps and history. For a long scan,
            // amortize the usual MT setup instead of paying Philox per word.
            Philox stream(shot, key ^ 0x47105caULL);
            if(blocks->long_scan) {
                Mt19937_64 rng(stream());
                scan(rng);
            } else scan(stream);
        });
    }
};
} // namespace magic_native
