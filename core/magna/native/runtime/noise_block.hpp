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

    // A 64-site scan gets cheaper for short binary expansions.
    static bool use_gap(const FileNoisePlan::Occurrences& group) {
        uint64_t t = group.coin.threshold;
        bool short_binary = (t << 4) == 0;
        return !group.coin.certain && t < (short_binary ? uint64_t(1) << 61 : UINT64_MAX / 20 * 3);
    }

    // Estimate random words in units of 2^-64 so fractional costs add
    // across groups without rounding the sampler decision per group.
    using Wide = __uint128_t;
    static constexpr Wide word = Wide(1) << 64;
    static Wide scan_words(const FileNoisePlan& plan, const FileNoisePlan::Occurrences& group) {
        uint64_t t = group.coin.threshold;
        Wide cost = 0;
        if(!group.coin.certain) {
            // A short tail scans one site at a time. For 64 lanes about one
            // is unresolved after six planes, fewer for short binary coins.
            size_t planes = std::min(7, 64 - __builtin_ctzll(t));
            size_t n = group.sites.size(), tail = n % 64;
            cost = word * (n / 64 * planes + (tail < 8 ? tail : planes));
        }
        for(auto j : group.sites) {
            const auto& category = *plan.categories[j];
            if(category.nonzero.size() < 2) continue;
            Wide reach = group.coin.certain ? word : t;
            if(category.uniform) cost += reach;
            // draw_present tests each nonuniform choice only if the
            // site fired and every preceding conditional coin missed.
            for(const auto& coin : category.conditional) {
                if(coin.certain) break;
                if(!coin.threshold) continue;
                cost += reach;
                reach -= (reach * coin.threshold) >> 64;
            }
        }
        return cost;
    }

    NoiseBlocks(const FileNoisePlan& plan, NoiseSampler method) {
        if(method == NoiseSampler::Scan || plan.guarded) return;
        // Many small groups can dominate the scan. Apply the setup cutoff
        // to the whole sparse workload, not to each probability separately.
        if(method == NoiseSampler::Auto) {
            size_t sparse_sites = 0;
            for(const auto& group : plan.occurrences) {
                if(use_gap(group)) sparse_sites += group.sites.size();
                if(sparse_sites >= 8) break;
            }
            if(sparse_sites < 8) return;
        }
        for(size_t i = 0; i < plan.occurrences.size(); ++i) {
            const auto& group = plan.occurrences[i];
            if(group.coin.certain || (method == NoiseSampler::Auto && !use_gap(group))) {
                scanned.push_back(i);
                continue;
            }
            size_t length = std::min(NoiseGap::window, group.sites.size() * width);
            sparse.push_back({i, NoiseGap(group.coin, length)});
        }
        if(sparse.empty()) return;
        // MT setup pays off at roughly 48 residual words per shot. Sum
        // across groups because the whole scan shares one generator.
        Wide words = 0;
        for(auto i : scanned) words += scan_words(plan, plan.occurrences[i]);
        long_scan = words >= 48 * word;
        uniform.reserve(plan.categories.size());
        for(const auto& ptr : plan.categories) {
            auto n = ptr->size;
            uniform.push_back(ptr->uniform && n == ptr->nonzero.size() && (n == 1 || n == 3 || n == 15) ? n : 0);
        }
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
