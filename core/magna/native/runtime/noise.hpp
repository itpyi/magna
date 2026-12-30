// Python-independent native implementation.
#pragma once
#include "../foundation/bounded_cache.hpp"
#include "../foundation/rational_random.hpp"
#include "../foundation/numeric.hpp"
#include <map>
#include <optional>
#include <memory>
#include <random>
#include <string>

namespace magic_native {
struct FileFraction {
    Integer n, d;
    FileFraction(Integer numerator = Integer(0), Integer denominator = Integer(1))
        : n(std::move(numerator)), d(std::move(denominator)) {}
};
inline FileFraction file_fraction_subtract(const FileFraction& a, const FileFraction& b) {
    return {a.n * b.d - b.n * a.d, a.d * b.d};
}

// Only round a complete nonnegative likelihood, never its individual factors.
inline std::pair<double, int64_t> noise_weight_ratio(const FileFraction& weight) {
    if(weight.n.zero()) return {0, 0};
    return numeric_detail::integer_ratio(weight.n, weight.d);
}

struct FileNoiseCategory {
    std::vector<FileFraction> probabilities;
    size_t size;
    RationalCoin occurrence{Integer(0), Integer(1)};
    std::vector<size_t> nonzero;
    std::vector<RationalCoin> conditional;
    bool uniform = true;
    explicit FileNoiseCategory(std::vector<FileFraction> input)
        : probabilities(std::move(input)), size(probabilities.size()) {
        FileFraction remaining(Integer(1));
        for(size_t k = 0; k < size; k++) {
            const auto& p = probabilities[k];
            if(p.n.neg || p.d.neg || p.d.zero()) throw std::invalid_argument("invalid rational probability");
            remaining =
                    remaining.d == p.d ? FileFraction(remaining.n - p.n, p.d) : file_fraction_subtract(remaining, p);
            if(remaining.n.neg) throw std::invalid_argument("category probability sum exceeds one");
            if(!p.n.zero()) {
                if(!nonzero.empty()) {
                    const auto& first = probabilities[nonzero.front()];
                    uniform = uniform && p.n * first.d == first.n * p.d;
                }
                nonzero.push_back(k);
            }
        }
        FileFraction total(remaining.d - remaining.n, remaining.d);
        occurrence = RationalCoin(total.n, total.d);
        if(uniform) return;
        remaining = std::move(total);
        for(size_t i = 0; i + 1 < nonzero.size(); i++) {
            const auto& p = probabilities[nonzero[i]];
            conditional.emplace_back(p.n * remaining.d, p.d * remaining.n);
            remaining =
                    remaining.d == p.d ? FileFraction(remaining.n - p.n, p.d) : file_fraction_subtract(remaining, p);
        }
    }
    template <class Rng> int64_t draw(Rng& rng) const {
        if(!occurrence.draw(rng)) return -1;
        return draw_present(rng);
    }
    template <class Rng> int64_t draw_present(Rng& rng) const {
        if(uniform) return int64_t(nonzero[uniform_index(nonzero.size(), rng)]);
        for(size_t i = 0; i < conditional.size(); i++)
            if(conditional[i].draw(rng)) return int64_t(nonzero[i]);
        return int64_t(nonzero.back());
    }
};
struct FileNoiseAction {
    std::string anchor, report;
    std::vector<std::pair<char, size_t>> gates;
};
// Fixed channels retain one site, not one object per virtual alternative.
// Explicit user actions retain their arbitrary ordered gate sequences.
class FileNoiseActions {
public:
    enum class Template { X, Y, Z, One, Two, Report };
    struct Site {
        std::string anchor, report;
        std::array<size_t, 2> targets;
        Template channel;
    };
    // A template action: its site and the Paulis ('I' when absent) on the site's two targets.
    struct Choice {
        size_t site;
        std::array<char, 2> paulis;
    };

private:
    std::vector<Site> sites_;
    // First action index of each site, kept dense so that locating a drawn
    // action searches a compact array rather than the site records.
    std::vector<size_t> starts_;
    std::vector<std::pair<size_t, FileNoiseAction>> explicit_;
    size_t size_ = 0;

public:
    size_t size() const { return size_; }
    const std::vector<Site>& sites() const { return sites_; }
    void push_back(FileNoiseAction action) { explicit_.emplace_back(size_++, std::move(action)); }
    void add(Template channel, std::string anchor, size_t first = 0, size_t second = 0, std::string report = {}) {
        sites_.push_back({std::move(anchor), std::move(report), {first, second}, channel});
        starts_.push_back(size_);
        size_ += channel == Template::Two ? 15 : channel == Template::One ? 3 : 1;
    }
    const FileNoiseAction* custom(size_t index) const {
        auto found = std::lower_bound(explicit_.begin(), explicit_.end(), index,
                [](const auto& entry, size_t value) { return entry.first < value; });
        return found != explicit_.end() && found->first == index ? &found->second : nullptr;
    }
    // Decomposes an action that custom() does not hold.
    Choice choice(size_t index) const {
        auto position = size_t(std::upper_bound(starts_.begin(), starts_.end(), index) - starts_.begin()) - 1;
        const auto& site = sites_[position];
        const size_t k = index - starts_[position];
        std::array<char, 2> paulis{'I', 'I'};
        switch(site.channel) {
        case Template::X: paulis[0] = 'X'; break;
        case Template::Y: paulis[0] = 'Y'; break;
        case Template::Z: paulis[0] = 'Z'; break;
        case Template::One: paulis[0] = "XYZ"[k]; break;
        case Template::Two: paulis = {"IXYZ"[(k + 1) / 4], "IXYZ"[(k + 1) % 4]}; break;
        case Template::Report: break;
        }
        return {position, paulis};
    }
    FileNoiseAction operator[](size_t index) const {
        if(const auto* action = custom(index)) return *action;
        auto [position, paulis] = choice(index);
        const auto& site = sites_[position];
        FileNoiseAction out{site.anchor, site.report, {}};
        for(size_t k = 0; k < 2; k++)
            if(paulis[k] != 'I') out.gates.emplace_back(paulis[k], site.targets[k]);
        return out;
    }
    FileNoiseAction at(size_t index) const {
        if(index >= size_) throw std::out_of_range("noise action index");
        return (*this)[index];
    }
    std::array<size_t, 3> storage_counts() const {
        size_t gates = 0;
        for(const auto& entry : explicit_) gates += entry.second.gates.capacity() * sizeof(std::pair<char, size_t>);
        return {sites_.capacity() * sizeof(Site) + starts_.capacity() * sizeof(size_t) +
                        explicit_.capacity() * sizeof(explicit_[0]),
                gates, sites_.size()};
    }
};
struct FileNoisePlan {
    struct Occurrences {
        RationalCoin coin{Integer(0), Integer(1)};
        std::vector<size_t> sites;
        std::vector<uint64_t> unconditional;
    };
    std::vector<Occurrences> occurrences;
    // Counts of absent likelihood factors, with/without guarded sites.
    std::array<std::vector<size_t>, 2> absent_counts;
    std::vector<std::shared_ptr<const FileNoiseCategory>> categories;
    std::vector<std::array<FileFraction, 2>> factors;
    // Equal likelihood factors share prepared powers; draws count uses only.
    std::vector<std::array<int64_t, 2>> factor_groups;
    std::vector<std::vector<FileFraction>> factor_powers;
    // Unconditional sites with the same two factors have a binomial count
    // sufficient for their likelihood. This table contains no sampled results.
    std::vector<int64_t> count_groups;
    std::vector<std::vector<FileFraction>> count_weights;
    std::vector<std::pair<double, int64_t>> count_scientific;
    // Zero denotes a plan that already has a cheap complete likelihood.
    size_t weight_cache_entries = 0;
    void prepare_weight_cache();
    void prepare_weights() {
        occurrences.clear();
        std::map<std::pair<uint64_t, bool>, size_t> occurrence_groups;
        for(size_t j = 0; j < categories.size(); j++) {
            const auto& coin = categories[j]->occurrence;
            if(!coin.certain && !coin.threshold) continue;
            bool guarded = !conditional.empty() && conditional[j];
            auto key = std::make_pair(coin.threshold, coin.certain);
            auto [it, inserted] = occurrence_groups.emplace(key, occurrences.size());
            if(inserted) occurrences.push_back({coin, {}, {}});
            auto& group = occurrences[it->second];
            auto bit = group.sites.size();
            if(bit % 64 == 0) group.unconditional.push_back(0);
            if(!guarded) group.unconditional.back() |= uint64_t(1) << (bit % 64);
            group.sites.push_back(j);
        }
        factor_groups.clear();
        factor_powers.clear();
        count_groups.clear();
        count_weights.clear();
        count_scientific.clear();
        using Key = std::pair<std::vector<uint32_t>, std::vector<uint32_t>>;
        std::map<Key, size_t> groups;
        std::vector<size_t> counts;
        for(const auto& pair : factors) {
            std::array<int64_t, 2> indices{-1, -1};
            for(size_t k = 0; k < 2; k++)
                if(!(pair[k].n == pair[k].d)) {
                    auto key = Key{pair[k].n.d, pair[k].d.d};
                    auto it = groups.find(key);
                    if(it == groups.end()) {
                        size_t id = factor_powers.size();
                        it = groups.emplace(std::move(key), id).first;
                        factor_powers.push_back({pair[k]});
                        counts.push_back(0);
                    }
                    indices[k] = int64_t(it->second);
                    counts[it->second]++;
                }
            factor_groups.push_back(indices);
        }
        for(size_t j = 0; j < counts.size(); j++)
            for(size_t n = counts[j]; n > 1; n >>= 1) {
                auto& powers = factor_powers[j];
                const auto& f = powers.back();
                powers.push_back({f.n * f.n, f.d * f.d});
            }
        std::map<std::array<int64_t, 2>, std::vector<size_t>> pairs;
        count_groups.assign(factors.size(), -1);
        for(size_t j = 0; j < factors.size(); j++)
            if((conditional.empty() || !conditional[j]) && factor_groups[j] != std::array<int64_t, 2>{-1, -1})
                pairs[factor_groups[j]].push_back(j);
        size_t available = 1024 * 1024;
        for(const auto& [pair, sites] : pairs) {
            size_t count = sites.size();
            if(count < 2 || count > 512) continue;
            size_t words = 1;
            for(auto id : pair)
                if(id >= 0) {
                    const auto& f = factor_powers[size_t(id)][0];
                    words = std::max(words, std::max(f.n.d.size(), f.d.d.size()));
                }
            // Conservative limb bound, including multiplication's extra limb.
            // Large groups retain the existing logarithmic power product.
            if(words > available / (8 * (count + 1) * (count + 1))) continue;
            size_t bytes = (count + 1) * (sizeof(FileFraction) + 8 * (count * words + 1));
            if(bytes > available) continue;
            available -= bytes;
            std::vector<FileFraction> table;
            table.reserve(count + 1);
            for(size_t present = 0; present <= count; present++) {
                FileFraction weight(Integer(1));
                for(size_t k = 0; k < 2; k++)
                    if(pair[k] >= 0)
                        for(size_t n = k ? present : count - present, bit = 0; n; n >>= 1, bit++)
                            if(n & 1) {
                                const auto& f = factor_powers[size_t(pair[k])][bit];
                                weight.n = weight.n * f.n;
                                weight.d = weight.d * f.d;
                            }
                table.push_back(std::move(weight));
            }
            for(auto site : sites) count_groups[site] = int64_t(count_weights.size());
            count_weights.push_back(std::move(table));
        }
        // Reuse the rounded ratio as well when a single table supplies the
        // complete weight. Mixed groups still round their exact final product.
        bool complete = count_weights.size() == 1;
        for(size_t j = 0; j < factor_groups.size(); j++)
            if(count_groups[j] < 0 && factor_groups[j] != std::array<int64_t, 2>{-1, -1}) complete = false;
        if(complete)
            for(const auto& f : count_weights.front())
                count_scientific.push_back(noise_weight_ratio(f));
        prepare_weight_cache();
        for(size_t skip = 0; skip < 2; skip++) {
            absent_counts[skip].assign(factor_powers.size(), 0);
            for(size_t j = 0; j < factor_groups.size(); j++) {
                if(skip && !conditional.empty() && conditional[j]) continue;
                auto id = factor_groups[j][0];
                if(count_groups[j] < 0 && id >= 0) absent_counts[skip][size_t(id)]++;
            }
        }
    }
    FileNoiseActions actions;
    std::vector<size_t> offsets;
    // Guarded category indices by physical instruction; ordinary draws skip these.
    std::map<size_t, std::vector<size_t>> conditional_sites;
    std::vector<bool> conditional;
    bool has_actions = false;
    size_t tilted = 0, guarded = 0, deterministic = 0;
};

struct FileNoiseDraw {
    std::vector<int64_t> selected;
    FileFraction weight{Integer(1)};
    std::optional<std::pair<double, int64_t>> scientific_weight;
};
// The sampled actions and these counts can be used separately. In a batch
// without diagnostics the likelihood product can wait until acceptance is known.
struct NoiseCounts {
    std::vector<size_t> counts, present;
    template<class Draw>
    void complete(const FileNoisePlan& plan, Draw& out) const {
        for(size_t j = 0; j < present.size(); j++) {
            const auto& f = plan.count_weights[j][present[j]];
            if(j == 0) out.weight = f;
            else {
                out.weight.n = out.weight.n * f.n;
                out.weight.d = out.weight.d * f.d;
            }
        }
        for(size_t j = 0; j < counts.size(); j++)
            for(size_t n = counts[j], bit = 0; n; n >>= 1, bit++)
                if(n & 1) {
                    const auto& f = plan.factor_powers[j][bit];
                    out.weight.n = out.weight.n * f.n;
                    out.weight.d = out.weight.d * f.d;
                }
        if(plan.factor_powers.empty()) out.scientific_weight = std::pair<double, int64_t>{0.5, 1};
        else if(!plan.count_scientific.empty()) out.scientific_weight = plan.count_scientific[present[0]];
    }
};

enum class NoiseSampler { Auto, Scan, Skip };

struct NoiseWeightOptions {
    std::optional<size_t> max_entries;
    size_t miss_budget = 32;
};

struct NoiseWeightEntry {
    NoiseCounts key;
    FileFraction weight;
    std::pair<double, int64_t> scientific;
    static constexpr size_t budget = 256 * 1024;
    static size_t bytes(size_t groups, size_t limbs) {
        return sizeof(NoiseWeightEntry) + groups * sizeof(size_t) + limbs * sizeof(uint32_t);
    }
};

inline void FileNoisePlan::prepare_weight_cache() {
    weight_cache_entries = 0;
    if(factor_powers.empty() || !count_scientific.empty() || tilted == 1) return;

    // Bit length minus one estimates log2 of a factor. Weight the two choices
    // by the compiled proposal, without sampling or consulting the decoder.
    // The sum of full bit lengths separately bounds the retained product.
    double typical_n = 0, typical_d = 0;
    size_t max_n = 0, max_d = 0;
    for(size_t j = 0; j < factors.size(); ++j) {
        const auto& coin = categories[j]->occurrence;
        double q = coin.certain ? 1. : std::ldexp(double(coin.threshold), -64);
        auto count = [&](const Integer& absent, const Integer& present, double& typical, size_t& bound) {
            auto a = integer_bits(absent), b = integer_bits(present);
            typical += (1 - q) * a + q * b - 1;
            bound += std::max(a, b);
        };
        const auto& pair = factors[j];
        count(pair[0].n, pair[1].n, typical_n, max_n);
        count(pair[0].d, pair[1].d, typical_d, max_d);
    }
    size_t bytes = NoiseWeightEntry::bytes(factor_powers.size() + count_weights.size(),
            (max_n + 31) / 32 + (max_d + 31) / 32);
    // A longer linear search pays off for large products if at least 64
    // entries fit. The larger operand should occupy at least 32 64-bit words.
    bool large = std::max(typical_n, typical_d) >= 31 * 64;
    weight_cache_entries = large && bytes <= NoiseWeightEntry::budget / 64 ? 128 : 32;
}

// A batch may span several advances. Only the noise plan and both sets of
// counts determine a likelihood, even for faults with no observable effect.
class NoiseWeightCache {
    std::shared_ptr<const FileNoisePlan> owner;
    BoundedCache<NoiseWeightEntry> entries;
    size_t capacity = 0, miss_budget = 0, miss_balance = 0;
    bool stopped() const { return miss_budget && miss_balance == miss_budget; }

public:
    // The cutoff already discarded the entries. Keep a warm cache and its balance intact.
    void retry_after_diagnostics() {
        if(stopped()) miss_balance = 0;
    }
    template<class Draw>
    void complete(const std::shared_ptr<const FileNoisePlan>& plan, const NoiseCounts& key, Draw& out,
            const NoiseWeightOptions& options = {}) {
        size_t limit = options.max_entries.value_or(plan->weight_cache_entries);
        if(owner != plan || capacity != limit || miss_budget != options.miss_budget) {
            entries.clear();
            owner = plan;
            capacity = limit;
            miss_budget = options.miss_budget;
            miss_balance = 0;
        }
        if(!plan->weight_cache_entries || !capacity || stopped())
            return key.complete(*plan, out);
        if(auto* hit = entries.find([&](const NoiseWeightEntry& e) {
               return e.key.present == key.present && e.key.counts == key.counts;
           })) {
            // One occasional hit on a small fraction cannot pay for many misses.
            // Credit one lookup per 64-bit word in the larger operand saved.
            const auto& w = hit->weight;
            size_t words = (std::max(w.n.d.size(), w.d.d.size()) + 1) / 2;
            miss_balance -= std::min(miss_balance, words);
            out.weight = w;
            out.scientific_weight = hit->scientific;
            return;
        }
        key.complete(*plan, out);
        if(miss_budget && ++miss_balance == miss_budget) {
            entries.clear();
            return;
        }
        const auto& w = out.weight;
        const size_t bytes = NoiseWeightEntry::bytes(key.counts.size() + key.present.size(),
                w.n.d.size() + w.d.d.size());
        if(bytes > NoiseWeightEntry::budget) return;
        // Non-unit responses still need the exact fraction.
        out.scientific_weight = noise_weight_ratio(w);
        entries.insert({key, w, *out.scientific_weight}, capacity, bytes, NoiseWeightEntry::budget);
    }
};

template<class Rng, class Select>
inline void scan_group(const FileNoisePlan::Occurrences& group, Rng& rng, bool skip_conditional, Select select) {
    for(size_t start = 0; start < group.sites.size(); start += 64) {
        auto count = std::min(size_t(64), group.sites.size() - start);
        auto live = count == 64 ? ~uint64_t(0) : (uint64_t(1) << count) - 1;
        if(skip_conditional) live &= group.unconditional[start / 64];
        if(count < 8) {
            for(size_t k = 0; k < count; k++)
                if((live & (uint64_t(1) << k)) && group.coin.draw(rng)) select(group.sites[start + k]);
            continue;
        }
        auto selected = group.coin.draw_bits(rng, live);
        while(selected) {
            auto bit = unsigned(__builtin_ctzll(selected));
            selected &= selected - 1;
            select(group.sites[start + bit]);
        }
    }
}

// The receiver can consume the selected category immediately. Likelihood
// counts always follow the physical site, including an invisible action.
template<class Receive, class Draw>
inline NoiseCounts count_categories(const FileNoisePlan& plan, bool skip_conditional, Receive receive, Draw draw) {
    auto counts = plan.absent_counts[skip_conditional];
    std::vector<size_t> present(plan.count_weights.size());
    auto select = [&](size_t j, int64_t choice) {
        receive(j, choice);
        if(!plan.factor_groups.empty()) {
            auto table = plan.count_groups[j];
            if(table >= 0) present[size_t(table)]++;
            else {
                auto pair = plan.factor_groups[j];
                if(pair[0] >= 0) counts[size_t(pair[0])]--;
                if(pair[1] >= 0) counts[size_t(pair[1])]++;
            }
        }
    };
    draw(select);
    return {std::move(counts), std::move(present)};
}

template<class Receive>
inline NoiseCounts sample_categories(const FileNoisePlan& plan, uint64_t seed, bool skip_conditional, Receive receive) {
    Mt19937_64 rng(seed);
    return count_categories(plan, skip_conditional, receive, [&](auto select) {
        for(const auto& group : plan.occurrences)
            scan_group(group, rng, skip_conditional, [&](size_t j) { select(j, plan.categories[j]->draw_present(rng)); });
    });
}
inline FileNoiseDraw draw_noise(const FileNoisePlan& plan, uint64_t seed, bool sparse, bool skip_conditional = false,
        NoiseCounts* pending = nullptr) {
    if(sparse && !plan.has_actions) throw std::invalid_argument("noise action table required");
    FileNoiseDraw out;
    if(!sparse) out.selected.assign(plan.categories.size(), -1);
    auto likelihood = sample_categories(plan, seed, skip_conditional, [&](size_t j, int64_t choice) {
        if(sparse) out.selected.push_back(int64_t(plan.offsets[j] + size_t(choice)));
        else out.selected[j] = choice;
    });
    // Groups may interleave in the source. Preserve original action order,
    // including arbitrary ordered Pauli products and report flips.
    if(sparse) std::sort(out.selected.begin(), out.selected.end());
    if(pending) *pending = std::move(likelihood);
    else likelihood.complete(plan, out);
    return out;
}

} // namespace magic_native
