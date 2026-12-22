// Exact bounded enumeration independent of Python.
#pragma once
#include "sampling.hpp"
#include <map>
namespace magic_native {
struct NoiseChoices {
    bool mandatory;
    std::vector<size_t> channels;
};
using NoisePattern = std::vector<std::pair<size_t, size_t>>;

// Only the support of each category enters the count and traversal.
inline std::vector<uint64_t> count_patterns(
        const std::vector<NoiseChoices>& sites, size_t requested, uint64_t cap) {
    if(!cap || cap > 1000000) throw std::invalid_argument("max_patterns must be 1..1000000");
    size_t n = sites.size(), k = std::min(requested, n);
    if(n > 100000 || (k && n > 10000000 / k))
        throw std::length_error(
                "low-weight enumeration supports at most 100000 noise sites and 10^7 site-weight pairs");
    // Coefficients of the product of (allowed no-fault choice + alternatives * x).
    // Saturate each coefficient separately: a later mandatory site can shift it out of range.
    std::vector<uint64_t> counts(k + 1, 0);
    counts[0] = 1;
    for(const auto& site : sites) {
        uint64_t alternatives = std::min<uint64_t>(site.channels.size(), cap + 1);
        for(size_t w = k; w > 0; w--) {
            uint64_t base = site.mandatory ? 0 : counts[w];
            counts[w] = std::min(cap + 1, base + counts[w - 1] * alternatives);
        }
        if(site.mandatory) counts[0] = 0;
    }
    return counts;
}

// Iterative depth-first traversal, with the no-fault choice first at each site.
// Keep only the nonidentity choices. A full pattern has a unique fault-free suffix.
class NoisePatterns {
    std::vector<NoiseChoices> sites;
    size_t limit, depth = 0;
    std::vector<size_t> mandatory, choice;
    bool backtrack = false;

public:
    uint64_t count = 0;
    NoisePattern selected;
    NoisePatterns(std::vector<NoiseChoices> input, size_t requested, uint64_t cap)
        : sites(std::move(input)), limit(std::min(requested, sites.size())) {
        for(auto n : count_patterns(sites, limit, cap)) {
            count += n;
            if(count > cap)
                throw ResourceLimitError(
                        "low-weight enumeration has more noise patterns than allowed; nothing was enumerated",
                        "max_patterns", double(cap), double(cap) + 1);
        }
        mandatory.resize(sites.size() + 1);
        choice.resize(sites.size());
        for(size_t i = sites.size(); i > 0; i--)
            mandatory[i - 1] = mandatory[i] + sites[i - 1].mandatory;
    }
    bool next() {
        if(!count) return false;
        while(true) {
            if(backtrack) {
                if(!depth) return false;
                depth--;
                if(!selected.empty() && selected.back().first == depth) selected.pop_back();
            }
            if(depth == sites.size() || selected.size() == limit) {
                backtrack = true;
                return true;
            }
            const auto& site = sites[depth];
            size_t c = choice[depth]++;
            if(c > site.channels.size() || (c && selected.size() + mandatory[depth + 1] >= limit)) {
                choice[depth] = 0;
                backtrack = true;
                continue;
            }
            backtrack = false;
            if(!c && site.mandatory) continue;
            if(c) selected.emplace_back(depth, site.channels[c - 1]);
            depth++;
        }
    }
};
inline std::vector<Bits> enumerate_boundary(
        const std::vector<std::pair<Scalar, Ket>>& terms, size_t width, size_t cap) {
    if(!cap || cap > 1000000 || width > 1000000) throw std::invalid_argument("invalid record enumeration budget");
    struct Node {
        Bits word;
        size_t depth;
        Scalar mass;
    };
    Workspace ws;
    auto total = boundary_sum(terms, {}, {}, ws);
    if(real_sign(total) <= 0) throw std::invalid_argument("nonpositive record marginal");
    auto branch_budget = [&](size_t needed) {
        return ResourceLimitError(
                "decoder-history enumeration exceeds the branch budget", "max_branches", double(cap), double(needed));
    };
    std::vector<Node> stack{{{}, 0, total}};
    std::vector<Bits> words;
    while(!stack.empty()) {
        auto node = std::move(stack.back());
        stack.pop_back();
        if(node.depth == width) {
            words.push_back(std::move(node.word));
            if(words.size() > cap) throw branch_budget(words.size());
            continue;
        }
        std::vector<Bits> rows;
        std::vector<int> bits;
        for(size_t j = 0; j <= node.depth; j++) {
            rows.push_back(Bits::unit(j));
            bits.push_back(j == node.depth ? 0 : node.word.bit(j));
        }
        auto zero = boundary_sum(terms, rows, bits, ws), one = node.mass + zero * Scalar(-1);
        if(real_sign(zero) < 0 || real_sign(one) < 0) throw std::runtime_error("negative record marginal");
        if(!one.zero()) {
            auto w = node.word;
            w.set(node.depth);
            stack.push_back({std::move(w), node.depth + 1, one});
        }
        if(!zero.zero()) stack.push_back({node.word, node.depth + 1, zero});
        if(words.size() + stack.size() > cap) throw branch_budget(words.size() + stack.size());
    }
    return words;
}

// A sector stores a running sum in units of the shared numerator factor.
struct ExactSum {
    size_t count = 0;
    Integer covered;
    std::vector<Scalar> sums;
    explicit ExactSum(size_t width) : sums(width) {}
    void add(const Integer& weight, const std::vector<std::optional<Scalar>>& values) {
        if(values.size() != sums.size()) throw std::invalid_argument("exact row width mismatch");
        if(!values.at(0) || !(*values[0] + Scalar(-1)).zero())
            throw std::runtime_error("feedback enumeration did not sum to unit mass");
        auto factor = file_integer_scalar(weight);
        for(size_t i = 0; i < sums.size(); i++)
            if(values[i] && !values[i]->zero()) sums[i] = sums[i] + *values[i] * factor;
        covered = covered + weight;
        count++;
    }
    void merge(const ExactSum& other) {
        for(size_t i = 0; i < sums.size(); i++) sums[i] = sums[i] + other.sums[i];
        covered = covered + other.covered;
        count += other.count;
    }
};
struct ExactAggregation {
    std::vector<Scalar> sums;
    Scalar error_normalization{1};
    Integer covered;
    using Scientific = std::pair<double, int64_t>;
    std::map<std::string, std::pair<Scientific, Scientific>> bounds;
    bool has_conditional = false, conditional_bound_missing = false;
    Scientific conditional;
};
inline ExactAggregation aggregate_exact(const ExactSum& sum, const Integer& common, const Integer& denominator,
        const std::vector<bool>& missing, const Scalar& error_normalization = Scalar(1)) {
    if(denominator.neg || denominator.zero()) throw std::invalid_argument("invalid weight denominator");
    ExactAggregation out;
    out.error_normalization = error_normalization;
    if(real_sign(error_normalization) <= 0) throw std::invalid_argument("positive target normalization required");
    out.covered = sum.covered * common;
    auto factor = file_integer_scalar(common);
    for(const auto& value : sum.sums) out.sums.push_back(value * factor);
    if(Integer::cmp(out.covered, denominator) > 0) throw std::runtime_error("noise mass exceeds one");
    auto tail = file_integer_scalar(denominator - out.covered), d = file_integer_scalar(denominator);
    const auto& sums = out.sums;
    if(sums.size() >= 3) {
        out.bounds["acceptance"] = {scaled_real_ratio(sums[1], d), scaled_real_ratio(sums[1] + tail, d)};
        if(!missing[2]) {
            out.bounds["error"] = {scaled_real_ratio(sums[2], d * error_normalization),
                    scaled_real_ratio(sums[2] + tail * error_normalization, d * error_normalization)};
            if(!sums[1].zero()) {
                out.has_conditional = true;
                out.conditional = scaled_real_ratio(sums[2], sums[1] * error_normalization);
            }
            auto high_a = sums[1] + tail;
            if(!high_a.zero())
                out.bounds["conditional_error"] = {scaled_real_ratio(sums[2], high_a * error_normalization),
                        scaled_real_ratio(sums[2] + tail * error_normalization, high_a * error_normalization)};
            else out.conditional_bound_missing = true;
        }
    }
    return out;
}
} // namespace magic_native
