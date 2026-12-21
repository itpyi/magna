// The exact route traverses original categorical assignments and global histories.
#pragma once
#include "file_execution.hpp"
#include "low_weight.hpp"
namespace magic_native {
struct HistoryBranchRequest {
    std::vector<Bits> words;
};
struct ExactHistoryResponse {
    std::vector<std::optional<Scalar>> values;
    size_t branches = 0;
};
inline ExactHistoryResponse enumerate_histories(
        CompiledExperiment& run, const ActualNoise& noise, ExecutionHooks hooks, size_t cap, size_t max_record_bits) {
    std::vector<std::vector<Bits>> pending{{}};
    ExactHistoryResponse result;
    size_t attempts = 0;
    while(!pending.empty()) {
        auto path = std::move(pending.back());
        pending.pop_back();
        size_t index = 0;
        hooks.branch = [&](const StabilizerTerms& terms, size_t width) {
            // A point support has no decision to replay and consumes no branch budget.
            auto same_point = [&](const auto& term) {
                return term.second.columns.empty() && term.second.base == terms.front().second.base;
            };
            if(!terms.empty() && std::all_of(terms.begin(), terms.end(), same_point))
                return terms.front().second.base;
            if(index < path.size()) return path[index++];
            if(width > max_record_bits)
                throw ResourceLimitError("decoder input has more unresolved record bits than enumeration allows",
                        "max_record_bits", double(max_record_bits), double(width));
            throw HistoryBranchRequest{enumerate_boundary(terms, width, cap)};
        };
        try {
            auto values = run.sample(hooks, noise).masses.exact_row();
            if(!result.branches) result.values = std::move(values);
            else {
                if(result.values.size() != values.size()) throw std::runtime_error("exact history row shape");
                for(size_t j = 0; j < values.size(); j++) {
                    if(bool(values[j]) != bool(result.values[j]))
                        throw std::runtime_error("exact history column mismatch");
                    if(values[j]) result.values[j] = *result.values[j] + *values[j];
                }
            }
            result.branches++;
        } catch(const HistoryBranchRequest& request) {
            if(result.branches + pending.size() + request.words.size() > cap)
                throw ResourceLimitError("decoder-history enumeration exceeds the branch budget", "max_branches",
                        double(cap), double(result.branches + pending.size() + request.words.size()));
            for(auto it = request.words.rbegin(); it != request.words.rend(); ++it) {
                auto next = path;
                next.push_back(*it);
                pending.push_back(std::move(next));
            }
        }
        attempts++;
        if(attempts > cap *
                        (1 + run.source.protocol.instructions.size() +
                                (run.source.recovery ? run.source.recovery->instructions.size() : 0)))
            throw ResourceLimitError("decoder-history traversal exceeds its step bound of max_branches per instruction",
                    "max_branches", double(cap));
    }
    return result;
}
inline std::vector<NoiseChoices> noise_choices(const FileNoisePlan& noise) {
    std::vector<NoiseChoices> sites;
    sites.reserve(noise.categories.size());
    for(const auto& law : noise.categories)
        sites.push_back({law->occurrence.certain, law->nonzero});
    return sites;
}

// Use the original common denominator, including for individual pattern details.
// If a law occurs m times and at most k sites can fault, at least m-k copies
// of its no-fault numerator divide every pattern. Only the rest vary per pattern.
class PatternWeights {
    struct Law {
        Integer denominator{1}, absent;
        std::vector<Integer> channels;
        size_t copies = 0;
        explicit Law(const FileNoiseCategory& law) {
            for(const auto& p : law.probabilities)
                denominator = integer_divmod(denominator, integer_gcd(denominator, p.d)).first * p.d;
            absent = denominator;
            for(const auto& p : law.probabilities) {
                auto n = p.n * integer_divmod(denominator, p.d).first;
                absent = absent - n;
                channels.push_back(std::move(n));
            }
        }
    };
    std::vector<Law> laws;
    std::vector<size_t> indices;
    Integer residual{1};

    // Each selected site cancels one known factor of the residual product.
    // With many different rates this product can still be large. For a one-word
    // factor, divide in place, carrying the remainder from one limb to the next.
    static void cancel(Integer& value, const Integer& factor) {
        if(factor.d.size() != 1) {
            auto [quotient, remainder] = integer_divmod(value, factor);
            if(!remainder.zero()) throw std::logic_error("inexact pattern weight");
            value = std::move(quotient);
            return;
        }
        uint32_t divisor = factor.d[0];
        uint64_t remainder = 0;
        for(size_t i = value.d.size(); i-- > 0;) {
            uint64_t word = (remainder << 32) | value.d[i];
            value.d[i] = uint32_t(word / divisor);
            remainder = word % divisor;
        }
        if(remainder) throw std::logic_error("inexact pattern weight");
        value.trim();
    }
    static Integer power(Integer base, size_t n) {
        Integer result(1);
        while(n) {
            if(n & 1) result = result * base;
            n >>= 1;
            if(n) base = base * base;
        }
        return result;
    }

public:
    Integer denominator{1}, common{1};
    PatternWeights(const FileNoisePlan& noise, size_t max_weight) {
        std::map<const FileNoiseCategory*, size_t> seen;
        for(const auto& law : noise.categories) {
            auto [it, added] = seen.try_emplace(law.get(), laws.size());
            if(added) laws.emplace_back(*law);
            indices.push_back(it->second);
            laws[it->second].copies++;
        }
        for(const auto& law : laws) {
            denominator = denominator * power(law.denominator, law.copies);
            if(law.absent.zero()) continue;
            auto variable = std::min(max_weight, law.copies);
            common = common * power(law.absent, law.copies - variable);
            residual = residual * power(law.absent, variable);
        }
    }
    Integer weight(const NoisePattern& selected) const {
        Integer numerator = residual;
        for(auto [site, channel] : selected) {
            const auto& law = laws[indices[site]];
            if(!law.absent.zero()) cancel(numerator, law.absent);
            numerator = numerator * law.channels[channel];
        }
        return numerator;
    }
};

inline ExactHistoryResponse evaluate_pattern(CompiledExperiment& run, const NoisePattern& pattern,
        const ExecutionHooks& hooks, size_t cap, size_t max_record_bits) {
    run.context.check(run.limits);
    FileNoiseDraw selected;
    for(auto [category, channel] : pattern)
        selected.selected.push_back(int64_t(run.noise.offsets.at(category) + channel));
    return enumerate_histories(run, noise_actions(run.noise, selected), hooks, cap, max_record_bits);
}

struct FileEnumeration {
    std::shared_ptr<CompiledExperiment> run;
    size_t cap, max_record_bits, next_index = 0, branches = 0;
    NoisePatterns patterns;
    PatternWeights weights;
    std::vector<bool> missing;
    std::map<size_t, ExactSum> sectors;
    FileEnumeration(std::shared_ptr<CompiledExperiment> run, size_t max_weight, size_t max_patterns, size_t cap,
            size_t max_record_bits)
        : run(std::move(run)), cap(cap), max_record_bits(max_record_bits),
          patterns(noise_choices(this->run->noise), max_weight, max_patterns), weights(this->run->noise, max_weight) {
        if(!cap || cap > 1000000 || !max_record_bits || max_record_bits > 1000000)
            throw std::invalid_argument("invalid record enumeration budget");
        missing = {false, false, !this->run->source.target};
        missing.resize(3 + this->run->task.boundaries.observables.size(), false);
    }
    struct Detail {
        Integer numerator;
        ExactHistoryResponse response;
    };
    std::optional<Detail> next(const ExecutionHooks& hooks, bool details) {
        if(!patterns.next()) throw std::logic_error("pattern count mismatch");
        const auto& pattern = patterns.selected;
        auto response = evaluate_pattern(*run, pattern, hooks, cap, max_record_bits);
        for(size_t j = 0; j < response.values.size(); j++)
            if(response.values[j].has_value() == missing.at(j))
                throw std::runtime_error("inconsistent exact row columns");
        auto weight = weights.weight(pattern);
        sectors.try_emplace(pattern.size(), missing.size()).first->second.add(weight, response.values);
        branches += response.branches;
        next_index++;
        if(!details) return {};
        return Detail{weight * weights.common, std::move(response)};
    }
    ExactAggregation aggregate(const ExactSum& sum) const {
        return aggregate_exact(sum, weights.common, weights.denominator, missing, run->target_normalization);
    }
    ExactAggregation aggregate() const {
        ExactSum total(missing.size());
        for(const auto& entry : sectors) total.merge(entry.second);
        return aggregate(total);
    }
};
} // namespace magic_native
