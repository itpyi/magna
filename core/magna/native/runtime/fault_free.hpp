// Integrate the no-event part of an aggregate CPU run once, before sampling.
#pragma once
#include "file_enumeration.hpp"
#include "history_efficiency.hpp"

namespace magic_native {
struct FaultFreeTerm {
    ScientificValue acceptance;
    std::optional<ScientificValue> error;
    ScientificMoments residual{};

    // Integrated runs have just two columns. Keep their centered
    // covariance factor so nearly proportional rows retain their uncertainty.
    void add(ScientificValue a, ScientificValue j) {
        residual.merge({1, {a.first, j.first}, {}, {a.second, j.second}});
    }

    static std::optional<FaultFreeTerm> prepare(CompiledExperiment& run, const ExecutionHooks& hooks) {
        const auto& noise = run.noise;
        const auto& task = run.task.boundaries;
        if(noise.guarded || !task.sample_records.empty() || !task.observables.empty()) return {};

        // Bound the size of the exact probability products before forming
        // them. Each site denominator divides the product of its channels'.
        size_t words = 8192;
        for(size_t i = 0; i < noise.categories.size(); i++) {
            const auto& site = *noise.categories[i];
            if(site.occurrence.certain) return {};
            for(const auto& p : site.probabilities) {
                if(p.d.d.size() > words) return {};
                words -= p.d.d.size();
            }
            if(!noise.factors.empty()) {
                const auto& absent = noise.factors[i][0];
                size_t n = std::max(absent.n.d.size(), absent.d.d.size());
                if(n > words) return {};
                words -= n;
            }
        }
        // The compiled categories give Q0. The likelihood of the all-absent
        // pattern converts it to P0, including nonuniform importance laws.
        PatternWeights proposal(noise, 0);
        HistoryResult term;
        NoiseCounts absent{noise.absent_counts[1], std::vector<size_t>(noise.count_weights.size())};
        absent.complete(noise, term.noise);
        term.noise.weight.n = term.noise.weight.n * proposal.common;
        term.noise.weight.d = term.noise.weight.d * proposal.denominator;
        term.noise.scientific_weight.reset();

        ExactHistoryResponse response;
        try {
            response = evaluate_pattern(run, {}, hooks, 64, 64);
        } catch(const ResourceLimitError& e) {
            if(e.option == "max_branches" || e.option == "max_record_bits") return {};
            throw;
        }
        auto& masses = term.masses;
        masses.history = *response.values.at(0);
        if(!(masses.history + Scalar(-1)).zero())
            throw std::runtime_error("fault-free histories did not sum to unit mass");
        masses.acceptance = *response.values.at(1);
        masses.error = response.values.at(2);
        masses.target_normalization = run.target_normalization;
        auto row = term.contribution(false);
        return FaultFreeTerm{*row.values[0].scientific, row.values[1].scientific};
    }

    static ScientificValue sum(ScientificValue x, ScientificValue y) {
        if(!x.first) return y;
        if(!y.first) return x;
        auto scale = std::max(x.second, y.second);
        return efficiency_scaled(efficiency_shift(x.first, x.second - scale) +
                efficiency_shift(y.first, y.second - scale), scale);
    }

    // First row of the centered covariance factor applied to (-J, A).
    // Align exponents before subtracting and retain the product roundoff.
    ScientificValue project(ScientificValue a, ScientificValue j) const {
        const auto& root = residual.root;
        auto x = a.second + residual.scales[1], y = j.second + residual.scales[0];
        if(!a.first || !root[1]) return efficiency_scaled(-j.first * root[0], y);
        if(!j.first || !root[0]) return efficiency_scaled(a.first * root[1], x);
        auto scale = std::max(x, y);
        auto u = efficiency_shift(a.first, x - scale), v = efficiency_shift(j.first, y - scale);
        auto p = v * root[0];
        return efficiency_scaled(std::fma(u, root[1], -p) - std::fma(v, root[0], -p), scale);
    }

    ScientificSummary summary() const {
        auto out = residual.summary(error.has_value());
        auto sampled_a = *out.estimates[0].scientific;
        auto a = sum(sampled_a, acceptance);
        out.estimates[0] = ranged_value(a);
        if(!error) return out;
        auto sampled_j = *out.estimates[1].scientific;
        auto j = sum(sampled_j, *error);
        out.estimates[1] = ranged_value(j);
        if(!a.first) return out;
        out.estimates[2] = ranged_value(efficiency_quotient(j, a));
        if(residual.count < 2) return out;

        // The ratio gradient is (-J, A) / A². Project the sampled means
        // and exact term separately: even a term too small to change the
        // rounded ratio can account for the entire standard error.
        auto first = sum(project(sampled_a, sampled_j), project(acceptance, *error));
        auto second = efficiency_scaled(a.first * residual.root[2], a.second + residual.scales[1]);
        auto scale = !first.first ? second.second : !second.first ? first.second : std::max(first.second, second.second);
        auto norm = std::hypot(efficiency_shift(first.first, first.second - scale),
                efficiency_shift(second.first, second.second - scale));
        auto divisor = std::sqrt((long double)residual.count * (residual.count - 1));
        out.standard_errors[2] = ranged_value(efficiency_scaled(norm / divisor / (a.first * a.first),
                scale - 2 * a.second));
        return out;
    }
};
} // namespace magic_native
