// Integrate the no-event part of an aggregate CPU run once, before sampling.
#pragma once
#include "file_enumeration.hpp"
#include "history_efficiency.hpp"

namespace magic_native {
struct FaultFreeTerm {
    ScientificValue acceptance;
    std::optional<ScientificValue> error;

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

    // Restore only the means. The standard errors of the two columns
    // already describe the random part, even for a partial run.
    void restore(const ScientificAccumulator& residual, ScientificSummary& out) const {
        auto add = [&](size_t i, ScientificValue term) {
            auto x = *out.estimates[i].scientific;
            if(!term.first) return x;
            if(!x.first) x = term;
            else {
                auto scale = std::max(x.second, term.second);
                x = efficiency_scaled(efficiency_shift(x.first, x.second - scale) +
                        efficiency_shift(term.first, term.second - scale), scale);
            }
            out.estimates[i] = ranged_value(x);
            return x;
        };
        auto a = add(0, acceptance);
        if(!error) return;
        auto j = add(1, *error);
        if(!a.first) return;
        auto ratio = efficiency_quotient(j, a);
        out.estimates[2] = ranged_value(ratio);
        if(residual.count < 2) return;

        // Put the residual error and ratio times residual acceptance on
        // a common scale before applying their centered covariance.
        const auto& stats = residual.stats;
        auto x = residual.scales[0] + ratio.second, y = residual.scales[1];
        auto scale = !ratio.first || !stats.acceptance.m2 ? y : !stats.error.m2 ? x : std::max(x, y);
        auto u = stats.acceptance.m2 ? efficiency_shift(ratio.first, x - scale) : 0;
        auto v = stats.error.m2 ? efficiency_shift(1, y - scale) : 0;
        auto variance = v * v * stats.error.m2 - 2 * u * v * stats.cross + u * u * stats.acceptance.m2;
        auto se = std::sqrt(std::max(0.L, variance) / residual.count / (residual.count - 1));
        out.standard_errors[2] = ranged_value(efficiency_scaled(se / a.first, scale - a.second));
    }
};
} // namespace magic_native
