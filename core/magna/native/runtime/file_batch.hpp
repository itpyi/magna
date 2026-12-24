// Native collection of complete histories; no per-draw language conversion.
// Statistics accumulate as draws arrive; only requested sampled records are kept.
#pragma once
#include "file_execution.hpp"
#include "history_efficiency.hpp"
namespace magic_native {
struct FileBatch {
    ScientificAccumulator values;
    WeightAccumulator weights;
    HistoryEfficiency efficiency;
    std::vector<std::vector<int>> records;
    // Storage reused by sample(); it carries nothing from one draw to the next.
    std::vector<std::optional<ScientificValue>> row;
    size_t count() const { return values.count; }
    void sample(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics) {
        auto result = diagnostics ? run.sample(hooks) : run.sample_without_diagnostics(hooks);
        HistoryContribution computed;
        const auto* contribution = result.unit_contribution.get();
        row.clear();
        if(!diagnostics && result.masses.acceptance.zero()) {
            // The paired statistics still need this draw, including the
            // distinction between zero error and a task with no error metric.
            row.assign(2 + result.masses.moments.size(), ScientificValue{0, 0});
            if(!result.masses.error) row[1].reset();
        } else {
            if(!contribution) {
                computed = result.contribution(diagnostics);
                contribution = &computed;
            }
            for(const auto& value : contribution->values) row.push_back(value.scientific);
            if(diagnostics) WeightAccumulator::validate(contribution->weight);
        }
        if(!result.samples.empty()) records.reserve(records.size() + 1);
        values.add(row);
        if(diagnostics) {
            weights.add(contribution->weight);
            efficiency.add(*row[0], row[1], contribution->weight, contribution->noise_weight);
        }
        if(!result.samples.empty()) records.push_back(result.samples);
    }
};
} // namespace magic_native
