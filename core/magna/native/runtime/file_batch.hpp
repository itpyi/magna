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
    // Storage reused by add(); it carries nothing from one draw to the next.
    std::vector<std::optional<ScientificValue>> row;
    size_t count() const { return values.count; }
    void add(const HistoryResult& result) {
        HistoryContribution computed;
        const auto& contribution =
                result.unit_contribution ? *result.unit_contribution : (computed = result.contribution());
        row.clear();
        for(const auto& value : contribution.values) row.push_back(value.scientific);
        // Every check precedes the first update, so a failed draw leaves the batch consistent.
        WeightAccumulator::validate(contribution.weight);
        if(!result.samples.empty()) records.reserve(records.size() + 1);
        values.add(row);
        weights.add(contribution.weight);
        efficiency.add(*row[0], row[1], contribution.weight, contribution.noise_weight);
        if(!result.samples.empty()) records.push_back(result.samples);
    }
};
} // namespace magic_native
