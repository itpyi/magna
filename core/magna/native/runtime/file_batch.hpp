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
    // Preview only a native stream. Advance the live stream at the original
    // draw and branch sites, including on decoder errors or budget stops.
    template<class Stream, class Check>
    void advance(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics, size_t count,
            const Stream* stream, Check& check) {
        if(!count) return;
        run.prepare_projection();
        if(!stream || !run.projection || run.noise.categories.empty() || count == 1) {
            for(size_t j = 0; j < count; j++) {
                sample(run, hooks, diagnostics);
                check();
            }
            return;
        }
        size_t branches = !run.sector_support.columns.empty();
        for(const auto& request : run.observation.protocol) branches += request.pending && !request.affine;
        std::vector<ProjectedNoise> block(std::min(count, size_t(32)));
        while(count) {
            auto preview = *stream;
            auto n = std::min(count, block.size());
            for(size_t j = 0; j < n; j++) {
                run.projection->draw(run.noise, preview.next64(), block[j]);
                for(size_t k = 0; k < branches; k++) preview.next64();
            }
            for(size_t j = 0; j < n; j++) {
                sample(run, hooks, diagnostics, &block[j]);
                check();
            }
            count -= n;
        }
    }
    void sample(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics, ProjectedNoise* ready = nullptr) {
        auto result = run.sample_batch(hooks, diagnostics, ready);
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
