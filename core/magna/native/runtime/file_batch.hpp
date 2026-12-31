// Native collection of complete histories; no per-draw language conversion.
// Statistics accumulate as draws arrive; only requested sampled records are kept.
#pragma once
#include "fault_free.hpp"
#include "history_efficiency.hpp"
#include "../foundation/philox.hpp"
#include <deque>
namespace magic_native {
struct FileBatch {
    ScientificAccumulator values;
    std::optional<FaultFreeTerm> constant;
    ScientificSummary summary() const {
        auto result = values.summary();
        if(constant && values.count) constant->restore(values, result);
        return result;
    }
    WeightAccumulator weights;
    NoiseWeightCache noise_weights;
    HistoryEfficiency efficiency;
    std::vector<std::vector<int>> records;
    // Storage reused by sample(); it carries nothing from one draw to the next.
    Bits symbols;
    std::vector<std::optional<ScientificValue>> row;
    size_t count() const { return values.count; }

    // Randomness is addressed by the absolute draw index, even when Python
    // splits a batch for a progress report or the diagnostic window.
    std::optional<uint64_t> key;
    NoiseBlock noise_block;
    std::optional<CompiledExperiment::BlockDraw> noise_draw(CompiledExperiment& run,
            const ExecutionHooks& hooks, size_t shot) {
        if(!run.uses_noise_blocks()) return {};
        if(!key) key = hooks.seed();
        return CompiledExperiment::BlockDraw{noise_block, shot, *key};
    }
    struct Lane {
        Philox random;
        ExecutionHooks hooks;
        Bits symbols;
        NoiseCounts counts;
        CompiledExperiment::CausalSample draw;
        std::vector<uint8_t> decisions;
        bool active = true;
        Lane(CompiledExperiment& run, uint64_t index, uint64_t key)
            : random(index, key), draw(run, hooks, false),
              decisions(run.source.controls.decision_order.size() +
                        (run.source.recovery_controls ? run.source.recovery_controls->decision_order.size() : 0)) {
            hooks.seed = [this]() { return random(); };
        }
    };

    // Sessions and their internal references stay at fixed addresses. Only
    // the list of surviving row pointers changes as selection becomes known.
    void sample_group(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics, size_t n) {
        if(!key) key = hooks.seed();
        const bool pending = !diagnostics && !run.noise.factor_powers.empty();
        std::deque<Lane> lanes;
        std::vector<Lane*> active;
        active.reserve(n);
        for(size_t j = 0; j < n; ++j) {
            auto& lane = lanes.emplace_back(run, count() + j, *key);
            auto& draw = lane.draw;
            run.start_batch_draw(draw, lane.symbols, lane.counts, pending, noise_weights,
                    noise_draw(run, hooks, count() + j), constant.has_value(), !diagnostics);
            if(draw.result.integrated && !diagnostics) continue;
            lane.active = !draw.stop_before(0, diagnostics);
            if(!lane.active) continue;
            draw.prepare_sector_draw();
            draw.prepare_session();
            active.push_back(&lane);
        }

        std::vector<uint8_t> matrix;
        std::vector<int> offsets;
        const auto& requests = run.observation.requests;
        for(size_t site = 0; !active.empty() && site < requests.size(); ++site) {
            const auto& request = requests[site];
            const auto& metadata = request.recovery ? *run.source.recovery_controls : run.source.controls;
            const auto& call = metadata.callbacks.at(request.index);
            const size_t base = request.recovery ? run.source.controls.decision_order.size() : 0;
            const size_t width = call.outputs.size();
            matrix.clear();
            offsets.resize(call.inputs.size());
            for(auto* lane : active) {
                for(size_t i = 0; i < call.inputs.size(); ++i) {
                    const auto& input = call.inputs[i];
                    int bit = input.constant;
                    for(auto index : input.decisions) bit ^= lane->decisions[base + index];
                    offsets[i] = bit;
                }
                auto bits = lane->draw.inputs(request, offsets);
                matrix.insert(matrix.end(), bits.begin(), bits.end());
            }
            run.context.check_time(run.limits);
            auto tick = std::chrono::steady_clock::now();
            auto out = hooks.batch(site, matrix, active.size(), width);
            run.context.decoder_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            run.context.check_time(run.limits);
            if(out.size() != active.size() * width ||
                    std::any_of(out.begin(), out.end(), [](uint8_t b) { return b > 1; }))
                throw std::invalid_argument("batch decoder must return the declared binary outputs");
            size_t kept = 0, pos = 0;
            for(auto* lane : active) {
                auto& draw = lane->draw;
                for(size_t k = 0; k < width; ++k) {
                    auto column = request.decision_columns[k];
                    int value = out[pos++];
                    lane->decisions[column] = uint8_t(value);
                    // Only frame transport can need a separate target assignment.
                    if(!draw.symbols && run.source.target) {
                        auto& state = request.recovery ? draw.recovery_values : draw.values;
                        state[metadata.decision_order.at(call.outputs[k])] = value;
                    }
                    if(value) draw.feedback(column);
                }
                lane->active = !draw.stop_before(site + 1, diagnostics);
                if(lane->active) active[kept++] = lane;
            }
            active.resize(kept);
        }

        // No contribution is committed before all callbacks in this group
        // succeed. Terminal evaluation and accumulation keep draw order.
        for(auto& lane : lanes) {
            if(lane.draw.result.integrated && !diagnostics) {
                add_zero();
                continue;
            }
            auto result = lane.draw.finish_observed(lane.active, diagnostics, pending);
            if(pending && !result.masses.acceptance.zero())
                noise_weights.complete(run.noise_owner, lane.counts, result.noise, run.limits.noise_weights);
            add(result, diagnostics);
        }
    }

    size_t advance(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics, size_t remaining) {
        if(!count() && run.limits.integrate_fault_free) constant = FaultFreeTerm::prepare(run, hooks);
        // Only the first advance after diagnostics has all previous draws in
        // the weight summary. Rejected draws now skip the weight lookup.
        if(!diagnostics && weights.count && count() == weights.count) noise_weights.retry_after_diagnostics();
        if(!hooks.batch || !run.proposal || !run.source.guarded_ids.empty() ||
                !run.task.boundaries.sample_records.empty()) {
            sample(run, hooks, diagnostics);
            return 1;
        }
        // With a hard budget, a later draw must never reach a callback
        // before the previous draw's terminal queries have been charged.
        const size_t n = (run.limits.queries || run.limits.seconds) ? 1 : std::min<size_t>(remaining, 64);
        sample_group(run, hooks, diagnostics, n);
        return n;
    }
    void sample(CompiledExperiment& run, const ExecutionHooks& hooks, bool diagnostics) {
        auto result = run.sample_batch(hooks, diagnostics, symbols, noise_weights,
                noise_draw(run, hooks, count()), constant.has_value());
        if(result.integrated && !diagnostics) add_zero();
        else add(result, diagnostics);
    }
    void add_zero() {
        row.assign(2, ScientificValue{0, 0});
        if(!constant->error) row[1].reset();
        values.add(row);
    }
    void add(const HistoryResult& result, bool diagnostics) {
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
        // Diagnostics describe the original proposal even for a row
        // whose contribution to the residual is zero.
        if(result.integrated) add_zero();
        else values.add(row);
        if(diagnostics) {
            weights.add(contribution->weight);
            efficiency.add(*contribution->values[0].scientific, contribution->values[1].scientific,
                    contribution->weight, contribution->noise_weight);
        }
        if(!result.samples.empty()) records.push_back(result.samples);
    }
};
} // namespace magic_native
