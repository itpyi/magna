// Native ownership and execution of whole fixed-input file query families.
#pragma once
#include "file_plans.hpp"
#include "affine_proposal.hpp"
#include "observation.hpp"
#include "selection_support.hpp"
#include "sampling.hpp"
#include "marginal.hpp"
#include <atomic>
#include <functional>
#include <thread>
#include <unordered_map>
namespace magic_native {
struct HistoryTask {
    QueryTask boundaries;
    std::vector<int> outcomes;
};
struct HistoryMasses {
    Scalar history, acceptance;
    std::optional<Scalar> error, target_success;
    std::vector<Scalar> moments;
    // Terminal cap rows in the sampling parent's certified label basis.
    std::map<std::string, std::vector<Bits>> completed_caps;
    Scalar target_normalization{1};
    std::vector<std::optional<Scalar>> exact_row() const {
        std::vector<std::optional<Scalar>> row{history, acceptance, error};
        for(const auto& v : moments) row.push_back(v);
        return row;
    }
};
struct HistoryResult {
    HistoryMasses masses;
    ActualNoise noise;
    std::vector<int> samples;
    std::optional<Integer> proposal_denominator;
    size_t decoder_calls = 0, recovery_decoder_calls = 0, sampled_parities = 0;
    // The contribution, already made from equal masses, of a draw with unit weight.
    std::shared_ptr<const HistoryContribution> unit_contribution;
    HistoryContribution contribution(bool diagnostics = true) const {
        if(unit_contribution) return *unit_contribution;
        const auto& m = masses;
        // Multiplying by an exact one changes no value; the ratios below depend only on the values.
        static const Scalar one(1);
        const bool normalized = m.target_normalization.power == one.power && m.target_normalization.c == one.c;
        auto scale = [&](const Scalar& value) { return normalized ? value : value * m.target_normalization; };
        std::vector<std::optional<Scalar>> numerators{scale(m.acceptance), m.error};
        for(const auto& value : m.moments) numerators.push_back(scale(value));
        auto inverse = proposal_denominator ? file_integer_scalar(*proposal_denominator) : Scalar(1);
        if(proposal_denominator)
            for(auto& value : numerators)
                if(value) *value = *value * inverse;
        auto result = history_contribution(scale(proposal_denominator ? Scalar(1) : m.history), numerators,
                noise.weight, noise.scientific_weight);
        // The estimator uses the joint masses above. Only diagnostics need
        // the likelihood of the unselected history under an affine proposal.
        if(diagnostics && proposal_denominator)
            result.weight = scaled_real_ratio(
                    m.history * inverse * file_integer_scalar(noise.weight.n), file_integer_scalar(noise.weight.d));
        return result;
    }
};
// Exact masses of evaluated draws of a task without a sampled history, by their Pauli frames.
// The protocol frame fixes the masses of a rejected draw, and of every draw when the task has no target;
// an accepted draw's masses also depend on its target frame.
// The table fills until it holds about 16 MiB and then stops growing.
struct FrameTable {
    size_t budget = size_t(16) << 20;
    struct Value {
        HistoryMasses masses;
        // Queries the evaluation counted; a reuse counts them again, so query budgets
        // and reported query counts do not depend on what the table holds.
        size_t queries = 0;
        // The contribution of a draw with unit weight depends on the masses alone; it is made on first use.
        std::shared_ptr<const HistoryContribution> unit_contribution;
    };
    struct Entry {
        Frame protocol;
        std::optional<Value> complete;
        std::vector<std::pair<Frame, Value>> targets;
        Value* find(const Frame& target) {
            for(auto& [frame, value] : targets)
                if(same(frame, target)) return &value;
            return nullptr;
        }
    };
    std::unordered_map<uint64_t, std::vector<Entry>> entries;
    size_t bytes = 0;
    // Frames may carry zero high words; equal frames compare and hash alike.
    static size_t used(const Bits& value) {
        size_t n = value.w.size();
        while(n && !value.w[n - 1]) n--;
        return n;
    }
    static bool same(const Bits& a, const Bits& b) {
        size_t n = used(a);
        return n == used(b) && std::equal(a.w.begin(), a.w.begin() + n, b.w.begin());
    }
    static bool same(const Frame& a, const Frame& b) { return a.p == b.p && same(a.x, b.x) && same(a.z, b.z); }
    static uint64_t hash(const Frame& frame) {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ uint64_t(frame.p);
        for(const auto* bits : {&frame.x, &frame.z}) {
            size_t n = used(*bits);
            for(size_t j = 0; j <= n; j++) {
                h ^= j < n ? bits->w[j] : n;
                h *= 0xbf58476d1ce4e5b9ULL;
                h ^= h >> 31;
            }
        }
        return h;
    }
    static Frame compact(const Frame& frame) {
        Frame out{frame.x, frame.z, frame.p};
        for(auto* bits : {&out.x, &out.z}) {
            bits->w.resize(used(*bits));
            bits->w.shrink_to_fit();
        }
        return out;
    }
    static size_t frame_bytes(const Frame& frame) { return sizeof(Frame) + 8 * (used(frame.x) + used(frame.z)); }
    // A value's masses and its unit-weight contribution.
    static size_t value_bytes(const HistoryMasses& m) {
        size_t n = sizeof(Value) + sizeof(HistoryContribution) + (2 + m.moments.size()) * sizeof(RangedValue);
        auto scalar = [&](const Scalar& value) {
            for(const auto& c : value.c) n += 4 * c.d.size();
        };
        for(const auto* value : {&m.history, &m.acceptance, &m.target_normalization}) scalar(*value);
        if(m.error) scalar(*m.error);
        if(m.target_success) scalar(*m.target_success);
        for(const auto& value : m.moments) {
            n += sizeof(Scalar);
            scalar(value);
        }
        return n;
    }
    Entry* find(const Frame& protocol) {
        auto found = entries.find(hash(protocol));
        if(found != entries.end())
            for(auto& entry : found->second)
                if(same(entry.protocol, protocol)) return &entry;
        return nullptr;
    }
    // Records masses for a protocol frame, either complete or for one target frame, within the budget.
    Value* add(Entry* entry, const Frame& protocol, const std::optional<Frame>& target, const HistoryMasses& masses) {
        if(bytes >= budget) return nullptr;
        auto size = value_bytes(masses) + (target ? frame_bytes(*target) : 0) +
                (entry ? 0 : sizeof(Entry) + frame_bytes(protocol) + 64);
        if(bytes + size > budget) return nullptr;
        bytes += size;
        if(!entry) {
            auto& bucket = entries[hash(protocol)];
            bucket.push_back({compact(protocol), {}, {}});
            entry = &bucket.back();
        }
        if(!target) return &entry->complete.emplace(Value{masses});
        entry->targets.emplace_back(compact(*target), Value{masses});
        return &entry->targets.back().second;
    }
    void clear() {
        entries.clear();
        bytes = 0;
    }
};
struct ExecutionHooks {
    std::function<uint64_t()> seed;
    std::function<std::vector<int>(const std::string&, size_t, const std::vector<int>&, size_t)> controller;
    std::function<Bits(const StabilizerTerms&, size_t)> branch;
};
struct CompiledExperiment {
    // One thread at a time uses a compiled experiment; nested use on that thread
    // (a decoder calling back into the same task) is allowed. Language bindings
    // hold an ExclusiveUse around every entry point that reads or updates it.
    std::atomic<std::thread::id> user{};
    size_t user_depth = 0;
    struct ExclusiveUse {
        CompiledExperiment& run;
        explicit ExclusiveUse(CompiledExperiment& value) : run(value) {
            auto self = std::this_thread::get_id();
            auto none = std::thread::id();
            if(run.user.load() == self) {
                run.user_depth++;
                return;
            }
            if(!run.user.compare_exchange_strong(none, self))
                throw std::runtime_error(
                        "this compiled circuit is in use by another thread; compile one circuit per thread");
            run.user_depth = 1;
        }
        ~ExclusiveUse() {
            if(--run.user_depth == 0) run.user.store(std::thread::id());
        }
        ExclusiveUse(const ExclusiveUse&) = delete;
        ExclusiveUse& operator=(const ExclusiveUse&) = delete;
    };
    FileSource source;
    HistoryTask task;
    // The public noise schedule and execution share a prepared, immutable plan.
    // The reference keeps draw-time access unchanged; the owner pins its lifetime.
    std::shared_ptr<const FileNoisePlan> noise_owner;
    const FileNoisePlan& noise;
    RuntimeLimits limits;
    PhaseDatabase database;
    RunContext context;
    PlanRepository plans;
    FileQueryFamily family;
    NamedRows sector_rows;
    Ket sector_support;
    std::shared_ptr<SamplingNetworkPlan> history, acceptance;
    bool cpu_selection = true, can_skip_suffix = false;
    SelectionChecks selection_checks;
    std::optional<TerminalProjection> projection;
    bool proposal = false;
    // Terminal cap rows in the sampling parent's certified label basis.
    std::map<std::string, std::vector<Bits>> completed_caps;
    // Fixed causal observation schedule; draws supply only reported values.
    ObservationTemplate observation;
    Scalar target_normalization{1};
    bool target_normalization_ready = false;
    std::map<std::string, std::vector<std::pair<std::string, std::shared_ptr<const CompiledNetwork>>>> resources;
    FrameTable frames;
    // Scratch storage of the per-draw reference queries, which call nothing outside the kernel while they run.
    Workspace workspace;
    bool complete = false;
    bool nonlinear() const {
        return !source.controls.callbacks.empty() ||
                (source.recovery_controls && !source.recovery_controls->callbacks.empty());
    }
    // Arithmetic payload retained by the prepared networks, proposal and transport, in bytes.
    struct PayloadReport {
        size_t persistent_networks = 0, networks = 0, proposal = 0, protocol_transport = 0, branch_transport = 0,
               branch_locations = 0;
    };
    PayloadReport payload_report() const {
        PayloadReport out;
        NetworkPayload payload;
        for(const auto& [stage, engine] : plans.prepared)
            for(const auto& [spec, cached] : engine->plan->networks) {
                auto before = payload.shared.size();
                out.networks += payload.network(*cached.network);
                out.persistent_networks += payload.shared.size() != before;
            }
        out.proposal = history ? history->payload_bytes() : 0;
        if(acceptance && history != acceptance) out.proposal += acceptance->payload_bytes();
        out.proposal += NetworkPayload::rows(selection_checks.rows) + NetworkPayload::rows(selection_checks.flags.labels);
        out.proposal += NetworkPayload::bits(selection_checks.expected) + selection_checks.ends.size() * sizeof(size_t);
        if(projection) out.proposal += projection->payload_bytes();
        for(const auto& [purpose, rows] : completed_caps) out.proposal += NetworkPayload::rows(rows);
        auto continuation_bytes = [](const auto& map) {
            size_t bytes = 24;
            for(const auto* images : {&map.x, &map.z})
                for(const auto& image : *images) bytes += image.x.payload_bytes() + image.z.payload_bytes() + 4;
            return bytes;
        };
        for(const auto& [stage, engine] : plans.prepared)
            if(engine->plan->compiled.plan.continuation)
                out.proposal += continuation_bytes(*engine->plan->compiled.plan.continuation);
        std::set<const Plan*> counted;
        for(const auto& [stage, engine] : plans.prepared) {
            const auto& plan = engine->plan->compiled.plan;
            if(!counted.insert(&plan).second) continue;
            if(plan.continuation) {
                out.branch_locations += plan.locations.size();
                out.branch_transport += continuation_bytes(*plan.continuation);
                continue;
            }
            size_t transport = plan.locations.size() * sizeof(Location);
            for(const auto& [wire, history] : plan.histories)
                transport += sizeof(wire) + history.size() * sizeof(std::pair<int, int>);
            for(const auto& [wire, suffix] : plan.suffix) {
                transport += sizeof(wire);
                for(const auto& image : suffix)
                    transport += sizeof(image.position) + image.x.x.payload_bytes() + image.x.z.payload_bytes() +
                            image.z.x.payload_bytes() + image.z.z.payload_bytes() + 8;
            }
            transport += engine->noise_images.size() * sizeof(engine->noise_images[0]);
            out.protocol_transport += transport;
        }
        return out;
    }
    QueryResourceSummary resource_summary() const {
        QueryResourceSummary summary;
        for(const auto& [stage, queries] : resources) {
            for(const auto& [purpose, network] : queries) summary.include(*network);
        }
        return summary;
    }
    CompiledExperiment(FileSource source, HistoryTask task, std::shared_ptr<const FileNoisePlan> noise,
            RuntimeLimits limits, PhaseDatabase database)
        : source(std::move(source)), task(std::move(task)), noise_owner(std::move(noise)), noise(*noise_owner),
          limits(std::move(limits)), database(std::move(database)),
          plans(this->source, this->limits, this->database, context) {
        if(this->task.boundaries.has_target) this->task.boundaries.target_records = this->source.target_records();
        const auto& input = this->task;
        validate_trace_outcomes(input.boundaries.selection.size(), input.outcomes);
        family = plan_file_queries(this->source.controls,
                this->source.recovery_controls ? &*this->source.recovery_controls : nullptr, this->task.boundaries);
    }
    void prepare() {
        prepare_target_normalization();
        auto stage = source.stage("recovery");
        std::shared_ptr<FileBoundary> engine, target;
        {
            CompilerPathPrefix prefix;
            engine = plans.get(stage, &prefix);
            plans.prepared[stage] = engine;
            if(source.target) {
                target = plans.get("target", &prefix);
                plans.prepared["target"] = target;
            }
        }
        prepare_sector(*engine, target.get());
        selection_checks = {};
        projection.reset();
        can_skip_suffix = false;
        prepare_feedback_frames(*engine);
        bool joint = cpu_selection && needs_history() && limits.capped_affine && !task.outcomes.empty() &&
                task.boundaries.sample_records.empty() && source.guarded_ids.empty() && !source.recovery;
        prepare_reference_network(*engine, "acceptance", joint);
        if(needs_history()) {
            if(acceptance && !selection_checks.causal_prefix) history = acceptance;
            else {
                auto sampling = prepare_reference_network(*engine, "sampling");
                auto tick = std::chrono::steady_clock::now();
                history = std::make_shared<SamplingNetworkPlan>(sampling);
                context.compile_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            }
            proposal = limits.capped_affine;
            if(proposal) {
                for(auto& item : resources[stage])
                    if(item.first == "sampling") item.first = "sampling_capped";
            }
        }
        if(target) prepare_reference_network(*target, "fidelity");
        if(history) {
            auto prepare_caps = [&](FileBoundary& terminal, const std::string& purpose) {
                const auto& parent = *terminal.reference_networks.at(purpose);
                std::map<size_t, size_t> records;
                for(const auto& [name, index] : terminal.records) {
                    auto found = engine->records.find(name);
                    if(found != engine->records.end()) records[index] = found->second;
                }
                auto& caps = completed_caps[purpose];
                caps.clear();
                for(size_t j = 0; j < parent.closed.size() + parent.capped_history; j++) {
                    Bits physical;
                    parent.labels.basis[j].each([&](size_t bit) { physical.flip(records.at(bit)); });
                    auto coordinates = history->parent->labels(physical);
                    if(!coordinates) throw std::logic_error("terminal history outside sampling label span");
                    caps.push_back(std::move(*coordinates));
                }
            };
            prepare_caps(*engine, "acceptance");
            if(target) prepare_caps(*target, "fidelity");
            auto tick = std::chrono::steady_clock::now();
            auto purpose = history == acceptance ? "acceptance" : "sampling";
            observation = prepare_observation(*history->parent, engine->reference_records.at(purpose),
                    source.controls, source.recovery_controls ? &*source.recovery_controls : nullptr,
                    source.protocol.num_records, task.boundaries.sample_records, completed_caps);
            // A decision-only callback still has to run and report failures,
            // even if an earlier selector has already rejected the history.
            can_skip_suffix = joint && std::all_of(observation.protocol.begin(), observation.protocol.end(),
                    [](const auto& request) { return request.pending != 0; });
            if(can_skip_suffix && acceptance && acceptance->contraction && !selection_checks.first &&
                    observation.protocol.size() == 1 && !observation.protocol.front().affine)
                projection.emplace(acceptance->contraction->clifford.columns, acceptance->parent->closed.size(),
                        observation.protocol.front().rows, selection_checks.flags, task.outcomes);
            context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        }
        for(const auto& [stage, engine] : plans.prepared) {
            if(!engine->plan->compiled.plan.continuation) {
                if(stage == "target") prepare_feedback_frames(*engine);
                if(noise.has_actions) {
                    auto tick = std::chrono::steady_clock::now();
                    engine->prepare_noise_images(noise.actions);
                    context.compile_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                }
            }
            engine->plan->finish_preparation();
        }
        complete = true;
    }

private:
    void prepare_feedback_frames(FileBoundary& engine) {
        auto tick = std::chrono::steady_clock::now();
        auto transport = [&](const std::vector<FeedbackFault>& faults) {
            return engine.plan->compiled.plan.fault_frame(engine.pack(faults, {}).faults, false);
        };
        engine.feedback_constant = transport(source.feedback_faults({}, {}, {}, "recovery"));
        auto prepare = [&](const FeedbackTemplate& feedback, const FileControlMetadata& controls,
                               const std::string& prefix, const std::map<size_t, size_t>* wires) {
            std::vector<Frame> frames;
            frames.reserve(controls.decision_order.size());
            for(const auto& decision : controls.decision_order) {
                std::vector<FeedbackFault> faults;
                auto found = feedback.consumers.find(decision);
                if(found != feedback.consumers.end())
                    for(auto j : found->second) {
                        const auto& update = feedback.updates[j];
                        faults.push_back(
                                {prefix + update.anchor, wires ? wires->at(update.wire) : update.wire, update.pauli});
                    }
                frames.push_back(transport(faults));
            }
            return frames;
        };
        engine.protocol_frames = prepare(source.feedback, source.controls, "", nullptr);
        if(source.recovery) {
            std::map<size_t, size_t> wires;
            for(size_t j = 0; j < source.outputs.size(); j++) wires[j] = source.outputs[j];
            for(size_t j = source.outputs.size(); j < source.recovery_feedback->wire_count; j++)
                wires[j] = source.feedback.wire_count + j - source.outputs.size();
            engine.recovery_frames =
                    prepare(*source.recovery_feedback, *source.recovery_controls, "__recovery/", &wires);
        }
        context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
    }
    Frame target_frame(const FileBoundary& target, const Frame& frame, const ActualNoise& noise,
            const DecisionValues& values, const DecisionValues& recovery_values) {
        if(const auto& continuation = target.plan->compiled.plan.continuation) {
            context.target_frame_reuses++;
            return continuation->apply(frame);
        }
        return actual_frame(target, target.plan->assignment_transport(), noise, values, recovery_values, "target");
    }
    void evaluate_fidelity(HistoryMasses& result, FileBoundary& target, const Frame& frame, const NamedRows& known,
            const std::vector<int>& outcomes, const Bits& sector, const std::vector<Bits>* numerical,
            SamplingNetworkSession* session) {
        result.target_normalization = target_normalization;
        auto rows = session ? ReferenceRows{} : history_coordinates(target, "fidelity", known, numerical);
        result.target_success =
                (session ? completed_total(target, "fidelity", frame, *session)
                         : reference_total_coordinates(target, "fidelity", frame, rows, outcomes, sector)) *
                Scalar(1, int64_t(source.target->traced.size()));
        result.error = result.acceptance * target_normalization + *result.target_success * Scalar(-1);
    }
    void constrain_sector(FileBoundary& boundary, const NamedRows& history, std::vector<Bits>& constraints,
            const BoundaryTracePlan* prefix = nullptr) {
        auto rows = boundary.rows(history);
        boundary.plan->prepare_axes(prefix);
        if(!boundary.plan->common_axes) {
            for(size_t j = 0; j < history.size(); j++) constraints.push_back(Bits::unit(j));
            return;
        }
        for(const auto& axis : boundary.plan->axes) {
            Bits anti;
            for(size_t j = 0; j < rows.size(); j++)
                if(axis.x.parity_and(rows[j])) anti.set(j);
            constraints.push_back(std::move(anti));
        }
    }
    void prepare_target_normalization() {
        if(source.target && !target_normalization_ready) {
            const auto& ideal = *source.target;
            if(!ideal.postselection.empty()) {
                std::vector<size_t> outputs(ideal.preparation_width);
                std::iota(outputs.begin(), outputs.end(), 0);
                FeedbackTemplate feedback(ideal.preparation);
                FileProgram program(ideal.preparation, outputs, feedback, nullptr, nullptr, nullptr, "protocol");
                FileBoundary boundary(program, limits, database);
                std::vector<Bits> caps;
                std::vector<int> values;
                for(auto [q, bit] : ideal.postselection) {
                    caps.push_back(Bits::unit(q));
                    values.push_back(bit);
                }
                Workspace ws;
                auto reference = boundary.plan->query({}, {}, caps, values, {}, {}, false, ws);
                target_normalization = boundary_sum(reference.terms, {}, {}, ws);
                if(real_sign(target_normalization) <= 0)
                    throw std::invalid_argument("target postselection has zero probability");
            }
            target_normalization_ready = true;
        }
    }

public:
    bool needs_history() const {
        return nonlinear() || !source.guarded_ids.empty() || !task.boundaries.sample_records.empty();
    }
    void prepare_sector(FileBoundary& engine, FileBoundary* target) {
        sector_rows.clear();
        sector_support = {};
        if(!needs_history()) return;
        const auto& history = family.terminal_history;
        std::vector<Bits> constraints;
        constrain_sector(engine, history, constraints);
        if(target) constrain_sector(*target, history, constraints, engine.plan.get());
        for(const auto& mask : Factor(constraints, history.size()).kernel) {
            std::set<std::string> names;
            for(auto j : mask.indices())
                for(const auto& name : history[j])
                    if(!names.erase(name)) names.insert(name);
            sector_rows.emplace_back(names.begin(), names.end());
        }
        if(!sector_rows.empty()) sector_support = engine.plan->affine_control_support(engine.rows(sector_rows));
    }
    std::shared_ptr<const ReferenceNetwork> prepare_reference_network(
            FileBoundary& engine, const std::string& purpose, bool joint = false) {
        auto found = engine.reference_networks.find(purpose);
        if(found != engine.reference_networks.end()) return found->second;
        auto tick = std::chrono::steady_clock::now();
        auto kept = engine.rows(family.terminal_history);
        NamedRows events;
        std::vector<int> outcomes;
        if(purpose != "sampling") {
            events = task.boundaries.selection;
            outcomes = task.outcomes;
        }
        if(purpose == "fidelity") {
            for(const auto& record : task.boundaries.target_records) {
                events.push_back({record});
                outcomes.push_back(0);
            }
        }
        auto physical = engine.rows(events);
        auto closed = engine.rows(sector_rows);
        std::shared_ptr<const ReferenceNetwork> reference_network;
        auto capped = [&]() {
            return std::make_shared<const ReferenceNetwork>(*engine.plan, kept, physical, outcomes,
                    closed, purpose == "sampling" ? 0 : kept.size());
        };
        if(joint) {
            // A multi-term projection at every cut can cost more than the
            // unselected prefix and a scalar terminal contraction together.
            if(SelectionChecks::moves_report(engine, source.controls, kept)) {
                reference_network = capped();
                if(SamplingNetworkPlan(reference_network).contraction) {
                    std::lock_guard<std::mutex> lock(engine.plan->networks_mutex);
                    engine.plan->networks.erase(reference_network->reference->boundary);
                    reference_network.reset();
                }
            }
            if(!reference_network) {
                auto labels = kept;
                labels.insert(labels.end(), physical.begin(), physical.end());
                try {
                    reference_network = std::make_shared<const ReferenceNetwork>(*engine.plan, labels,
                            std::vector<Bits>{}, std::vector<int>{}, closed);
                    acceptance = std::make_shared<SamplingNetworkPlan>(reference_network);
                } catch(const PhaseBudgetError&) {
                    // Open flags can exceed a budget satisfied by fixed caps.
                    reference_network = capped();
                }
            }
            selection_checks.prepare(*reference_network, engine, source.controls, kept, physical, outcomes,
                    bool(acceptance));
        } else reference_network = capped();
        std::vector<size_t> record_indices;
        size_t count = source.protocol.num_records + (source.recovery ? source.recovery->num_records : 0);
        record_indices.reserve(count);
        for(size_t j = 0; j < count; j++) record_indices.push_back(engine.records.at("m" + std::to_string(j)));
        engine.reference_records.emplace(purpose,
                ReferenceRecordMap(reference_network, std::move(record_indices), kept));
        engine.reference_networks[purpose] = reference_network;
        context.reference_network_preparations++;
        auto stage = purpose == "fidelity" ? "target" : source.stage("recovery");
        if(!complete) resources[stage].push_back({purpose, reference_network->reference});
        context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        return reference_network;
    }
    ReferenceRows history_coordinates(FileBoundary& engine, const std::string& purpose, const NamedRows& names,
            const std::vector<Bits>* numerical) {
        auto parent = prepare_reference_network(engine, purpose);
        return numerical ? engine.reference_records.at(purpose)(*numerical)
                         : ReferenceRows{parent->coordinates(engine.rows(names))};
    }
    BoundaryResult reference_query_coordinates(FileBoundary& engine, const std::string& purpose, const Frame& frame,
            const ReferenceRows& keep, const ReferenceRows& events, const std::vector<int>& outcomes,
            const Bits& sector = {}) {
        auto reference_network = prepare_reference_network(engine, purpose);
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        auto result =
                reference_network->query_coordinates(*engine.plan, frame, keep, events, outcomes, workspace, sector);
        context.reference_network_evaluations[purpose]++;
        context.reference_network_resource_constructions += result.diagnostics.resource_constructions;
        context.reference_network_coordinate_constructions += result.diagnostics.phase_coordinate_constructions;
        context.kernel_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        engine.plan->finish_preparation();
        return result;
    }
    Scalar reference_total_coordinates(FileBoundary& engine, const std::string& purpose, const Frame& frame,
            const ReferenceRows& events, const std::vector<int>& outcomes, const Bits& sector = {}) {
        auto result = reference_query_coordinates(engine, purpose, frame, {}, events, outcomes, sector);
        return boundary_sum(result.terms, {}, {}, workspace);
    }
    Scalar completed_total(
            FileBoundary& engine, const std::string& purpose, const Frame& frame, SamplingNetworkSession& session) {
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        Workspace ws;
        const auto& parent = *engine.reference_networks.at(purpose);
        context.completed_history_reuses++;
        Scalar total;
        if(acceptance && purpose == "acceptance") {
            auto& joint = session.selection_view(*acceptance, frame);
            auto b = selection_checks.selected(joint, frame, {}, task.outcomes);
            if(!b.zero) total = boundary_sum(joint.weighted(frame), b.events, b.outcomes, ws);
        } else if(!session.zero && !session.committed.boundary.zero) {
            auto caps = parent.selection;
            for(const auto& recipe : observation.caps.at(purpose)) {
                if(!recipe) throw std::invalid_argument("terminal reference requires the complete causal history");
                caps.push_back(session.committed.value(*recipe));
            }
            auto result = parent.reference->evaluate(frame, engine.plan->compiled.plan.magic, caps, false, ws,
                    engine.plan->limits, &engine.plan->database, true,
                    purpose != "fidelity" || engine.plan->compiled.plan.continuation ? &session.common : nullptr);
            total = boundary_sum(result.terms, {}, {}, ws);
            context.reference_network_resource_constructions += result.diagnostics.resource_constructions;
            context.reference_network_coordinate_constructions += result.diagnostics.phase_coordinate_constructions;
        }
        context.reference_network_evaluations[purpose]++;
        context.kernel_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        return total;
    }
    void configure(RuntimeLimits updated) {
        auto key = [](const RuntimeLimits& v) {
            return std::make_tuple(v.paths, v.doubled, v.phase.max_quotient_rank, v.phase.max_terms,
                    v.phase.max_table_bytes, v.capped_affine);
        };
        if(key(limits) != key(updated)) {
            history.reset();
            acceptance.reset();
            observation = {};
            proposal = false;
            plans.clear();
            resources.clear();
            frames.clear();
            complete = false;
        }
        limits = std::move(updated);
    }
    ActualNoise draw(const ExecutionHooks& hooks, NoiseCounts* pending = nullptr) const {
        if(noise.categories.empty()) return {};
        auto selected = draw_noise(noise, hooks.seed(), true, true, pending);
        ActualNoise out;
        out.drawn = std::move(selected.selected);
        out.weight = std::move(selected.weight);
        out.scientific_weight = selected.scientific_weight;
        return out;
    }
    BoundaryResult query(const FileBoundary& engine, const Assignment& assignment, const NamedRows& keep,
            const NamedRows& events, const std::vector<int>& outcomes, const Bits& x = {}, const Bits& z = {},
            const Frame* frame = nullptr) {
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        Workspace ws;
        auto result = engine.plan->query(
                assignment, engine.rows(keep), engine.rows(events), outcomes, x, z, false, ws, true, frame);
        auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        context.kernel_seconds += elapsed;
        return result;
    }
    Scalar total(const FileBoundary& engine, const Assignment& assignment, const NamedRows& events,
            const std::vector<int>& outcomes, const Bits& x = {}, const Bits& z = {}, const Frame* frame = nullptr) {
        auto result = query(engine, assignment, {}, events, outcomes, x, z, frame);
        Workspace ws;
        return boundary_sum(result.terms, {}, {}, ws);
    }
    // Feedback and named noise only; drawn indices are transported by actual_frame.
    Assignment assignment(const FileBoundary& engine, const ActualNoise& noise, const DecisionValues& values,
            const DecisionValues& recovery_values, const std::string& stage) const {
        return engine.pack(source.faults(values, recovery_values, noise, source.stage(stage)), noise.flips);
    }
    Frame actual_frame(const FileBoundary& engine, const Plan& transport, const ActualNoise& noise,
            const DecisionValues& values, const DecisionValues& recovery_values, const std::string& stage) const {
        auto frame = transport.fault_frame(assignment(engine, noise, values, recovery_values, stage).faults, false);
        engine.transport_noise(this->noise.actions, noise.drawn, frame);
        return frame;
    }
    void zero_outputs(HistoryMasses& result) const {
        result.moments.resize(task.boundaries.observables.size());
        if(source.target) {
            result.target_normalization = target_normalization;
            result.target_success = Scalar();
            result.error = Scalar();
        }
    }
    HistoryMasses evaluate(const ActualNoise& noise, const DecisionValues& values,
            const DecisionValues& recovery_values, const NamedRows& known, const std::vector<int>& outcomes,
            const Bits& sector = {}, SamplingNetworkSession* session = nullptr,
            const std::vector<Bits>* numerical = nullptr, const ReferenceRows* sampling_rows = nullptr,
            const Frame* supplied_frame = nullptr, std::optional<Frame>* cached_target = nullptr,
            const Scalar* sampled_mass = nullptr, bool need_history = true,
            const Scalar* accepted_mass = nullptr) {
        auto engine = plans.get(source.stage("recovery"));
        Frame local;
        if(!supplied_frame) {
            local = actual_frame(*engine, engine->plan->compiled.plan, noise, values, recovery_values, "recovery");
            supplied_frame = &local;
        }
        const auto& frame = *supplied_frame;
        HistoryMasses result;
        auto* completed_session = session;
        ReferenceRows converted;
        if(needs_history() && !sampling_rows) {
            converted = history_coordinates(*engine, "sampling", known, numerical);
            sampling_rows = &converted;
        }
        if(sampled_mass) result.history = *sampled_mass;
        else if(!need_history) result.history = {};
        else if(session || proposal) {
            std::optional<SamplingNetworkSession> local;
            if(!session) {
                local.emplace(*history, *engine->plan, sector);
                session = &*local;
            }
            context.check(limits);
            context.queries++;
            auto tick = std::chrono::steady_clock::now();
            result.history =
                    local ? session->mass_coordinates(frame, *sampling_rows, outcomes) : session->mass_committed(frame);
            if(local) {
                context.reference_network_resource_constructions += local->resource_constructions;
                context.reference_network_coordinate_constructions += local->coordinate_constructions;
            }
            auto purpose = acceptance && acceptance == history ? "acceptance" : proposal ? "sampling_capped" : "sampling";
            context.reference_network_evaluations[purpose]++;
            context.kernel_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        } else
            result.history = needs_history()
                    ? reference_total_coordinates(*engine, "sampling", frame, *sampling_rows, outcomes, sector)
                    : Scalar(1);
        session = completed_session;
        if(session) {
            session->committed.synchronize(frame);
            session->update_common(frame);
        }
        if(accepted_mass) result.acceptance = *accepted_mass;
        else if(session) result.acceptance = completed_total(*engine, "acceptance", frame, *session);
        else {
            auto rows = history_coordinates(*engine, "acceptance", known, numerical);
            result.acceptance = reference_total_coordinates(*engine, "acceptance", frame, rows, outcomes, sector);
        }
        if(result.acceptance.zero()) {
            // A positive semidefinite accepted state with zero trace has zero
            // output moments and target overlap. History sampling and all decoders are complete.
            zero_outputs(result);
            return result;
        }
        if(!task.boundaries.observables.empty()) {
            auto events = numerical ? record_names(*numerical) : known;
            events.insert(events.end(), task.boundaries.selection.begin(), task.boundaries.selection.end());
            auto rhs = outcomes;
            rhs.insert(rhs.end(), task.outcomes.begin(), task.outcomes.end());
            for(const auto& [x, z] : task.boundaries.observables)
                result.moments.push_back(total(*engine, {}, events, rhs, x, z, &frame));
        }
        if(source.target) {
            // A cache lookup may already have derived the target frame. On a miss, keep the frame
            // used for fidelity so insertion needs no plan lookup after the last allowed query.
            auto target = plans.get("target");
            std::optional<Frame> local_target;
            auto& assignment = cached_target ? *cached_target : local_target;
            if(!assignment) assignment = target_frame(*target, frame, noise, values, recovery_values);
            evaluate_fidelity(result, *target, *assignment, known, outcomes, sector, numerical, session);
        }
        return result;
    }
    // Sets the masses of a draw without a sampled history, which depend only on its protocol and target frames,
    // and shares the contribution of a draw with unit weight. A rejected draw never derives its target frame,
    // as in evaluate().
    void evaluate_frames(HistoryResult& result, const DecisionValues& values, const DecisionValues& recovery_values,
            const Frame& frame, const Scalar& sampled_mass, bool pending_weight) {
        const auto& noise = result.noise;
        auto* entry = frames.find(frame);
        std::optional<Frame> target;
        FrameTable::Value* value = nullptr;
        if(entry) {
            if(entry->complete) value = &*entry->complete;
            else {
                target = target_frame(*plans.get("target"), frame, noise, values, recovery_values);
                value = entry->find(*target);
            }
        }
        if(value) {
            for(size_t j = 0; j < value->queries; j++) {
                context.check(limits);
                context.queries++;
            }
            result.masses = value->masses;
        } else {
            auto before = context.queries;
            result.masses = evaluate(noise, values, recovery_values, {}, {}, {}, nullptr, &observation.rows,
                    &observation.coordinates, &frame, &target, &sampled_mass);
            value = frames.add(entry, frame, target, result.masses);
            if(value) value->queries = context.queries - before;
        }
        // A deferred likelihood is still unknown, even on a frame hit.
        if(pending_weight) return;
        const auto& weight = noise.weight;
        // Invalid fractions must reach the ordinary contribution validation even on a cache hit.
        bool unit = !result.proposal_denominator && !weight.d.neg && !weight.d.zero() && weight.n == weight.d &&
                (!noise.scientific_weight || *noise.scientific_weight == ScientificValue{0.5, 1});
        if(value && unit) {
            if(!value->unit_contribution)
                value->unit_contribution = std::make_shared<const HistoryContribution>(result.contribution());
            result.unit_contribution = value->unit_contribution;
        }
    }

private:
    // One physical draw's existing local state. No cache or network owner lives here.
    struct CausalSample {
        CompiledExperiment& run;
        const ExecutionHooks& hooks;
        bool supplied;
        bool aggregate = false, rejected = false, diagnostics = true;
        HistoryResult result;
        NoiseActions candidates;
        // Per inserted observation row: its reported bit and its reduced value
        // in the template's GF(2) basis.
        std::vector<int> observed, reduced;
        DecisionValues values, recovery_values;
        ReferenceAssignment protocol_assignment;
        std::shared_ptr<FileBoundary> engine;
        Bits sector;
        Scalar sampled_mass{1};
        std::optional<Scalar> accepted_mass;
        std::optional<SamplingNetworkSession> session;

        CausalSample(CompiledExperiment& run, const ExecutionHooks& hooks, bool supplied)
            : run(run), hooks(hooks), supplied(supplied) {}

        void initialize() {
            // Supplied draws are candidates, as in exact categorical enumeration.
            // Future guarded candidates are absent until their reported guard is known.
            if(supplied)
                for(const auto& id : run.source.guarded_ids) {
                    auto found = result.noise.actions.find(id);
                    if(found != result.noise.actions.end()) {
                        candidates.emplace(id, std::move(found->second));
                        result.noise.actions.erase(found);
                    }
                }
            engine = run.plans.get(run.source.stage("recovery"));
            protocol_assignment.apply(engine->feedback_constant);
            protocol_assignment.append(engine->plan->compiled.plan,
                    engine->pack(run.source.original_faults(result.noise), result.noise.flips).faults);
            engine->transport_noise(run.noise.actions, result.noise.drawn, protocol_assignment.frame);
            if(run.proposal) result.proposal_denominator = Integer(1);
            if(aggregate && run.selection_checks.excludes(protocol_assignment.frame)) {
                run.context.check(run.limits);
                // The empty prefix has proposal and unselected mass one.
                // Sum over the unused suffix, keeping the original noise weight.
                // Preserve the noise stream for fixed schedules. A nonempty
                // affine envelope consumes one seed even at dimension zero.
                if(!run.sector_support.columns.empty()) hooks.seed();
                for(const auto& request : run.observation.protocol)
                    if(!request.affine) hooks.seed();
                reject_prefix();
                return;
            }
            prepare_sector_draw();
            prepare_session();
        }
        void prepare_sector_draw() {
            if(!run.sector_rows.empty()) {
                size_t dimension = run.sector_support.columns.size();
                Bits coordinates;
                sampled_mass.power = -int64_t(dimension);
                if(result.proposal_denominator)
                    *result.proposal_denominator = result.proposal_denominator->shift(dimension);
                if(dimension) {
                    Ket uniform;
                    uniform.width = dimension;
                    uniform.power = -2 * int64_t(dimension);
                    for(size_t j = 0; j < dimension; j++) uniform.columns.push_back(Bits::unit(j));
                    uniform.linear.resize(dimension);
                    uniform.upper.resize(dimension);
                    StabilizerTerms distribution{{Scalar(1), std::move(uniform)}};
                    coordinates = hooks.branch ? hooks.branch(distribution, dimension)
                                               : sample_boundary(distribution, dimension, hooks.seed());
                }
                sector = run.sector_support.base ^ xors(run.sector_support.columns, coordinates);
            }
        }
        void prepare_session() {
            if(run.history) {
                auto tick = std::chrono::steady_clock::now();
                session.emplace(*run.history, *engine->plan, sector, run.observation.layout.get());
                observed.reserve(run.observation.rows.size());
                reduced.reserve(run.observation.rows.size());
                run.context.support_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            }
        }
        void reject_prefix() {
            // Trace the unused suffix in the unselected law. For an empty
            // observation prefix only the uniform sector has been sampled.
            rejected = true;
            if(!diagnostics || observed.empty()) result.masses.history = sampled_mass;
            else {
                run.context.check(run.limits);
                run.context.queries++;
                result.masses.history = session->mass_committed(protocol_assignment.frame);
                auto purpose = run.history == run.acceptance ? "acceptance" : "sampling_capped";
                run.context.reference_network_evaluations[purpose]++;
            }
            run.zero_outputs(result.masses);
        }
        Bits projected_word(const ObservationRequest& request) {
            // inputs() checked the query budget. This single evaluation also
            // supplies the two masses when the surviving term is uniform.
            run.context.queries++;
            run.context.reference_network_evaluations["acceptance"]++;
            const auto& frame = protocol_assignment.frame;
            const auto& terms = session->weighted(frame);
            if(terms.empty()) {
                reject_prefix();
                return {};
            }
            const auto& [coefficient, k] = terms.front();
            const auto& flags = run.selection_checks.flags;
            auto closed = run.acceptance->parent->closed.size();
            std::optional<TerminalProjection> changed;
            if(session->elimination != &run.acceptance->contraction->clifford)
                changed.emplace(k.columns, closed, request.rows, flags, run.task.outcomes);
            const auto& map = changed ? *changed : *run.projection;
            auto origin = (k.base << closed) ^ session->actual_closed(frame);
            auto rhs = map.required ^ parities(flags.labels, origin);
            for(const auto& check : map.checks)
                if(check.parity_and(rhs)) {
                    reject_prefix();
                    return {};
                }
            auto base = parities(request.rows.labels, origin) ^ xors(map.shifts, rhs);
            auto [word, inside] = draw_selection(std::move(base), map.selected, map.extra, hooks.seed(),
                    *result.proposal_denominator);
            if(std::all_of(k.linear.begin(), k.linear.end(), [](int v) { return v == 0; }) &&
                    std::all_of(k.upper.begin(), k.upper.end(), [](const Bits& row) { return row.empty(); })) {
                auto point = coefficient * omega(k.phase, k.power);
                sampled_mass = point;
                sampled_mass.power += int64_t(map.history_power);
                accepted_mass = inside ? point : Scalar();
                if(inside) accepted_mass->power += int64_t(map.accepted_power);
            }
            return word;
        }
        // The shared closed and history generators precede any extra flag
        // labels, so the earlier observation echelon embeds without a relabel.
        Bits terminal_word(const ObservationRequest& request) {
            if(run.projection) return projected_word(request);
            const auto& frame = protocol_assignment.frame;
            auto& joint = session->selection_view(*run.acceptance, frame);
            auto b = run.selection_checks.selected(joint, frame, request.rows, run.task.outcomes);
            Ket selected, full;
            if(b.zero) selected.zero = true;
            else if(run.acceptance->contraction) {
                const auto& terms = joint.weighted(frame);
                if(terms.empty()) {
                    reject_prefix();
                    return {};
                }
                const auto& support = terms.front().second;
                selected = project_support(support, b.keep, b.events, b.outcomes);
                selected.base ^= b.offset;
                // Selection cannot increase the projected rank. Equal
                // dimension already certifies the full proposal support.
                if(!selected.zero && selected.columns.size() == support.columns.size())
                    return propose_selected(selected, selected, hooks.seed(), *result.proposal_denominator);
                if(!selected.zero) {
                    const auto& prefix = joint.committed.boundary;
                    full = project_support(support, b.keep, prefix.events, prefix.outcomes);
                    full.base ^= b.offset;
                }
            } else {
                // Condition every term independently. Cross-term cancellation
                // remains the responsibility of the exact final contraction.
                selected = joint.support_projected(frame, b.keep.size(), b.keep, b.events, b.outcomes, b.offset, false);
                if(!selected.zero) full = joint.support_committed(frame, request.rows);
            }
            if(selected.zero) {
                reject_prefix();
                return {};
            }
            return propose_selected(selected, full, hooks.seed(), *result.proposal_denominator);
        }
        // Reported values of one prepared request; offsets are the expressions'
        // decision-dependent constants.
        std::vector<int> inputs(const ObservationRequest& request, const std::vector<int>& offsets) {
            Bits word;
            const size_t pending = request.pending;
            if(pending) {
                const auto& frame = protocol_assignment.frame;
                session->committed.synchronize(frame);
                if(request.affine) word = affine_word(request, sector, frame);
                else if(run.proposal) {
                    run.context.check(run.limits);
                    auto tick = std::chrono::steady_clock::now();
                    bool terminal = aggregate && run.acceptance && request.index >= run.selection_checks.first;
                    Ket support;
                    if(terminal) word = terminal_word(request);
                    else support = session->support_committed(frame, request.rows);
                    run.context.support_updates++;
                    run.context.support_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                    if(rejected) return {};
                    // A previous affine envelope can admit an interference-zero
                    // prefix. Complete its remaining decisions deterministically;
                    // its final zero weight remains in the average, without redraw.
                    if(!terminal && !support.zero) {
                        auto dimension = support.columns.size();
                        *result.proposal_denominator = result.proposal_denominator->shift(dimension);
                        support.linear.resize(dimension);
                        support.upper.resize(dimension);
                        support.power = -2 * int64_t(dimension);
                        StabilizerTerms uniform{{Scalar(1), std::move(support)}};
                        word = hooks.branch ? hooks.branch(uniform, pending)
                                            : sample_boundary(uniform, pending, hooks.seed());
                    }
                } else {
                    run.context.check(run.limits);
                    run.context.queries++;
                    auto tick = std::chrono::steady_clock::now();
                    auto marginal = session->query_committed(frame, request.rows);
                    run.context.reference_network_evaluations["sampling"]++;
                    run.context.kernel_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                    if(hooks.branch) {
                        word = hooks.branch(marginal.terms, pending);
                        sampled_mass = ProbabilityMarginal{marginal.terms, pending}.value(word);
                    } else word = sample_boundary(marginal.terms, pending, hooks.seed(), &sampled_mass);
                }
            }
            if(word.size() > pending) throw std::invalid_argument("sampled word outside requested labels");
            // Dependent observations still receive their consistency check.
            for(size_t j = 0; j < pending; j++) {
                int bit = word.bit(j), value = bit;
                for(auto row = request.chains.begin(j); row != request.chains.end(j); ++row) value ^= reduced[*row];
                if(request.inserted[j] != ReferenceHistoryLayout::absent) {
                    reduced.push_back(value);
                    observed.push_back(bit);
                    session->committed.append(bit);
                } else if(value) throw std::runtime_error("sampled parities violate an existing linear relation");
            }
            std::vector<int> result;
            result.reserve(offsets.size());
            for(size_t e = 0; e < offsets.size(); e++) {
                int bit = offsets[e];
                for(auto row = request.known.begin(e); row != request.known.end(e); ++row) bit ^= reduced[*row];
                if(request.outputs[e]) bit ^= word.bit(*request.outputs[e]);
                result.push_back(bit);
            }
            return result;
        }
        std::vector<int> invoke(const std::string& stage, size_t index, const std::vector<int>& bits, size_t count) {
            auto tick = std::chrono::steady_clock::now();
            auto out = hooks.controller(stage, index, bits, count);
            run.context.decoder_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            if(out.size() != count || std::any_of(out.begin(), out.end(), [](int b) { return b != 0 && b != 1; }))
                throw std::invalid_argument("controller must return the declared binary outputs");
            return out;
        }
        void apply_conditional_noise(const ConditionalNoiseCall& call) {
            std::vector<FeedbackFault> added;
            if(supplied) {
                auto found = candidates.find(call.id);
                if(found != candidates.end()) {
                    result.noise.actions.emplace(found->first, found->second);
                    for(const auto& [pauli, wire] : found->second) added.push_back({found->first, wire, pauli});
                }
            } else {
                std::vector<int64_t> drawn;
                auto site = run.noise.conditional_sites.find(call.instruction);
                if(site != run.noise.conditional_sites.end())
                    for(auto category : site->second) {
                        Mt19937_64 rng(hooks.seed());
                        auto choice = run.noise.categories[category]->draw(rng);
                        if(choice >= 0) drawn.push_back(int64_t(run.noise.offsets[category] + size_t(choice)));
                    }
                engine->transport_noise(run.noise.actions, drawn, protocol_assignment.frame);
                result.noise.drawn.insert(result.noise.drawn.end(), drawn.begin(), drawn.end());
            }
            if(!added.empty()) protocol_assignment.append(engine->plan->compiled.plan, engine->pack(added, {}).faults);
        }
        void controllers(const FileControlMetadata& metadata, const std::vector<ObservationRequest>& requests,
                DecisionValues& state, const std::string& stage) {
            auto offset = [&](const ControllerInput& input) {
                int bit = input.constant;
                for(auto index : input.decisions) bit ^= state.at(metadata.decision_order.at(index));
                return bit;
            };
            for(const auto& request : requests) {
                if(request.guard) {
                    const auto& call = metadata.conditional_noise[request.index];
                    if(!inputs(request, {offset(call.guard)}).at(0)) continue;
                    apply_conditional_noise(call);
                } else {
                    size_t j = request.index;
                    const auto& call = metadata.callbacks[j];
                    std::vector<int> offsets;
                    offsets.reserve(call.inputs.size());
                    for(const auto& input : call.inputs) offsets.push_back(offset(input));
                    if(aggregate && j && run.selection_checks.excludes(protocol_assignment.frame, j))
                        reject_prefix();
                    auto bits = rejected ? std::vector<int>{} : inputs(request, offsets);
                    if(rejected) {
                        for(size_t k = j; k < requests.size(); k++)
                            if(requests[k].pending && !requests[k].affine) hooks.seed();
                        return;
                    }
                    auto out = invoke(stage, j, bits, call.outputs.size());
                    if(stage == "protocol") result.decoder_calls++;
                    else result.recovery_decoder_calls++;
                    for(size_t k = 0; k < out.size(); k++) {
                        auto index = call.outputs[k];
                        state[metadata.decision_order.at(index)] = out[k];
                        if(out[k]) {
                            bool protocol = stage == "protocol";
                            protocol_assignment.apply(
                                    (protocol ? engine->protocol_frames : engine->recovery_frames).at(index));
                        }
                    }
                }
            }
        }
        HistoryResult finish(bool pending_weight) {
            const auto& schedule = run.observation;
            controllers(run.source.controls, schedule.protocol, values, "protocol");
            if(schedule.samples)
                result.samples = inputs(*schedule.samples, std::vector<int>(run.task.boundaries.sample_records.size()));
            if(run.source.recovery)
                controllers(*run.source.recovery_controls, schedule.recovery, recovery_values, "recovery");
            if(!rejected && run.history)
                result.masses = run.evaluate(result.noise, values, recovery_values, {}, observed, sector,
                        session ? &*session : nullptr, &schedule.rows, &schedule.coordinates,
                        &protocol_assignment.frame, nullptr, run.proposal && !accepted_mass ? nullptr : &sampled_mass,
                        diagnostics || !run.proposal, accepted_mass ? &*accepted_mass : nullptr);
            else if(!rejected)
                run.evaluate_frames(result, values, recovery_values, protocol_assignment.frame, sampled_mass, pending_weight);
            for(auto* view = session ? &*session : nullptr; view; view = view->terminal.get()) {
                run.context.support_geometry_updates += view->geometry_updates;
                run.context.support_geometry_reuses += view->geometry_reuses;
                run.context.support_term_visits += view->term_visits;
                run.context.support_tensor_expansions += view->tensor_expansions;
                run.context.reference_network_resource_constructions += view->resource_constructions;
                run.context.reference_network_coordinate_constructions += view->coordinate_constructions;
            }
            result.sampled_parities = observed.size();
            return std::move(result);
        }
    };

public:
    HistoryResult sample(const ExecutionHooks& hooks, std::optional<ActualNoise> supplied = {}) {
        if(!complete) prepare();
        CausalSample draw_state(*this, hooks, bool(supplied));
        draw_state.result.noise = supplied ? std::move(*supplied) : draw(hooks);
        draw_state.initialize();
        return draw_state.finish(false);
    }
    // Aggregate-only draw. The likelihood of a zero row and the unselected
    // mass under an affine proposal are never exposed to single-draw callers.
    HistoryResult sample_batch(const ExecutionHooks& hooks, bool diagnostics) {
        if(!complete) prepare();
        CausalSample draw_state(*this, hooks, false);
        NoiseCounts counts;
        draw_state.aggregate = can_skip_suffix;
        draw_state.diagnostics = diagnostics;
        const bool pending = !diagnostics && !noise.factor_powers.empty();
        draw_state.result.noise = draw(hooks, pending ? &counts : nullptr);
        draw_state.initialize();
        if(draw_state.rejected) return std::move(draw_state.result);
        auto result = draw_state.finish(pending);
        if(pending && !result.masses.acceptance.zero()) counts.complete(noise, result.noise);
        return result;
    }
};
} // namespace magic_native
