// Native ownership and execution of whole fixed-input file query families.
#pragma once
#include "file_plans.hpp"
#include "noise_block.hpp"
#include "affine_proposal.hpp"
#include "observation.hpp"
#include "compile_symbols.hpp"
#include "sampling.hpp"
#include "marginal.hpp"
#include <atomic>
#include <functional>
#include <thread>
#include <unordered_map>
#include <variant>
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
    bool integrated = false;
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
// Without a sampled history, one shared assignment determines all masses.
// For physical frames a successful draw may also need the target frame.
// The cache fills up to a separate 16 MiB limit.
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
        std::variant<Frame, Bits> key;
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
    static uint64_t hash(const Frame& frame, const Bits* symbols) {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (symbols ? 4 : uint64_t(frame.p));
        auto add = [&](const Bits* bits) {
            size_t n = used(*bits);
            for(size_t j = 0; j <= n; j++) {
                h ^= j < n ? bits->w[j] : n;
                h *= 0xbf58476d1ce4e5b9ULL;
                h ^= h >> 31;
            }
        };
        if(symbols) add(symbols);
        else {
            add(&frame.x);
            add(&frame.z);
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
    Entry* find(const Frame& protocol, const Bits* symbols) {
        auto found = entries.find(hash(protocol, symbols));
        if(found != entries.end())
            for(auto& entry : found->second) {
                if(symbols) {
                    auto* bits = std::get_if<Bits>(&entry.key);
                    if(bits && same(*bits, *symbols)) return &entry;
                } else if(auto* frame = std::get_if<Frame>(&entry.key); frame && same(*frame, protocol)) return &entry;
            }
        return nullptr;
    }
    // A joint key is complete. A physical key can need an additional target frame.
    Value* add(Entry* entry, const Frame& protocol, const std::optional<Frame>& target, const HistoryMasses& masses,
            const Bits* symbols) {
        if(bytes >= budget) return nullptr;
        auto words = symbols ? used(*symbols) : used(protocol.x) + used(protocol.z);
        auto size = value_bytes(masses) + (target ? frame_bytes(*target) : 0) +
                (entry ? 0 : sizeof(Entry) + words * sizeof(uint64_t) + 64);
        if(bytes + size > budget) return nullptr;
        bytes += size;
        if(!entry) {
            entry = &entries[hash(protocol, symbols)].emplace_back();
            if(symbols) entry->key = *symbols;
            else entry->key = compact(protocol);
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
    // Site, row-major inputs, active rows and declared output width.
    std::function<std::vector<uint8_t>(size_t, const std::vector<uint8_t>&, size_t, size_t)> batch;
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
    std::shared_ptr<const NoiseBlocks> noise_blocks;
    PhaseDatabase database;
    RunContext context;
    PlanRepository plans;
    FileQueryFamily family;
    NamedRows sector_rows;
    Ket sector_support;
    std::unique_ptr<SamplingNetworkPlan> history;
    bool proposal = false;
    SelectionChecks selection_checks;
    std::unique_ptr<const CompiledSymbols> symbol_plan;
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
        out.proposal += NetworkPayload::rows(selection_checks.rows) + NetworkPayload::bits(selection_checks.expected) +
                selection_checks.ends.size() * sizeof(size_t);
        if(symbol_plan) out.proposal += symbol_plan->payload_bytes;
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
        if(complete) return;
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
        prepare_reference_network(*engine, "acceptance");
        if(needs_history()) {
            auto sampling = prepare_reference_network(*engine, "sampling");
            auto tick = std::chrono::steady_clock::now();
            history = std::make_unique<SamplingNetworkPlan>(sampling);
            proposal = limits.capped_affine;
            if(proposal) {
                for(auto& item : resources[stage])
                    if(item.first == "sampling") item.first = "sampling_capped";
            }
            context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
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
            observation = prepare_observation(*history->parent, engine->reference_records.at("sampling"),
                    source.controls, source.recovery_controls ? &*source.recovery_controls : nullptr,
                    source.protocol.num_records, task.boundaries.sample_records, completed_caps);
            context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        }
        for(const auto& [stage, engine] : plans.prepared) {
            if(!engine->plan->compiled.plan.continuation) {
                prepare_feedback_frames(*engine);
                if(noise.has_actions) {
                    auto tick = std::chrono::steady_clock::now();
                    engine->prepare_noise_images(noise.actions);
                    context.compile_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                }
            }
            engine->plan->finish_preparation();
        }
        // The map and the release schedule depend only on this task and
        // its compiled networks. Only aggregate CPU draws use them.
        if((!history || proposal) && source.guarded_ids.empty() && task.boundaries.sample_records.empty()) {
            auto tick = std::chrono::steady_clock::now();
            if(!task.outcomes.empty() && observation.every_call_observes())
                selection_checks = SelectionChecks(*engine->reference_networks.at("acceptance"),
                        engine->decision_frames, observation);
            if(noise.actions.size() || (!history && !task.outcomes.empty())) {
                symbol_plan = SymbolCompiler::compile(*engine, target.get(), noise, task.boundaries, observation,
                        selection_checks);
                if(symbol_plan) selection_checks = {};
            }
            context.compile_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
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
        auto append = [&](const FeedbackTemplate& feedback, const FileControlMetadata& controls,
                               const std::string& prefix, const std::map<size_t, size_t>* wires) {
            auto& frames = engine.decision_frames;
            frames.reserve(frames.size() + controls.decision_order.size());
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
        };
        engine.decision_frames.clear();
        append(source.feedback, source.controls, "", nullptr);
        if(source.recovery) {
            std::map<size_t, size_t> wires;
            for(size_t j = 0; j < source.outputs.size(); j++) wires[j] = source.outputs[j];
            for(size_t j = source.outputs.size(); j < source.recovery_feedback->wire_count; j++)
                wires[j] = source.feedback.wire_count + j - source.outputs.size();
            append(*source.recovery_feedback, *source.recovery_controls, "__recovery/", &wires);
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
            FileBoundary& engine, const std::string& purpose) {
        auto found = engine.reference_networks.find(purpose);
        if(found != engine.reference_networks.end()) return found->second;
        auto tick = std::chrono::steady_clock::now();
        auto kept = family.terminal_history;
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
        auto reference_network =
                std::make_shared<const ReferenceNetwork>(*engine.plan, engine.rows(kept), engine.rows(events), outcomes,
                        engine.rows(sector_rows), purpose == "sampling" ? 0 : family.terminal_history.size());
        std::vector<size_t> record_indices;
        size_t count = source.protocol.num_records + (source.recovery ? source.recovery->num_records : 0);
        record_indices.reserve(count);
        for(size_t j = 0; j < count; j++) record_indices.push_back(engine.records.at("m" + std::to_string(j)));
        engine.reference_records.emplace(purpose,
                ReferenceRecordMap(reference_network, std::move(record_indices), engine.rows(family.terminal_history)));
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
            FileBoundary& engine, const std::string& purpose, const QueryInput& input, SamplingNetworkSession* session) {
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        Workspace ws;
        const auto& parent = *engine.reference_networks.at(purpose);
        if(session) context.completed_history_reuses++;
        Scalar total;
        if(!session || (!session->zero && !session->committed.boundary.zero)) {
            auto caps = parent.selection;
            if(session)
                for(const auto& recipe : observation.caps.at(purpose)) {
                    if(!recipe) throw std::invalid_argument("terminal reference requires the complete causal history");
                    caps.push_back(session->committed.value(*recipe));
                }
            auto result = parent.reference->evaluate(input, engine.plan->compiled.plan.magic, caps, false, ws,
                    engine.plan->limits, &engine.plan->database, true,
                    session && (purpose != "fidelity" || engine.plan->compiled.plan.continuation)
                            ? &session->common : nullptr);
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
            observation = {};
            selection_checks = {};
            symbol_plan.reset();
            proposal = false;
            plans.clear();
            resources.clear();
            frames.clear();
            complete = false;
        }
        if(limits.noise_sampler != updated.noise_sampler) noise_blocks.reset();
        limits = std::move(updated);
    }
    bool uses_noise_blocks() {
        if(!noise_blocks) noise_blocks = std::make_shared<NoiseBlocks>(noise, limits.noise_sampler);
        return !noise_blocks->sparse.empty();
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
    Scalar moment(const FileBoundary& engine, const NamedRows& events, const std::vector<int>& outcomes,
            const Bits& x, const Bits& z, const QueryInput& input) {
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        Workspace ws;
        auto result = engine.plan->query({}, {}, engine.rows(events), outcomes, x, z, false, ws, true, &input);
        context.kernel_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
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
    // A positive semidefinite accepted state with zero trace has zero
    // output moments and target overlap, even with an unfinished history.
    void zero_outputs(HistoryMasses& result) const {
        result.moments.resize(task.boundaries.observables.size());
        if(source.target) {
            result.target_normalization = target_normalization;
            result.target_success = Scalar();
            result.error = Scalar();
        }
    }
    // The unselected mass uses the same sampling network for a prefix
    // stopped by postselection and for a complete history.
    Scalar history_mass(SamplingNetworkSession& session, const QueryInput& input,
            const ReferenceRows* rows = nullptr, const std::vector<int>& outcomes = {}) {
        context.check(limits);
        context.queries++;
        auto tick = std::chrono::steady_clock::now();
        auto mass = rows ? session.mass_coordinates(input, *rows, outcomes) : session.mass_committed(input);
        if(rows) {
            context.reference_network_resource_constructions += session.resource_constructions;
            context.reference_network_coordinate_constructions += session.coordinate_constructions;
        }
        context.reference_network_evaluations[proposal ? "sampling_capped" : "sampling"]++;
        context.kernel_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        return mass;
    }
    QueryInput sampling_input(const Frame& frame, const Bits* symbols) const {
        return symbols ? QueryInput(*symbols, symbol_plan->sampling, symbol_plan->protocol) : QueryInput(frame);
    }
    HistoryMasses evaluate(const ActualNoise& noise, const DecisionValues& values,
            const DecisionValues& recovery_values, const NamedRows& known, const std::vector<int>& outcomes,
            const Bits& sector = {}, SamplingNetworkSession* session = nullptr,
            const std::vector<Bits>* numerical = nullptr, const ReferenceRows* sampling_rows = nullptr,
            const Frame* supplied_frame = nullptr, std::optional<Frame>* cached_target = nullptr,
            const Scalar* sampled_mass = nullptr, bool need_history = true,
            const Bits* symbols = nullptr) {
        auto engine = plans.get(source.stage("recovery"));
        Frame local;
        if(!supplied_frame) {
            local = actual_frame(*engine, engine->plan->compiled.plan, noise, values, recovery_values, "recovery");
            supplied_frame = &local;
        }
        const auto& frame = *supplied_frame;
        const auto sampling = sampling_input(frame, symbols);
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
            result.history = history_mass(*session, sampling, local ? sampling_rows : nullptr, outcomes);
        } else
            result.history = needs_history()
                    ? reference_total_coordinates(*engine, "sampling", frame, *sampling_rows, outcomes, sector)
                    : Scalar(1);
        session = completed_session;
        if(session) {
            session->committed.synchronize(sampling);
            session->update_common(sampling);
        }
        auto terminal = [&](FileBoundary& boundary, const std::string& purpose, const QueryInput& input) {
            if(session || input.boundary) return completed_total(boundary, purpose, input, session);
            auto rows = history_coordinates(boundary, purpose, known, numerical);
            return reference_total_coordinates(boundary, purpose, *input.frame, rows, outcomes, sector);
        };
        result.acceptance = terminal(*engine, "acceptance",
                symbols ? QueryInput(*symbols, symbol_plan->acceptance, symbol_plan->protocol) : QueryInput(frame));
        if(result.acceptance.zero()) {
            zero_outputs(result);
            return result;
        }
        if(!task.boundaries.observables.empty()) {
            auto events = numerical ? record_names(*numerical) : known;
            events.insert(events.end(), task.boundaries.selection.begin(), task.boundaries.selection.end());
            auto rhs = outcomes;
            rhs.insert(rhs.end(), task.outcomes.begin(), task.outcomes.end());
            for(const auto& [x, z] : task.boundaries.observables) {
                auto input = symbols ? QueryInput(*symbols, symbol_plan->moments, symbol_plan->protocol,
                        result.moments.size()) : QueryInput(frame);
                result.moments.push_back(moment(*engine, events, rhs, x, z, input));
            }
        }
        if(source.target) {
            auto target = plans.get("target");
            // Symbols already include the target. Only a physical cache miss
            // may require an independent target frame.
            std::optional<Frame> local_target;
            auto& assignment = cached_target ? *cached_target : local_target;
            if(!symbols && !assignment) assignment = target_frame(*target, frame, noise, values, recovery_values);
            auto mass = terminal(*target, "fidelity",
                    symbols ? QueryInput(*symbols, symbol_plan->fidelity, symbol_plan->target) : QueryInput(*assignment));
            result.target_normalization = target_normalization;
            result.target_success = mass * Scalar(1, int64_t(source.target->traced.size()));
            result.error = result.acceptance * target_normalization + *result.target_success * Scalar(-1);
        }
        return result;
    }
    // Reuse exact masses for equal assignments without a sampled history.
    void evaluate_cached(HistoryResult& result, const DecisionValues& values, const DecisionValues& recovery_values,
            const Frame& frame, const Scalar& sampled_mass, bool pending_weight,
            const Bits* symbols) {
        const auto& noise = result.noise;
        // The joint key already includes the target. Never match a projected
        // bit string against a physical frame from an individual sample().
        auto* entry = frames.find(frame, symbols);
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
                    &observation.coordinates, &frame, &target, &sampled_mass, true, symbols);
            value = frames.add(entry, frame, target, result.masses, symbols);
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
    friend struct FileBatch;
    // One physical draw's existing local state. No cache or network owner lives here.
    struct CausalSample {
        CompiledExperiment& run;
        const ExecutionHooks& hooks;
        bool supplied;
        std::optional<size_t> replay_queries;
        const SelectionChecks* checks = nullptr;
        Bits* symbols = nullptr;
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
        std::optional<SamplingNetworkSession> session;

        CausalSample(CompiledExperiment& run, const ExecutionHooks& hooks, bool supplied)
            : run(run), hooks(hooks), supplied(supplied) {}

        // An integrated scalar replay has no terminal evaluation. Each
        // exact marginal still checks its own budget before it runs.
        void check_remaining_budget() const {
            if(replay_queries && !*replay_queries) run.context.check_time(run.limits);
            else run.context.check(run.limits);
        }
        bool stop_before(size_t cut, bool diagnostics) {
            const auto* packed = symbols ? &run.symbol_plan->checks : nullptr;
            if(packed ? packed->excludes(*symbols, cut) : checks && checks->excludes(protocol_assignment.frame, cut))
                return true;
            // Continuing requires an acceptance query unless a later check
            // can reject. With diagnostics even that prefix needs a mass query.
            if(run.limits.queries) {
                bool later = packed ? packed->can_exclude_after(cut) : checks && checks->can_exclude_after(cut);
                if(diagnostics || !later) check_remaining_budget();
            }
            return false;
        }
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
            if(!symbols) {
                protocol_assignment.apply(engine->feedback_constant);
                protocol_assignment.append(engine->plan->compiled.plan,
                        engine->pack(run.source.original_faults(result.noise), result.noise.flips).faults);
                engine->transport_noise(run.noise.actions, result.noise.drawn, protocol_assignment.frame);
            }
            if(run.proposal) result.proposal_denominator = Integer(1);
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
                session.emplace(*run.history, *engine->plan, sector,
                        run.observation.layout.get(), symbols ? &run.symbol_plan->changes : nullptr);
                observed.reserve(run.observation.rows.size());
                reduced.reserve(run.observation.rows.size());
                run.context.support_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            }
        }
        // Reported values of one prepared request; offsets are the expressions'
        // decision-dependent constants.
        std::vector<int> inputs(const ObservationRequest& request, const std::vector<int>& offsets) {
            Bits word;
            const size_t pending = request.pending;
            if(pending) {
                const auto input = run.sampling_input(protocol_assignment.frame, symbols);
                session->committed.synchronize(input);
                if(request.affine) word = affine_word(request, session->committed.actual_closed);
                else if(run.proposal) {
                    run.context.check_time(run.limits);
                    auto tick = std::chrono::steady_clock::now();
                    auto support = session->support_committed(input, request.rows);
                    run.context.support_updates++;
                    run.context.support_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                    // A previous affine envelope can admit an interference-zero
                    // prefix. Complete its remaining decisions deterministically;
                    // its final zero weight remains in the average, without redraw.
                    if(!support.zero) {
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
                    auto marginal = session->query_committed(input, request.rows);
                    run.context.reference_network_evaluations["sampling"]++;
                    run.context.kernel_seconds +=
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
                    if(run.limits.queries) {
                        if(replay_queries) --*replay_queries;
                        check_remaining_budget();
                    }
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
        void feedback(size_t column) {
            if(symbols) run.symbol_plan->faults.feedback(*symbols, column);
            else protocol_assignment.apply(engine->decision_frames[column]);
        }
        bool observe(bool diagnostics) {
            if(stop_before(0, diagnostics)) return false;
            prepare_sector_draw();
            prepare_session();
            const auto& requests = run.observation.requests;
            for(size_t cut = 0; cut < requests.size(); cut++) {
                const auto& request = requests[cut];
                if(request.kind == ObservationRequest::Kind::Records) {
                    result.samples = inputs(request, std::vector<int>(request.outputs.size()));
                    continue;
                }
                const auto& metadata = request.recovery ? *run.source.recovery_controls : run.source.controls;
                auto& state = request.recovery ? recovery_values : values;
                auto offset = [&](const ControllerInput& input) {
                    int bit = input.constant;
                    for(auto index : input.decisions) bit ^= state.at(metadata.decision_order.at(index));
                    return bit;
                };
                if(request.kind == ObservationRequest::Kind::Guard) {
                    const auto& call = metadata.conditional_noise[request.index];
                    if(inputs(request, {offset(call.guard)}).at(0)) apply_conditional_noise(call);
                    continue;
                }
                const auto& call = metadata.callbacks[request.index];
                std::vector<int> offsets;
                offsets.reserve(call.inputs.size());
                for(const auto& input : call.inputs) offsets.push_back(offset(input));
                auto out = invoke(request.recovery ? "recovery" : "protocol", request.index,
                        inputs(request, offsets), call.outputs.size());
                if(request.recovery) result.recovery_decoder_calls++;
                else result.decoder_calls++;
                for(size_t k = 0; k < out.size(); k++) {
                    state[metadata.decision_order.at(call.outputs[k])] = out[k];
                    if(out[k]) feedback(request.decision_columns[k]);
                }
                if(stop_before(cut + 1, diagnostics)) return false;
            }
            return true;
        }
        HistoryResult finish(bool diagnostics, bool pending_weight) {
            return finish_observed(observe(diagnostics), diagnostics, pending_weight);
        }
        HistoryResult finish_observed(bool complete, bool diagnostics, bool pending_weight) {
            const auto& schedule = run.observation;
            result.sampled_parities = observed.size();
            if(!complete) {
                run.context.check_time(run.limits);
                run.zero_outputs(result.masses);
                // The omitted suffix sums to one conditionally. Before the
                // first observation, even the sector has not been sampled.
                if(diagnostics)
                    result.masses.history = session ? run.history_mass(*session,
                            run.sampling_input(protocol_assignment.frame, symbols)) : Scalar(1);
            } else if(run.history)
                result.masses = run.evaluate(result.noise, values, recovery_values, {}, observed, sector,
                        session ? &*session : nullptr, &schedule.rows, &schedule.coordinates,
                        &protocol_assignment.frame, nullptr, run.proposal ? nullptr : &sampled_mass,
                        diagnostics || !run.proposal, symbols);
            else run.evaluate_cached(result, values, recovery_values, protocol_assignment.frame, sampled_mass,
                    pending_weight, symbols);
            if(session) {
                run.context.support_geometry_updates += session->geometry_updates;
                run.context.support_geometry_reuses += session->geometry_reuses;
                run.context.support_term_visits += session->term_visits;
                run.context.support_tensor_expansions += session->tensor_expansions;
                run.context.reference_network_resource_constructions += session->resource_constructions;
                run.context.reference_network_coordinate_constructions += session->coordinate_constructions;
            }
            return std::move(result);
        }
    };

public:
    HistoryResult sample(const ExecutionHooks& hooks, std::optional<ActualNoise> supplied = {}) {
        if(!complete) prepare();
        // Individual draws always evaluate acceptance. Check before taking
        // even the noise seed from the caller's stream.
        if(limits.queries) context.check(limits);
        CausalSample draw_state(*this, hooks, bool(supplied));
        draw_state.result.noise = supplied ? std::move(*supplied) : draw(hooks);
        draw_state.initialize();
        return draw_state.finish(true, false);
    }
    // Aggregate-only draw. The likelihood of a zero row and the unselected
    // mass under an affine proposal are never exposed to single-draw callers.
    struct BlockDraw {
        NoiseBlock& block;
        size_t shot;
        uint64_t key;
    };
    void start_batch_draw(CausalSample& draw_state, Bits& symbols, NoiseCounts& counts, bool pending,
            NoiseWeightCache& weights, std::optional<BlockDraw> block, bool integrate, bool skip_empty) {
        const auto& hooks = draw_state.hooks;
        if(!selection_checks.rows.empty()) draw_state.checks = &selection_checks;
        if(symbol_plan) {
            symbol_plan->faults.start(symbols);
            draw_state.symbols = &symbols;
        }
        // A selected physical channel counts even if it projects to zero
        // or cancels another channel. The projected symbols cannot tell us.
        bool empty = true;
        if(block) {
            auto& drawn = draw_state.result.noise.drawn;
            counts = block->block.sample(noise, noise_blocks, block->shot, block->key, [&](size_t site, int64_t choice) {
                empty = false;
                if(symbol_plan) symbol_plan->faults.fault(symbols, site, size_t(choice));
                else drawn.push_back(int64_t(noise.offsets[site] + size_t(choice)));
            });
            if(!symbol_plan) std::sort(drawn.begin(), drawn.end());
        } else if(!symbol_plan) {
            draw_state.result.noise = draw(hooks, &counts);
            empty = draw_state.result.noise.drawn.empty();
        } else if(!noise.categories.empty()) {
            counts = sample_categories(noise, hooks.seed(), true, [&](size_t site, int64_t choice) {
                empty = false;
                symbol_plan->faults.fault(symbols, site, size_t(choice));
            });
        }
        draw_state.result.integrated = integrate && empty;
        if(draw_state.result.integrated && skip_empty) {
            context.check_time(limits);
            return;
        }
        if(!pending && !noise.categories.empty())
            weights.complete(noise_owner, counts, draw_state.result.noise, limits.noise_weights);
        draw_state.initialize();
    }
    HistoryResult sample_batch(const ExecutionHooks& hooks, bool diagnostics, Bits& symbols, NoiseWeightCache& weights,
            std::optional<BlockDraw> block = {}, bool integrate = false) {
        CausalSample draw_state(*this, hooks, false);
        NoiseCounts counts;
        const bool pending = !diagnostics && !noise.factor_powers.empty();
        // A scalar history shares the caller's RNG with later draws. Keep
        // its observation schedule even when the terminal score is known.
        bool skip = integrate && !diagnostics && !history;
        start_batch_draw(draw_state, symbols, counts, pending, weights, block, integrate, skip);
        if(draw_state.result.integrated && !diagnostics) {
            if(history) {
                if(limits.queries) {
                    // Exact marginal requests are fixed before any callbacks.
                    // Stop before the next decoder if a later query is mandatory.
                    draw_state.replay_queries = proposal ? 0 : std::count_if(
                            observation.requests.begin(), observation.requests.end(),
                            [](const auto& request) { return request.pending && !request.affine; });
                }
                draw_state.observe(false);
            }
            context.check_time(limits);
            return std::move(draw_state.result);
        }
        auto result = draw_state.finish(diagnostics, pending);
        if(pending && !result.masses.acceptance.zero())
            weights.complete(noise_owner, counts, result.noise, limits.noise_weights);
        return result;
    }
};
} // namespace magic_native
