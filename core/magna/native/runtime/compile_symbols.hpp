// Compose endpoint transport with the parities requested by the task.
// Row numbers exist only while compiling. Readers keep direct symbol IDs.
#pragma once
#include "fault_map.hpp"
#include "file_plans.hpp"
#include "selection_support.hpp"

namespace magic_native {
struct CompiledSymbols {
    FaultMap faults;
    RotationSymbols protocol, target;
    BoundarySymbols sampling, acceptance, fidelity, moments;
    SamplingIncidence changes;
    SymbolChecks checks;
    size_t payload_bytes = 0;
};

class SymbolCompiler {
    // A destination is bound once, after equivalence classes are known.
    struct Reader {
        size_t start, size;
        std::vector<Symbol>* labels;
    };
    struct Readers {
        size_t width = 0;
        std::vector<Reader> readers;
        size_t request(std::vector<Symbol>& labels, size_t count) {
            auto start = width;
            readers.push_back({start, count, &labels});
            width += count;
            return start;
        }
        void bind(const std::vector<Symbol>& ids) const {
            for(auto [start, size, labels] : readers)
                labels->assign(ids.begin() + start, ids.begin() + start + size);
        }
    };
    struct Rows {
        std::vector<std::vector<size_t>> x, z;
        const Plan& plan;
        Readers& readers;
        size_t reversal, phase;
        Rows(const FileBoundary& engine, Readers& readers, RotationSymbols& rotations)
            : plan(engine.plan->compiled.plan), readers(readers),
              reversal(readers.request(rotations.reversal, plan.magic.size())),
              phase(readers.request(rotations.phase, plan.magic.size())) {
            x.resize(plan.physical + plan.magic.size());
            z.resize(x.size());
        }
        void events(std::vector<Symbol>& ids, const std::vector<Bits>& masks) {
            auto row = readers.request(ids, masks.size());
            for(const auto& mask : masks) {
                mask.each([&](size_t bit) { x.at(bit).push_back(row); });
                ++row;
            }
        }
        void sign(size_t row, const Bits& a, const Bits& b) {
            a.each([&](size_t bit) { z.at(bit).push_back(row); });
            b.each([&](size_t bit) { x.at(bit).push_back(row); });
        }
        void boundary(BoundarySymbols& out, const BoundarySpec& b) {
            events(out.events, b.events);
            events(out.keep, b.keep);
            sign(readers.request(out.signs, 1), b.x, b.z);
        }
        void finish() {
            while(!x.empty() && x.back().empty()) x.pop_back();
            while(!z.empty() && z.back().empty()) z.pop_back();
        }
        void apply(Bits& bits, const Frame& frame) const {
            // The extended frame already holds rotation changes in order.
            // Transfer whole words, visiting only endpoints with other uses.
            auto transfer = [&](const Bits& source, const auto& endpoints, size_t start) {
                if(source.size() > plan.physical) bits ^= (source >> plan.physical) << start;
                auto add = [&](size_t bit) {
                    for(auto j : endpoints[bit]) bits.flip(j);
                };
                if(source.size() <= endpoints.size()) source.each(add);
                else if(!endpoints.empty()) source.low(endpoints.size()).each(add);
            };
            transfer(frame.x, x, reversal);
            transfer(frame.z, z, phase);
        }
    };

    // Compile a categorical site into Pauli generators or explicit alternatives.
    static bool columns_for(const FileBoundary& engine, const FileBoundary* target, const FileNoisePlan& noise,
            Rows& protocol, std::optional<Rows>& terminal, size_t columns, FaultMap& map, FaultColumns& builder) {
        using Kind = FileNoiseActions::Template;
        auto project = [&](const Frame& frame, auto independent) {
            Bits bits;
            protocol.apply(bits, frame);
            if(terminal) terminal->apply(bits, independent());
            return bits;
        };
        // Treat the fixed offset as a column too. A constant flip must
        // participate in initial and incremental sampling just like a fault.
        auto fixed = project(engine.feedback_constant, [&]() -> const Frame& { return target->feedback_constant; });
        if(!builder.constant(map, fixed)) return false;
        map.decisions.reserve(engine.decision_frames.size());
        for(size_t j = 0; j < engine.decision_frames.size(); j++) {
            auto delta = project(engine.decision_frames[j],
                    [&]() -> const Frame& { return target->decision_frames.at(j); });
            if(!builder.append(map.decisions, delta)) return false;
        }
        // A template site needs only its independent Pauli generators.
        // Explicit correlated alternatives retain their own columns.
        map.sites.reserve(noise.categories.size());
        map.actions.reserve(columns);
        Bits bits;
        Frame scratch;
        auto append = [&]() {
            if(!builder.append(map.actions, bits)) return false;
            bits.w.clear();
            return true;
        };
        size_t template_site = 0;
        for(size_t i = 0; i < noise.categories.size(); i++) {
            auto start = noise.offsets[i];
            if(noise.actions.custom(start)) {
                map.sites.push_back({uint32_t(map.actions.size()), false});
                for(size_t k = 0; k < noise.categories[i]->size; k++) {
                    std::vector<int64_t> selected{int64_t(start + k)};
                    auto image = [&](const FileBoundary& boundary) {
                        Frame f;
                        boundary.transport_noise(noise.actions, selected, f);
                        return f;
                    };
                    bits = project(image(engine), [&]() { return image(*target); });
                    if(!append()) return false;
                }
                continue;
            }
            auto column = [&](size_t wire, int pauli) {
                auto apply = [&](const FileBoundary& boundary, const Rows& rows) {
                    scratch.x.w.clear();
                    scratch.z.w.clear();
                    Plan::xor_fault(*boundary.noise_images.at(template_site)[wire], pauli, scratch);
                    rows.apply(bits, scratch);
                };
                apply(engine, protocol);
                if(terminal) apply(*target, *terminal);
                return append();
            };
            auto kind = noise.actions.sites().at(template_site).channel;
            bool multi = kind == Kind::One || kind == Kind::Two;
            map.sites.push_back({uint32_t(map.actions.size()), multi});
            if(multi) {
                // The low base-four digit addresses the last wire.
                if(kind == Kind::Two && (!column(1, 1) || !column(1, 2))) return false;
                if(!column(0, 1) || !column(0, 2)) return false;
            } else if(!column(0, kind == Kind::Y ? 3 : kind == Kind::Z ? 2 : 1)) return false;
            template_site++;
        }
        return true;
    }
    // A changed phase and a changed reversal can name the same rotation.
    static IndexLists incidence(size_t count, const std::vector<Symbol>& ids, size_t n,
            const std::vector<Symbol>* phases = nullptr) {
        std::vector<std::vector<size_t>> lists(count);
        for(size_t j = 0; j < n; ++j) {
            auto bit = ids[j];
            if(bit != no_symbol) lists[bit].push_back(j);
            if(phases) {
                auto other = (*phases)[j];
                if(other != bit && other != no_symbol) lists[other].push_back(j);
            }
        }
        IndexLists out;
        out.offsets.reserve(count + 1);
        for(const auto& list : lists) out.push(list);
        return out;
    }

public:
    static std::unique_ptr<CompiledSymbols> compile(const FileBoundary& engine, const FileBoundary* target,
            const FileNoisePlan& noise, const QueryTask& task, const ObservationTemplate& observation,
            const SelectionChecks& selection) {
        using Kind = FileNoiseActions::Template;
        size_t columns = noise.actions.size();
        for(const auto& site : noise.actions.sites()) {
            if(site.channel == Kind::Two) columns -= 15 - 4;
            if(site.channel == Kind::One) columns -= 3 - 2;
        }
        size_t remaining = engine.plan->limits.max_table_bytes;
        auto reserve = [&](size_t count, size_t bytes) {
            if(count > remaining / bytes) return false;
            remaining -= count * bytes;
            return true;
        };
        auto decisions = engine.decision_frames.size();
        if(columns >= UINT32_MAX || decisions >= UINT32_MAX - columns ||
                !reserve(noise.categories.size(), sizeof(FaultMap::Site)) ||
                !reserve(columns + decisions, sizeof(uint32_t))) return {};

        auto out = std::make_unique<CompiledSymbols>();
        Readers readers;
        Rows protocol(engine, readers, out->protocol);
        if(observation.layout)
            protocol.boundary(out->sampling, engine.reference_networks.at("sampling")->reference->boundary);
        protocol.boundary(out->acceptance, engine.reference_networks.at("acceptance")->reference->boundary);
        if(!task.observables.empty()) {
            auto events = record_names(observation.rows);
            events.insert(events.end(), task.selection.begin(), task.selection.end());
            protocol.events(out->moments.events, engine.rows(events));
            auto row = readers.request(out->moments.signs, task.observables.size());
            for(const auto& [x, z] : task.observables) protocol.sign(row++, x, z);
        }
        std::optional<Rows> terminal;
        if(target) {
            terminal.emplace(*target, readers, out->target);
            terminal->boundary(out->fidelity, target->reference_networks.at("fidelity")->reference->boundary);
        }
        std::vector<Symbol> checks;
        protocol.events(checks, selection.rows);
        if(readers.width >= UINT32_MAX / 2 ||
                !reserve(readers.width - selection.rows.size(), sizeof(Symbol))) return {};

        // Pull the target masks back once through the shared endpoint map.
        // Each endpoint then contributes to both networks in the same pass.
        if(terminal && terminal->plan.continuation) {
            const auto& map = *terminal->plan.continuation;
            auto compose = [&](auto& dest, const auto& images, const auto& copied, size_t rotations) {
                for(size_t j = 0; j < dest.size(); j++) {
                    Bits delta;
                    if(j < images.size()) terminal->apply(delta, images[j].materialize());
                    if(j >= map.source_physical && j - map.source_physical < map.source_magic) {
                        auto slot = j - map.source_physical;
                        delta.flip(rotations + slot);
                        for(auto i : copied.at(map.target_physical + slot)) delta.flip(i);
                    }
                    delta.each([&](size_t i) { dest[j].push_back(i); });
                }
            };
            compose(protocol.x, map.x, terminal->x, terminal->reversal);
            compose(protocol.z, map.z, terminal->z, terminal->phase);
            terminal.reset();
        }
        protocol.finish();
        if(terminal) terminal->finish();
        FaultColumns builder(remaining);
        std::vector<Symbol> ids(readers.width);
        if(!columns_for(engine, target, noise, protocol, terminal, columns, out->faults, builder) ||
                !builder.finish(out->faults, ids, remaining)) return {};
        readers.bind(ids);
        out->checks.prepare(selection, checks);
        if(!reserve(out->checks.tests.capacity(), sizeof(SymbolChecks::Test)) ||
                !reserve(out->checks.ends.capacity(), sizeof(size_t))) return {};
        if(observation.layout) {
            const auto& parent = *engine.reference_networks.at("sampling");
            auto n = out->faults.symbols;
            out->changes.closed = incidence(n, out->sampling.events, parent.closed.size());
            out->changes.rotations = incidence(n, out->protocol.reversal, protocol.plan.magic.size(),
                    &out->protocol.phase);
            for(auto* lists : {&out->changes.closed, &out->changes.rotations})
                if(!reserve(lists->offsets.capacity() + lists->items.capacity(), sizeof(size_t))) return {};
        }
        // The budget includes column objects and vector capacity. The report
        // counts only the arithmetic payload, consistently with other plans.
        const auto& map = out->faults;
        out->payload_bytes = map.sites.size() * sizeof(FaultMap::Site) +
                (columns + decisions) * sizeof(uint32_t) + (readers.width - checks.size()) * sizeof(Symbol) +
                out->checks.tests.size() * sizeof(SymbolChecks::Test) + out->checks.ends.size() * sizeof(size_t);
        for(const auto& mask : map.masks) out->payload_bytes += mask.payload_bytes();
        if(observation.layout)
            out->payload_bytes += NetworkPayload::lists(out->changes.closed) + NetworkPayload::lists(out->changes.rotations);
        return out;
    }
};
} // namespace magic_native
