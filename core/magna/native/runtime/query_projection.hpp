// Packed changes to the linear inputs of CPU queries, indexed by noise site
// and by returned feedback bit. Histories and exact contractions stay dynamic.
#pragma once
#include "file_plans.hpp"
#include "selection_support.hpp"
namespace magic_native {
struct ProjectedNoise {
    uint64_t seed;
    Bits bits;
    NoiseCounts counts;
};
struct QueryProjection {
    QueryOffsets sampling, acceptance, fidelity;
    std::vector<QueryOffsets> moments;
    std::optional<ReferenceHistoryLayout> layout;
    size_t checks = 0, width = 0, payload_bytes = 0;
    Bits constant;
    std::vector<StoredBits> actions, decisions;
    struct Site {
        size_t first;
        bool generators;
    };
    std::vector<Site> sites;

    // Temporary transpose of the parity masks on one extended Pauli frame.
    // Only the composed columns survive preparation.
    struct Rows {
        std::vector<std::vector<size_t>> x, z;
        size_t& width;
        const Plan& plan;
        Rows(const FileBoundary& engine, size_t& width)
            : width(width), plan(engine.plan->compiled.plan) {
            x.resize(plan.physical + plan.magic.size());
            z.resize(x.size());
        }
        size_t append(const std::vector<Bits>& masks) {
            auto start = width;
            for(const auto& mask : masks) {
                mask.each([&](size_t bit) { x.at(bit).push_back(width); });
                width++;
            }
            return start;
        }
        QueryOffsets rotations() {
            QueryOffsets out;
            out.reversal = width;
            width += plan.magic.size();
            out.phase = width;
            width += plan.magic.size();
            for(size_t j = 0; j < plan.magic.size(); j++) {
                x[plan.physical + j].push_back(out.reversal + j);
                z[plan.physical + j].push_back(out.phase + j);
            }
            return out;
        }
        size_t sign(const Bits& a, const Bits& b) {
            a.each([&](size_t bit) { z.at(bit).push_back(width); });
            b.each([&](size_t bit) { x.at(bit).push_back(width); });
            return width++;
        }
        void boundary(QueryOffsets& out, const BoundarySpec& b) {
            out.events = append(b.events);
            out.keep = append(b.keep);
            out.sign = sign(b.x, b.z);
        }
        void apply(Bits& bits, const Frame& frame) const {
            frame.x.each([&](size_t bit) {
                for(auto j : x.at(bit)) bits.flip(j);
            });
            frame.z.each([&](size_t bit) {
                for(auto j : z.at(bit)) bits.flip(j);
            });
        }
    };

    // The projection is optional. Stop building as soon as the table no
    // longer fits and let the caller keep the original frame transport.
    bool build(const FileBoundary& engine, const FileBoundary* target, const FileNoisePlan& noise,
            const QueryTask& task, const ObservationTemplate& observation, const SelectionChecks& selection) {
        // Reserve the column storage once. A two-wire channel has four
        // generators for 15 alternatives and a one-wire channel has two for three.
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
        // Conservatively allow for the column objects as well as their
        // arithmetic payload. The resource report counts only the latter.
        if(!reserve(noise.categories.size(), sizeof(Site)) || !reserve(columns, sizeof(StoredBits)) ||
                !reserve(engine.decision_frames.size(), sizeof(StoredBits)) ||
                !reserve(task.observables.size(), sizeof(QueryOffsets))) return false;
        payload_bytes = noise.categories.size() * sizeof(Site);
        auto store = [&](auto& table, const Bits& bits) {
            auto bytes = table.emplace_back(bits).payload_bytes();
            if(!reserve(1, bytes)) return false;
            payload_bytes += bytes;
            return true;
        };
        Rows protocol(engine, width);
        if(observation.layout) {
            const auto& parent = *engine.reference_networks.at("sampling");
            // Closed shifts come first, so every prefix can synchronize by
            // label. The observed values themselves stay in the live session.
            protocol.boundary(sampling, parent.reference->boundary);
        }
        acceptance = protocol.rotations();
        sampling.reversal = acceptance.reversal;
        sampling.phase = acceptance.phase;
        protocol.boundary(acceptance, engine.reference_networks.at("acceptance")->reference->boundary);
        if(!task.observables.empty()) {
            moments.reserve(task.observables.size());
            auto events = record_names(observation.rows);
            events.insert(events.end(), task.selection.begin(), task.selection.end());
            auto start = protocol.append(engine.rows(events));
            for(const auto& [x, z] : task.observables) {
                auto query = acceptance;
                query.events = start;
                query.sign = protocol.sign(x, z);
                moments.push_back(query);
            }
        }
        std::optional<Rows> terminal;
        if(target) {
            terminal.emplace(*target, width);
            fidelity = terminal->rotations();
            terminal->boundary(fidelity, target->reference_networks.at("fidelity")->reference->boundary);
        }
        // These rows are combinations of acceptance events. Keep each one
        // with its own expected bit and release cut, even if dependent.
        checks = protocol.append(selection.rows);
        // Pull the target masks back once through the shared endpoint map.
        // Each endpoint then contributes to both networks in the same pass.
        if(terminal && terminal->plan.continuation) {
            const auto& map = *terminal->plan.continuation;
            auto compose = [&](auto& dest, const auto& images, const auto& copied) {
                for(size_t j = 0; j < dest.size(); j++) {
                    Bits delta;
                    if(j < images.size()) terminal->apply(delta, images[j].materialize());
                    if(j >= map.source_physical && j - map.source_physical < map.source_magic)
                        for(auto i : copied.at(map.target_physical + (j - map.source_physical))) delta.flip(i);
                    delta.each([&](size_t i) { dest[j].push_back(i); });
                }
            };
            compose(protocol.x, map.x, terminal->x);
            compose(protocol.z, map.z, terminal->z);
            terminal.reset();
        }
        auto project = [&](const Frame& frame, auto independent) {
            Bits bits;
            protocol.apply(bits, frame);
            if(terminal) terminal->apply(bits, independent());
            return bits;
        };
        constant = project(engine.feedback_constant, [&]() -> const Frame& { return target->feedback_constant; });
        if(!reserve(constant.w.capacity(), sizeof(uint64_t))) return false;
        payload_bytes += NetworkPayload::bits(constant);
        decisions.reserve(engine.decision_frames.size());
        for(size_t j = 0; j < engine.decision_frames.size(); j++) {
            auto delta = project(engine.decision_frames[j],
                    [&]() -> const Frame& { return target->decision_frames.at(j); });
            if(!store(decisions, delta)) return false;
        }
        // A template site needs only its independent Pauli generators.
        // Explicit correlated alternatives retain their own columns.
        sites.reserve(noise.categories.size());
        actions.reserve(columns);
        Bits bits;
        Frame scratch;
        auto append = [&]() {
            if(!store(actions, bits)) return false;
            bits.w.clear();
            return true;
        };
        size_t template_site = 0;
        for(size_t i = 0; i < noise.categories.size(); i++) {
            auto start = noise.offsets[i];
            if(noise.actions.custom(start)) {
                sites.push_back({actions.size(), false});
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
            sites.push_back({actions.size(), multi});
            if(multi) {
                // The low base-four digit addresses the last wire.
                if(kind == Kind::Two && (!column(1, 1) || !column(1, 2))) return false;
                if(!column(0, 1) || !column(0, 2)) return false;
            } else if(!column(0, kind == Kind::Y ? 3 : kind == Kind::Z ? 2 : 1)) return false;
            template_site++;
        }
        if(observation.layout) {
            layout.emplace(*engine.reference_networks.at("sampling"), true);
            for(const auto& row : observation.coordinates.labels) layout->append(row);
            layout->finish();
        }
        return true;
    }
    void xor_action(Bits& bits, size_t site, size_t choice) const {
        auto add = [&](size_t j) { actions[j].xor_into(bits); };
        const auto& entry = sites[site];
        if(!entry.generators) return add(entry.first + choice);
        // Each I,X,Y,Z digit becomes a two-bit mask on X,Z generators.
        auto code = unsigned(choice + 1);
        code ^= (code >> 1) & 0b0101;
        while(code) {
            add(entry.first + __builtin_ctz(code));
            code &= code - 1;
        }
    }
    void draw(const FileNoisePlan& noise, uint64_t seed, ProjectedNoise& out) const {
        out.seed = seed;
        out.bits = constant;
        out.bits.w.reserve((width + 63) / 64);
        out.counts = sample_categories(noise, seed, true, [&](size_t site, int64_t choice) {
            xor_action(out.bits, site, size_t(choice));
        });
    }
    void feedback(Bits& bits, size_t index) const { decisions[index].xor_into(bits); }
};
} // namespace magic_native
