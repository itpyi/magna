// Necessary constraints on the assignment and terminal history of a joint
// probability network. Selection and history are classical labels, never
// coherent alternatives.
#pragma once
#include "file_plans.hpp"
#include "affine_proposal.hpp"
namespace magic_native {
struct SelectionChecks {
    std::vector<Bits> rows;
    Bits expected;
    ReferenceRows flags;
    size_t first = 0;
    bool causal_prefix = false;
    std::vector<size_t> ends;

    // A Pauli translation of a future report proves there is a causal
    // prefix. Test this before opening the flags of a costly decomposition.
    static bool moves_report(const FileBoundary& engine, const FileControlMetadata& controls,
            const std::vector<Bits>& reports) {
        for(size_t j = 0; j + 1 < controls.callbacks.size(); j++)
            for(auto output : controls.callbacks[j].outputs)
                if(!parities(reports, engine.protocol_frames[output].x).empty()) return true;
        return false;
    }
    void prepare(const ReferenceNetwork& parent, const FileBoundary& engine, const FileControlMetadata& controls,
            const std::vector<Bits>& reports, const std::vector<Bits>& physical,
            const std::vector<int>& values, bool joint) {
        const auto& n = *parent.reference;
        if(joint) flags.labels = parent.coordinates(physical);
        // Pull the selection equations back through the open labels and
        // virtual sector. Eliminate every free path coordinate together
        // with all unresolved decisions before the first observation.
        std::vector<Bits> forms;
        Bits offset;
        for(size_t j = 0; j < values.size(); j++) {
            Bits form;
            int bit = values[j];
            auto add = [&](size_t index) {
                const auto& term = n.traced.clifford.boundary.at(index);
                form ^= term.first;
                bit ^= term.second;
            };
            if(joint)
                flags.labels[j].each([&](size_t k) {
                    add(k < parent.closed.size() ? n.boundary.keep.size() + k : k - parent.closed.size());
                });
            else add(j);
            if(bit) offset.set(j);
            forms.push_back(std::move(form));
        }
        size_t width = n.traced.clifford.n;
        std::vector<std::pair<size_t, size_t>> releases;
        // A decision cannot affect its own inputs. Earlier decisions whose
        // Pauli images move a record or a surviving phase end a causal group.
        for(size_t j = 0; j < controls.callbacks.size(); j++) {
            for(auto output : controls.callbacks[j].outputs) {
                const auto& frame = engine.protocol_frames[output];
                auto delta = parities(physical, frame.x);
                if(!delta.empty()) {
                    delta.each([&](size_t k) { forms[k].set(width); });
                    releases.emplace_back(j + 1, width++);
                }
                if(!joint) continue;
                bool phase = false;
                (frame.x | frame.z).each([&](size_t bit) {
                    if(bit < n.physical || bit >= n.physical + n.magic.size()) return;
                    auto i = bit - n.physical;
                    if(n.maps->bra_magic[i] != n.maps->ket_magic[i] || n.bra_offsets[i] != n.ket_offsets[i])
                        phase = true;
                });
                bool moves = phase || !parities(reports, frame.x).empty();
                if(moves && j + 1 < controls.callbacks.size()) causal_prefix = true;
                if(moves || !delta.empty()) first = j + 1;
            }
        }
        // Only dependencies are needed. Avoid constructing a kernel with
        // one vector for every free path variable.
        CausalKnowledge basis;
        std::vector<Bits> provenance;
        auto insert = [&](const Bits& form, Bits check) {
            std::vector<size_t> chain;
            bool inserted = basis.insert(form, 0, &chain).first;
            for(auto earlier : chain) check ^= provenance[earlier];
            if(inserted) provenance.push_back(std::move(check));
            else {
                if(check.parity_and(offset)) expected.set(rows.size());
                rows.push_back(xors(physical, check));
            }
        };
        for(size_t j = 0; j < forms.size(); j++) insert(forms[j], Bits::unit(j));
        // The frame now includes each resolved decision. Its unknown
        // increment is zero. Insert that equation once at the first cut
        // where it is known, and test only newly exposed checks there.
        ends.push_back(rows.size());
        for(auto [cut, bit] : releases) {
            if(cut == controls.callbacks.size()) break;
            ends.resize(cut + 1, rows.size());
            insert(Bits::unit(bit), {});
            ends.back() = rows.size();
        }
    }
    bool excludes(const Frame& frame, size_t cut = 0) const {
        if(cut >= ends.size()) return false;
        for(size_t j = cut ? ends[cut - 1] : 0; j < ends[cut]; j++)
            if(rows[j].parity_and(frame.x) != expected.bit(j)) return true;
        return false;
    }
    ReferenceBoundary selected(SamplingNetworkSession& session, const Frame& frame,
            const ReferenceRows& keep, const std::vector<int>& values) const {
        auto b = session.prepared.parent->project_coordinates(keep, flags, values, session.actual_closed(frame));
        const auto& prefix = session.committed.boundary;
        b.zero |= prefix.zero;
        b.events.insert(b.events.end(), prefix.events.begin(), prefix.events.end());
        b.outcomes.insert(b.outcomes.end(), prefix.outcomes.begin(), prefix.outcomes.end());
        return b;
    }
};
// Split the proposal between the selected envelope and its complement.
// Each branch has probability 1/2, so the reciprocal remains an integer.
// The boolean says whether the report came from the selected envelope.
inline std::pair<Bits, bool> draw_selection(Bits word, const std::vector<Bits>& selected,
        const std::vector<Bits>& extra, uint64_t seed, Integer& denominator) {
    Mt19937_64 rng(seed);
    for(const auto& col : selected)
        if(rng() & 1) word ^= col;
    if(extra.empty() || !(rng() & 1)) {
        denominator = denominator.shift(selected.size() + !extra.empty());
        return {std::move(word), true};
    }
    // Draw a uniformly random nonzero coset.
    Bits offset;
    while(offset.empty())
        for(const auto& col : extra)
            if(rng() & 1) offset ^= col;
    denominator = denominator.shift(selected.size() + extra.size() + 1) - denominator.shift(selected.size() + 1);
    return {word ^ offset, false};
}
inline Bits propose_selected(const Ket& selected, const Ket& full, uint64_t seed, Integer& denominator) {
    if(full.zero || selected.columns.size() > full.columns.size())
        throw std::logic_error("invalid conditional dimension");
    std::vector<Bits> extra;
    if(selected.columns.size() < full.columns.size()) {
        CausalKnowledge basis;
        for(const auto& col : selected.columns) basis.insert(col);
        for(const auto& col : full.columns)
            if(basis.insert(col).first) extra.push_back(col);
        if(extra.size() + selected.columns.size() != full.columns.size() ||
                !basis.reduce(selected.base ^ full.base).first.empty())
            throw std::logic_error("selection outside the unselected support");
    }
    return draw_selection(selected.base, selected.columns, extra, seed, denominator).first;
}

// A single Clifford probability term with no earlier observations. Eliminate
// the flag equations once. A draw supplies only the translated label origin
// (closed sector first) and the probability of one point of the joint support.
struct TerminalProjection {
    std::vector<Bits> checks, shifts, selected, extra;
    Bits required;
    size_t history_power, accepted_power;

    TerminalProjection(const std::vector<Bits>& columns, size_t closed, const ReferenceRows& reports,
            const ReferenceRows& flags, const std::vector<int>& outcomes) {
        std::vector<Bits> images, events;
        for(const auto& col : columns) {
            auto labels = col << closed;
            images.push_back(parities(reports.labels, labels));
            events.push_back(parities(flags.labels, labels));
        }
        Factor allowed(transpose(events, outcomes.size()), columns.size());
        checks = std::move(allowed.zeros);
        for(size_t j = 0; j < outcomes.size(); j++) {
            if(outcomes[j]) required.set(j);
            shifts.push_back(xors(images, allowed.solve(Bits::unit(j))));
        }
        // Span the selected reports first, then extend to the unselected
        // space in the same column order as the per-draw projection.
        CausalKnowledge basis;
        for(const auto& axis : allowed.kernel) {
            auto image = xors(images, axis);
            if(basis.insert(image).first) selected.push_back(std::move(image));
        }
        for(const auto& image : images)
            if(basis.insert(image).first) extra.push_back(image);
        // Each report has 2^(domain dimension - image rank) preimages.
        history_power = columns.size() - selected.size() - extra.size();
        accepted_power = allowed.kernel.size() - selected.size();
    }
    size_t payload_bytes() const {
        return NetworkPayload::rows(checks) + NetworkPayload::rows(shifts) + NetworkPayload::rows(selected) +
                NetworkPayload::rows(extra) + NetworkPayload::bits(required) + 2 * sizeof(size_t);
    }
};
} // namespace magic_native
