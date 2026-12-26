// Necessary linear conditions for postselection on an incomplete draw.
#pragma once
#include "observation.hpp"
namespace magic_native {
struct SelectionChecks {
    std::vector<Bits> rows;
    Bits expected;
    std::vector<size_t> ends;

    SelectionChecks() = default;
    SelectionChecks(const ReferenceNetwork& parent, const std::vector<Frame>& decisions,
            const ObservationTemplate& schedule) {
        // Selection caps precede sector and history caps in the acceptance
        // network. Leave every path variable free, including unknown reports.
        const auto& n = *parent.reference;
        const auto count = parent.selection.size();
        std::vector<Bits> physical(n.boundary.events.begin(), n.boundary.events.begin() + count);
        std::vector<std::pair<Bits, int>> forms;
        for(size_t j = 0; j < count; j++) {
            auto [form, bit] = n.traced.clifford.boundary.at(n.boundary.keep.size() + j);
            forms.emplace_back(std::move(form), bit ^ parent.selection[j]);
        }
        // Each unresolved decision can still translate the reported flags.
        // Give it an independent column until its actual frame is known.
        size_t width = n.traced.clifford.n;
        std::vector<std::pair<size_t, size_t>> releases;
        size_t first_cut = 0;
        for(size_t j = 0; j < schedule.requests.size(); j++) {
            for(auto output : schedule.requests[j].decision_columns) {
                const auto& frame = decisions.at(output);
                // A Pauli shift only translates future reports. A changed
                // rotation can change which proposal prefixes have support,
                // so keep that decision if a later proposal may need it.
                if(schedule.proposals > 1 && j + 1 < schedule.proposal_end &&
                        (frame.x.size() > n.physical || frame.z.size() > n.physical))
                    first_cut = j + 1;
                auto delta = parities(physical, frame.x);
                if(delta.empty()) continue;
                delta.each([&](size_t k) { forms[k].first.set(width); });
                releases.emplace_back(j + 1, width++);
            }
        }
        // Apply the same elimination to the physical masks. Each dependent
        // row leaves a parity check on the frame, independent of all free bits.
        CausalKnowledge basis;
        std::vector<Bits> masks;
        auto insert = [&](const Bits& form, int bit, Bits mask) {
            std::vector<size_t> chain;
            auto [independent, value] = basis.insert(form, bit, &chain);
            for(auto i : chain) mask ^= masks[i];
            if(independent) masks.push_back(std::move(mask));
            else if(value || !mask.empty()) {
                if(value) expected.set(rows.size());
                rows.push_back(std::move(mask));
            }
        };
        for(size_t j = 0; j < count; j++) insert(forms[j].first, forms[j].second, std::move(physical[j]));
        ends.push_back(rows.size());
        // After each callback its translation is in the frame, so its
        // remaining unknown increment is zero. Only test new dependencies.
        for(auto [cut, bit] : releases) {
            if(cut == schedule.requests.size()) break;
            ends.resize(cut + 1, rows.size());
            insert(Bits::unit(bit), 0, {});
            ends.back() = rows.size();
        }
        // Earlier checks remain valid at the first safe stopping point.
        if(ends.size() <= first_cut) ends.resize(first_cut + 1, rows.size());
        std::fill_n(ends.begin(), first_cut, 0);
    }
    bool excludes(const Frame& frame, size_t cut, std::optional<size_t> offset = {}) const {
        if(cut >= ends.size()) return false;
        for(size_t j = cut ? ends[cut - 1] : 0; j < ends[cut]; j++)
            if((offset ? frame.x.bit(*offset + j) : rows[j].parity_and(frame.x)) != expected.bit(j)) return true;
        return false;
    }
};
} // namespace magic_native
