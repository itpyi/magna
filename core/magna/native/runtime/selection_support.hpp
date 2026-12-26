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
    bool can_exclude_after(size_t cut) const {
        return cut < ends.size() && ends[cut] < rows.size();
    }
    bool excludes(const Frame& frame, size_t cut) const {
        if(cut >= ends.size()) return false;
        for(size_t j = cut ? ends[cut - 1] : 0; j < ends[cut]; j++)
            if(rows[j].parity_and(frame.x) != expected.bit(j)) return true;
        return false;
    }
};

// Group checks by their release cut, then by the word of the assignment.
// Opposite expectations on an aliased bit make that cut impossible.
struct SymbolChecks {
    struct Test {
        size_t word;
        uint64_t mask, expected;
    };
    std::vector<Test> tests;
    std::vector<size_t> ends;
    size_t impossible = SIZE_MAX;

    void prepare(const SelectionChecks& selection, const std::vector<Symbol>& ids) {
        size_t j = 0;
        for(auto end : selection.ends) {
            std::map<size_t, Test> words;
            for(; j < end; ++j) {
                auto bit = ids[j];
                bool expected = selection.expected.bit(j);
                if(bit == no_symbol) {
                    if(expected) impossible = std::min(impossible, ends.size());
                    continue;
                }
                auto index = bit / 64;
                auto& word = words.try_emplace(index, Test{index, 0, 0}).first->second;
                auto mask = uint64_t(1) << (bit % 64);
                if((word.mask & mask) && bool(word.expected & mask) != expected)
                    impossible = std::min(impossible, ends.size());
                word.mask |= mask;
                if(expected) word.expected |= mask;
            }
            for(const auto& entry : words) tests.push_back(entry.second);
            ends.push_back(tests.size());
        }
    }
    bool can_exclude_after(size_t cut) const {
        return (cut < impossible && impossible != SIZE_MAX) || (cut < ends.size() && ends[cut] < tests.size());
    }
    bool excludes(const Bits& bits, size_t cut) const {
        if(cut >= impossible) return true;
        if(cut >= ends.size()) return false;
        for(size_t j = cut ? ends[cut - 1] : 0; j < ends[cut]; ++j) {
            const auto& test = tests[j];
            auto value = test.word < bits.w.size() ? bits.w[test.word] : 0;
            if((value & test.mask) != test.expected) return true;
        }
        return false;
    }
};
} // namespace magic_native
