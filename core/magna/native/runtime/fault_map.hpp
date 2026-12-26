// Linear response of the shared symbols to categorical choices and decisions.
#pragma once
#include "../compile/plan.hpp"
#include <unordered_map>

namespace magic_native {
struct FaultMap {
    struct Site {
        uint32_t first;
        bool generators;
    };
    std::vector<Site> sites;
    std::vector<uint32_t> actions, decisions;
    std::vector<StoredBits> masks;
    std::optional<uint32_t> constant;
    size_t symbols = 0;

    void start(Bits& bits) const {
        bits.w.reserve((symbols + 63) / 64);
        bits.w.clear();
        if(constant) masks[*constant].xor_into(bits);
    }
    void fault(Bits& bits, size_t site, size_t choice) const {
        const auto& entry = sites[site];
        auto add = [&](size_t j) { masks[actions[entry.first + j]].xor_into(bits); };
        if(!entry.generators) return add(choice);
        // I,X,Y,Z in each base-four digit select neither, X, X+Z, Z.
        auto code = unsigned(choice + 1);
        code ^= (code >> 1) & 0b0101;
        while(code) {
            add(__builtin_ctz(code));
            code &= code - 1;
        }
    }
    void feedback(Bits& bits, size_t index) const { masks[decisions[index]].xor_into(bits); }
};

// Exact column interning and row partitioning. Only the compiled FaultMap and
// the readers' final symbol IDs survive. No probabilities or network state.
class FaultColumns {
    struct Hash {
        size_t operator()(const Bits& bits) const {
            uint64_t h = bits.w.size();
            for(auto word : bits.w) h = (h ^ word) * 0x9e3779b97f4a7c15ULL;
            return h ^ (h >> 32);
        }
    };
    std::unordered_map<Bits, uint32_t, Hash> dictionary;
    size_t scratch;
    bool insert(const Bits& bits, uint32_t& index) {
        auto [it, added] = dictionary.try_emplace(bits, uint32_t(dictionary.size()));
        index = it->second;
        if(!added) return true;
        auto cost = sizeof(Bits) + bits.w.size() * sizeof(uint64_t);
        if(cost > scratch) return false;
        scratch -= cost;
        return true;
    }

    // Split an equivalence class only on columns touching it. Class zero
    // contains the rows with no incidence. A split allocates one temporary
    // class per affected old class, even if all its members move together.
    size_t index_rows(std::vector<uint32_t>& symbols) const {
        const size_t width = symbols.size();
        struct Group { size_t count = 0; uint32_t child = 0; };
        std::vector<Group> groups(1, {width, 0});
        std::vector<uint32_t> unused, touched;
        for(const auto& column : dictionary) {
            column.first.each([&](size_t row) {
                auto old = symbols[row];
                if(!groups[old].child) {
                    uint32_t id;
                    if(unused.empty()) {
                        id = uint32_t(groups.size());
                        groups.emplace_back();
                    } else {
                        id = unused.back();
                        unused.pop_back();
                    }
                    groups[old].child = id;
                    touched.push_back(old);
                }
                --groups[old].count;
                symbols[row] = groups[old].child;
                ++groups[symbols[row]].count;
            });
            for(auto id : touched) {
                groups[id].child = 0;
                if(id && !groups[id].count) unused.push_back(id);
            }
            touched.clear();
        }
        // Assign the compact bits in order of first use.
        uint32_t count = 0;
        for(auto& id : symbols) {
            if(!id) id = UINT32_MAX;
            else {
                auto& label = groups[id].child;
                if(!label) label = ++count;
                id = label - 1;
            }
        }
        return count;
    }

public:
    explicit FaultColumns(size_t budget) : scratch(budget) {}
    // The constant is an always-selected input. Equal linear responses with
    // opposite fixed offsets must remain distinguishable.
    bool constant(FaultMap& map, const Bits& bits) {
        return bits.empty() || insert(bits, map.constant.emplace());
    }
    bool append(std::vector<uint32_t>& ids, const Bits& bits) {
        ids.emplace_back();
        return insert(bits, ids.back());
    }
    bool finish(FaultMap& out, std::vector<uint32_t>& ids, size_t& budget) const {
        if(dictionary.size() > budget / sizeof(StoredBits)) return false;
        budget -= dictionary.size() * sizeof(StoredBits);
        out.symbols = index_rows(ids);
        out.masks.resize(dictionary.size());
        Bits mask;
        for(const auto& entry : dictionary) {
            mask.w.clear();
            // Several rows can name the same bit. Set it exactly once.
            entry.first.each([&](size_t row) { mask.set(ids[row]); });
            auto& column = out.masks[entry.second];
            column = StoredBits(mask);
            if(column.payload_bytes() > budget) return false;
            budget -= column.payload_bytes();
        }
        return true;
    }
};
} // namespace magic_native
