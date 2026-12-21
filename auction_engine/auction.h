#pragma once
#include "battle_rng.h"

#include <array>
#include <cstdint>
#include <optional>

#include <vector>
#include <stdexcept>

namespace auction {

constexpr int width = 10;
constexpr int height = 25;
constexpr int cells = width * height;
constexpr int role_count = 7;
constexpr int kit_count = 12;
constexpr int seats = 4;
constexpr int max_tools = 8;
constexpr int quality = 1, shape = 2, value = 4, category = 8, identity = 16, full = 31;

constexpr std::array units{category, category | quality, category | shape, identity, quality, shape, value};
// The order of units matches the reference's lexicographically sorted evidence tuples.

enum Role { survey, followup, spectrum, counter, category_scan, random_role, observer };

enum Target { all_items, largest, top, by_category, by_quality, by_area };

struct Item {
    std::int32_t quality, category, width, height, value;
    int area() const { return width * height; }
};

struct Tool {
    std::int32_t fields, count, target, filter, fee, label;
};

struct CluePrior {
    double value;
    double area;
};

struct ValuationFacts {
    double prior_value = 0;
    double prior_area = 0;
    std::int64_t known_value = 0;
    int known_prices = 0;
    int known_cells = 0;
    std::array<int, 6> quality_counts{};
    int outlines = 0;
    int identities = 0;
    int count = 0;
};

struct Settings {
    std::vector<Item> items;
    std::vector<double> item_cdf, threshold_cdf, roles, kits;
    std::vector<int> thresholds, tool_counts, ratios;
    std::vector<Tool> tools;
    std::vector<std::array<int, 2>> cards;
    // Sorted candidate lists keyed only by the visible dimensions of an item.
    std::vector<std::vector<Item>> candidates;
    bool shuffle;
    int entry_fee, max_bid;

    static int key(int dimension, int q, int c) {
        return (dimension * 7 + q + 1) * 7 + c + 1;
    }

    void index_catalog() {
        candidates.resize((cells + 1) * 7 * 7);
        auto by_price = items;
        std::sort(by_price.begin(), by_price.end(), [](const Item &a, const Item &b) {
            return a.value < b.value;
        });
        for (const auto &item : by_price) {
            for (int dim : {0, (item.height - 1) * width + item.width})
                for (int q : {-1, item.quality})
                    for (int cat : {-1, item.category})
                        candidates[key(dim, q, cat)].push_back(item);
        }
    }
};

struct Items {
    std::array<std::uint16_t, cells> ids{};
    int size = 0;

    void add(int id) { ids[size++] = static_cast<std::uint16_t>(id); }
    auto begin() const { return ids.begin(); }
    auto end() const { return ids.begin() + size; }
    int operator[](int i) const { return ids[i]; }
};

Items sample(Items pool, int count, BattleRandom &rng) {
    const int n = pool.size;
    count = std::min(count, n);
    Items result;
    int set_size = 21;
    if (count > 5) {
        int power = 4;
        while (power < 3 * count) power *= 4;
        set_size += power;
    }
    if (n <= set_size) {
        for (int i = 0; i < count; ++i) {
            const int picked = rng.below(n - i);
            result.add(pool[picked]);
            pool.ids[picked] = pool.ids[n - i - 1];
        }
    } else {
        for (int i = 0; i < count; ++i) {
            int id;
            do {
                id = pool[rng.below(n)];
            } while (std::find(result.begin(), result.end(), id) != result.end());
            result.add(id);
        }
    }
    return result;
}

struct Warehouse {
    Items lot;
    Items every;
    std::array<int, cells> positions{};
    int threshold = 0;
    int area = 0;
    int largest_area = 0;
    std::int64_t value = 0;
    std::array<std::uint8_t, cells> anchors{};

    bool place(const Settings &cfg) {
        std::array<unsigned, height> rows{};

        for (int i = 0; i < lot.size; ++i) {
            const auto &item = cfg.items[lot[i]];
            const unsigned columns = (1U << (width + 1 - item.width)) - 1;
            bool placed = false;
            for (int y = 0; y <= height - item.height; ++y) {
                unsigned occupancy = 0;
                for (int row = y; row < y + item.height; ++row) occupancy |= rows[row];
                unsigned blocked = occupancy;
                for (int offset = 1; offset < item.width; ++offset) blocked |= occupancy >> offset;
                const unsigned free = columns & ~blocked;
                if (!free) continue;
                const int x = std::countr_zero(free);
                anchors[i] = y * width + x;
                const unsigned mask = ((1U << item.width) - 1) << x;
                for (int row = y; row < y + item.height; ++row) rows[row] |= mask;
                positions[i] = y * width + x;
                placed = true;
                break;
            }
            if (!placed) return false;
        }

        return true;
    }

    bool draw(const Settings &cfg, BattleRandom &rng) {
        threshold = cfg.thresholds[rng.weighted(cfg.threshold_cdf.data(), cfg.thresholds.size())];
        const int target = threshold;
        for (int attempt = 0; attempt < 100; ++attempt) {
            lot.size = area = largest_area = 0;
            value = 0;
            while (area < target) {
                const int count = std::min(32, target - area);
                for (int i = 0; i < count; ++i) {
                    if (area >= target) {
                        rng.random();  // The reference draws the whole block before consuming it.
                        continue;
                    }
                    const int id = rng.weighted(cfg.item_cdf.data(), cfg.items.size());
                    const auto &item = cfg.items[id];
                    lot.add(id);
                    area += item.area();
                    largest_area = std::max(largest_area, item.area());
                    value += item.value;
                }
            }
            if (cfg.shuffle) {
                for (int i = lot.size - 1; i > 0; --i) std::swap(lot.ids[i], lot.ids[rng.below(i + 1)]);
            }
            if (place(cfg)) {
                for (int i = 0; i < lot.size; ++i) every.add(i);
                return true;
            }
        }
        return false;
    }
};

using Evidence = std::array<std::uint8_t, cells>;
using Snapshots = std::array<Evidence, seats>;
using Bids = std::array<std::int64_t, seats>;

struct Seat {
    int role, kit;
    int fees = 0;
    unsigned used = 0;
    unsigned scans = 0;
    bool count_known = false;
    bool active = true;
    bool left = false;
    Items discovered;
    unsigned knowledge_version = 0;
    Items first_samples;
    std::array<std::int64_t, max_tools> readings{};
    Evidence known{};
    Evidence evidence{};
    Evidence seen_markers{};
    std::array<int, 5> tool_history{};
    // Settlement only. One nibble per round: absent, skipped, or slot + 2.
    std::int64_t tool_choices = 0;
    std::array<int, 3> fortune{};
};

using Loadout = std::array<std::array<int, 2>, seats>;
using ItemRow = std::array<std::int64_t, 14>;

// The flat integer layout is unpacked by auction_engine.__init__.py. No pointers
// to game state cross the NumPy boundary.
struct Extra {
    std::int64_t minimum, floor;
    std::int64_t cards[2][3], players[seats][2], tools[5][seats], bids[5][seats];
    std::int64_t prices[max_tools], used[max_tools], fortune[3];
};

struct Result {
    std::int64_t area, count, value, winner, price, rounds, red, max_item, top3, sum_squares;
    std::int64_t fees[seats], roles[seats], kits[seats], bids[seats], tool_choices[seats];
};

enum ClueSource { public_event, role_event, observer_event, tool_event };
using ClueHandler = std::function<void(int, int, int, int, const Items &, std::int64_t)>;
struct Settlement {
    bool done;
    int winner;
    std::int64_t price;
};

class Game {
    const Settings &cfg;
    BattleRandom rng;
    ClueHandler on_clue;
    Warehouse warehouse;
    std::array<Seat, seats> players;
    Bids previous{};
    std::array<Bids, 5> history{};
    std::array<int, 2> public_groups{}, public_ids{};
    std::array<int, 2> public_readings{};
    std::optional<BattleRandom> marker_rng;
    Evidence markers{};  // one-based position, only exposed to seats that saw the point
    bool instruments = true;

    int round = 1;
    bool public_count = false;
    bool public_area = false;

    const Item &item(int i) const { return cfg.items[warehouse.lot[i]]; }

    template <class Predicate>
    Items select(Predicate matches) const {
        Items result;
        for (int id : warehouse.every) if (matches(id)) result.add(id);
        return result;
    }

    Items strongest(const Seat *unknown_to = nullptr) const {
        Items result;
        int best = -1;
        for (int id : warehouse.every) {
            if (unknown_to && unknown_to->known[id]) continue;
            const auto rank = item(id).quality;
            if (rank > best) {
                result.size = 0;
                best = rank;
            }
            if (rank == best) result.add(id);
        }
        return result;
    }

    void clue(int source, int index, int code, int fields, const Items &ids = {}, std::int64_t reading = 0) {
        if (on_clue) on_clue(source, index, code, fields, ids, reading);
    }

    void reveal_one(Seat &seat, int id, int fields, unsigned evidence) {
        if (!seat.known[id]) seat.discovered.add(id);
        if ((seat.known[id] & fields) != fields) ++seat.knowledge_version;
        seat.known[id] |= fields;
        seat.evidence[id] |= evidence;
        if (!(fields & shape) && (fields & (quality | value))) {
            if (!markers[id]) {
                if (!marker_rng) marker_rng.emplace(rng.peek64() ^ 0xA76C26D4);
                const auto &entry = item(id);
                const int offset = marker_rng->below(entry.area());
                markers[id] = 1 + warehouse.anchors[id] + offset % entry.width + offset / entry.width * width;
            }
            seat.seen_markers[id] = markers[id];
        }
    }

    void reveal(Seat &seat, const Items &items, int fields) {
        const int evidence_fields = fields == full ? identity : fields;
        unsigned evidence = 0;
        for (unsigned i = 0; i < units.size(); ++i) {
            if (evidence_fields == units[i]
                || (evidence_fields == (quality | shape) && (units[i] == quality || units[i] == shape))) {
                evidence |= 1U << i;
            }
        }
        for (int id : items) reveal_one(seat, id, fields, evidence);
    }

    void public_clue() {
        const int choice = rng.below(cfg.cards.size());
        const auto [kind, rank] = cfg.cards[choice];
        const int slot = round / 2;
        public_ids[slot] = choice + 1;
        // Preserve the original dense group indices for targeted statistics.
        public_groups[slot] = rank < 0 ? 18 + choice + 1 : 1 + rank + kind * 6;
        public_count |= rank < 0 && kind == 0;
        public_area |= rank < 0 && kind == 1;
        const auto group = rank < 0 ? warehouse.every : select([&](int i) { return item(i).quality == rank; });
        public_readings[slot] = statistic(group, kind);
        // Live rooms render the card from its one-based index in effects.PUBLIC_CARDS.
        clue(public_event, -1, choice + 1, 0, {}, public_readings[slot]);
    }

    std::int64_t statistic(const Items &group, int kind) const {
        if (kind == 0) return group.size;
        std::int64_t total = 0;
        for (int i : group) total += kind == 1 ? item(i).area() : item(i).value;
        if (kind == 2) return group.size ? total / group.size : -1;
        return total;
    }

    void copy_evidence(int index, const Snapshots &snapshot) {
        auto &seat = players[index];
        Items eligible;
        Evidence options{};
        for (int id : warehouse.every) {
            for (int other = 0; other < seats; ++other) {
                if (other != index) options[id] |= snapshot[other][id];
            }
            for (unsigned k = 0; k < units.size(); ++k) {
                if (seat.known[id] & units[k]) options[id] &= ~(1U << k);
            }
            if (options[id]) eligible.add(id);
        }
        const auto copied = sample(eligible, 3, rng);
        std::int64_t kinds = 0;
        int offset_bits = 0;
        for (int id : copied) {
            auto choices = options[id];
            int offset = rng.below(std::popcount(choices));
            while (offset-- > 0) choices &= choices - 1;
            int kind = std::countr_zero(choices);
            kinds |= std::int64_t(kind) << offset_bits;
            offset_bits += 3;
            reveal_one(seat, id, units[kind] == identity ? full : units[kind], 1U << kind);
        }
        clue(observer_event, index, 0, 0, copied, kinds);
    }

    void role_clue(int index, const Snapshots &snapshot, bool can_copy) {
        auto &seat = players[index];
        const auto unknown = [&] { return select([&](int i) { return !seat.known[i]; }); };
        auto report = [&](const Items &ids, int fields, int code = 0, std::int64_t reading = 0) {
            reveal(seat, ids, fields);
            clue(role_event, index, code, fields, ids, reading);
        };
        switch (seat.role) {
        case survey:
            if (round == 1) report(sample(warehouse.every, 5, rng), quality | shape);
            else report(sample(unknown(), 2, rng), quality);
            break;
        case followup:
            if (round == 1) {
                seat.first_samples = sample(warehouse.every, 8, rng);
                report(seat.first_samples, shape);
            } else if (round == 3) report(seat.first_samples, full);
            break;
        case spectrum:
            if (round == 5) {
                seat.count_known = true;
                report(warehouse.every, quality, 0, warehouse.lot.size);
            }
            break;
        case counter:
            if (round == 1 && on_clue) {
                clue(role_event, index, 0, 0, {}, select([&](int id) { return item(id).quality >= 3; }).size);
            }
            break;
        case category_scan:
            if (round <= 3) {
                const unsigned remaining = 0x3fU & ~seat.scans;
                int offset = rng.below(std::popcount(remaining));
                unsigned available = remaining;
                while (offset-- > 0) available &= available - 1;
                const int chosen = std::countr_zero(available);
                seat.scans |= 1U << chosen;
                report(select([&](int id) { return item(id).category == chosen; }), category | shape, chosen);
            } else if (round == 5) {
                Items group;
                for (int id : seat.discovered) if (seat.known[id] & quality) group.add(id);
                report(group, shape);
            }
            break;
        case random_role:
            if (round % 2) {
                const int choice = rng.below(100) / 17;
                seat.fortune[round / 2] = choice + 1;
                if (!choice) {
                    seat.count_known = true;
                    clue(role_event, index, choice, 0, {}, warehouse.lot.size);
                } else {
                    constexpr int counts[] = {0, 1, 3, 6, 6, 1};
                    constexpr int fields[] = {0, shape, full, quality, shape, value};
                    const auto pool = choice == 1 || choice == 5 ? strongest() : warehouse.every;
                    const auto ids = sample(pool, counts[choice], rng);
                    report(ids, fields[choice], choice, choice == 5 ? item(ids[0]).value : 0);
                }
            }
            break;
        case observer:
            report(sample(unknown(), 4, rng), shape);
            if (can_copy) copy_evidence(index, snapshot);
            break;
        }
    }

    void use_tool(int index, int slot) {
        auto &seat = players[index];
        const auto &tool = cfg.tools[seat.kit * max_tools + slot];
        seat.used |= 1U << slot;
        seat.fees += tool.fee;
        seat.tool_history[round - 1] = tool.label;

        Items pool;
        switch (tool.target) {
        case all_items: pool = warehouse.every; break;
        case largest: pool = select([&](int i) { return item(i).area() == warehouse.largest_area; }); break;
        case top: pool = strongest(&seat); break;
        case by_category: pool = select([&](int i) { return item(i).category == tool.filter; }); break;
        case by_quality: pool = select([&](int i) { return item(i).quality == tool.filter; }); break;
        case by_area: pool = select([&](int i) { return item(i).area() == tool.filter; }); break;
        }
        if (!tool.count) {
            seat.readings[slot] = statistic(pool, tool.fields);
            clue(tool_event, index, slot, 0, {}, seat.readings[slot]);
            return;
        }
        const auto ids = sample(pool, tool.count, rng);
        const int fields = tool.fields | (tool.target == by_category ? category : 0);
        reveal(seat, ids, fields);
        clue(tool_event, index, slot, fields, ids);
    }

public:
    Game(const Settings &settings, std::uint64_t seed, std::uint64_t loadout_seed, const Loadout *fixed = nullptr)
        : cfg(settings), rng(seed) {
        if (!warehouse.draw(cfg, rng)) throw std::runtime_error("Warehouse did not fit");
        BattleRandom loadout(loadout_seed);
        for (int i = 0; i < seats; ++i) {
            auto &seat = players[i];
            seat.role = fixed ? (*fixed)[i][0] : loadout.weighted(cfg.roles.data(), role_count);
            seat.kit = fixed ? (*fixed)[i][1] : loadout.weighted(cfg.kits.data(), kit_count);
        }
        open_round();
    }

    Game(const Settings &settings, BattleRandom random, const std::vector<int> &lot,
         const std::array<std::array<int, 2>, seats> &loadout, ClueHandler handler)
        : cfg(settings), rng(std::move(random)), on_clue(std::move(handler)) {
        if (lot.empty() || lot.size() > cells) throw std::invalid_argument("invalid warehouse size");
        for (int id : lot) {
            const auto &entry = cfg.items.at(id);
            warehouse.every.add(warehouse.lot.size);
            warehouse.lot.add(id);
            warehouse.area += entry.area();
            warehouse.value += entry.value;
            warehouse.largest_area = std::max(warehouse.largest_area, entry.area());
        }
        for (int i = 0; i < seats; ++i) {
            players[i].role = loadout[i][0];
            players[i].kit = loadout[i][1];
            if (players[i].role < 0 || players[i].role >= role_count ||
                players[i].kit < 0 || players[i].kit >= kit_count) throw std::invalid_argument("invalid loadout");
        }
    }

    void leave(int index) { players.at(index).left = true; }
    bool legal_bid(int index, std::int64_t amount) const {
        return amount == 0 || (amount >= minimum(index) && amount <= cfg.max_bid);
    }
    bool active(int index) const { return players.at(index).active; }
    int turn() const { return round; }
    std::int64_t minimum(int i) const { return round == 6 ? previous.at(i) : 1; }
    std::int64_t lot_value() const { return warehouse.value; }
    int lot_area() const { return warehouse.area; }
    int tool_count(int index) const { return cfg.tool_counts[players[index].kit]; }
    const Tool &tool_at(int index, int slot) const { return cfg.tools[players[index].kit * max_tools + slot]; }
    const Bids &last_bids() const { return previous; }
    const Bids &bids_in_round(int number) const { return history[number - 1]; }
    std::int64_t bid_limit() const { return cfg.max_bid; }
    double jitter(double low, double high) { return rng.uniform(low, high); }

    void instrument(int index, int slot) {
        if (slot < 0 || !valid(index, slot + 1) || !instruments)
            throw std::invalid_argument("invalid instrument");
        use_tool(index, slot);
    }

    void open_round() {
        instruments = round <= 5;
        if (!instruments) return;
        if (round == 1 || round == 3) public_clue();
        Snapshots snapshot;
        for (int i = 0; i < seats; ++i) snapshot[i] = players[i].evidence;
        auto high = *std::max_element(previous.begin(), previous.end());
        for (int i = 0; i < seats; ++i) {
            if (players[i].active) role_clue(i, snapshot, previous[i] != high);
        }
    }

    bool valid(int i, std::int64_t action) const {
        const auto &seat = players[i];
        if (action == 0) return true;
        if (!seat.active || action < 0) return false;
        if (instruments) return action <= cfg.tool_counts[seat.kit] && !(seat.used & (1U << (action - 1)));
        return legal_bid(i, action);
    }

    bool step(const std::int64_t *actions, std::int64_t *reward, Result *result = nullptr) {
        if (instruments) {
            for (int i = 0; i < seats; ++i) {
                if (players[i].active)
                    players[i].tool_choices |= (actions[i] + 1) << (4 * (round - 1));
                if (actions[i]) use_tool(i, actions[i] - 1);
            }
            instruments = false;
            return false;
        }
        const auto outcome = resolve(actions, reward, result);
        if (!outcome.done) open_round();
        return outcome.done;
    }

    Settlement resolve(const std::int64_t *actions, std::int64_t *reward, Result *result = nullptr) {
        std::copy_n(actions, seats, previous.begin());
        auto sorted = previous;
        std::sort(sorted.rbegin(), sorted.rend());
        const auto high = sorted[0];
        const int n = round <= 4 ? cfg.ratios[2 * (round - 1)] : 1;
        const int d = round <= 4 ? cfg.ratios[2 * (round - 1) + 1] : 1;
        bool sold = high * d > sorted[1] * n;
        if (!sold && high && round < 6) {
            history[round - 1] = previous;
            for (int i = 0; i < seats; ++i) {
                players[i].active = !players[i].left && actions[i] && (round != 5 || actions[i] == high);
            }
            ++round;
            return {false, -1, 0};
        }
        const auto bonus = sold ? std::max<std::int64_t>(0, high - warehouse.value) / 10 : 0;
        for (int i = 0; i < seats; ++i) {
            auto gross = sold && actions[i] == high ? warehouse.value - high : bonus;
            reward[i] = gross - cfg.entry_fee - players[i].fees;
        }
        if (result) {
            result->area = warehouse.area;
            result->count = warehouse.lot.size;
            result->value = warehouse.value;
            result->rounds = round;
            result->winner = -1;
            result->price = sold ? high : 0;
            for (int i = 0; i < seats; ++i) {
                if (sold && actions[i] == high) result->winner = i;
                result->fees[i] = players[i].fees;
                result->roles[i] = players[i].role;
                result->kits[i] = players[i].kit;
                result->tool_choices[i] = players[i].tool_choices;
                // Only players tied for first take part in the tiebreaker.
                // An inactive seat's placeholder zero is not a voluntary pass.
                result->bids[i] = round == 6 && !players[i].active ? history[4][i] : actions[i];
            }
            std::array<std::int64_t, 3> top_values{};
            for (int id : warehouse.every) {
                auto price = std::int64_t(item(id).value);
                result->red += item(id).quality == 5;
                result->sum_squares += price * price;
                for (auto &best : top_values)
                    if (price > best) std::swap(price, best);
            }
            result->max_item = top_values[0];
            result->top3 = top_values[0] + top_values[1] + top_values[2];
        }
        const int winner = sold ? std::distance(previous.begin(), std::find(previous.begin(), previous.end(), high)) : -1;
        return {true, winner, sold ? high : 0};
    }

    unsigned knowledge_version(int index) const { return players.at(index).knowledge_version; }
    int known_count(int index) const {
        return public_count || players.at(index).count_known ? warehouse.lot.size : -1;
    }
    int known_area() const { return public_area ? warehouse.area : -1; }

    ValuationFacts valuation(int index, const std::vector<std::array<CluePrior, 32>> &prior) const {
        ValuationFacts facts;
        const auto &seat = players.at(index);
        for (int id : warehouse.every) {
            int mask = seat.known[id];
            if (!mask) continue;
            ++facts.count;
            const auto &entry = item(id);
            const auto &belief = prior[warehouse.lot[id]][mask];
            facts.prior_value += belief.value;
            facts.prior_area += belief.area;
            if (mask & value) {
                facts.known_value += entry.value;
                ++facts.known_prices;
            }
            if (mask & shape) {
                facts.known_cells += entry.area();
                ++facts.outlines;
            }
            if (mask & quality) ++facts.quality_counts[entry.quality];
            if (mask & identity) ++facts.identities;
        }
        return facts;
    }

    void observe(int i, float *row) const {
        const auto &seat = players[i];
        row[0] = seat.active;
        row[1] = instruments;
        row[2] = round;
        row[3] = round == 6 ? previous[i] : 1;
        row[4] = seat.role;
        row[5] = seat.kit;
        row[6] = seat.fees;
        row[7] = public_count || seat.count_known ? warehouse.lot.size : -1;
        row[8] = public_area ? warehouse.area : -1;
        row[9] = seat.role == counter ? select([&](int id) { return item(id).quality >= 3; }).size : -1;
        row[10] = seat.scans;
        for (int k = 0; k < 2; ++k) {
            row[11 + k * 2] = public_groups[k];
            row[12 + k * 2] = public_readings[k];
        }
        for (int k = 0; k < cfg.tool_counts[seat.kit]; ++k) {
            row[15 + k] = instruments && seat.active && !(seat.used & (1U << k));
            row[23 + k] = seat.readings[k];
            row[31 + k] = cfg.tools[seat.kit * max_tools + k].fee;
        }
        for (int r = 0; r < round - 1; ++r) {
            for (int j = 0; j < seats; ++j) row[39 + r * seats + j] = history[r][(i+j)%seats];
        }
        for (int id : warehouse.every) {
            const int mask = seat.known[id];
            if (!mask) continue;
            const auto &entry = item(id);
            ++row[59];
            if (mask & quality) ++row[60 + entry.quality];
            if (mask & shape) row[66] += entry.area();
            if (mask & value) row[67] += entry.value;
            if (mask & category) ++row[68 + entry.category];
        }
    }

    using Layout = std::array<unsigned, height>;

    static bool fits_point(const Item &candidate, int x, int y, const Layout &occupied) {
        const unsigned mask = (1U << candidate.width) - 1;
        const int end_y = std::min(y, height - candidate.height);
        const int end_x = std::min(x, width - candidate.width);
        for (int top = std::max(0, y - candidate.height + 1); top <= end_y; ++top) {
            unsigned blocked = 0;
            for (int row = top; row < top + candidate.height; ++row) blocked |= occupied[row];
            for (int left = std::max(0, x - candidate.width + 1); left <= end_x; ++left) {
                if (!(blocked & (mask << left))) return true;
            }
        }
        return false;
    }

    // The floor uses only disclosed attributes and visible geometry. A point
    // may be anywhere inside a candidate, including its lower/right edges.
    std::int64_t price_floor(const ItemRow *items, int count, unsigned scans, Layout &occupied) const {
        std::int64_t total = 0;
        for (int i = 0; i < count; ++i) {
            const auto &tile = items[i];
            if (tile[6] >= 0) {
                total += tile[6];
                continue;
            }
            const int x = tile[0], y = tile[1], w = tile[2], h = tile[3];
            const int dim = w < 0 ? 0 : (h - 1) * width + w;
            const auto &candidates = cfg.candidates[Settings::key(dim, tile[4], tile[5])];
            if (!dim) occupied[y] &= ~(1U << x);
            for (const auto &candidate : candidates) {
                if (tile[5] < 0 && (scans & (1U << candidate.category))) continue;
                if (!dim && !fits_point(candidate, x, y, occupied)) continue;
                total += candidate.value;
                break;
            }
            if (!dim) occupied[y] |= 1U << x;
        }
        return total;
    }

    int sparse(int i, Extra &out, ItemRow *items) const {
        const auto &seat = players[i];
        out.minimum = round == 6 ? previous[i] : 1;
        for (int k = 0; k < 2; ++k) {
            if (!public_ids[k]) continue;
            out.cards[k][0] = public_ids[k];
            out.cards[k][1] = cfg.cards[public_ids[k] - 1][1];
            out.cards[k][2] = public_readings[k];
        }
        for (int j = 0; j < seats; ++j) {
            const int relative = (i + j) % seats;
            const auto &other = players[relative];
            out.players[j][0] = other.role;
            out.players[j][1] = other.active;
            for (int r = 0; r < round - 1; ++r) {
                out.tools[r][j] = other.tool_history[r];
                out.bids[r][j] = history[r][relative];
            }
        }
        for (int k = 0; k < max_tools; ++k) {
            out.used[k] = (seat.used >> k) & 1;
            const auto &tool = cfg.tools[seat.kit * max_tools + k];
            out.prices[k] = out.used[k] && !tool.count ? seat.readings[k] : -1;
        }
        std::copy(seat.fortune.begin(), seat.fortune.end(), out.fortune);
        Layout occupied{};
        int count = 0;
        for (int id : warehouse.every) {
            int mask = seat.known[id];
            if (!mask) continue;
            const auto &entry = item(id);
            const int marker = int(seat.seen_markers[id]) - 1;
            const int position = mask & shape ? warehouse.anchors[id] : marker;
            const int x = position % width, y = position / width;
            const int w = mask & shape ? entry.width : -1, h = mask & shape ? entry.height : -1;
            // Both public masks are empty under the ten statistics-only cards.
            items[count++] = {x, y, w, h, mask & quality ? entry.quality : -1,
                              mask & category ? entry.category : -1, mask & value ? entry.value : -1,
                              mask & identity ? warehouse.lot[id] : -1, mask, 0, 0,
                              marker < 0 ? -1 : marker % width, marker < 0 ? -1 : marker / width, mask};
            const unsigned columns = ((1U << std::max(1, w)) - 1) << x;
            for (int dy = 0; dy < std::max(1, h); ++dy) occupied[y + dy] |= columns;
        }
        // The server never discloses placement order or an internal lot index.
        std::sort(items, items + count, [](const auto &a, const auto &b) {
            return a[1] == b[1] ? a[0] < b[0] : a[1] < b[1];
        });
        out.floor = price_floor(items, count, seat.scans, occupied);
        return count;
    }
};

} // namespace auction
