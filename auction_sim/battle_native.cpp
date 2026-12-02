#include "battle_rng.h"

#include <array>
#include <cstdint>

namespace {

constexpr int width = 10;
constexpr int height = 25;
constexpr int cells = width * height;
constexpr int role_count = 7;
constexpr int kit_count = 12;
constexpr int seats = 4;
constexpr int max_tools = 8;
constexpr int quality = 1, shape = 2, value = 4, category = 8, identity = 16, full = 31;
constexpr int mask_count = full + 1;
constexpr std::array units{category, category | quality, category | shape, identity, quality, shape, value};
// The order of units matches the reference's lexicographically sorted evidence tuples.

enum Role { survey, followup, spectrum, counter, category_scan, random_role, observer };
enum Strategy { estimate, fixed };
enum Target { all_items, largest, top, by_category, by_quality, by_area };

struct Item {
    std::int32_t quality, category, width, height, value;
    int area() const { return width * height; }
};

struct Tool {
    std::int32_t fields, count, target, filter, fee;
};

struct Settings {
    const Item *items;
    const double *item_cdf;
    const double *priors;
    const std::int32_t *thresholds;
    const double *threshold_cdf;
    const Tool *tools;
    const std::int32_t *tool_counts;
    const double *roles;
    const double *kits;
    const std::int32_t *strategies;
    const std::int32_t *ratios;
    const std::int32_t *fixed_bids;
    std::int32_t item_count, threshold_count, shuffle, entry_fee, max_bid;
    double mean_value, mean_count, value_per_cell;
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
    Items order;
    Items every;
    int area = 0;
    int largest_area = 0;
    std::int64_t value = 0;

    bool place(const Settings &cfg) {
        std::array<unsigned, height> rows{};
        std::array<std::uint16_t, cells> anchors{};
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
                const unsigned mask = ((1U << item.width) - 1) << x;
                for (int row = y; row < y + item.height; ++row) rows[row] |= mask;
                anchors[y * width + x] = static_cast<std::uint16_t>(i + 1);
                placed = true;
                break;
            }
            if (!placed) return false;
        }
        // The estimator sums observations in board order.
        for (int mark : anchors) if (mark) order.add(mark - 1);
        return true;
    }

    bool draw(const Settings &cfg, BattleRandom &rng) {
        const int target = cfg.thresholds[rng.weighted(cfg.threshold_cdf, cfg.threshold_count)];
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
                    const int id = rng.weighted(cfg.item_cdf, cfg.item_count);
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
    Items first_samples;
    Evidence known{};
    Evidence evidence{};
};

struct Totals {
    std::int64_t games = 0, wins = 0, net = 0, profitable = 0, fees = 0;

    void record(bool won, std::int64_t profit, int cost) {
        ++games;
        wins += won;
        net += profit;
        profitable += profit > 0;
        fees += cost;
    }
};

struct Report {
    std::int64_t sold = 0, rounds = 0;
    Totals buckets[seats][role_count][kit_count]{};
};

class Game {
    const Settings &cfg;
    BattleRandom rng;
    Warehouse warehouse;
    std::array<Seat, seats> players;
    Bids previous{};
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

    static void reveal(Seat &seat, const Items &items, int fields) {
        const int evidence_fields = fields == full ? identity : fields;
        unsigned evidence = 0;
        for (unsigned i = 0; i < units.size(); ++i) {
            if (evidence_fields == units[i]
                || (evidence_fields == (quality | shape) && (units[i] == quality || units[i] == shape))) {
                evidence |= 1U << i;
            }
        }
        for (int id : items) {
            seat.known[id] |= fields;
            seat.evidence[id] |= evidence;
        }
    }

    void public_clue() {
        const int choice = rng.below(8);
        if (choice < 3) {
            constexpr int counts[] = {6, 5, 2};
            constexpr int fields[] = {shape, quality, full};
            const auto items = sample(warehouse.every, counts[choice], rng);
            for (auto &seat : players) reveal(seat, items, fields[choice]);
        } else if (choice == 3) {
            public_count = true;
        } else if (choice == 4) {
            public_area = true;
        } else {
            rng.below(choice == 5 ? 4 : 5);  // Quality-specific statistics are unread by these policies.
        }
    }

    void copy_evidence(int index, const Snapshots &snapshot) {
        auto &seat = players[index];
        constexpr int kinds = static_cast<int>(units.size());
        std::array<int, cells * kinds> pool;
        int length = 0;
        for (int id : warehouse.every) {
            unsigned alternatives = 0;
            for (int other = 0; other < seats; ++other) {
                if (other != index) alternatives |= snapshot[other][id];
            }
            while (alternatives) {
                const int kind = std::countr_zero(alternatives);
                if (!(units[kind] & seat.known[id])) pool[length++] = id * kinds + kind;
                alternatives &= alternatives - 1;
            }
        }
        for (int copied = 0; copied < 3 && length; ++copied) {
            const auto selected = pool[rng.below(length)];
            const int id = selected / kinds, kind = selected % kinds;
            const int fields = units[kind] == identity ? full : units[kind];
            seat.known[id] |= fields;
            seat.evidence[id] |= 1U << kind;
            int retained = 0;
            for (int i = 0; i < length; ++i) {
                const int entry = pool[i];
                if (entry / kinds != id || !(units[entry % kinds] & fields)) pool[retained++] = entry;
            }
            length = retained;
        }
    }

    void role_clue(int index, const Snapshots &snapshot, bool can_copy) {
        auto &seat = players[index];
        const auto unknown = [&] { return select([&](int i) { return !seat.known[i]; }); };
        switch (seat.role) {
        case survey:
            if (round == 1) reveal(seat, sample(warehouse.every, 5, rng), quality | shape);
            else reveal(seat, sample(unknown(), 2, rng), quality);
            break;
        case followup:
            if (round == 1) {
                seat.first_samples = sample(warehouse.every, 8, rng);
                reveal(seat, seat.first_samples, shape);
            } else if (round == 3) reveal(seat, seat.first_samples, full);
            break;
        case spectrum:
            if (round == 5) {
                reveal(seat, warehouse.every, quality);
                seat.count_known = true;
            }
            break;
        case counter:
            break;  // The existing policies do not consume this count.
        case category_scan:
            if (round <= 3) {
                const unsigned remaining = 0x3fU & ~seat.scans;
                int offset = rng.below(std::popcount(remaining));
                unsigned available = remaining;
                while (offset-- > 0) available &= available - 1;
                const int chosen = std::countr_zero(available);
                seat.scans |= 1U << chosen;
                reveal(seat, select([&](int i) { return item(i).category == chosen; }), category | shape);
            } else if (round == 5) {
                reveal(seat, select([&](int i) { return seat.known[i] & quality; }), shape);
            }
            break;
        case random_role:
            if (round % 2) {
                const int choice = rng.below(6);
                if (!choice) {
                    seat.count_known = true;
                } else {
                    constexpr int counts[] = {0, 1, 3, 6, 6, 1};
                    constexpr int fields[] = {0, shape, full, quality, shape, value};
                    const auto pool = choice == 1 || choice == 5 ? strongest() : warehouse.every;
                    reveal(seat, sample(pool, counts[choice], rng), fields[choice]);
                }
            }
            break;
        case observer:
            reveal(seat, sample(unknown(), 4, rng), shape);
            if (can_copy) copy_evidence(index, snapshot);
            break;
        }
    }

    struct Appraisal {
        std::int64_t estimate;
        int visible;
        unsigned num_known_id;
        unsigned num_known_shape;
        unsigned num_known_quality;
    };

    Appraisal appraise(const Seat &seat) const {
        double known_value = 0, known_area = 0;
        int visible = 0;
        unsigned full_names = 0, shapes = 0, qualities = 0;
        for (int id : warehouse.order) {
            const auto fields = seat.known[id];
            if (!fields) continue;
            const auto *prior = cfg.priors + (warehouse.lot[id] * mask_count + fields) * 2;
            known_value += prior[0];
            known_area += prior[1];
            ++visible;
            full_names += bool(fields & identity);
            shapes += bool(fields & shape);
            qualities += bool(fields & quality);
        }
        double unknown;
        if (public_count || seat.count_known) {
            unknown = (warehouse.lot.size - visible) * cfg.mean_value;
        } else if (public_area) {
            unknown = std::max(0.0, warehouse.area - known_area) * cfg.value_per_cell;
        } else {
            unknown = std::max(0.0, cfg.mean_count - visible) * cfg.mean_value;
        }
        return {static_cast<std::int64_t>(known_value + unknown), visible, full_names, shapes, qualities};
    }

    int choose_tool(const Seat &seat, int strategy, const Appraisal &current) {
        int available[max_tools];
        int count = 0, best = -1;
        double best_score = 0;
        const double budget = std::min(12000.0, current.estimate * 0.035);
        const double total = std::max(cfg.mean_count, static_cast<double>(current.visible));
        for (int slot = 0; slot < cfg.tool_counts[seat.kit]; ++slot) {
            if (seat.used & (1U << slot)) continue;
            if (strategy == fixed) {
                available[count++] = slot;
                continue;
            }
            const auto &tool = cfg.tools[seat.kit * max_tools + slot];
            if (tool.target != all_items || tool.fee > budget) continue;
            double signal;
            unsigned covered;
            switch (tool.fields) {
            case full: signal = 1.0; covered = current.num_known_id; break;
            case quality: signal = 0.65; covered = current.num_known_quality; break;
            case shape: signal = 0.30; covered = current.num_known_shape; break;
            default: continue;
            }
            const double score = tool.count * signal * std::max(0.0, 1 - covered / total) / std::max(1, tool.fee);
            if (score > best_score) {
                best = slot;
                best_score = score;
            }
        }
        return count ? available[rng.below(count)] : best;
    }

    void use_tool(Seat &seat, int slot) {
        const auto &tool = cfg.tools[seat.kit * max_tools + slot];
        seat.used |= 1U << slot;
        seat.fees += tool.fee;
        if (!tool.count) return;
        Items pool;
        switch (tool.target) {
        case all_items: pool = warehouse.every; break;
        case largest: pool = select([&](int i) { return item(i).area() == warehouse.largest_area; }); break;
        case top: pool = strongest(&seat); break;
        case by_category: pool = select([&](int i) { return item(i).category == tool.filter; }); break;
        case by_quality: pool = select([&](int i) { return item(i).quality == tool.filter; }); break;
        case by_area: pool = select([&](int i) { return item(i).area() == tool.filter; }); break;
        }
        reveal(seat, sample(pool, tool.count, rng), tool.fields | (tool.target == by_category ? category : 0));
    }

    std::int64_t bid(int index) {
        auto &seat = players[index];
        const int strategy = cfg.strategies[index];
        Appraisal current{};
        if (strategy == estimate) current = appraise(seat);
        if (round <= 5) {
            const int slot = choose_tool(seat, strategy, current);
            if (slot >= 0) {
                use_tool(seat, slot);
                if (strategy == estimate) current = appraise(seat);
            }
        }
        const std::int64_t minimum = round == 6 ? previous[index] : 1;
        if (strategy == fixed) return std::max<std::int64_t>(minimum, cfg.fixed_bids[(round - 1 + index) % 4]);
        const auto ceiling = std::min<std::int64_t>(cfg.max_bid, current.estimate * (round < 5 ? 0.84 : 0.90));
        if (ceiling < minimum) return 0;
        if (round == 6) {
            const auto extra = static_cast<std::int64_t>((ceiling - minimum) * rng.uniform(0.15, 0.35));
            return std::min(ceiling, minimum + std::max<std::int64_t>(1, extra));
        }
        constexpr double fractions[] = {0.58, 0.63, 0.69, 0.75, 0.82};
        auto amount = static_cast<std::int64_t>(current.estimate * (fractions[round - 1] + rng.uniform(-0.035, 0.035)));
        if (round > 1) {
            std::int64_t opponents[3];
            int count = 0;
            for (int i = 0; i < seats; ++i) {
                if (i != index && previous[i] > 0) opponents[count++] = previous[i];
            }
            if (count) {
                std::sort(opponents, opponents + count);
                const double median = (opponents[count / 2] + opponents[(count - 1) / 2]) * 0.5;
                amount = std::max(amount, static_cast<std::int64_t>(median * rng.uniform(1.01, 1.06)));
            }
        }
        return std::clamp(amount, minimum, ceiling);
    }

public:
    Game(const Settings &settings, std::uint64_t auction_seed) : cfg(settings), rng(auction_seed) {}

    bool play(std::uint64_t loadout_seed, Report &report) {
        if (!warehouse.draw(cfg, rng)) return false;
        BattleRandom loadout(loadout_seed);
        for (int i = 0; i < seats; ++i) {
            players[i].role = loadout.weighted(cfg.roles + i * role_count, role_count);
            players[i].kit = loadout.weighted(cfg.kits + i * kit_count, kit_count);
        }
        int winner = -1;
        std::int64_t price = 0;
        for (; round <= 6; ++round) {
            if (round == 1 || round == 3) public_clue();
            if (round <= 5) {
                std::array<bool, seats> copies{};
                Snapshots snapshot;
                if (round > 1) {
                    const auto high = *std::max_element(previous.begin(), previous.end());
                    for (int i = 0; i < seats; ++i) {
                        copies[i] = players[i].active && players[i].role == observer && previous[i] != high;
                    }
                    if (std::any_of(copies.begin(), copies.end(), [](bool copy) { return copy; })) {
                        for (int i = 0; i < seats; ++i) snapshot[i] = players[i].evidence;
                    }
                }
                for (int i = 0; i < seats; ++i) {
                    if (players[i].active) role_clue(i, snapshot, copies[i]);
                }
            }
            Bids bids{};
            std::int64_t highest = 0, second = 0;
            for (int i = 0; i < seats; ++i) {
                if (!players[i].active) continue;
                bids[i] = bid(i);
                if (bids[i] > highest) {
                    second = highest;
                    highest = bids[i];
                } else {
                    second = std::max(second, bids[i]);
                }
            }
            if (!highest) break;
            const int numerator = round <= 4 ? cfg.ratios[2 * (round - 1)] : 1;
            const int denominator = round <= 4 ? cfg.ratios[2 * (round - 1) + 1] : 1;
            if (highest * denominator > second * numerator) {
                winner = static_cast<int>(std::find(bids.begin(), bids.end(), highest) - bids.begin());
                price = highest;
                break;
            }
            if (round == 6) break;
            for (int i = 0; i < seats; ++i) players[i].active = bids[i] > 0 && (round != 5 || bids[i] == highest);
            previous = bids;
        }
        report.sold += winner >= 0;
        report.rounds += round;
        const std::int64_t bonus = std::max<std::int64_t>(0, price - warehouse.value) / 10;
        for (int i = 0; i < seats; ++i) {
            const auto &seat = players[i];
            const auto gross = i == winner ? warehouse.value - price : bonus;
            report.buckets[i][seat.role][seat.kit].record(i == winner, gross - cfg.entry_fee - seat.fees, seat.fees);
        }
        return true;
    }
};

}  // namespace

#ifdef _WIN32
#define BATTLE_EXPORT extern "C" __declspec(dllexport)
#else
#define BATTLE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

BATTLE_EXPORT int play_block(const Settings *settings, const std::uint64_t *seeds, int count, Report *report) {
    for (int i = 0; i < count; ++i) {
        Game game(*settings, seeds[2 * i]);
        if (!game.play(seeds[2 * i + 1], *report)) return i + 1;
    }
    return 0;
}
