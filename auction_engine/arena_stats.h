#pragma once

#include "auction.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>

namespace auction {
namespace py = pybind11;

// Keep counts and monetary amounts exact. A few maximum bids already exceed
// int64 when squared and summed. Two unsigned limbs also work on MSVC.
struct ArenaRow {
    std::array<std::int64_t, 12> fields{};
    std::uint64_t lo = 0, hi = 0;

    void record(std::int64_t net, const Result &r, int seat) {
        const bool won = r.winner == seat;
        const auto excess = won ? std::max<std::int64_t>(0, r.price - r.value) : 0;
        const auto magnitude = net < 0 ? -static_cast<std::uint64_t>(net) : static_cast<std::uint64_t>(net);
        // (a + b*2^32)^2. Add both carries, including the low word's own overflow.
        const std::uint64_t a = magnitude & 0xffffffffULL, b = magnitude >> 32;
        const std::uint64_t cross = 2 * a * b;
        const std::uint64_t low_square = magnitude * magnitude;
        lo += low_square;
        hi += b * b + (cross >> 32) + (low_square < a * a) + (lo < low_square);
        ++fields[0];
        fields[1] += net;
        fields[3] += won;
        fields[4] += net > 0;
        fields[5] += r.fees[seat];
        fields[6] += r.rounds;
        fields[7] += excess > 0;
        fields[8] += excess;
        fields[9] += won ? net : 0;
        fields[10] += won && net < 0;
        fields[11] += r.bids[seat] == 0;
    }

    py::list pack() const {
        py::list out = py::cast(fields);
        out[2] = hi ? py::int_(hi).attr("__lshift__")(64) + py::int_(lo) : py::int_(lo);
        return out;
    }
};

struct ArenaStats {
    using I = std::int64_t;
    using Lineup = std::array<std::string, seats>;
    using Matrix = py::array_t<I, py::array::c_style>;
    using Pair = std::array<I, 2>;
    using Buckets = std::unordered_map<int, ArenaRow>;
    static constexpr int choices = 1 + max_tools;
    using KitCounts = std::array<I, 5 * choices>;
    enum Group { role, kit, combo, area, value_band, concentration, reds, top, top3,
                 max_value, rounds, opponent, group_count };
    struct Stats {
        ArenaRow overall;
        I bids = 0;
        std::array<Buckets, group_count> groups;
        std::unordered_map<int, Pair> tail;
        std::array<KitCounts, kit_count> tools{};
    };

    std::vector<Stats> tracked;
    std::vector<std::string> names;
    std::unordered_map<std::string, int> ids;
    std::vector<std::pair<I, std::vector<Pair>>> snapshots;
    I games = 0, interval, next;
    bool detailed;

    int intern(const std::string &name) {
        auto [it, inserted] = ids.try_emplace(name, static_cast<int>(names.size()));
        if (inserted) names.push_back(name);
        return it->second;
    }

    ArenaStats(const std::vector<std::string> &keys, I every, I progress, bool full)
        : tracked(keys.size()), interval(every), next(every - progress), detailed(full) {
        for (const auto &name : keys) intern(name);
        if (names.size() != keys.size() || every < 0 || progress < 0 || (progress && progress >= every))
            throw std::invalid_argument("invalid statistics configuration");
    }

    template <typename T, typename U>
    static int band(T amount, std::initializer_list<U> limits) {
        return static_cast<int>(std::upper_bound(limits.begin(), limits.end(), amount) - limits.begin());
    }

    void record(const Lineup &players, const I *net, const Result &r) {
        std::array<int, seats> keys;
        for (int i = 0; i < seats; ++i) keys[i] = intern(players[i]);
        const auto total = std::max<I>(1, r.value);
        const double sum = static_cast<double>(total);
        const int common[] = {
            band(r.area, {80, 120, 160, 200}),
            band(r.value, {500000, 1000000, 1500000, 2000000, 3000000}),
            band(r.sum_squares / (sum * sum), {.05, .1, .2, .4}),
            static_cast<int>(r.red),
            band(r.max_item / sum, {.1, .25, .5}),
            band(r.top3 / sum, {.25, .5, .75}),
            band(r.max_item, {100000, 300000, 1000000}),
            static_cast<int>(r.rounds)
        };
        static_assert(std::size(common) == opponent - area);
        for (int i = 0; i < seats; ++i) {
            if (static_cast<size_t>(keys[i]) >= tracked.size()) continue;
            auto &s = tracked[keys[i]];
            const I amount = net[i];
            s.overall.record(amount, r, i);
            if (!detailed) continue;
            auto trace = r.tool_choices[i];
            if (trace) {
                if (r.kits[i] < 0 || r.kits[i] >= kit_count)
                    throw std::invalid_argument("invalid instrument kit");
                auto &counts = s.tools[r.kits[i]];
                for (int turn = 0; turn < 5 && trace; ++turn, trace >>= 4) {
                    const int code = trace & 15;
                    if (code < 1 || code > choices)
                        throw std::invalid_argument("invalid instrument decision");
                    ++counts[turn * choices + code - 1];
                }
            }
            s.bids += r.bids[i];
            const int sign = amount < 0 ? -1 : 1;
            const auto magnitude = sign * static_cast<std::uint64_t>(amount);
            const int bucket = sign * static_cast<int>(std::bit_width(magnitude));
            auto &tail = s.tail[bucket];
            ++tail[0];
            tail[1] += amount;
            auto add = [&](int group, int id) { s.groups[group][id].record(amount, r, i); };
            add(role, r.roles[i]);
            add(kit, r.kits[i]);
            add(combo, r.roles[i] * kit_count + r.kits[i]);
            for (int g = area; g < opponent; ++g) add(g, common[g - area]);
            for (int other : keys)
                if (other != keys[i]) add(opponent, other);
        }
        if (++games == next && interval) {
            auto &point = snapshots.emplace_back(games, std::vector<Pair>{}).second;
            point.reserve(tracked.size());
            for (const auto &s : tracked) point.push_back({s.overall.fields[0], s.overall.fields[1]});
            next += interval;
        }
    }

    void add(const std::vector<Lineup> &lineups, const Matrix &net, const Matrix &results) {
        const auto n = static_cast<py::ssize_t>(lineups.size());
        if (net.ndim() != 2 || net.shape(0) != n || net.shape(1) != seats ||
            results.ndim() != 2 || results.shape(0) != n || results.shape(1) != sizeof(Result) / sizeof(I))
            throw std::invalid_argument("invalid arena settlement matrices");
        py::gil_scoped_release release;
        for (py::ssize_t k = 0; k < n; ++k) {
            Result result;
            std::memcpy(&result, results.data(k), sizeof(result));
            if (result.rounds <= 0) throw std::invalid_argument("unfinished arena room");
            record(lineups[k], net.data(k), result);
        }
    }

    py::tuple finish() const {
        py::list rows;
        for (const auto &s : tracked) {
            py::list groups;
            for (const auto &table : s.groups) {
                py::dict values;
                for (const auto &[id, row] : table) values[py::int_(id)] = row.pack();
                groups.append(values);
            }
            py::dict tools;
            if (detailed) {
                for (int kit = 0; kit < kit_count; ++kit) {
                    const auto &counts = s.tools[kit];
                    if (std::any_of(counts.begin(), counts.begin() + choices, [](I n) { return n != 0; }))
                        tools[py::int_(kit)] = py::cast(counts);
                }
            }
            rows.append(py::make_tuple(s.overall.pack(), s.bids, s.tail, groups, tools));
        }
        return py::make_tuple(names, rows, snapshots);
    }
};

// Derive presentation metrics from the merged checkpoint counters, never
// average averages from unequal batches. Python stores the unbounded sums.
inline py::dict describe_stats(const std::array<double, 12> &row, const py::object &tail, double bid) {
    using namespace pybind11::literals;
    const auto &[count, net, square, wins, profit, fees, turns, over, excess, win_net, bad, passes] = row;
    const double n = std::max(1., count), w = std::max(1., wins), mean = net / n;
    py::dict result("n"_a = static_cast<std::int64_t>(count), "mean"_a = mean,
                    "sd"_a = std::sqrt(std::max(0., square / n - mean * mean)),
                    "winRate"_a = wins / n, "profitRate"_a = profit / n,
                    "fees"_a = fees / n, "rounds"_a = turns / n, "overRate"_a = over / w,
                    "overpay"_a = excess / std::max(1., over), "winMean"_a = win_net / w,
                    "lossOnWin"_a = bad / w, "passRate"_a = passes / n);
    if (!tail.is_none()) {
        // The signed logarithmic bucket keys are strings in the checkpoint.
        std::map<int, std::array<double, 2>> buckets;
        for (auto [key, amounts] : tail.cast<py::dict>())
            buckets.emplace(std::stoi(key.cast<std::string>()), amounts.cast<std::array<double, 2>>());
        const double worst = std::max(1., std::ceil(count / 20));
        double remaining = worst, total = 0;
        for (const auto &[key, amounts] : buckets) {
            const auto [size, amount] = amounts;
            const double used = std::min(remaining, size);
            total += amount * used / size;
            remaining -= used;
            if (!remaining) break;
        }
        result["tail"] = total / worst;
        result["avgBid"] = bid / n;
    }
    return result;
}

inline double opponent_spread(const std::vector<double> &means) {
    if (means.empty()) return 0;
    long double avg = 0, sum = 0;
    for (double value : means) avg += value;
    avg /= means.size();
    for (double value : means) sum += (value - avg) * (value - avg);
    return static_cast<double>(std::sqrt(sum / means.size()));
}

inline void bind_arena_stats(py::module_ &module) {
    module.def("describe_stats", &describe_stats);
    module.def("opponent_spread", &opponent_spread);
    module.def("arena_score", [](double mean, double spread, double stability, double drop, double robustness) {
        return mean - stability * spread - robustness * std::max(0., drop);
    });
    py::class_<ArenaStats>(module, "ArenaStats")
        .def(py::init<const std::vector<std::string> &, std::int64_t, std::int64_t, bool>())
        .def("add", &ArenaStats::add, py::arg("lineups"), py::arg("net").noconvert(), py::arg("results").noconvert())
        .def("finish", &ArenaStats::finish);
}
}
