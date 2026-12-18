#include "evaluate.h"
#include "arena_stats.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cstring>
#include <memory>
#include <optional>

namespace py = pybind11;
using namespace auction;

namespace {
constexpr int features = 74;
constexpr int extra_columns = sizeof(Extra) / sizeof(std::int64_t);
constexpr int result_columns = sizeof(Result) / sizeof(std::int64_t);
static_assert(extra_columns == 75 && result_columns == 26);

using IntArray = py::array_t<std::int64_t>;
using Actions = py::array_t<std::int64_t, py::array::c_style>;
using SeedPairs = std::vector<std::array<std::uint64_t, 2>>;

Settings parse_settings(const py::dict &data) {
    Settings cfg;
    for (auto row : data["items"].cast<std::vector<std::array<int, 5>>>()) {
        auto [q, category_id, w, h, price] = row;
        if (w < 1 || w > width || h < 1 || h > height || q < 0 || q >= 6 ||
            category_id < 0 || category_id >= 6 || price < 0)
            throw std::invalid_argument("invalid item");
        cfg.items.push_back({q, category_id, w, h, price});
    }
    cfg.thresholds = data["thresholds"].cast<std::vector<int>>();
    cfg.shuffle = data["shuffle"].cast<bool>();
    cfg.entry_fee = data["entry_fee"].cast<int>();
    cfg.max_bid = data["max_bid"].cast<int>();
    cfg.ratios = data["ratios"].cast<std::vector<int>>();
    cfg.cards = data["cards"].cast<std::vector<std::array<int, 2>>>();
    cfg.item_cdf = data["item_cdf"].cast<std::vector<double>>();
    cfg.threshold_cdf = data["threshold_cdf"].cast<std::vector<double>>();
    cfg.roles = data["roles"].cast<std::vector<double>>();
    cfg.kits = data["kits"].cast<std::vector<double>>();
    if (cfg.items.empty() || cfg.items.size() > 65536 || cfg.thresholds.empty() ||
        cfg.roles.size() != role_count || cfg.kits.size() != kit_count ||
        cfg.thresholds.size() != cfg.threshold_cdf.size() || cfg.items.size() != cfg.item_cdf.size() ||
        cfg.cards.size() != 10 || cfg.ratios.size() != 8) throw std::invalid_argument("invalid model dimensions");
    cfg.index_catalog();
    for (int k : cfg.thresholds)
        if (k < 1 || k > cells) throw std::invalid_argument("invalid threshold");
    for (auto &pack : data["tools"].cast<std::vector<std::vector<std::array<int, 6>>>>()) {
        if (pack.size() > max_tools) throw std::invalid_argument("too many instruments");
        cfg.tool_counts.push_back(pack.size());
        pack.resize(max_tools);
        for (const auto &t : pack) cfg.tools.push_back({t[0], t[1], t[2], t[3], t[4], t[5]});
    }
    if (cfg.tool_counts.size() != kit_count) throw std::invalid_argument("wrong pack count");
    return cfg;
}

BattleRandom room_random(const py::object &rng) {
    auto below = rng.attr("_randbelow");
    auto random = rng.attr("random");
    return BattleRandom(
        [below](unsigned n) { return below(n).cast<int>(); },
        [random]() { return random().cast<double>(); }
    );
}

class Rules {
public:
    Settings cfg;
    std::vector<std::array<CluePrior, 32>> prior;

    void set_prior(const std::vector<std::array<std::array<double, 2>, 32>> &values) {
        if (values.size() != cfg.items.size()) throw std::invalid_argument("invalid clue prior size");
        prior.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            for (int mask = 0; mask < 32; ++mask)
                prior[i][mask] = {values[i][mask][0], values[i][mask][1]};
        }
    }

    explicit Rules(const py::dict &data) : cfg(parse_settings(data)) {}

    py::tuple draw(const py::object &rng) const {
        auto stream = room_random(rng);
        Warehouse lot;
        if (!lot.draw(cfg, stream)) throw std::runtime_error("Warehouse did not fit");
        py::list placed;
        for (int id : lot.every) {
            int anchor = lot.positions[id];
            placed.append(py::make_tuple(lot.lot[id], anchor % width, anchor / width));
        }
        return py::make_tuple(lot.threshold, placed);
    }
};

struct EvaluatedRoom {
    Bids net{};
    int winner = -1;
    int rounds = 0;
    bool recovered = false;
    std::vector<Bids> bids;
    std::vector<std::array<int, seats>> instruments;
};

class LearnedEvaluation {
    const Rules &rules;
    LearnedPolicy learned;
    LinearPolicy linear;

public:
    LearnedEvaluation(const Rules &rules, const std::array<double, 3> &catalog,
                      double intercept, const std::array<double, 16> &mean,
                      const std::array<double, 16> &scale, const std::array<double, 16> &weights,
                      const std::array<double, 15> &bid_weights,
                      const std::array<std::int64_t, 5> &factors, std::int64_t threshold, bool include_self, std::optional<std::int64_t> recovery_threshold)
        : rules(rules), learned{catalog[0], catalog[1], catalog[2], intercept, mean, scale, weights, bid_weights},
          linear{factors, threshold, include_self, recovery_threshold.value_or(-1)} {
        if (recovery_threshold && *recovery_threshold <= threshold)
            throw std::invalid_argument("recovery threshold must exceed the give-up threshold");
        if (rules.prior.empty()) throw std::logic_error("clue prior is not initialized");
        const auto bound = (INT64_MAX - 5000) / rules.cfg.max_bid;
        for (auto factor : factors) {
            if (factor < 0 || factor > bound) throw std::invalid_argument("linear factor exceeds native range");
        }
    }

    EvaluatedRoom run(int target, std::uint64_t seed, std::uint64_t loadout_seed, bool trace) const {
        if (target < 0 || target >= seats) throw std::invalid_argument("invalid linear seat");
        Game game(rules.cfg, seed, loadout_seed);
        bool giving_up = false;
        EvaluatedRoom result;
        for (;;) {
            Bids bids{};
            std::array<int, seats> tools;
            tools.fill(-1);
            for (int i = 0; i < seats; ++i) {
                if (!game.active(i)) continue;
                if (i == target) {
                    const auto &last = game.last_bids();
                    const auto high = linear.include_self ? *std::max_element(last.begin(), last.end())
                                                          : RivalBids(last, i).high();
                    const bool was_giving_up = giving_up;
                    bids[i] = linear.bid(game.turn(), high,
                                         game.minimum(i), game.bid_limit(), giving_up);
                    result.recovered |= was_giving_up && !giving_up;
                } else {
                    auto facts = game.valuation(i, rules.prior);
                    auto base = learned.baseline(game, i, facts);
                    if (game.turn() <= 5) {
                        const int tool = learned.tool(game, i, facts, base);
                        if (tool >= 0) {
                            tools[i] = tool;
                            game.instrument(i, tool);
                            facts = game.valuation(i, rules.prior);
                            base = learned.baseline(game, i, facts);
                        }
                    }
                    bids[i] = learned.bid(game, i, facts, base);
                }
            }
            ++result.rounds;
            if (trace) {
                result.bids.push_back(bids);
                result.instruments.push_back(tools);
            }
            const auto outcome = game.resolve(bids.data(), result.net.data());
            if (outcome.done) {
                result.winner = outcome.winner;
                return result;
            }
            game.open_round();
        }
    }

    py::tuple trace(int seat, std::uint64_t seed, std::uint64_t loadout_seed) const {
        auto result = run(seat, seed, loadout_seed, true);
        return py::make_tuple(result.net, result.winner, result.bids, result.instruments);
    }

    py::list play(const std::vector<std::array<std::uint64_t, 3>> &cases, bool include_recovery) const {
        std::vector<EvaluatedRoom> results;
        results.reserve(cases.size());
        {
            py::gil_scoped_release release;
            for (auto [index, seed, loadout_seed] : cases)
                results.push_back(run(index % seats, seed, loadout_seed, false));
        }
        py::list rows;
        for (const auto &result : results) {
            if (include_recovery)
                rows.append(py::make_tuple(result.net, result.winner, result.rounds, result.recovered));
            else
                rows.append(py::make_tuple(result.net, result.winner, result.rounds));
        }
        return rows;
    }
};

class RoomGame {
    const Rules &rules;
    Game game;

public:
    RoomGame(const Rules &rules, const py::object &rng, const std::vector<int> &lot,
             const std::array<std::array<int, 2>, seats> &loadout, const py::object &handler)
        : rules(rules), game(rules.cfg, room_random(rng), lot, loadout,
               handler.is_none() ? ClueHandler{} : ClueHandler([handler](int source, int seat, int code, int fields, const Items &ids, std::int64_t reading) {
                   handler(source, seat, code, fields, std::vector<int>(ids.begin(), ids.end()), reading);
               })) {}

    void open_round() { game.open_round(); }
    void instrument(int index, int slot) { game.instrument(index, slot); }
    void leave(int index) { game.leave(index); }
    bool legal_bid(int index, std::int64_t amount) const { return game.legal_bid(index, amount); }
    std::int64_t minimum(int index) const { return game.minimum(index); }

    py::tuple valuation(int index, int last_version) const {
        const auto version = game.knowledge_version(index);
        const auto count = game.known_count(index);
        const auto area = game.known_area();
        if (last_version >= 0 && version == static_cast<unsigned>(last_version))
            return py::make_tuple(version, count, area, py::none(), 0);
        if (rules.prior.empty()) throw std::logic_error("clue prior is not initialized");
        const auto facts = game.valuation(index, rules.prior);
        return py::make_tuple(version, count, area,
            py::make_tuple(facts.prior_value, facts.prior_area, facts.known_value, facts.known_prices,
                           facts.known_cells, facts.quality_counts, facts.outlines, facts.identities),
            facts.count);
    }

    py::tuple resolve(const Bids &bids) {
        Bids net{};
        auto outcome = game.resolve(bids.data(), net.data());
        if (outcome.done)
            return py::make_tuple(game.turn(), py::none(), outcome.winner, outcome.price,
                                  game.lot_value(), game.lot_area(), net);
        std::array<bool, seats> active{};
        for (int i = 0; i < seats; ++i) active[i] = game.active(i);
        return py::make_tuple(game.turn(), active);
    }
};

class Batch {
    // A fork has independent game and RNG state but uses the same immutable catalog.
    std::shared_ptr<const Settings> cfg;
    int count;
    std::mt19937_64 seeds;
    std::vector<std::unique_ptr<Game>> games;
    bool sparse_mode = false;
    std::optional<IntArray> arena_net, arena_results;

    std::unique_ptr<Game> next_game(const Loadout *fixed = nullptr) {
        auto auction_seed = seeds();
        return std::make_unique<Game>(*cfg, auction_seed, seeds(), fixed);
    }

    py::array_t<float> observations() const {
        py::array_t<float> result({count, seats, features});
        auto *out = result.mutable_data();
        std::fill_n(out, result.size(), 0.f);
        for (int k = 0; k < count; ++k) {
            for (int i = 0; i < seats; ++i) {
                if (games[k]) games[k]->observe(i, out);
                out += features;
            }
        }
        return result;
    }

    py::tuple sparse_observations() const {
        auto dense = observations();
        int total = 0;
        for (int k = 0; k < count * seats; ++k)
            total += static_cast<int>(dense.data()[k * features + 59]);
        IntArray extra({count, seats, extra_columns});
        IntArray items({total, 14});
        IntArray owners(total);
        std::array<ItemRow, cells> rows;
        int start = 0;
        for (int k = 0; k < count; ++k) {
            for (int i = 0; i < seats; ++i) {
                Extra view{};
                const int n = games[k] ? games[k]->sparse(i, view, rows.data()) : 0;
                std::memcpy(extra.mutable_data(k, i), &view, sizeof(Extra));
                if (!n) continue;
                std::memcpy(items.mutable_data(start), rows.data(), n * sizeof(ItemRow));
                std::fill_n(owners.mutable_data(start), n, k * seats + i);
                start += n;
            }
        }
        return py::make_tuple(dense, extra, items, owners);
    }

public:
    Batch(int size, const py::dict &data) : count(size) {
        if (size < 1) throw std::invalid_argument("num_envs must be positive");
        cfg = std::make_shared<Settings>(parse_settings(data));
    }

    Batch(const Batch &parent, const std::vector<int> &rooms)
        : cfg(parent.cfg), count(static_cast<int>(rooms.size())), sparse_mode(true) {
        if (!parent.sparse_mode || rooms.empty())
            throw std::invalid_argument("fork requires live finite rooms");
        games.reserve(count);
        for (int k : rooms) {
            if (k < 0 || k >= parent.count || !parent.games.at(k))
                throw std::invalid_argument("cannot fork an invalid or settled room");
            games.emplace_back(std::make_unique<Game>(*parent.games[k]));
        }
    }

    void start(std::uint64_t seed, const SeedPairs &pairs, const std::vector<Loadout> &loadouts, bool sparse) {
        if (!pairs.empty() && pairs.size() != static_cast<size_t>(count))
            throw std::invalid_argument("one seed pair per environment required");
        if (!loadouts.empty() && loadouts.size() != static_cast<size_t>(count))
            throw std::invalid_argument("one loadout per environment required");
        for (const auto &room : loadouts)
            for (auto [role, kit] : room)
                if (role < 0 || role >= role_count || kit < 0 || kit >= kit_count)
                    throw std::invalid_argument("role or kit outside catalog");
        sparse_mode = sparse;
        arena_net.reset();
        arena_results.reset();
        seeds.seed(seed);
        games.clear();
        for (int k = 0; k < count; ++k) {
            const Loadout *fixed = loadouts.empty() ? nullptr : &loadouts[k];
            games.push_back(pairs.empty() ? next_game(fixed) :
                std::make_unique<Game>(*cfg, pairs[k][0], pairs[k][1], fixed));
        }
    }

    py::array_t<float> reset(std::uint64_t seed, const SeedPairs &pairs) {
        start(seed, pairs, {}, false);
        return observations();
    }

    py::tuple reset_sparse(std::uint64_t seed, const SeedPairs &pairs, const std::vector<Loadout> &loadouts) {
        start(seed, pairs, loadouts, true);
        return sparse_observations();
    }

    py::tuple step(Actions actions, bool sparse, bool retain) {
        if (games.size() != static_cast<size_t>(count) || sparse != sparse_mode)
            throw std::runtime_error("call the matching reset method first");
        if (actions.ndim() != 2 || actions.shape(0) != count || actions.shape(1) != seats)
            throw std::invalid_argument("expected actions[num_envs, 4]");
        for (int k = 0; k < count; ++k) {
            for (int i = 0; i < seats; ++i) {
                const auto action = *actions.data(k, i);
                if (games[k] ? !games[k]->valid(i, action) : action != 0)
                    throw std::invalid_argument("illegal action in environment " + std::to_string(k)
                                                + ", seat " + std::to_string(i));
            }
        }
        if (retain && !sparse) throw std::invalid_argument("retained results require finite rooms");
        if (retain && !arena_net) {
            arena_net.emplace(IntArray({count, seats}));
            arena_results.emplace(IntArray({count, result_columns}));
            std::fill_n(arena_net->mutable_data(), arena_net->size(), 0);
            std::fill_n(arena_results->mutable_data(), arena_results->size(), 0);
        }
        IntArray rewards = retain ? *arena_net : IntArray({count, seats});
        py::array_t<bool> done(count);
        if (!retain) std::fill_n(rewards.mutable_data(), rewards.size(), 0);
        IntArray results = retain ? *arena_results : IntArray({sparse ? count : 0, result_columns});
        for (int k = 0; k < count; ++k) {
            if (retain && !games[k]) {
                *done.mutable_data(k) = true;
                continue;
            }
            Result result{};
            bool finished = !games[k] || games[k]->step(actions.data(k), rewards.mutable_data(k),
                                                         sparse ? &result : nullptr);
            *done.mutable_data(k) = finished;
            if (sparse && (!retain || finished)) std::memcpy(results.mutable_data(k), &result, sizeof(result));
            if (finished) games[k] = sparse ? nullptr : next_game();
        }
        if (sparse) return py::make_tuple(sparse_observations(), rewards, done, results);
        return py::make_tuple(observations(), rewards, done);
    }
};
}

PYBIND11_MODULE(_auction_batch, module) {
    bind_arena_stats(module);
    py::class_<Rules>(module, "Rules")
        .def(py::init<const py::dict &>())
        .def("draw", &Rules::draw)
        .def("set_prior", &Rules::set_prior);
    py::class_<LearnedEvaluation>(module, "LearnedEvaluation")
        .def(py::init<const Rules &, const std::array<double, 3> &, double,
                      const std::array<double, 16> &, const std::array<double, 16> &,
                      const std::array<double, 16> &, const std::array<double, 15> &,
                      const std::array<std::int64_t, 5> &, std::int64_t, bool, std::optional<std::int64_t>>(), py::keep_alive<1, 2>())
        .def("play", &LearnedEvaluation::play, py::arg("cases"), py::arg("include_recovery") = false)
        .def("trace", &LearnedEvaluation::trace);
    py::class_<RoomGame>(module, "RoomGame")
        .def(py::init<const Rules &, const py::object &, const std::vector<int> &,
                      const std::array<std::array<int, 2>, seats> &, const py::object &>(),
             py::keep_alive<1, 2>())
        .def("open_round", &RoomGame::open_round)
        .def("instrument", &RoomGame::instrument)
        .def("leave", &RoomGame::leave)
        .def("minimum", &RoomGame::minimum)
        .def("legal_bid", &RoomGame::legal_bid)
        .def("resolve", &RoomGame::resolve)
        .def("valuation", &RoomGame::valuation);
    py::class_<Batch>(module, "Batch")
        .def(py::init<int, const py::dict &>())
        .def("fork", [](const Batch &parent, const std::vector<int> &rooms) {
            return std::make_unique<Batch>(parent, rooms);
        })
        .def("reset", &Batch::reset)
        .def("reset_sparse", &Batch::reset_sparse)
        .def("step", &Batch::step, py::arg("actions").noconvert(), py::arg("sparse") = false,
             py::arg("retain") = false);
}
