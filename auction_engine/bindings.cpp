#include "auction.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cstring>
#include <memory>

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

class Batch {
    Settings cfg;
    int count;
    std::mt19937_64 seeds;
    std::vector<std::unique_ptr<Game>> games;
    bool sparse_mode = false;

    std::unique_ptr<Game> next_game(const Loadout *fixed = nullptr) {
        auto auction_seed = seeds();
        return std::make_unique<Game>(cfg, auction_seed, seeds(), fixed);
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
        seeds.seed(seed);
        games.clear();
        for (int k = 0; k < count; ++k) {
            const Loadout *fixed = loadouts.empty() ? nullptr : &loadouts[k];
            games.push_back(pairs.empty() ? next_game(fixed) :
                std::make_unique<Game>(cfg, pairs[k][0], pairs[k][1], fixed));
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

    py::tuple step(Actions actions, bool sparse) {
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
        py::array_t<std::int64_t> rewards({count, seats});
        py::array_t<bool> done(count);
        std::fill_n(rewards.mutable_data(), rewards.size(), 0);
        IntArray results({sparse ? count : 0, result_columns});
        for (int k = 0; k < count; ++k) {
            Result result{};
            bool finished = !games[k] || games[k]->step(actions.data(k), rewards.mutable_data(k),
                                                         sparse ? &result : nullptr);
            *done.mutable_data(k) = finished;
            if (sparse) std::memcpy(results.mutable_data(k), &result, sizeof(result));
            if (finished) games[k] = sparse ? nullptr : next_game();
        }
        if (sparse) return py::make_tuple(sparse_observations(), rewards, done, results);
        return py::make_tuple(observations(), rewards, done);
    }
};
}

PYBIND11_MODULE(_auction_batch, module) {
    py::class_<Batch>(module, "Batch")
        .def(py::init<int, const py::dict &>())
        .def("reset", &Batch::reset)
        .def("reset_sparse", &Batch::reset_sparse)
        .def("step", &Batch::step, py::arg("actions").noconvert(), py::arg("sparse") = false);
}
