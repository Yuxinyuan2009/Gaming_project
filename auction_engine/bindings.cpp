#include "auction.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <memory>

namespace py = pybind11;
using namespace auction;

namespace {
constexpr int features = 74;

class Batch {
    Settings cfg;
    int count;
    std::mt19937_64 seeds;
    std::vector<std::unique_ptr<Game>> games;

    std::unique_ptr<Game> next_game() {
        auto auction_seed = seeds();
        return std::make_unique<Game>(cfg, auction_seed, seeds());
    }

    py::array_t<float> observations() const {
        py::array_t<float> result({count, seats, features});
        auto *out = result.mutable_data();
        std::fill_n(out, result.size(), 0.f);
        for (int k = 0; k < count; ++k) {
            for (int i = 0; i < seats; ++i) {
                games[k]->observe(i, out);
                out += features;
            }
        }
        return result;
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
        cfg.item_cdf = data["item_cdf"].cast<std::vector<double>>();
        cfg.threshold_cdf = data["threshold_cdf"].cast<std::vector<double>>();
        cfg.roles = data["roles"].cast<std::vector<double>>();
        cfg.kits = data["kits"].cast<std::vector<double>>();
        if (cfg.items.empty() || cfg.items.size() > 65536 || cfg.thresholds.empty() ||
            cfg.roles.size() != role_count || cfg.kits.size() != kit_count ||
            cfg.thresholds.size() != cfg.threshold_cdf.size() || cfg.items.size() != cfg.item_cdf.size() ||
            cfg.ratios.size() != 8) throw std::invalid_argument("invalid model dimensions");
        for (int k : cfg.thresholds)
            if (k < 1 || k > cells) throw std::invalid_argument("invalid threshold");
        for (auto &pack : data["tools"].cast<std::vector<std::vector<std::array<int, 5>>>>()) {
            if (pack.size() > max_tools) throw std::invalid_argument("too many instruments");
            cfg.tool_counts.push_back(pack.size());
            pack.resize(max_tools);
            for (const auto &t : pack) cfg.tools.push_back({t[0], t[1], t[2], t[3], t[4]});
        }
        if (cfg.tool_counts.size() != kit_count) throw std::invalid_argument("wrong pack count");
    }

    py::array_t<float> reset(std::uint64_t seed, const std::vector<std::array<std::uint64_t, 2>> &pairs) {
        if (!pairs.empty() && pairs.size() != static_cast<size_t>(count))
            throw std::invalid_argument("one seed pair per environment required");
        seeds.seed(seed);
        games.clear();
        for (int k = 0; k < count; ++k) {
            games.push_back(pairs.empty() ? next_game() :
                std::make_unique<Game>(cfg, pairs[k][0], pairs[k][1]));
        }
        return observations();
    }

    py::tuple step(py::array_t<std::int64_t, py::array::c_style> actions) {
        if (games.size() != static_cast<size_t>(count)) throw std::runtime_error("call reset first");
        if (actions.ndim() != 2 || actions.shape(0) != count || actions.shape(1) != seats)
            throw std::invalid_argument("expected actions[num_envs, 4]");
        for (int k = 0; k < count; ++k) {
            for (int i = 0; i < seats; ++i) {
                if (!games[k]->valid(i, *actions.data(k, i)))
                    throw std::invalid_argument("illegal action in environment " + std::to_string(k)
                                                + ", seat " + std::to_string(i));
            }
        }
        py::array_t<std::int64_t> rewards({count, seats});
        py::array_t<bool> done(count);
        std::fill_n(rewards.mutable_data(), rewards.size(), 0);
        for (int k = 0; k < count; ++k) {
            bool finished = games[k]->step(actions.data(k), rewards.mutable_data(k));
            *done.mutable_data(k) = finished;
            if (finished) games[k] = next_game();
        }
        return py::make_tuple(observations(), rewards, done);
    }
};
}

PYBIND11_MODULE(_auction_batch, module) {
    py::class_<Batch>(module, "Batch")
        .def(py::init<int, const py::dict &>())
        .def("reset", &Batch::reset)
        .def("step", &Batch::step, py::arg("actions").noconvert());
}
