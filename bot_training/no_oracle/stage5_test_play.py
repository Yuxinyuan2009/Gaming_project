"""Consistency test: stage5_play.play must reproduce stage2.play bit for bit before it is trusted.

Also checks that room copies leave the parent untouched and that a live intervention equals the
fork-based counterfactual on the same games.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2
import stage5
import stage5_play
from stage5 import agent_name, install_loader, scene_seeds

torch.set_num_threads(1)
install_loader()
started = time.time()
report = {}


def columns(outcome):
    return np.column_stack((outcome["net"], outcome["details"])).astype(np.int64)


def compare(label, scenes, seats, lineups, agent, config, opponent_lineups=None):
    net, _, _, _, detail = stage2.play(scenes, seats, lineups, agent, config, diagnostic=True)
    mine = columns(stage5_play.play(scenes, seats, lineups, agent, config))
    reference = np.column_stack((net, detail)).astype(np.int64)
    same = np.array_equal(mine, reference)
    report[label] = dict(games=len(scenes), identical=bool(same), mean_net=float(reference[:, 0].mean()))
    print(label, report[label], flush=True)
    assert same, label
    return reference


n = 96
scenes = scene_seeds("additional", 7, n)
seats = np.arange(n) % 4
stage5.DEVELOPMENT = (6121841, 6121842)
stage5.REVIEW = (6121861, 6121862)
internal = [stage5.internal_lineup("dev", 2, i) for i in range(n)]
hand = [stage5.EXTERNAL_LINEUPS["hand"]] * n
strong = [stage5.EXTERNAL_LINEUPS["strong"]] * n
compare("internal-median", scenes, seats, internal, "C-6121801-a1", {"inference": "median"})
compare("internal-sample", scenes, seats, internal, "C-6121801-a1", {"inference": "sample"})
compare("hand-median", scenes, seats, hand, "C-6121802-327680", {"inference": "median"})
compare("strong-sample", scenes, seats, strong, "C-6121803-a1", {"inference": "sample"})
compare("exit", scenes, seats, hand, "exit", {})
compare("a0-vs-a1", scenes, seats, [stage5.internal_lineup("review", 0, i) for i in range(n)],
        agent_name(6121801, "A0"), {"inference": "sample"})

# Room copies must not move the parent, and a live "always" intervention must equal the fork return.
kinds = stage5_play.TABLE
plain = stage5_play.play(scenes, seats, internal, "C-6121801-a1", {"inference": "median"})
forked = stage5_play.play(scenes, seats, internal, "C-6121801-a1", {"inference": "median"}, forks=kinds)
assert np.array_equal(plain["net"], forked["net"]) and np.array_equal(plain["details"], forked["details"])
report["fork_parent_identical"] = True
for kind in kinds:
    triggered = forked["branch"][kind]["triggered"]
    live = stage5_play.play(scenes, seats, internal, "C-6121801-a1", {"inference": "median"},
                            intervention=dict(kind=kind, mode="always", model=None))
    expected = np.where(triggered, forked["branch"][kind]["net1"], plain["net"])
    assert np.array_equal(live["net"], expected), kind
    assert np.array_equal(live["branch"][kind]["replaced"], triggered), kind
    gain = (forked["branch"][kind]["net1"][triggered] - plain["net"][triggered])
    report[f"live_equals_fork_{kind}"] = dict(triggered=int(triggered.sum()), mean_gain=float(gain.mean()) if len(gain) else None)
    print(kind, report[f"live_equals_fork_{kind}"], flush=True)

# A ridge model that predicts +1 everywhere must equal "always"; one that predicts -1 everywhere
# must equal the original policy.
x = forked["branch"]["I1"]["features"][forked["branch"]["I1"]["triggered"]]
width = x.shape[1]
binary = stage5_play.binary_mask("I1")
assert binary.shape[0] == width
always_model = dict(mean=np.zeros(width), scale=np.ones(width), binary=binary, weight=np.zeros(width), intercept=2.0)
never_model = dict(always_model, intercept=-2.0)
live = stage5_play.play(scenes, seats, internal, "C-6121801-a1", {"inference": "median"},
                        intervention=dict(kind="I1", mode="regression", model=always_model))
assert np.array_equal(live["net"], np.where(forked["branch"]["I1"]["triggered"], forked["branch"]["I1"]["net1"], plain["net"]))
live = stage5_play.play(scenes, seats, internal, "C-6121801-a1", {"inference": "median"},
                        intervention=dict(kind="I1", mode="regression", model=never_model))
assert np.array_equal(live["net"], plain["net"])
report["regression_extremes"] = True
report["elapsed"] = round(time.time() - started, 1)
print("ALL CONSISTENCY CHECKS PASSED", report["elapsed"], "s", flush=True)
