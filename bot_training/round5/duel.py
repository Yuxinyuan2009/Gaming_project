"""Four-seat head-to-head matches, paired by warehouse across four seat rotations."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
import numpy as np
from collect import BASE, OUT, decide, environment, native
from bots import BOT_MODES
from train import write

NEW = "learned-round5"
N = 3000
SEED = 9182743


def duel(other):
    rng = Random(SEED)
    records = []
    lineup = [NEW, other, BASE, "estimate"]
    for start in range(0, N, 32):
        n = min(32, N-start)
        seeds = [[rng.getrandbits(64) for _ in range(3)] for _ in range(n)]
        env = environment(n*4)
        obs = env.reset_sparse(seed_pairs=[s[:2] for s in seeds for _ in range(4)])
        rngs = [Random(s[2]) for s in seeds for _ in range(4)]
        pos = (np.arange(4) + np.arange(n*4)[:, None]) % 4
        modes = {}
        for i, row in enumerate(pos):
            for j, seat in enumerate(row):
                modes.setdefault(lineup[j], []).append(4*i+seat)
        modes = {k: np.sort(v) for k,v in modes.items()}
        memory = np.zeros(n*4, bool)
        result = np.zeros((n*4, 4))
        while True:
            actions = decide(obs, modes, rngs, memory)
            obs, reward, done, metrics = env.step_sparse(actions)
            result[:, :2] += np.take_along_axis(reward, pos[:, :2], axis=1)
            result[:, 2:] += (metrics["winner"][:, None] == pos[:, :2]) & (metrics["price"][:, None] > 0)
            if done.all():
                break
        records.append(result.reshape(n, 4, 4).mean(1))
    games = np.concatenate(records)
    diff = games[:, 0] - games[:, 1]
    margin = 1.96 * diff.std(ddof=1) / np.sqrt(N)
    a,b,c,d = games.mean(0)
    return dict(opponent=other, new_net=a, rival_net=b, new_win=c, rival_win=d,
                delta=a-b, ci95=[a-b-margin, a-b+margin])


if __name__ == "__main__":
    native()
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(duel, [m for m in BOT_MODES if m != NEW] + ["linear"]))
    write(OUT / "duel.json", dict(seed=SEED, scenarios=N, rotations=4,
                                  anchors=[BASE, "estimate"], matches=rows))
    for row in rows:
        print(row["opponent"], *[round(x) for x in (row["new_net"], row["rival_net"], row["delta"], *row["ci95"])])
