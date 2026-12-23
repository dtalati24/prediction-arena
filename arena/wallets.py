"""Phase 4, step 3: on-chain transparency.

On Polymarket every trade settles on a public blockchain: anyone can see every wallet's position
and trades under a pseudonymous address, but not who is behind it or what their strategy is. The
simulator works the same way: every order function receives `shares`, all wallets' positions
after the last tick's trades. A wallet is a column; a bot may read any wallet's positions and its
public track record (profit on past markets), never its type or genome.

Does that ledger hold exploitable information? This tests the simplest user of it: a wallet
watcher that copies (or fades) the wallets at the top (or bottom) of a public leaderboard.

Run `python -m arena.wallets` for the checks and the experiment (needs the runs/pop*.npz files
from arena.evolve; name some, e.g. `pop pop_seed1`, to test only those).
"""
import sys

import numpy as np

from arena import RUNS
from arena.evolve import N_EVO, N_PUNT, NAMES, WALLETS, drop_in, forecaster, labels, population_number
from arena.market import simulate

# First number of the seeds of each use's markets, so no two share events. (A longer seed isn't enough:
# numpy gives [5] and [5, 0] the same numbers.) TRAIN and DECAY, 1003 and 1004, are in ppo.py and decay.py.
BOARD, TEST, HUNT, COPY = 1001, 1002, 1005, 1006  # leaderboards, PPO's tests, arena.hunt, this experiment


def idle(base, est, size):
    """make_agent for drop_in: a trader that never trades."""
    def fn(t, price_hist, truth, shares, rng):
        d, a, e = base(t, price_hist, truth, shares, rng)
        d[:, -1], a[:, -1] = 0, 0
        return d, a, e
    return fn


def leaderboard(pop, n_markets, seed):
    """Public track record from a separate batch of past markets: every wallet's total profit,
    and its profit per unit of risk (mean / s.d. of its profit per market)."""
    _, r = drop_in(pop, idle, n_markets, seed)
    p = r["profit"][:, :WALLETS]
    return {"profit": p.sum(0), "profit per risk": p.mean(0) / (p.std(0) + 1e-9)}


def top_and_bottom(profit, pop, n=10):
    """The n best and n worst wallets by profit per unit of risk. profit (M, >= WALLETS): the last
    markets' results. pop: who owns the wallets now; one born since then has no record of its own
    (its column's record belongs to the bot it replaced), so it can't be picked."""
    p = profit[:, :WALLETS]
    rank = np.argsort(-(p.mean(0) / (p.std(0) + 1e-9)), kind="stable")
    rank = rank[np.r_[pop["age"] > 0, np.ones(N_PUNT, bool)][rank]]
    return rank[:n], rank[-n:]


def watcher(watch, sign):
    """make_agent for drop_in: hold sign x the average position of the watched wallets, as last
    seen on chain (after the previous tick's trades). sign +1 copies them, -1 fades them."""
    def make(base, est, size):
        def fn(t, price_hist, truth, shares, rng):
            d, a, e = base(t, price_hist, truth, shares, rng)
            d[:, -1] = sign * shares[:, watch].mean(1) - shares[:, -1]  # market order to the target
            a[:, -1] = 0  # not price-sensitive (base fills this column as an insider slot)
            return d, a, e
        return fn
    return make


def check(quick=False):
    # Check: a watcher copying (fading) a wallet that always holds +10 ends up holding +10 (-10).
    def holder(t, price_hist, truth, shares, rng):
        d, z = np.zeros(shares.shape), np.zeros(shares.shape)
        d[:, 0] = 10 - shares[:, 0]
        return d, z, z.copy()
    for sign in [1, -1]:
        r = simulate(watcher([0], sign)(holder, None, None), 2, n_markets=50, seed=0)
        assert np.allclose(r["shares"][:, 1], 10 * sign), "watcher doesn't mirror the wallet"

    # A wallet that changed hands since the results came in can't be picked, however it did.
    profit = np.linspace(1, -1, WALLETS) + np.random.default_rng(0).standard_normal((50, 1))  # best first, equal risk
    pop = {"age": np.ones(N_EVO, int)}
    assert set(top_and_bottom(profit, pop, 3)[0]) == {0, 1, 2} and WALLETS - 1 in top_and_bottom(profit, pop, 3)[1]
    pop["age"][[0, 1]] = 0
    assert set(top_and_bottom(profit, pop, 3)[0]) == {2, 3, 4}, "a newborn is on the watch list"
    print("wallet checks passed")


if __name__ == "__main__":
    check()

    # Experiment: in each evolved population, rank wallets on 2000 past markets, then drop in one
    # watcher on 2000 new markets. Same seed for every watcher, so differences are paired.
    pops = {f.stem: dict(np.load(f)) for f in sorted(RUNS.glob("pop*.npz"))
            if "fee" not in f.stem and "watch" not in f.stem  # no fee, no wallet watchers
            and f.stem in (sys.argv[1:] or [f.stem])}
    assert pops, "run arena.evolve first (it saves the final population)"
    M = 2000
    names = np.array(NAMES + ["punter"])
    for f, pop in pops.items():
        boards = leaderboard(pop, M, seed=[BOARD, population_number(f)])
        kind = np.r_[labels(pop), np.full(N_PUNT, len(NAMES))]
        print(f"== {f}")
        p, r = drop_in(pop, forecaster, M, seed=[COPY, population_number(f)])
        print(f"   a plain forecaster instead: expected profit after research {p.mean() - r['research']:+.2f}"
              f" +- {p.std() / np.sqrt(M):.2f}/market, risk {r['profit'][:, -1].std():.1f}")
        for by, board in boards.items():
            rank = np.argsort(-board)  # best first
            for k in [1, 10]:
                for side, watch in [("top", rank[:k]), ("bottom", rank[-k:])]:
                    who = ", ".join(f"{n} {c}" for n, c in zip(*np.unique(names[kind[watch]], return_counts=True)))
                    for sign, verb in [(1, "copy"), (-1, "fade")]:
                        p, r = drop_in(pop, watcher(watch, sign), M, seed=[COPY, population_number(f)])
                        print(f"   by {by}: {verb} {side} {k:2d} ({who}): expected profit {p.mean():+.2f}"
                              f" +- {p.std() / np.sqrt(M):.2f}/market, risk {r['profit'][:, -1].std():.1f}", flush=True)
