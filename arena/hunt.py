"""Phase 4, step 6: wallet lock-on. Can a population hurt one trader by targeting its wallet?

The watchers of arena.evolve follow a leaderboard spot, so they lose a trader whose spot moves.
Here watchers are handed the trained agent's wallet directly. Two questions, on the same markets
as a control where those bots are idle:
  damage  does the agent earn less?
  payoff  do the hunters earn more than 0? If not, selection has no reason to keep them.

    python -m arena.hunt pop_watch    # checks + payoff table (needs runs/ppo_pop_watch.pt); saves runs/hunt_pop_watch.npz
    python -m arena.hunt report       # the chart: what does being copied cost?
"""
import argparse

import numpy as np
import torch

from arena import FIGURES, RUNS
from arena.evolve import FORECAST, WALLETS, WATCH, drop_in, forecaster, population_number, random_population, research_cost
from arena.ppo import Agent, rl_trader
from arena.wallets import HUNT

M = 1000


def free_slots(pop, keep, k):
    """k near-idle bots (not forecasters, not on the agent's watch list) to turn into hunters."""
    slots = [j for j in np.flatnonzero(pop["kind"] != FORECAST) if j not in set(keep)]
    assert len(slots) >= k, f"only {len(slots)} free slots"
    return np.array(slots[:k])


def hunted(pop, make_agent, slots, target, alpha, lag, n_markets, seed):
    """drop_in with the bots in slots locked on to wallet target (alpha: one copy size, or one a slot).
    Returns the trader's expected profit per market, each hunter's (M, k), the positions of hunters and
    target by tick, and the simulation."""
    p = {k: v.copy() for k, v in pop.items()}
    p["kind"][slots], p["alpha"][slots], p["lag"][slots], p["target"][slots] = WATCH, alpha, lag, target
    pos = []

    def make(*args):
        fn = make_agent(*args)

        def recorded(t, price_hist, truth, shares, rng):
            pos.append(shares[:, np.r_[slots, target]].copy())
            return fn(t, price_hist, truth, shares, rng)
        return recorded
    profit, r = drop_in(p, make, n_markets, seed)
    pos = np.array(pos + [r["shares"][:, np.r_[slots, target]]])
    gain = (np.diff(pos[:, :, :-1], axis=0) * (r["truth"][:-1] - r["fills"])[:, :, None]).sum(0)
    real = (np.diff(pos[:, :, :-1], axis=0) * (r["outcome"] - r["fills"])[:, :, None]).sum(0)
    assert np.allclose(real, r["profit"][:, slots]), "hunters' bookkeeping is off"
    return profit, gain, pos, r


def how(pos, r):
    """Where the last wallet in pos makes its profit: (cents the next tick's price moves per 100 shares it
    buys, by regression; expected profit a market of the trades, or parts of them, that open or add to a
    position; and of those that close one)."""
    q, d = pos[:-1, :, -1], np.diff(pos[:, :, -1], axis=0)
    move, x = np.diff(r["fills"], axis=0), d[:-1]
    closing = np.where(q * d < 0, np.sign(d) * np.minimum(np.abs(d), np.abs(q)), 0)  # a reversal closes, then opens
    edge = r["truth"][:-1] - r["fills"]
    return 1e4 * (x * move).sum() / (x * x).sum(), ((d - closing) * edge).sum(0).mean(), (closing * edge).sum(0).mean()


def check(quick=False):
    """A small hunter holds exactly alpha x the trader's position one tick earlier, and with alpha 0
    the hunters never trade."""
    pop = random_population(np.random.default_rng(1), watchers=True)
    pop["alpha"][pop["kind"] == FORECAST] = 50
    slots = free_slots(pop, [], 1)
    _, _, pos, _ = hunted(pop, forecaster, slots, WALLETS, 0.05, 200, 50, 5)
    assert np.abs(pos[:, :, 1]).max() > 10, "the trader should trade"
    assert np.allclose(pos[1:, :, 0], 0.05 * pos[:-1, :, 1]), "hunter doesn't follow the trader"
    _, gain, pos, _ = hunted(pop, forecaster, slots, WALLETS, 0.0, 200, 50, 5)
    assert (gain == 0).all() and (pos[:, :, 0] == 0).all(), "idle control traded"

    # how(): buy 10, buy 10, then sell 30. That closes 20 and opens a short of 10.
    pos = np.array([0, 10, 20, -10.0])[:, None, None]
    r = {"fills": np.array([[0.5], [0.6], [0.4]]), "truth": np.array([[0.6], [0.6], [0.6], [1.0]])}
    slope, opened, closed = how(pos, r)
    assert np.isclose(slope, 1e4 * (10 * 0.1 - 10 * 0.2) / 200) and np.isclose(opened, 1 + 0 - 10 * 0.2) and np.isclose(closed, -20 * 0.2)
    print("hunt checks passed", flush=True)


def cost_chart():
    """What does being copied cost? 10 bots at a quarter of the trader's position each, copying all of it
    (the planted copiers of arena.decay), or betting against it. One row per population."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grey, orange, blue = "#191919", "#666666", "#9c9c9c", "#f47230", "#257de0"
    files = sorted(RUNS.glob("hunt_*.npz"))
    assert files, "run arena.hunt on some populations first"
    data = [np.load(f) for f in files]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1]))
    y = np.arange(len(data))
    alone = np.array([d["alone"] for d in data])
    left.scatter(alone, y, s=80, color=grey, marker="o", edgecolor="white", linewidth=1.5, zorder=3, label="left alone")
    for key, c, m, label in (("copied", orange, "D", "10 bots copy it"), ("faded", blue, "s", "10 bots bet against it")):
        trader, bot = np.array([d[key] for d in data]).T
        left.scatter(trader, y, s=80, color=c, marker=m, edgecolor="white", linewidth=1.5, zorder=3, label=label)
        left.hlines(y, alone, trader, color=c, lw=2, alpha=0.5, zorder=1)
        right.scatter(bot, y, s=80, color=c, marker=m, edgecolor="white", linewidth=1.5, zorder=3)
        for f, a, t, b in zip(files, alone, trader, bot):
            print(f"{f.stem:22s} {label:24s} trader {a:+.2f} -> {t:+.2f} after research, each bot {b:+.2f}")
    for a, title in ((left, "The trader's profit, after research"), (right, "Each of those 10 bots' profit")):
        a.set_title(title, loc="left", fontsize=11, color=ink)
        a.axvline(0, color=grey, lw=1)
        a.grid(axis="x", color="#eeeeee")
        a.set_axisbelow(True)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(length=0, colors=soft)
        a.set_xlabel("dollars a market", color=soft)
    left.set_yticks(y, [f"population {population_number(f.stem)}" for f in files], color=ink)
    left.set_ylim(len(data) - 0.5, -0.5)
    right.set_xlim(right=max(0.3, right.get_xlim()[1]))
    fig.suptitle("What does being copied cost?", x=0.01, ha="left", fontsize=15, fontweight="bold", color=ink)
    fig.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURES / "copying.png", dpi=130)
    print("chart saved to figures/copying.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pop")
    args = ap.parse_args()
    if args.pop == "report":
        cost_chart()
        raise SystemExit
    check()
    torch.set_num_threads(1)
    pop = dict(np.load(RUNS / f"{args.pop}.npz"))
    log = np.load(RUNS / f"ppo_{args.pop}_log.npz")
    agent = Agent()
    agent.load_state_dict(torch.load(RUNS / f"ppo_{args.pop}.pt"))
    make = rl_trader(agent, log["top"], log["bottom"], greedy=True)
    keep, seed = np.r_[log["top"], log["bottom"]], [HUNT, population_number(args.pop)]

    top_fc = next((int(c) for c in log["top"] if c < len(pop["kind"]) and pop["kind"][c] == FORECAST), None)
    cost = research_cost(np.median(pop["look"][pop["kind"] == FORECAST]))
    slots, saved = free_slots(pop, keep, 10), {}
    base, _, pos, r = hunted(pop, make, slots, WALLETS, 0.0, 1, M, seed)

    def mechanism(pos, r):
        slope, opened, closed = how(pos, r)
        return f"next price {slope:+.2f}c per 100 bought; profit {opened:+.2f} opening, {closed:+.2f} closing"
    print(f"== {args.pop}, 10 hunters, before research: agent alone {base.mean():+.3f}/market | {mechanism(pos, r)}", flush=True)
    rows = [("agent", WALLETS, a, lag) for a in [1.0, 0.25, -0.25, -1.0] for lag in [1, 20, 200]]
    if top_fc is not None:
        rows += [("forecaster", top_fc, a, 200) for a in [0.25, -0.25]]  # control: same trading, other wallet
    for who, target, alpha, lag in rows:
        p, gain, pos, r = hunted(pop, make, slots, target, alpha, lag, M, seed)
        d, g, whole = p - base, gain.mean(1), (who, abs(alpha), lag) == ("agent", 0.25, 200)
        print(f"   {'copy' if alpha > 0 else 'fade'} {who:10s} x{abs(alpha):4.2f} lag {lag:3d}: "
              f"agent {d.mean():+.3f} +- {d.std() / np.sqrt(M):.3f} ({100 * d.mean() / base.mean():+4.0f}%), "
              f"each hunter {g.mean():+.3f} +- {g.std() / np.sqrt(M):.3f}"
              f" | agent expected {p.mean():+.2f}, real {r['profit'][:, -1].mean():+.2f} +- {r['profit'][:, -1].std() / np.sqrt(M):.2f}"
              + (f" | {mechanism(pos, r)}" if whole else ""), flush=True)
        if whole:  # the planted copiers of arena.decay, and their opposite
            saved.update({"alone": base.mean() - cost, "copied" if alpha > 0 else "faded": [p.mean() - cost, g.mean()]})

    # Is it the number of copiers or the amount they copy? The same ten bots, some of them idle.
    amounts = []
    for k, alpha in [(1, 0.25), (10, 0.025), (10, 0.05), (1, 1.0), (10, 0.1), (10, 0.25)]:
        p, gain, _, _ = hunted(pop, make, slots, WALLETS, np.r_[np.full(k, alpha), np.zeros(10 - k)], 200, M, seed)
        g = gain.sum(1)
        amounts.append([k, alpha, p.mean() - cost, g.mean(), g.std() / np.sqrt(M)])
        print(f"   {k:2d} bots copy {alpha:5.3f} of it each, {k * alpha:4.2f} in all: agent {(p - base).mean():+.2f},"
              f" copiers together {g.mean():+.2f} +- {g.std() / np.sqrt(M):.2f}", flush=True)
    np.savez(RUNS / f"hunt_{args.pop}.npz", **saved, amounts=np.array(amounts))
