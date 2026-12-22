"""Phase 4, step 5: edge decay. Does a learned edge survive a population that adapts to it?

A trained PPO agent joins an evolving population; it never reproduces or dies. Each generation is
400 markets with the agent inside, then the population evolves on profit exactly as in evolve.py,
so whatever the agent takes from a species becomes selection pressure on that species.

Three versions per seed, from the same starting population and the same markets:
  forecaster  a plain forecaster joins instead (control: how much the market drifts anyway)
  frozen      the trained agent, never updated
  learning    the trained agent keeps training: each generation is one PPO update

All three keep the research and size they started with. The agent's on-chain watch list (top and
bottom 10 wallets by profit per unit of risk) is re-ranked from the previous generation's public
results, since wallets change hands as bots die; a wallet that just changed hands isn't on it.
The learning agent explores, which costs it money, so every GREEDY_EVERY generations it is also
replayed without exploring, on the same markets: compare that with the frozen agent.

In a population with wallet watchers (runs/pop_watch*.npz, from `arena.evolve --watchers`), the
dropped-in trader is a wallet on the public leaderboard like any other, so watchers can pick it.

    python -m arena.decay run pop --gens 200   # runs/pop.npz with runs/ppo_pop.pt, all three versions
    python -m arena.decay run pop_watch --gens 200   # a population with wallet watchers
    python -m arena.decay run pop_watch --lock              # watchers can lock on to one wallet
    python -m arena.decay run pop_watch --lock --plant 10   # ...and 10 start locked on to the trader
    python -m arena.decay run pop_watch --lock --plant 10 --versions frozen --watch-step 0.02 --replay 10
                                               # finer copy-size mutation + matched control (runs/rerun_*)
    python -m arena.decay report               # charts from every finished run
"""
import argparse
import time
from collections import defaultdict

import numpy as np
import torch

from arena import FIGURES, RUNS
from arena.evolve import (FORECAST, N_EVO, N_MARKETS, NAMES, WATCH, WATCHED, drop_in, forecaster, labels,
                          next_generation, population_number, research_cost, targets, watch_stats)
from arena.hunt import free_slots
from arena.market import EVOLUTION, LOCK, stream
from arena.ppo import LR, Agent, rl_trader, update, watch_list
from arena.wallets import WALLETS, top_and_bottom

VERSIONS = ["forecaster", "frozen", "learning"]
DECAY = 1004  # first number of these markets' seeds, so none of them is one the population evolved on
GREEDY_EVERY = 5
REPLAY = ["generation", "hunters", "copied", "idle", "hunted", "control", "hunter_profit", "control_profit",
          "hunter_position", "control_position"]  # columns of the "replay" history


def matched_control(pop, make, seed, look, size, hunted, prev, n_markets=N_MARKETS):
    """What this generation's hunters do to the trader, on the same markets.

    hunted: this generation's (expected profit, simulation). Replayed twice: with the hunters idle,
    and with them copying last generation's best forecaster, scaled to a similar position size.
    Returns REPLAY without the generation: how many hunters, how many times the trader's position they
    copy between them (minus any that bet against it), the trader's expected profit idle / hunted / control, each hunter's real profit
    hunted / control, and their total final position in shares hunted / control (all nan but the
    first two if there's nothing to compare).
    """
    on = np.flatnonzero((pop["kind"] == WATCH) & (pop["target"] == WALLETS))
    fc = np.flatnonzero((pop["kind"] == FORECAST) & (pop["age"] > 0))
    if not len(on) or not len(fc) or prev is None:
        return [len(on), pop["alpha"][on].sum()] + [np.nan] * 7
    idle = {k: v.copy() for k, v in pop.items()}
    idle["alpha"][on] = 0
    p0, r0 = drop_in(idle, make, n_markets, seed, look=look, size=size)
    f = fc[np.argmax(prev[fc])]
    scale = np.abs(r0["shares"][:, -1]).mean() / (np.abs(r0["shares"][:, f]).mean() + 1e-9)
    other = {k: v.copy() for k, v in pop.items()}
    other["target"][on], other["alpha"][on] = f, pop["alpha"][on] * scale
    p1, r1 = drop_in(other, make, n_markets, seed, look=look, size=size)
    p, r = hunted
    return [len(on), pop["alpha"][on].sum(), p0.mean(), p.mean(), p1.mean(),
            r["profit"][:, on].mean(), r1["profit"][:, on].mean(),
            np.abs(r["shares"][:, on]).sum(1).mean(), np.abs(r1["shares"][:, on]).sum(1).mean()]


def run(pop, version, agent, gens, seed, log=print, lock=False, plant=0, watch_step=1.0, replay=0,
        n_markets=N_MARKETS):
    """Co-evolve pop with one dropped-in trader for gens generations; per-generation history.

    lock: watchers get a lock-on gene (half start with it). plant: this many near-idle bots start
    as quiet hunters of the trader (copy its whole position at 0.25x), locked on to its wallet.
    watch_step: the absolute part of a watcher child's copy-size mutation. replay: every this many
    generations, also run matched_control (history "replay": generation, then what it returns).
    """
    assert not (replay and version == "learning"), "a replay would be recorded as training data"
    torch.manual_seed(seed)
    rng = stream([DECAY, seed], EVOLUTION)
    fc = pop["kind"] == FORECAST
    look, size = np.median(pop["look"][fc]), np.median(np.abs(pop["alpha"][fc]))  # fixed from here on
    opt = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5) if version == "learning" else None
    watch = watch_list(pop, seed, 5 * n_markets)
    if lock:  # its own random stream, so the markets are those of the runs without the gene
        pop = {**{k: v.copy() for k, v in pop.items()},
               "lock": stream([DECAY, seed], LOCK).integers(0, 2, N_EVO)}
        if plant:
            j = free_slots(pop, np.r_[watch], plant)
            pop["kind"][j], pop["alpha"][j], pop["lag"][j] = WATCH, 0.25, 200
            pop["lock"][j], pop["target"][j] = 1, WALLETS
    hist, start, prev = defaultdict(list), time.time(), None
    for g in range(gens):
        rec = defaultdict(list)
        if version == "forecaster":
            make = forecaster
        else:
            make = rl_trader(agent, *watch, rec if version == "learning" else None, greedy=version == "frozen")
        p, r = drop_in(pop, make, n_markets, [DECAY, seed, g], look=look, size=size)
        if version == "learning":
            if (g + 1) % GREEDY_EVERY == 0:  # the same policy without exploring, on the same markets
                q, _ = drop_in(pop, rl_trader(agent, *watch, greedy=True), n_markets, [DECAY, seed, g], look=look, size=size)
                hist["greedy"].append([g, q.mean()])
            update(agent, opt, rec, r)

        prof = r["profit"]
        if replay and (g + 1) % replay == 0:
            hist["replay"].append([g, *matched_control(pop, make, [DECAY, seed, g], look, size, (p, r), prev, n_markets)])
        prev = prof.mean(0)
        lab = labels(pop)
        hist["agent"].append(p.mean())
        hist["research"].append(r["research"])
        hist["agent_real"].append(prof[:, -1].mean())
        hist["share"].append(np.bincount(lab, minlength=len(NAMES)) / N_EVO)
        hist["type_profit"].append([prof[:, :N_EVO][:, lab == k].sum(1).mean() / max((lab == k).sum(), 1) for k in range(len(NAMES))])
        if "rank" in pop:
            for k, v in watch_stats(pop, lab).items():
                hist[k].append(v)
        if "lock" in pop:
            w = pop["kind"] == WATCH
            on_it = w & (pop["target"] == WALLETS)
            hist["hunters"].append(on_it.sum())
            hist["hunter_alpha"].append(np.median(pop["alpha"][on_it]) if on_it.any() else np.nan)
            hist["hunter_profit"].append(prof[:, :N_EVO][:, on_it].mean() if on_it.any() else np.nan)
            hist["locked"].append(pop["lock"][w].mean() if w.any() else np.nan)
        hist["fc_size"].append(np.median(np.abs(pop["alpha"][lab == 2])) if (lab == 2).any() else np.nan)
        hist["gap"].append(np.abs(r["prices"][1:] - r["truth"][:-1]).mean())
        fitness = prof[:, :N_EVO].sum(0) - (pop["kind"] == FORECAST) * n_markets * research_cost(pop["look"])
        pop = next_generation(pop, fitness, rng, watch_step)
        watch = top_and_bottom(prof, pop)  # public results -> next generation's watch list
        if "rank" in pop:  # public results, the dropped-in trader's included -> next leaderboard
            pop["target"] = targets(pop, prof)
        if (g + 1) % 25 == 0:
            el = time.time() - start
            on = f", watchers on it {np.mean([x[-1] for x in hist['watched'][-25:]]):.2f}" if "watched" in hist else ""
            log(f"{version} gen {g + 1}/{gens}: agent {np.mean(hist['agent'][-25:]):+.3f}/market (last 25){on}, "
                f"{el / 60:.0f} min elapsed, ~{el / (g + 1) * (gens - g - 1) / 60:.0f} min left")
    return {k: np.array(v) for k, v in hist.items()}


def cost_of_copying(histories):
    """One row per run, averaged over its replays: what copiers do to the trader, on the same markets.

    Returns dicts: profit after research with copiers idle / on the trader / on a forecaster, the mean and
    standard error of the paired differences, each copier's real profit, and how much they copied.
    """
    rows = []
    for name, h in histories.items():
        d = dict(zip(REPLAY, h["replay"][np.isfinite(h["replay"]).all(1)].T))
        research, n = h["research"].mean(), len(d["idle"])
        row = dict(name=name, replays=n, of=len(h["replay"]), hunters=d["hunters"].mean(), copied=d["copied"].mean(),
                   hunter_profit=d["hunter_profit"].mean(), control_hunter_profit=d["control_profit"].mean())
        for k in ("idle", "hunted", "control"):
            row[k] = d[k].mean() - research
        for k in ("hunted", "control"):
            diff = d[k] - d["idle"]
            row[k + "_cost"], row[k + "_se"] = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
        rows.append(row)
    return rows


def cost_chart(steps):
    """What does being copied cost? steps: {copy-size mutation: rows of cost_of_copying}, a row of panels each."""
    import matplotlib.pyplot as plt

    ink, soft, grey, orange, blue = "#191919", "#666666", "#9c9c9c", "#f47230", "#257de0"
    fig, ax = plt.subplots(len(steps), 2, figsize=(11, 0.6 + 3.4 * len(steps)), squeeze=False, sharex="col",
                           gridspec_kw=dict(width_ratios=[1.5, 1]))
    for (left, right), (step, rows) in zip(ax, steps.items()):
        y = np.arange(len(rows))
        for i, d in enumerate(rows):
            left.plot([d["idle"], d["hunted"]], [i, i], color=orange, lw=2, alpha=0.5, zorder=1)
            left.annotate(f"{d['hunted_cost'] / d['idle']:+.0%}" if d["idle"] > 0 else f"{d['hunted_cost']:+.1f}",
                          (d["hunted"], i), (0, 9), textcoords="offset points", ha="center", fontsize=9, color=ink)
        for a, keys in ((left, [("idle", grey, "o", "nobody copies"), ("control", blue, "D", "same bots copy a forecaster instead"),
                                ("hunted", orange, "o", "bots copy the trader")]),
                        (right, [("control_hunter_profit", blue, "D", None), ("hunter_profit", orange, "o", None)])):
            for k, c, m, label in keys:
                a.scatter([d[k] for d in rows], y, s=70, color=c, marker=m, edgecolor="white", linewidth=1.5, label=label, zorder=3)
            a.axvline(0, color=grey, lw=1)
            a.grid(axis="x", color="#eeeeee")
            a.set_axisbelow(True)
            a.spines[["top", "right", "left"]].set_visible(False)
            a.tick_params(length=0, colors=soft)
            a.set_ylim(len(rows) - 0.5, -0.6)
        left.set_yticks(y, [f"population {population_number(d['name'])}\n{d['hunters']:.0f} copiers, {d['copied']:.1f}x its trades" for d in rows], color=ink)
        right.set_yticks(y, [])
        left.set_title(f"The trader's profit ({step} copy-size mutation)", loc="left", fontsize=11, color=ink)
        right.set_title("Each copier's profit", loc="left", fontsize=11, color=ink)
    for a in ax[-1]:
        a.set_xlabel("profit per market", color=soft)
    ax[0, 0].legend(loc="lower left", bbox_to_anchor=(-0.02, 1.12), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("What does being copied cost?", x=0.01, ha="left", fontsize=15, fontweight="bold", color=ink)
    fig.tight_layout()
    return fig


def check(quick=False):
    """A short run of every version, with planted hunters and the matched control."""
    from arena.evolve import random_population
    pop = random_population(np.random.default_rng(1), watchers=True)
    pop["alpha"][pop["kind"] == FORECAST] = 50
    agent, M = Agent(), 20 if quick else 100
    h = run(pop, "frozen", agent, 3, 0, lock=True, plant=10, watch_step=0.02, replay=1, n_markets=M)
    rows = h["replay"]
    assert rows.shape == (3, len(REPLAY)) and np.isfinite(rows[1:]).all(), rows
    assert np.array_equal(rows[:, REPLAY.index("hunted")][1:], h["agent"][1:]), "the replay isn't of the same markets"
    assert tuple(rows[0, 1:3]) == (10, 2.5), "10 hunters at 0.25x should start on the trader"
    row, = cost_of_copying({"pop": h})
    assert row["replays"] == np.isfinite(rows).all(1).sum() and np.isclose(row["hunted"] - row["idle"], row["hunted_cost"])
    torch.manual_seed(0)
    start = Agent().state_dict()

    def learn():
        agent = Agent()
        agent.load_state_dict(start)
        return run(pop, "learning", agent, 5, 0, n_markets=M)
    base, again = learn(), learn()
    assert base["greedy"].shape == (1, 2) and np.array_equal(base["share"], again["share"])
    print("decay checks passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("pop", nargs="?", help="population name in runs/, e.g. pop or pop_seed1")
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--versions", nargs="+", default=VERSIONS)
    ap.add_argument("--lock", action="store_true", help="watchers can lock on to one wallet")
    ap.add_argument("--plant", type=int, default=0, help="hunters locked on to the trader at the start")
    ap.add_argument("--watch-step", type=float, default=1.0, help="watcher children's copy-size mutation step")
    ap.add_argument("--seed", type=int, help="seed of the markets and the evolution (default: the population's number)")
    ap.add_argument("--replay", type=int, default=0, help="run the matched control every this many generations")
    args = ap.parse_args()
    torch.set_num_threads(1)

    if args.plant and not args.lock:
        ap.error("--plant needs --lock")
    if args.replay and (not args.lock or "learning" in args.versions):
        ap.error("--replay needs --lock, and --versions without learning")
    if args.mode == "run":
        check()
        name = args.pop.removesuffix(".npz")
        seed = population_number(name) if args.seed is None else args.seed
        out = name + ("_lock" if args.lock else "") + (str(args.plant) if args.plant else "")
        kind = "decay"
        if (args.watch_step, args.seed, args.replay) != (1.0, None, 0):  # kept apart from the standard runs
            kind, out = "rerun", f"{out}_step{args.watch_step:g}" + (f"_markets{seed}" if args.seed is not None else "")
        for version in args.versions:
            agent = Agent()
            if version != "forecaster":
                agent.load_state_dict(torch.load(RUNS / f"ppo_{name}.pt"))
            h = run(dict(np.load(RUNS / f"{name}.npz")), version, agent, args.gens, seed=seed,
                    log=lambda s: print(s, flush=True), lock=args.lock, plant=args.plant,
                    watch_step=args.watch_step, replay=args.replay)
            np.savez(RUNS / f"{kind}_{out}_{version}.npz", **h)
            print(f"saved runs/{kind}_{out}_{version}.npz", flush=True)

    else:  # report: one chart for the original populations, one for those with wallet watchers, and the cost of being copied
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        all_names = sorted({f.stem.removeprefix("decay_").rsplit("_", 1)[0] for f in RUNS.glob("decay_*_*.npz")})
        assert all_names, "run some decay experiments first"
        colors = dict(forecaster="black", frozen="tab:red", learning="tab:blue")
        for group in ["", "watch", "lock"]:
            names = [n for n in all_names
                     if group == ("lock" if "_lock" in n else "watch" if "watch" in n else "")]
            watch = group != ""
            if not names:
                continue
            rows = 3 if watch else 2
            fig, ax = plt.subplots(rows, len(names), figsize=(5 * len(names), 3.25 * rows), squeeze=False, sharex=True)
            for i, name in enumerate(names):
                print(f"== {name}")
                for v in VERSIONS:
                    try:
                        h = np.load(RUNS / f"decay_{name}_{v}.npz")
                    except FileNotFoundError:
                        continue
                    a, G = h["agent"], len(h["agent"])
                    q = max(G // 8, 1)
                    shares = ", ".join(f"{n} {x:.2f}" for n, x in zip(NAMES, h["share"][-q:].mean(0)))
                    # Medians too: a copy-trading herd now and then hands one generation's traders 10-100x the usual profit.
                    print(f"   {v:10s} agent expected profit/market: first {q} gens {a[:q].mean():+.3f} (median {np.median(a[:q]):+.3f}),"
                          f" last {q} gens {a[-q:].mean():+.3f} (median {np.median(a[-q:]):+.3f})"
                          f" | real (all gens) {h['agent_real'].mean():+.3f} | final shares {shares}"
                          f" | forecaster size {np.nanmean(h['fc_size'][-q:]):.0f} | gap {h['gap'][-q:].mean():.3f}")
                    if "greedy" in h:
                        g_ = h["greedy"]
                        late = g_[g_[:, 0] >= G - q, 1]
                        print(f"   {'':10s} without exploring, last {q} gens: {late.mean():+.3f} (median {np.median(late):+.3f})")
                    w = min(10, G)
                    ax[0, i].plot(np.arange(w - 1, G), np.convolve(a, np.ones(w) / w, "valid"), color=colors[v], label=v)
                    if "hunters" in h:
                        n = h["hunters"]
                        print(f"   {'':10s} hunters of it: at start {n[0]}, after 10 gens {n[min(10, G - 1)]}, last {q} gens"
                              f" {n[-q:].mean():.1f}, most {n.max()}; watchers with the lock gene {np.nanmean(h['locked'][-q:]):.2f}")
                    if watch:
                        on = h["watched"][:, -1]  # share of watchers watching the dropped-in trader
                        last = h["watched"][-q:]
                        last = last[last.sum(1) > 0]  # generations with any watchers
                        print(f"   {'':10s} watchers watching it: first {q} gens {on[:q].mean():.2f}, last {q} gens {on[-q:].mean():.2f}, most in any"
                              f" generation {on.max():.2f} | watching (last {q}): " + ", ".join(f"{n} {x:.2f}" for n, x in zip(WATCHED, last.mean(0))))
                        ax[2, i].plot(np.arange(w - 1, G), np.convolve(on, np.ones(w) / w, "valid"), color=colors[v], label=v)
                    ls = "-" if v == "frozen" else "--" if v == "forecaster" else None
                    if ls:
                        series = [(h["share"][:, 0], "tab:orange", "momentum"), (h["share"][:, 2], "tab:green", "forecaster")]
                        if watch:
                            series.append((h["share"][:, 3:].sum(1), "tab:purple", "watcher"))
                        for y, c, n in series:
                            ax[1, i].plot(y, color=c, ls=ls, label=f"{n} share ({v} inside)")
                ax[0, i].axhline(0, color="grey", lw=0.5)
                br = "\n" if group == "lock" else " "  # six columns: the title needs two lines
                ax[0, i].set_title(f"{name}:{br}dropped-in trader's profit (10-gen avg)")
                ax[-1, i].set_xlabel("generation after the trader joins")
                ax[1, i].set_ylim(0, 1)
                if watch:
                    ax[2, i].set_ylim(-0.02, 1.02)
                    ax[2, i].set_title("share of watchers watching the trader (10-gen avg)", fontsize=9)
            ax[0, 0].set_ylabel("expected profit per market")
            ax[1, 0].set_ylabel("population share")
            ax[0, 0].legend(fontsize=8)
            ax[1, 0].legend(fontsize=7)
            fig.tight_layout()
            path = FIGURES / f"phase4_decay{'_' + group if group else ''}.png"
            fig.savefig(path, dpi=120)
            print(f"chart saved to figures/{path.name}")

        reruns = {}
        for step, word in ((0.02, "small"), (0.1, "large")):
            files = sorted(RUNS.glob(f"rerun_pop_watch*_lock10_step{step:g}_frozen.npz"))
            if files:
                reruns[word] = cost_of_copying({f.stem.removeprefix("rerun_").split("_lock")[0]: np.load(f) for f in files})
                print(f"== what being copied costs, {word} copy-size mutation ({step:g}); profit per market after research")
                for d in reruns[word]:
                    print(f"   {d['name']:16s} idle {d['idle']:+.2f} | copied {d['hunted_cost']:+.2f} +- {d['hunted_se']:.2f}"
                          f" ({d['hunted_cost'] / d['idle']:+.0%}) | copying a forecaster {d['control_cost']:+.2f} +- {d['control_se']:.2f}"
                          f" | {d['hunters']:.1f} copiers, {d['copied']:.1f}x | each earns {d['hunter_profit']:+.2f}, on a forecaster"
                          f" {d['control_hunter_profit']:+.2f} | {d['replays']}/{d['of']} replays")
        if reruns:
            cost_chart(reruns).savefig(FIGURES / "copying.png", dpi=130)
            print("chart saved to figures/copying.png")
