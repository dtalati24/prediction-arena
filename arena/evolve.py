"""Phase 2: an evolving population of trading bots.

100 strategy bots evolve; 50 punters are fixed (they would otherwise die out and take everyone's
edge with them). Each generation is 400 fresh markets; fitness is total profit.

With --watchers a third species can evolve: the wallet watcher. Every wallet's positions are
public (as on Polymarket), and so is last generation's leaderboard. A watcher picks a spot on that
leaderboard and trades like a trend bot, but on the wallet in that spot instead of on the price:
it holds alpha x (that wallet's position now - its position lag ticks ago). alpha > 0 copies the
wallet, alpha < 0 fades it; a short lag follows its latest trades, a long one copies its whole
position.

Run `python -m arena.evolve` for the Phase 2 run, check and chart (`--watchers` for the run with
wallet watchers).
"""
import argparse
import time
from collections import defaultdict

import numpy as np
from scipy.special import expit

from arena import FIGURES, RUNS, events
from arena.market import EVOLUTION, LOCK, PUNTERS, RESEARCH, draw_events, lo, simulate, stream
from arena.measure import SCALARS, dashboard, measure, perfect

TREND, FORECAST, WATCH = 0, 1, 2
NAMES = ["momentum", "contrarian", "forecaster", "copier", "fader"]  # what labels() returns
# Insiders (N_INS) are off: with even 2 of them they took most of the profit and starved the
# ecology. They come back later as a stress-test scenario.
N_EVO, N_PUNT, N_INS = 100, 50, 0
WALLETS = N_EVO + N_PUNT  # wallets on the leaderboard; a dropped-in trader is the next column
N_MARKETS = 400     # at 100, a bot's fitness was ~half luck (rank agreement 0.5 vs 0.91 at 400)
PUNTER_SIZE = 5.0   # punters' random trade size: the "food" the strategy bots compete for
INSIDER_LEAD = 10  # insiders see the true probability this many ticks ahead
INSIDER_SIZE = 200  # insider holds this many shares per unit of log-odds mispricing
PRICE = 0.6         # dollars a market for research with looks of noise LOOK_SD (accuracy isn't free);
                    # a forecaster pays PRICE * LOOK_SD / its look noise
LOOK_SD = 3.73      # lead points: the noise that gives an average error of 0.053 (docs/research-error-design.md)
LOOK_MIN, LOOK_MAX = 0.05, 500.0
N_DIE = 20          # bottom 20% replaced each generation
TOURNAMENT = 3
SWITCH_PROB = 0.05  # chance a child switches between trend follower and forecaster
SNAPSHOTS = 5       # populations saved from the last fifth of a run: one is a single point of a boom-bust cycle
FEE = 0.0           # per share traded; a 1c fee (`python -m arena.evolve --fee 0.01`) left forecasters ~zero profit
ALPHA_MAX = 100     # size cap; uncapped, forecaster size drifted from 13 to ~1000 and switched
                    # giants turned into momentum bots that caused fake bubbles
RANK_STEP = 0.05    # mutation s.d. of a watcher's leaderboard spot (0 = top, 1 = bottom)
WATCH_LAG_MAX = 200  # a watcher may look back a whole market (200 ticks), i.e. copy the whole position


def random_population(rng, watchers=False, race=False):
    """race: forecasters start with research of any quality (it then evolves); otherwise all buy the same."""
    kind = rng.integers(0, 3 if watchers else 2, N_EVO)
    # Trend bots: + momentum, - contrarian. They send market orders that all land in the same
    # batch, so they start small; at size 20 their combined orders whipped the price every tick.
    # Watchers start the same way: alpha ~1 holds about what the watched wallet holds.
    alpha = np.where(kind == FORECAST, np.abs(rng.normal(0, 20, N_EVO)), rng.normal(0, 2, N_EVO))
    pop = dict(kind=kind, alpha=alpha,
               lag=rng.integers(1, 31, N_EVO),                          # trend/watcher lookback, ticks
               look=np.exp(rng.uniform(np.log(0.5), np.log(200), N_EVO)) if race  # forecaster's look noise,
               else np.full(N_EVO, LOOK_SD),                                      # lead points
               age=np.zeros(N_EVO, int))                               # generations lived (0 = no record of its own yet)
    if watchers:
        pop.update(rank=rng.uniform(0, 1, N_EVO),      # leaderboard spot: 0 top, 1 bottom
                   board=rng.integers(0, 2, N_EVO),    # ranked by 0: profit, 1: profit per unit of risk
                   target=np.full(N_EVO, -1))          # wallet watched this generation (-1: none yet)
    return pop


def targets(pop, profit):
    """The wallet each watcher watches next generation: the one in its spot on the leaderboard.

    profit (M, W): last generation's profit per market of every wallet (strategy bots, punters,
    then any dropped-in trader), all public on chain. A wallet is ranked only on a record of its
    own, so a strategy bot born this generation is left off (its column's record belongs to the bot
    it replaced); and no watcher watches itself. Returns (N_EVO,) wallet columns, -1 for non-watchers.

    With a "lock" gene (arena.decay --lock), a locked watcher keeps the wallet it already watches
    until that wallet's owner dies, wherever it moves on the leaderboard. Children inherit the wallet.
    """
    has_record = np.r_[pop["age"] > 0, np.ones(profit.shape[1] - N_EVO, bool)]
    boards = [profit.mean(0), profit.mean(0) / (profit.std(0) + 1e-9)]  # board 0 profit, 1 profit per risk
    ranked = [[c for c in np.argsort(-b, kind="stable") if has_record[c]] for b in boards]  # best first
    out = np.full(N_EVO, -1)
    for j in np.flatnonzero(pop["kind"] == WATCH):
        held = pop["target"][j]
        if "lock" in pop and pop["lock"][j] and held >= 0 and held != j and has_record[held]:
            out[j] = held
            continue
        others = [c for c in ranked[pop["board"][j]] if c != j]
        out[j] = others[round(pop["rank"][j] * (len(others) - 1))]
    return out


def research_cost(look):
    """Dollars a market for research with looks of this noise."""
    return PRICE * LOOK_SD / look


class Estimates:
    """What every forecaster in a population believes, tick by tick: est(t) is (M, forecasters), in
    log-odds, plus a last column for a dropped-in trader if extra (its look noise) is given.

    Each is the best guess from that forecaster's own noisy looks at the lead (arena.events), so
    nothing in its past improves on it.
    """
    def __init__(self, pop, event, seed, extra=None):
        looks = pop["look"][pop["kind"] == FORECAST]
        self.sd = looks if extra is None else np.r_[looks, extra]
        self.source = events.estimates(event, self.sd, stream(seed, RESEARCH))
        self.truth, self.t, self.now = event["truth"], -1, None
        self.sq = np.zeros(len(self.sd))  # squared error of the probability, summed over ticks

    def __call__(self, t):
        if t != self.t:
            assert t == self.t + 1, "estimates come one tick at a time"
            self.t, self.now = t, next(self.source)
            self.sq += ((expit(self.now) - self.truth[t][:, None]) ** 2).mean(0)
        return self.now

    def error(self):
        """Each one's average error (root mean square, in probability) so far."""
        return np.sqrt(self.sq / (self.t + 1))


def make_orders(pop, est):
    """Order function for simulate(): evolving bots, then punters, then insiders.

    Strategy bots and insiders hold a target position and trade the difference:
    trend bots target alpha x (recent log-odds move) as a market order; forecasters and insiders
    target size x (estimate - clearing log-odds), so they never chase the price past their estimate;
    watchers target alpha x (watched wallet's position now - lag ticks ago) as a market order.
    """
    is_trend, fc = pop["kind"] == TREND, np.flatnonzero(pop["kind"] == FORECAST)
    ev, ins = slice(0, N_EVO), slice(N_EVO + N_PUNT, N_EVO + N_PUNT + N_INS)  # a dropped-in trader, after these, gets no order
    w = np.flatnonzero(pop["kind"] == WATCH)
    if len(w):
        tgt = pop["target"][w]
        cols, inv = np.unique(np.maximum(tgt, 0), return_inverse=True)  # each watched wallet stored once
    seen = {}  # positions of the watched wallets at every tick so far, as seen on chain

    def fn(t, price_hist, truth, shares, rng):
        now = lo(price_hist[-1])                                  # (M,)
        past = lo(price_hist[np.maximum(t - pop["lag"], 0)]).T    # (M, N_EVO), each bot's own lookback
        d, a, e = np.zeros(shares.shape), np.zeros(shares.shape), np.zeros(shares.shape)
        d[:, ev] = np.where(is_trend, pop["alpha"] * (now[:, None] - past), 0) - shares[:, ev]
        a[:, ev] = np.where(pop["kind"] == FORECAST, np.abs(pop["alpha"]), 0)
        e[:, fc] = est(t)[:, :len(fc)]
        if len(w):
            if t == 0:
                seen["pos"] = np.zeros((len(truth), len(now), len(cols)))
            seen["pos"][t] = shares[:, cols]  # after last tick's trades (all 0 at t = 0)
            move = seen["pos"][t][:, inv] - seen["pos"][np.maximum(t - pop["lag"][w], 0), :, inv].T  # (M, len(w))
            d[:, w] = np.where(tgt >= 0, pop["alpha"][w] * move, 0) - shares[:, w]  # no target yet: hold 0
        d[:, N_EVO:N_EVO + N_PUNT] = PUNTER_SIZE * rng.standard_normal((len(now), N_PUNT))
        d[:, ins] = -shares[:, ins]
        a[:, ins] = INSIDER_SIZE
        e[:, ins] = lo(truth[min(t + INSIDER_LEAD, len(truth) - 1)])[:, None]
        return d, a, e
    return fn


def labels(pop):
    """Index into NAMES: 0 momentum, 1 contrarian, 2 forecaster, 3 copier, 4 fader."""
    up = pop["alpha"] >= 0
    return np.select([pop["kind"] == FORECAST, pop["kind"] == WATCH], [2, np.where(up, 3, 4)], np.where(up, 0, 1))


def next_generation(pop, fitness, rng, watch_step=1.0, race=False):
    if "rank" in pop:
        # Watchers often end a generation on exactly 0 (watching wallets that hold nothing), and
        # argsort orders ties by column, so the low columns would always die first and the high
        # ones never. Break ties at random. (Without watchers no two profits are ever equal.)
        order = np.lexsort((rng.random(N_EVO), fitness))
    else:
        order = np.argsort(fitness, kind="stable")
    dead, alive = order[:N_DIE], order[N_DIE:]
    picks = rng.choice(alive, (N_DIE, TOURNAMENT))
    parents = picks[np.arange(N_DIE), np.argmax(fitness[picks], 1)]
    pop = {k: v.copy() for k, v in pop.items()}
    for k in pop:
        pop[k][dead] = pop[k][parents]
    lag = pop["lag"][dead].copy()
    # Mutate the children only.
    step = np.where(pop["kind"][dead] == WATCH, watch_step, 1)  # absolute part of the size mutation
    pop["alpha"][dead] = np.clip(pop["alpha"][dead] + rng.normal(0, 0.2 * np.abs(pop["alpha"][dead]) + step),
                                 -ALPHA_MAX, ALPHA_MAX)
    lag_step = rng.integers(-3, 4, N_DIE)
    pop["lag"][dead] = np.clip(lag + lag_step, 1, 50)
    if race:
        pop["look"][dead] = np.clip(pop["look"][dead] * np.exp(rng.normal(0, 0.4, N_DIE)), LOOK_MIN, LOOK_MAX)
    pop["age"] += 1
    pop["age"][dead] = 0
    flip = dead[rng.random(N_DIE) < SWITCH_PROB]
    if "rank" not in pop:  # two species: trend bots and forecasters
        pop["kind"][flip] = 1 - pop["kind"][flip]
        return pop

    # With watchers: a switching child becomes one of the other two species.
    pop["kind"][flip] = (pop["kind"][flip] + rng.integers(1, 3, len(flip))) % 3
    # ...at its new species' usual size, drawn as in random_population. A forecaster's size (~100)
    # carried into a watcher copies at 100x: it maxes out on any move, loses ~40/market and dies,
    # after feeding everyone else for a generation.
    pop["alpha"][flip] = np.where(pop["kind"][flip] == FORECAST, np.abs(rng.normal(0, 20, len(flip))),
                                  rng.normal(0, 2, len(flip)))
    # A watcher's lookback runs up to a whole market, so it mutates in proportion as well as by
    # +-3 ticks (by steps alone it would take hundreds of generations to get from 20 to 200).
    w = pop["kind"][dead] == WATCH
    grown = np.rint(lag * np.exp(rng.normal(0, 0.2, N_DIE))).astype(int) + lag_step
    pop["lag"][dead[w]] = np.clip(grown[w], 1, WATCH_LAG_MAX)
    pop["rank"][dead] = np.clip(pop["rank"][dead] + rng.normal(0, RANK_STEP, N_DIE), 0, 1)
    swap = dead[rng.random(N_DIE) < SWITCH_PROB]
    pop["board"][swap] = 1 - pop["board"][swap]
    if "lock" in pop:
        swap = dead[rng.random(N_DIE) < SWITCH_PROB]
        pop["lock"][swap] = 1 - pop["lock"][swap]
    return pop


def forecaster(base, est, size):
    """make_agent for drop_in: a plain forecaster."""
    def fn(t, price_hist, truth, shares, rng):
        d, a, e = base(t, price_hist, truth, shares, rng)
        d[:, -1], a[:, -1], e[:, -1] = -shares[:, -1], size, est(t)[:, -1]
        return d, a, e
    return fn


def drop_in(pop, make_agent, n_markets, seed, look=None, size=None):
    """Run an evolved population with one extra trader in the last column, and score it.

    make_agent(base_fn, est, size) returns the full order function; est(t)[:, -1] is the extra
    trader's own research, as good as the median forecaster's; size is the median forecaster's size
    (either can be fixed by passing it). Agents that need neither ignore them. Returns the trader's
    expected profit per market and the simulation, with r["trades"] (its trades per tick) and
    r["research"] (what that research costs a market, not deducted: a copier doesn't buy it).

    Expected profit: each trade is valued at the true probability when it was made instead of at the
    final 0/1 outcome. That has the same average but removes the luck of how each market resolved.
    """
    fc = pop["kind"] == FORECAST
    look = np.median(pop["look"][fc]) if look is None else look
    size = np.median(np.abs(pop["alpha"][fc])) if size is None else size
    event = draw_events(n_markets, seed)
    est = Estimates(pop, event, seed, extra=look)
    fn = make_agent(make_orders(pop, est), est, size)
    pos = []

    def recorded(t, price_hist, truth, shares, rng):
        pos.append(shares[:, -1].copy())  # its position before this tick's trade
        return fn(t, price_hist, truth, shares, rng)
    r = simulate(recorded, N_EVO + N_PUNT + 1, n_markets=n_markets, seed=seed, event=event)
    trades = np.diff(np.vstack(pos + [r["shares"][:, -1]]), axis=0)  # (T, M)
    # Bookkeeping check (no fees here): valuing trades at the outcome gives the real profit.
    assert np.allclose((trades * (r["outcome"] - r["fills"])).sum(0), r["profit"][:, -1])
    r["trades"], r["research"] = trades, research_cost(look)
    return (trades * (r["truth"][:-1] - r["fills"])).sum(0), r


def evolve(generations=300, seed=0, fee=FEE, progress=False, watchers=False, n_markets=N_MARKETS, race=False):
    """Returns the population after the last selection, the per-generation history, and snapshots:
    the populations that traded in SNAPSHOTS evenly spaced generations of the last fifth."""
    rng = stream(seed, EVOLUTION)
    pop = random_population(rng, watchers, race)
    n_lab = len(NAMES) if watchers else 3
    hist, snaps = defaultdict(list), []
    keep = set(np.linspace(generations * 4 // 5, generations - 1, SNAPSHOTS).astype(int))
    start = time.time()
    for g in range(generations):
        if progress and g and g % 50 == 0:
            el = time.time() - start
            print(f"gen {g}/{generations}  {el / 60:.0f} min elapsed, ~{el / g * (generations - g) / 60:.0f} min left", flush=True)
        if g in keep:
            snaps.append({k: v.copy() for k, v in pop.items()})
        event = draw_events(n_markets, [seed, g])
        est = Estimates(pop, event, [seed, g])
        r = simulate(make_orders(pop, est), N_EVO + N_PUNT + N_INS, n_markets=n_markets, fee=fee, seed=[seed, g], event=event)
        m, ref = measure(r), measure(perfect(r))  # Phase 3 measures, plus the perfect-bot benchmark
        for k in SCALARS + ["news_response"]:
            hist[k].append(m[k])
            hist["ref_" + k].append(ref[k])
        profit = r["profit"].sum(0)
        fitness = profit[:N_EVO] - (pop["kind"] == FORECAST) * n_markets * research_cost(pop["look"])

        lab = labels(pop)
        hist["share"].append(np.bincount(lab, minlength=n_lab) / N_EVO)
        hist["fitness"].append([fitness[lab == k].mean() / n_markets if (lab == k).any() else np.nan for k in range(n_lab)])
        hist["alpha"].append([np.median(np.abs(pop["alpha"][lab == k])) if (lab == k).any() else np.nan for k in range(n_lab)])
        hist["lag"].append(np.median(pop["lag"][lab < 2]) if (lab < 2).any() else np.nan)
        hist["look"].append(np.median(pop["look"][lab == 2]) if (lab == 2).any() else np.nan)
        hist["error"].append(np.median(est.error()) if (lab == 2).any() else np.nan)
        hist["insider"].append(profit[N_EVO + N_PUNT:].mean() / n_markets if N_INS else 0.0)
        hist["punter"].append(profit[N_EVO:N_EVO + N_PUNT].mean() / n_markets)
        if watchers:
            for k, v in watch_stats(pop, lab).items():
                hist[k].append(v)

        pop = next_generation(pop, fitness, rng, race=race)
        if watchers:  # this generation's results are next generation's leaderboard
            pop["target"] = targets(pop, r["profit"][:, :WALLETS])
    return pop, {k: np.array(v) for k, v in hist.items()}, {k: np.array([p[k] for p in snaps]) for k in pop}


def chart(h, path):
    """h: the history evolve() returns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_lab, watchers = h["share"].shape[1], "watched" in h
    names, colors = NAMES[:n_lab], ["tab:red", "tab:green", "tab:blue", "tab:purple", "tab:orange"][:n_lab]
    gens = np.arange(len(h["gap"]))
    rows = 3 if watchers else 2
    fig, ax = plt.subplots(rows, 2, figsize=(11, 3.5 * rows), sharex=True)
    ax[0, 0].stackplot(gens, h["share"].T, labels=names, colors=colors, alpha=0.8)
    ax[0, 0].set_title("share of the bots")
    ax[0, 0].legend(loc="upper left", fontsize=8)
    for k in range(n_lab):
        ax[0, 1].plot(gens, h["fitness"][:, k], color=colors[k], label=names[k])
    ax[0, 1].axhline(0, color="grey", lw=0.5)
    ax[0, 1].set_yscale("symlog", linthresh=1)  # rare herds hand one generation's forecasters 100x the usual
    ax[0, 1].set_title("average profit per market, after research (log scale past 1)")
    ax[1, 0].plot(gens, h["alpha"][:, 2], color="tab:blue", label="forecaster size (cap 100)")
    ax[1, 0].plot(gens, h["lag"], color="tab:red", label="trend lookback (ticks)")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("typical traits (median)")
    ax[1, 1].plot(gens, h["gap_now"], color="black")
    ax[1, 1].set_title("how far the price is from the truth (0.04 = 4 cents)")
    if watchers:
        ax[2, 0].stackplot(gens, h["watched"][:, :-1].T, labels=WATCHED[:-1], colors=colors + ["tab:gray"], alpha=0.8)
        ax[2, 0].legend(loc="upper left", fontsize=7)
        ax[2, 0].set_title("what the watchers watch (share of watchers)")
        ax[2, 1].plot(gens, h["watch_lag"] / WATCH_LAG_MAX, label=f"lookback / {WATCH_LAG_MAX} ticks")
        ax[2, 1].plot(gens, h["watch_ppr"], label="share ranking by profit per risk")
        ax[2, 1].plot(gens, h["watch_rank"], label="leaderboard spot (0 top, 1 bottom)")
        ax[2, 1].set_ylim(-0.02, 1.02)
        ax[2, 1].legend(fontsize=7)
        ax[2, 1].set_title("watcher traits (median)")
    for a_ in ax[-1]:
        a_.set_xlabel("generation")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def population_number(name):
    """Which population a runs/ file came from: 1 for pop_watch_seed1, 0 without a seed in the name."""
    return int(name.rsplit("_seed", 1)[1].split("_")[0]) if "_seed" in name else 0


WATCHED = NAMES + ["punter", "dropped-in trader"]


def watch_stats(pop, lab):
    """What the watchers are doing: share of them watching each kind of wallet (WATCHED; a
    dropped-in trader is column WALLETS), their median lookback, the share ranking by profit per
    risk, and their median leaderboard spot."""
    w = pop["kind"] == WATCH
    tgt = pop["target"][w & (pop["target"] >= 0)]
    kind_of = np.r_[lab, np.full(N_PUNT, len(NAMES)), len(NAMES) + 1]
    return {"watched": np.bincount(kind_of[tgt], minlength=len(WATCHED)) / max(len(tgt), 1),
            "watch_lag": np.median(pop["lag"][w]) if w.any() else np.nan,
            "watch_ppr": pop["board"][w].mean() if w.any() else np.nan,
            "watch_rank": np.median(pop["rank"][w]) if w.any() else np.nan}


def check(quick=False):
    """The checks of evolution, research and the watchers (quick: smaller runs)."""
    # Same seed, same result.
    for w in [False, True]:
        gens, M = (3, 50) if quick else (5, N_MARKETS)
        (_, a, snaps), (_, b, _) = evolve(gens, watchers=w, n_markets=M), evolve(gens, watchers=w, n_markets=M)
        assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a), "not deterministic"
        assert (snaps["age"].max(1) == gens - 1).any(), "a snapshot should be a population that traded"

    # A dropped-in trader gets no order, and nobody's knowledge of the future, unless it makes its own.
    pop = random_population(np.random.default_rng(0))
    p, r = drop_in(pop, lambda base, est, size: base, 50, 3)
    assert (r["shares"][:, -1] == 0).all() and (p == 0).all(), "a trader that does nothing traded"

    # Expected profit values a trade at the truth of its own tick.
    def one_trade(base, est, size):
        def fn(t, price_hist, truth, shares, rng):
            d, a, e = base(t, price_hist, truth, shares, rng)
            d[:, -1] = 10 * (t == 50)
            return d, a, e
        return fn
    p, r = drop_in(pop, one_trade, 50, 3)
    assert np.allclose(p, 10 * (r["truth"][50] - r["fills"][50])), "a trade is valued at another tick's truth"

    # Every use of random numbers has its own stream.
    assert len({events.STREAM, PUNTERS, RESEARCH, EVOLUTION, LOCK}) == 5, "two uses share random numbers"

    # Research has its own random stream: another research seed leaves the events and the punters alone.
    pop = random_population(np.random.default_rng(0))
    M = 500 if quick else 2000
    e = draw_events(M, 5)
    a, b = Estimates(pop, e, 5), Estimates(pop, e, 6)
    known = [a(t) for t in range(2)]
    assert np.allclose(known[0], 0, atol=1e-9), "every market opens at a known 50%, so tick 0 has nothing to estimate"
    assert not np.array_equal([b(t) for t in range(2)][1], known[1])
    assert np.array_equal(draw_events(M, 5)["lead"], e["lead"])
    blind = Estimates({**pop, "look": np.full(N_EVO, 1e9)}, e, 5)
    [blind(t) for t in range(2)]
    assert np.abs(blind.now).max() < 1e-6, "worthless research should say 50%"
    # An estimate knows the past, not the future: it predicts no later move of the lead.
    early = Estimates({**pop, "look": np.full(N_EVO, LOOK_SD)}, e, 5)
    [early(t) for t in range(2)]
    later = np.diff(e["lead"], axis=0)[1:]
    c = max(abs(np.corrcoef(early.now[:, 0], move)[0, 1]) for move in later)
    assert c < 5.5 / np.sqrt(M), f"an estimate predicts a later move (correlation {c:.2f})"

    # Remembering doesn't beat research: subtracting the first estimate changes nothing (it is 0),
    # and a trade's value at the truth is what it really pays, within sampling error.
    drop = {k: v.copy() for k, v in pop.items()}
    drop["look"][:], drop["alpha"][drop["kind"] == FORECAST] = LOOK_SD, 50
    p, r = drop_in(drop, forecaster, M, 9)
    luck = r["profit"][:, -1] - p
    assert abs(luck.mean()) < 4 * luck.std() / np.sqrt(M), f"real minus expected profit {luck.mean():+.2f}"
    assert np.isclose(r["research"], PRICE), "the design's look should cost PRICE"

    # Research is the same for everyone and stays so, unless it's a race.
    rng = np.random.default_rng(6)
    for race in (False, True):
        p = random_population(rng, race=race)
        looks = next_generation(p, np.arange(N_EVO, dtype=float), rng, race=race)["look"]
        assert (np.ptp(looks) > 0) == race and (race or np.allclose(research_cost(looks), PRICE))

    # Watcher check 1: a watcher holds alpha x (watched wallet's position now - lag ticks ago).
    # All other bots idle (forecasters of size 0); the watchers watch the first punter's wallet.
    # No limits on money or positions, so every order fills in full.
    pop = random_population(np.random.default_rng(0), watchers=True)
    pop["kind"][:], pop["alpha"][:] = FORECAST, 0
    tests = [(0.5, 5), (-1.0, 1), (1.0, 300)]  # (alpha, lag); a lag longer than the market copies the whole position
    for j, (al, lg) in enumerate(tests):
        pop["kind"][j], pop["alpha"][j], pop["lag"][j], pop["target"][j] = WATCH, al, lg, N_EVO
    pop["kind"][3], pop["alpha"][3], pop["target"][3] = WATCH, 1.0, -1  # no leaderboard yet: holds nothing
    fn, seen = make_orders(pop, Estimates(pop, draw_events(50, 0), 0)), []

    def recorded(t, price_hist, truth, shares, rng):
        seen.append(shares.copy())
        return fn(t, price_hist, truth, shares, rng)
    r = simulate(recorded, WALLETS, n_markets=50, budget=1e9, limit=1e9, seed=0)
    pos, ticks = np.array(seen + [r["shares"]]), np.arange(events.T)  # pos[t]: positions before tick t's trades
    assert np.abs(pos[:, :, N_EVO]).max() > 10, "the watched wallet should move"
    for j, (al, lg) in enumerate(tests):
        want = al * (pos[ticks, :, N_EVO] - pos[np.maximum(ticks - lg, 0), :, N_EVO])
        assert np.allclose(pos[ticks + 1, :, j], want), f"watcher {j} doesn't follow the wallet"
    assert (pos[:, :, 3] == 0).all(), "a watcher with no target should hold nothing"

    # Watcher check 2: the leaderboard. Wallet 5 has the most profit, wallet WALLETS-2 the best
    # profit per unit of risk (tiny s.d.), wallet 0 the least profit.
    pop = random_population(np.random.default_rng(1), watchers=True)
    pop["kind"][:], pop["age"][:] = TREND, 1
    z = np.random.default_rng(2).standard_normal(10)
    z = (z - z.mean()) / z.std()
    mean, sd = np.linspace(-1, 1, WALLETS), np.ones(WALLETS)
    mean[5], sd[WALLETS - 2] = 5, 0.01
    profit = mean + sd * z[:, None]
    for j, (board, rank) in enumerate([(0, 1), (0, 0), (1, 0)]):
        pop["kind"][j], pop["board"][j], pop["rank"][j] = WATCH, board, rank
    got = targets(pop, profit)
    # Watcher 0 wants the bottom wallet (0), which is itself, so it gets the next one up.
    assert list(got[:3]) == [1, 5, WALLETS - 2] and (got[3:] == -1).all(), got[:3]
    pop["age"][5] = 0  # wallet 5 just changed hands: its record belongs to the bot that died
    assert targets(pop, profit)[1] == WALLETS - 1
    # A dropped-in trader (column WALLETS) is on the leaderboard too.
    assert targets(pop, np.c_[profit, np.full(10, 9.0)])[1] == WALLETS

    # Lock-on: a locked watcher keeps its wallet when that wallet's spot changes; it picks again by
    # spot only when the owner dies, when it has no wallet yet, or when the wallet is its own.
    locked = {**{k: v.copy() for k, v in pop.items()}, "lock": np.zeros(N_EVO, int)}
    locked["lock"][1], locked["target"][1] = 1, 7
    assert targets(locked, profit)[1] == 7, "a locked watcher lost its wallet"
    locked["age"][7] = 0
    assert targets(locked, profit)[1] == WALLETS - 1, "a locked watcher followed a dead wallet's column"
    for held in [-1, 1]:
        locked["target"][1] = held
        assert targets(locked, profit)[1] == WALLETS - 1, "a locked watcher should have picked by spot"
    last_place = np.c_[profit, np.full(10, -9.0)]  # a dropped-in trader at the bottom of the board
    locked["kind"][:], locked["lock"][:], locked["target"][:] = WATCH, 1, WALLETS
    assert (targets(locked, last_place) == WALLETS).all(), "lock-on should hold whatever the spot"
    child = next_generation(locked, np.arange(N_EVO, dtype=float), np.random.default_rng(4))
    assert (targets(child, last_place) == WALLETS).sum() > 90, "children should inherit the wallet"

    # Watcher check 3: when many bots tie on exactly 0, which of them die doesn't depend on their
    # column. 10 losers, 70 on zero, 20 winners: 10 of the zeros die each generation.
    rng = np.random.default_rng(3)
    deaths = np.zeros(N_EVO)
    for _ in range(400):
        f = np.zeros(N_EVO)
        f[:10], f[80:] = -1, 1
        deaths += next_generation(pop, f, rng)["age"] == 0
    zero = deaths[10:80] / 400
    assert (deaths[:10] == 400).all() and (deaths[80:] == 0).all()
    assert abs(zero[:35].mean() - zero[35:].mean()) < 0.03 and abs(zero.mean() - 10 / 70) < 0.01, zero.round(2)

    # Watcher check 4: a child that switches species starts at its new species' size. All parents
    # are forecasters of size 100; children that became trend bots or watchers must be small.
    pop["kind"][:], pop["alpha"][:] = FORECAST, ALPHA_MAX
    switched = []
    for _ in range(200):
        child = next_generation(pop, np.arange(N_EVO, dtype=float), rng)
        switched += list(child["alpha"][child["kind"] != FORECAST])
    assert len(switched) > 50 and np.abs(switched).max() < 15, (len(switched), np.abs(switched).max())
    # A fine mutation step keeps a quiet watcher's children quiet; the standard step doesn't.
    quiet = random_population(np.random.default_rng(2), watchers=True)
    quiet["kind"][:], quiet["alpha"][:] = WATCH, 0.25
    for s, stays in [(0.02, True), (1.0, False)]:
        kids = next_generation(quiet, np.arange(N_EVO, dtype=float), np.random.default_rng(3), watch_step=s)
        born = (kids["age"] == 0) & (kids["kind"] == WATCH)
        assert (np.abs(kids["alpha"][born]).max() < 0.6) == stays, f"watch_step {s} has no effect"

    print("watcher checks passed")


if __name__ == "__main__":
    check()

    # The default run is the main setup; other fees/seeds/lengths get suffixed output files.
    ap = argparse.ArgumentParser()
    ap.add_argument("--fee", type=float, default=FEE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", type=int, default=1000)
    ap.add_argument("--price", type=float, help="dollars a market for the design's research (default PRICE)")
    ap.add_argument("--race", action="store_true", help="how much research to buy evolves too (an arms race)")
    ap.add_argument("--watchers", action="store_true", help="wallet watchers can evolve too")
    args = ap.parse_args()
    if args.price is not None:
        PRICE = args.price
    tag = ("_race" if args.race else "") + (f"_price{args.price:g}" if args.price is not None else "") + (f"_fee{args.fee:g}" if args.fee != FEE else "") + ("_watch" if args.watchers else "") \
        + (f"_seed{args.seed}" if args.seed else "") + (f"_g{args.gens}" if args.gens != 1000 else "")
    pop, h, snaps = evolve(args.gens, seed=args.seed, fee=args.fee, progress=True, watchers=args.watchers, race=args.race)
    assert np.allclose(h["share"].sum(1), 1)
    np.savez(RUNS / f"phase2{tag}.npz", **h)  # per-generation history, for analysis
    np.savez(RUNS / f"pop{tag}.npz", **pop)    # final population (after the last selection), for dropping new agents into
    np.savez(RUNS / f"snaps{tag}.npz", **snaps)  # SNAPSHOTS populations that traded, to test agents in
    dashboard(h, FIGURES / f"phase3{tag}.png")

    n_lab = h["share"].shape[1]
    names = NAMES[:n_lab]
    for k in range(n_lab):
        print(f"{names[k]:>11}: share {h['share'][0, k]:.2f} -> {h['share'][-1, k]:.2f}, "
              f"profit/market (last 50 gens) {np.nanmean(h['fitness'][-50:, k]):6.2f}")
    print(f"forecaster look noise:  {h['look'][0]:.1f} -> {h['look'][-1]:.1f} lead points, average error {h['error'][-50:].mean():.3f}")
    print(f"trend lookback:         {h['lag'][0]:.0f} -> {h['lag'][-1]:.0f}")
    print(f"price-truth gap:        {h['gap_now'][:20].mean():.3f} -> {h['gap_now'][-20:].mean():.3f}")
    print(f"insider / punter profit per market (last 50): {h['insider'][-50:].mean():.2f} / {h['punter'][-50:].mean():.2f}")
    if args.watchers and (h["watched"][-50:].sum(1) > 0).any():
        wt = h["watched"][-50:]
        wt = wt[wt.sum(1) > 0]  # generations with any watchers
        print("watchers watch (last 50 gens): " + ", ".join(f"{n} {s:.2f}" for n, s in zip(WATCHED[:-1], wt.mean(0))))
        print(f"watchers (median, last 50 gens): lookback {np.nanmedian(h['watch_lag'][-50:]):.0f} ticks, "
              f"share ranking by profit per risk {np.nanmean(h['watch_ppr'][-50:]):.2f}, "
              f"leaderboard spot {np.nanmedian(h['watch_rank'][-50:]):.2f} (0 = top)")
    print("Phase 2 checks passed")

    chart(h, FIGURES / f"phase2{tag}.png")
    print(f"charts saved to figures/phase2{tag}.png and figures/phase3{tag}.png; data in runs/")
