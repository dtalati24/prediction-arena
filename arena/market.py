"""Phase 1: the market.

Each market is a binary event (arena.events): a hidden "score lead" does a random walk with rare
news jumps, and the event happens if the lead is positive at the end. An LMSR market maker trades
with the bots. All markets run side by side as numpy arrays.

Run `python -m arena.market` for the Phase 1 check and chart.
"""
from math import exp

import numpy as np
from numba import njit
from scipy.special import expit

from arena import events
from arena.events import T, lo, stream

GRID = 40 / 2**30  # clearing-price precision in log-odds (30 halvings of [-20, 20])
PUNTERS, RESEARCH, EVOLUTION, LOCK = range(101, 105)  # random streams (events and ecology have their own)


def draw_events(n_markets, seed):
    """This market's events: every one starts at 50%, and everyone knows it."""
    return events.draw(n_markets, seed, start_sd=0.0)


@njit(cache=True)
def _order(L, d, a, e, shares, cash, limit, fee):
    """A bot's order if the batch clears at log-odds L, within its limits, and whether it is inside them.

    Full collateral, as on real prediction markets: a long must be paid for in cash, and a short (YES
    sold) must keep $1 per share in cash, so no bot can lose more than its budget. Everyone trades at
    the clearing price, so that's what buyers pay and sellers receive (plus or minus the fee).
    """
    p = 1 / (1 + exp(-L))
    f = min(fee, p, 1 - p)  # the fee actually charged (simulate)
    hi = min(limit, shares + cash / (p + f))
    lo_ = max(-limit, -(cash + shares * (p - f)) / (1 - p + f))
    # If a bot is ever short of collateral (rounding), it may be forced to close its position,
    # never pushed into a bigger opposite one.
    hi, lo_ = max(hi, min(shares, 0.0)), min(lo_, max(shares, 0.0))
    target = shares + d + a * (e - L)
    return min(max(target, lo_), hi) - shares, lo_ < target < hi


@njit(cache=True)
def clear(x, d, a, e, shares, cash, b, limit, fee):
    """Each market's clearing log-odds (M,) and every bot's order at it (M, N).

    LMSR log-odds after the trade is (x + net order) / b, and orders are judged at that same price.
    Net order falls as L rises, so solve b*L = x + net order(L). The answer is the middle of the step,
    on a grid of 2^30 steps over [-20, 20], that holds the root: exactly what 30 rounds of bisection
    give. (At 2^20 the clearing price and the LMSR's price afterwards differed by ~0.001 log-odds, worth
    ~0.03 per market to a forecaster.) Guesses only pick which grid point to test, so they change the
    speed, never the answer. Each guess is a Newton step (slope = b + total size of the bots not at a
    limit), or, if that lands outside the bracket or the last step didn't halve it, false position with
    the Illinois fix (Newton alone stalled when many bots hit their limits). After 12 tries, plain
    bisection takes over.

    If a crowd's market orders would push past +-20 the search stops there. That's a price within 3e-9
    of 0 or 1, so nothing is lost (there's a check).
    """
    M, N = d.shape
    out, orders = np.empty(M), np.empty((M, N))
    for m in range(M):
        k_lo, k_hi, f_lo, f_hi = 0, 2**30, np.nan, np.nan  # f: net - b*L at the bracket ends, once tested
        last, halved, L, i = 0, True, x[m] / b, 0          # last: which end moved, +1 low, -1 high
        while k_hi - k_lo > 1:
            L_lo, L_hi, width = -20 + k_lo * GRID, -20 + k_hi * GRID, k_hi - k_lo
            if i >= 12:
                k = (k_lo + k_hi) // 2
            else:
                if not (np.isnan(f_lo + f_hi) or (L_lo < L < L_hi and halved)):
                    L = L_lo + f_lo * (L_hi - L_lo) / (f_lo - f_hi)
                k = int(np.floor((min(max(L, -21.0), 21.0) + 20) / GRID))
            k = min(max(k, k_lo + 1), k_hi - 1)
            Lk, net, slope = -20 + k * GRID, x[m], b
            for j in range(N):
                o, free = _order(Lk, d[m, j], a[m, j], e[m, j], shares[m, j], cash[m, j], limit, fee)
                net += o
                slope += a[m, j] * free
            f = net - b * Lk
            # Illinois: if the same end moves twice in a row, halve the other end's value.
            if f > 0:
                f_hi = f_hi / 2 if last == 1 else f_hi
                k_lo, f_lo, last = k, f, 1
            else:
                f_lo = f_lo / 2 if last == -1 else f_lo
                k_hi, f_hi, last = k, f, -1
            halved = 2 * (k_hi - k_lo) <= width
            L = Lk + f / slope
            i += 1
        out[m] = L = -20 + (k_lo + 0.5) * GRID
        for j in range(N):
            orders[m, j] = _order(L, d[m, j], a[m, j], e[m, j], shares[m, j], cash[m, j], limit, fee)[0]
    return out, orders


def simulate(order_fn, n_bots, n_markets=100, b=50.0, budget=100.0, limit=100.0, fee=0.0, seed=0, event=None):
    """Run n_markets markets for T ticks, on the events of this seed (or those given).

    order_fn(t, price_hist, truth, shares, rng) returns (d, a, e), each (n_markets, n_bots).
    A bot's order in YES shares (+ buy, - sell) is d + a * (e - L), where L is the clearing
    log-odds of this tick's batch auction: d is a plain market order, and a > 0 makes the bot
    price-sensitive (like a limit order) around its valuation e in log-odds.
    price_hist is (t+1, n_markets); truth is the whole (T+1, n_markets) true-probability path. Bots
    get noisy estimates instead (arena.evolve); only test oracles and insiders read it.
    """
    rng = stream(seed, PUNTERS)
    M, N = n_markets, n_bots
    e = draw_events(M, seed) if event is None else event
    truth, news = e["truth"], e["news"]  # trading never moves the truth

    x = np.zeros(M)  # net YES shares the LMSR has sold; its price is expit(x / b)
    cash = np.full((M, N), budget)
    shares = np.zeros((M, N))
    mm_cash = np.zeros(M)
    prices = np.empty((T + 1, M))
    prices[0] = 0.5
    fills = np.empty((T, M))  # the price each tick's batch traded at

    for t in range(T):
        d, a, e = order_fn(t, prices[:t + 1], truth, shares, rng)

        L, d = clear(x, d, a, e, shares, cash, b, limit, fee)

        # Uniform-price batch auction (as in frequent batch auctions): every order in the batch
        # trades at the one clearing price, the price its limit was judged at. The LMSR takes the
        # net order at that price. (An earlier version filled everyone at the LMSR's average price
        # over the batch, which is better than the clearing price for whoever trades with the net
        # flow: a large trader could push the clearing price past the truth and buy cheaply from
        # bots selling into it. The RL agent found that within 2 training iterations.)
        D = d.sum(1)
        fill = fills[t] = expit(L)
        # Fee per share traded goes to the exchange; like real exchanges, it never exceeds the
        # contract's price (or 1 - price), so selling never costs more than it brings in.
        fee_ps = np.minimum(fee, np.minimum(fill, 1 - fill))[:, None]
        cash -= d * fill[:, None] + fee_ps * np.abs(d)
        shares += d
        mm_cash += D * fill
        x += D
        prices[t + 1] = expit(x / b)

    outcome = truth[T]
    cash += shares * outcome[:, None]  # each YES share pays 1 or 0
    return dict(prices=prices, truth=truth, outcome=outcome, news=news, fills=fills, shares=shares,
                profit=cash - budget, mm_pnl=mm_cash - x * outcome)


def check(quick=False):
    """The market's checks (quick: fewer markets). Returns the runs for the chart."""
    N, b = 51, 50.0  # bot 0 is the oracle, bots 1..50 are punters

    def orders(oracle):
        def fn(t, price_hist, truth, shares, rng):
            d = rng.standard_normal(shares.shape)  # punters: random buys/sells, ~1 share
            a, e = np.zeros(shares.shape), np.zeros(shares.shape)
            d[:, 0] = 0
            if oracle:  # oracle holds 200 shares per unit of log-odds the price is below the truth
                d[:, 0], a[:, 0], e[:, 0] = -shares[:, 0], 200, lo(truth[t])
            return d, a, e
        return fn

    r = simulate(orders(True), N, b=b)
    r0 = simulate(orders(False), N, b=b)
    err = np.abs(r["prices"] - r["truth"]).mean()
    err0 = np.abs(r0["prices"] - r0["truth"]).mean()

    # Collateral: no bot may lose more than its budget, however recklessly it trades and whatever
    # the fee. 20 bots jump to random positions of up to +-100 shares each tick, 10 place random
    # limit orders, the rest are large punters.
    def flippers(t, price_hist, truth, shares, rng):
        M = len(shares)
        d, a, e = 20 * rng.standard_normal(shares.shape), np.zeros(shares.shape), np.zeros(shares.shape)
        d[:, :20] = rng.uniform(-100, 100, (M, 20)) - shares[:, :20]
        a[:, 20:30], e[:, 20:30] = rng.uniform(0, 300, (M, 10)), rng.normal(0, 3, (M, 10))
        return d, a, e
    worst = min(simulate(flippers, 50, n_markets=100 if quick else 400, fee=fee, seed=s)["profit"].min()
                for fee in [0, 0.01, 0.05] for s in range(2))

    print(f"worst loss, reckless bots: {worst:7.2f}   (budget 100)")
    print(f"oracle profit / market:   {r['profit'][:, 0].mean():7.2f}")
    print(f"punter profit / market:   {r['profit'][:, 1:].mean():7.2f}")
    print(f"LMSR pnl / market:        {r['mm_pnl'].mean():7.2f}   (worst {r['mm_pnl'].min():.2f}, cap {-b * np.log(2):.2f})")
    print(f"price vs truth gap:       {err:.3f} with oracle, {err0:.3f} punters only")

    # Tolerance 0.01: the clearing price is exact to ~2e-8 log-odds; rounding could leave a bot a
    # tiny fraction of a cent past its budget, never more.
    assert np.isfinite(worst) and worst >= -100 - 0.01, "a bot lost more than its budget (positions not fully collateralised)"
    assert np.allclose(r["profit"].sum(1) + r["mm_pnl"], 0), "money not conserved"
    assert r["mm_pnl"].min() >= -b * np.log(2) - 1e-9, "LMSR lost more than its cap"
    assert r["profit"][:, 0].mean() > 0 > r["profit"][:, 1:].mean(), "oracle should win, punters lose"
    assert err < err0, "oracle should pull the price toward the truth"

    # The compiled price search against the definition: the root of x + net order(L) = b*L by plain
    # bisection, orders written out independently. Random books, some against their limits.
    rng = np.random.default_rng(3)
    M, n = 200, 30
    x, sh = rng.normal(0, 200, M), rng.uniform(-100, 100, (M, n))
    d, a, e = rng.normal(0, 150, (M, n)), rng.choice([0.0, 5.0, 90.0], (M, n)), rng.normal(0, 2, (M, n))
    money = np.where(sh < 0, -sh, 0) + rng.uniform(0, 100, (M, n))
    for fee in (0.0, 0.05):
        def order(L):
            p = expit(L)[:, None]
            f = np.minimum(fee, np.minimum(p, 1 - p))
            most = np.minimum(100, sh + money / (p + f))                       # what its cash can hold long
            least = np.maximum(-100, -(money + sh * (p - f)) / (1 - p + f))    # ...and short
            most, least = np.maximum(most, np.minimum(sh, 0)), np.minimum(least, np.maximum(sh, 0))
            return np.clip(sh + d + a * (e - L[:, None]), least, most) - sh
        low, high = np.full(M, -20.0), np.full(M, 20.0)
        for _ in range(60):
            mid = (low + high) / 2
            above = x + order(mid).sum(1) > b * mid
            low, high = np.where(above, mid, low), np.where(above, high, mid)
        L, got = clear(x, d, a, e, sh, money, b, 100.0, fee)
        assert np.abs(L - low).max() < 2 * GRID and np.abs(got - order(L)).max() < 1e-9, "wrong clearing price"

    # A crowd that buys past the end of the price search still trades at a price of (almost) 1.
    def stampede(t, price_hist, truth, shares, rng):
        return 100 - shares, np.zeros(shares.shape), np.zeros(shares.shape)
    s = simulate(stampede, 20, n_markets=3, b=b)
    assert (s["shares"] > 99).all() and (1 - s["fills"][0] < 3e-9).all(), "a stampede should clear at 1"
    assert np.allclose(s["profit"].sum(1) + s["mm_pnl"], 0)

    # A holder can always get out: with a price below the fee, the sale is still worth nothing or more.
    def dump(t, price_hist, truth, shares, rng):
        d = np.zeros(shares.shape)
        d[:, 0] = 20 - shares[:, 0] if t < 5 else -shares[:, 0]     # buys 20, sells them at tick 5
        d[:, 1:] = 0 if t < 4 else -100 - shares[:, 1:]             # the rest crash the price before that
        return d, np.zeros(shares.shape), np.zeros(shares.shape)
    s = simulate(dump, 10, n_markets=3, b=b, fee=0.05)
    assert (s["fills"][5] < 0.05).all() and np.allclose(s["shares"][:, 0], 0), "couldn't sell below the fee"

    # The events come from their own random stream: the punters' numbers don't predict them.
    e = draw_events(2000, 7)
    assert np.allclose(e["truth"][0], 0.5) and np.array_equal(e["truth"], simulate(orders(False), 2, n_markets=2000, seed=7)["truth"])
    drawn = []

    def listen(t, price_hist, truth, shares, rng):
        if t == 0:
            drawn.append(rng.standard_normal((201, 2000)))
        return (np.zeros(shares.shape),) * 3
    simulate(listen, 1, n_markets=2000, seed=7)
    first = np.diff(e["lead"], axis=0)[0]
    c = max(abs(np.corrcoef(row, first)[0, 1]) for row in drawn[0])
    assert c < 0.3, f"the punters' random numbers predict the event (correlation {c:.2f})"
    print("market checks passed")
    return r, r0


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, r0 = check()
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for ax, m in zip(axes, range(3)):
        ax.plot(r["truth"][:, m], label="true probability", color="black")
        ax.plot(r["prices"][:, m], label="price (with oracle)", color="tab:blue")
        ax.plot(r0["prices"][:, m], label="price (punters only)", color="tab:orange", alpha=0.6)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f"market {m}")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("tick")
    fig.tight_layout()
    from arena import FIGURES
    fig.savefig(FIGURES / "phase1.png", dpi=120)
    print("chart saved to figures/phase1.png")
