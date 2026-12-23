"""Phase 4, step 4: a reinforcement-learning trader (PPO).

Same information as a forecaster: its private estimate s (from research as good as the median
forecaster's), the price, its own position, and the public on-chain ledger (what the top and
bottom wallets of the leaderboard hold). Each tick a small neural network picks two numbers: how
far to shift its valuation away from its estimate, and a multiplier on its size (capped at 100,
like everyone). With both at 0 it is exactly a forecaster, and training starts there, so whatever
it learns is an improvement on the forecaster's rule.

Reward: each trade valued at the true probability when it was made (as in evolve.drop_in). The
network never sees the truth; this reward has the same expected value as real profit but far less
noise, so it learns the same thing faster.

PPO as in CleanRL (clipped objective, GAE, Adam). Each iteration runs 400 fresh markets, i.e. 400
parallel episodes of 200 ticks, against a fixed evolved population.

    python -m arena.ppo train pop      # checks, then training on runs/pop.npz; saves runs/ppo_pop.pt,
                                       # and tests it in the population's snapshots
    python -m arena.ppo report         # every trained agent against simple rules at equal risk
"""
import argparse
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from arena import FIGURES, RUNS
from arena.evolve import N_EVO, drop_in, forecaster, population_number
from arena.market import lo
from arena.wallets import BOARD, TEST, idle, top_and_bottom

T = 200
FEATURES = ["estimate - price", "avg past (estimate - price)", "time left", "own position",
            "price level", "price move 1 tick", "price move 5 ticks",
            "top wallets' position", "bottom wallets' position", "top wallets' last trade",
            "bottom wallets' last trade"]
N_OBS, N_ACT = len(FEATURES), 2  # actions: valuation shift (log-odds), log size multiplier
N_TRAIN = 400
TRAIN = 1003  # first number of the training markets' seeds
RULE_SIZES = [50, 100, 200, 400]  # plain forecasters PPO is compared with, at equal risk
PUSH_SIZES = [12, 25, 50, 100]     # ...and one_line rules (100 is the most a bot may use)
LR, GAE_LAMBDA, CLIP, EPOCHS, MINIBATCH, MAX_GRAD = 3e-4, 0.95, 0.2, 4, 4096, 0.5


def layer(n_in, n_out, std=np.sqrt(2)):
    lin = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.critic = nn.Sequential(layer(N_OBS, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, 1, 1.0))
        # Last layer starts near zero, so the untrained agent is (almost) a forecaster.
        self.actor = nn.Sequential(layer(N_OBS, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, N_ACT, 0.01))
        # Small exploration noise: noise in the valuation each tick makes it trade back and forth.
        self.log_std = nn.Parameter(torch.full((N_ACT,), -2.0))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())


def rl_trader(agent, top, bottom, record=None, greedy=False):
    """make_agent for evolve.drop_in. top/bottom: wallet columns it watches on chain.
    record (dict of lists) collects observations, actions, log-probs and values per tick."""
    def make(base, est, size):
        st = {}

        def fn(t, price_hist, truth, shares, rng):
            d, a, e = base(t, price_hist, truth, shares, rng)
            s = est(t)[:, -1]
            L, L1, L5 = (lo(price_hist[max(t - k, 0)]) for k in (0, 1, 5))
            top_pos, bot_pos = shares[:, top].mean(1), shares[:, bottom].mean(1)
            if t == 0:
                st["sum"], st["top"], st["bot"] = np.zeros(len(s)), top_pos, bot_pos
            else:  # last tick's estimate vs the price that cleared on it
                st["sum"] += st["prev"] - L
            obs = np.stack([s - L, st["sum"] / max(t, 1), np.full(len(s), (T - t) / T), shares[:, -1] / 100,
                            L / 6, L - L1, L - L5, top_pos / 100, bot_pos / 100,
                            (top_pos - st["top"]) / 10, (bot_pos - st["bot"]) / 10], 1)
            st["prev"], st["top"], st["bot"] = s, top_pos, bot_pos
            with torch.no_grad():
                ob = torch.as_tensor(obs, dtype=torch.float32)
                dist = agent.dist(ob)
                act = dist.mean if greedy else dist.sample()
                if record is not None:
                    record["obs"].append(ob)
                    record["act"].append(act)
                    record["logp"].append(dist.log_prob(act).sum(1))
                    record["val"].append(agent.critic(ob)[:, 0])
            act = act.numpy().astype(float)
            d[:, -1] = -shares[:, -1]
            a[:, -1] = np.clip(size * np.exp(act[:, 1]), 0, 100)
            e[:, -1] = s + act[:, 0]
            return d, a, e
        return fn
    return make


def one_line(base, est, size):
    """make_agent for drop_in: a forecaster that bids twice as far from the last price as its estimate says.

    Momentum bots' orders push the price away from what forecasters believe. Forecasters earn money
    correcting that, and a trader that reacts harder takes it from them. No memory, nothing learned.
    """
    def fn(t, price_hist, truth, shares, rng):
        d, a, e = base(t, price_hist, truth, shares, rng)
        s = est(t)[:, -1]
        d[:, -1], a[:, -1], e[:, -1] = -shares[:, -1], size, 2 * s - lo(price_hist[-1])
        return d, a, e
    return fn


def watch_list(pop, number=0, n_markets=2000):
    """Top and bottom 10 wallets by profit per unit of risk on past markets (public data), which
    today's owners traded themselves."""
    _, r = drop_in(pop, idle, n_markets, [BOARD, *np.atleast_1d(number)])
    return top_and_bottom(r["profit"], {"age": np.ones(N_EVO, int)})


def update(agent, opt, rec, r):
    """One PPO update from a rollout: rec from rl_trader, r from drop_in. Returns the mean KL."""
    rew = torch.as_tensor(r["trades"] * (r["truth"][:-1] - r["fills"]), dtype=torch.float32)  # (T, M)
    obs, act, logp, val = (torch.stack(rec[k]) for k in ("obs", "act", "logp", "val"))

    # GAE with no discounting: every episode ends at tick T, value 0 after that.
    adv, last = torch.zeros_like(rew), torch.zeros(rew.shape[1])
    for t in reversed(range(T)):
        nxt = val[t + 1] if t + 1 < T else torch.zeros(rew.shape[1])
        last = rew[t] + nxt - val[t] + GAE_LAMBDA * last
        adv[t] = last
    ret = adv + val
    obs, act, logp, adv, ret = obs.reshape(-1, N_OBS), act.reshape(-1, N_ACT), logp.reshape(-1), adv.reshape(-1), ret.reshape(-1)

    n, kls = len(obs), []
    for epoch in range(EPOCHS):
        for mb in torch.randperm(n).split(MINIBATCH):
            dist = agent.dist(obs[mb])
            ratio = (dist.log_prob(act[mb]).sum(1) - logp[mb]).exp()
            if not kls:  # nothing updated yet: new policy = old policy, or the data is misaligned
                assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4), "rollout data misaligned"
            a_ = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
            pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - CLIP, 1 + CLIP)).mean()
            v_loss = 0.5 * ((agent.critic(obs[mb])[:, 0] - ret[mb]) ** 2).mean()
            loss = pg + 0.5 * v_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD)
            opt.step()
            kls.append(((ratio - 1) - ratio.log()).mean().item())
    return np.mean(kls)


def train(pop, iters, watch, number=0, seed=0, log=print):
    torch.manual_seed(seed)
    top, bottom = watch
    agent = Agent()
    opt = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5)
    hist = defaultdict(list)
    start = time.time()
    for it in range(iters):
        rec = defaultdict(list)
        p, r = drop_in(pop, rl_trader(agent, top, bottom, rec), N_TRAIN, seed=[TRAIN, number, it])
        kl = update(agent, opt, rec, r)
        hist["profit"].append(p.mean())
        hist["std"].append(agent.log_std.exp().detach().numpy().copy())
        hist["kl"].append(kl)
        if it % 10 == 0 or it == iters - 1:
            el = time.time() - start
            log(f"iter {it}/{iters}: expected profit {p.mean():+.3f}/market, noise {hist['std'][-1].round(3)}, "
                f"kl {hist['kl'][-1]:.4f}, {el / 60:.0f} min elapsed, ~{el / (it + 1) * (iters - it - 1) / 60:.0f} min left")
    return agent, {k: np.array(v) for k, v in hist.items()}


def at_risk(risk, risks, profits):
    """What the simple rule earns at this risk: read off the line through its sizes (held at the ends).
    profits: one number a size, or one array a size (say, profit by market)."""
    order = np.argsort(risks)
    risks, profits = np.asarray(risks)[order], np.asarray(profits)[order]
    i = np.clip(np.searchsorted(risks, risk), 1, len(risks) - 1)
    w = np.clip((risk - risks[i - 1]) / (risks[i] - risks[i - 1]), 0, 1)
    return (1 - w) * profits[i - 1] + w * profits[i]


def compare(agent, snaps, number, n_markets=1000):
    """The agent against plain forecasters and one_line rules of several sizes, in every snapshot of its population.

    Same markets for all. Returns, per snapshot: the traders' expected profits per market (traders, M),
    their risks (s.d. of real profit), the research cost, and the agent's observations and actions.
    """
    out = []
    for i in range(len(snaps["kind"])):
        pop, seed = {k: v[i] for k, v in snaps.items()}, [TEST, number, i]
        rec = defaultdict(list)
        watch = watch_list(pop, [number, i], n_markets)
        runs = [drop_in(pop, rl_trader(agent, *watch, rec, greedy=True), n_markets, seed), drop_in(pop, forecaster, n_markets, seed)]
        runs += [drop_in(pop, forecaster, n_markets, seed, size=z) for z in RULE_SIZES]
        runs += [drop_in(pop, one_line, n_markets, seed, size=z) for z in PUSH_SIZES]
        out.append(dict(profit=np.array([p for p, _ in runs]), risk=np.array([r["profit"][:, -1].std() for _, r in runs]),
                        research=runs[0][1]["research"], obs=torch.stack(rec["obs"]).numpy(), act=torch.stack(rec["act"]).numpy()))
    return out


def check(quick=False):
    """With its last layer zeroed, the greedy agent is exactly a forecaster, and training runs."""
    from arena.evolve import FORECAST, random_population
    pop = random_population(np.random.default_rng(1))
    pop["alpha"][pop["kind"] == FORECAST] = 50
    agent, M = Agent(), 50 if quick else 200
    with torch.no_grad():
        agent.actor[-1].weight.zero_()
        agent.actor[-1].bias.zero_()
    watch = watch_list(pop, n_markets=M)
    rl, _ = drop_in(pop, rl_trader(agent, *watch, greedy=True), M, seed=5)
    fc, _ = drop_in(pop, forecaster, M, seed=5)
    assert np.array_equal(rl, fc), "untrained agent should match the forecaster exactly"
    class Rule:  # one_line is a policy PPO could learn: shift = estimate - price, size unchanged
        dist = staticmethod(lambda ob: torch.distributions.Normal(torch.stack([ob[:, 0], 0 * ob[:, 0]], 1), 1.0))
    rl, _ = drop_in(pop, rl_trader(Rule, *watch, greedy=True), M, seed=5)
    assert np.allclose(rl, drop_in(pop, one_line, M, seed=5)[0], atol=1e-2), "one_line isn't what its docstring says"
    rec = defaultdict(list)
    _, r = drop_in(pop, rl_trader(agent, *watch, rec), M, seed=6)
    before = agent.actor[-1].weight.clone()
    update(agent, torch.optim.Adam(agent.parameters(), lr=LR), rec, r)  # asserts that the recorded data lines up
    assert not torch.equal(before, agent.actor[-1].weight), "an update should change the agent"
    assert at_risk(15, [10, 20], [1.0, 3.0]) == 2.0 and at_risk(99, [20, 10], [3.0, 1.0]) == 3.0
    print("PPO checks passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("pop", nargs="?", help="population name in runs/, e.g. pop or pop_seed1")
    ap.add_argument("--iters", type=int, default=150)
    args = ap.parse_args()
    torch.set_num_threads(1)

    if args.mode == "train":  # one population: train, then test in its snapshots
        check()
        name = args.pop.removesuffix(".npz")
        number, pop = population_number(name), dict(np.load(RUNS / f"{name}.npz"))
        watch = watch_list(pop, number)
        agent, hist = train(pop, args.iters, watch, number, log=lambda s: print(s, flush=True))
        torch.save(agent.state_dict(), RUNS / f"ppo_{name}.pt")
        tests = compare(agent, dict(np.load(RUNS / f"{name.replace('pop', 'snaps', 1)}.npz")), number)
        np.savez(RUNS / f"ppo_{name}_log.npz", top=watch[0], bottom=watch[1], **hist,
                 **{"test_" + k: np.array([t[k] for t in tests]) for k in ("profit", "risk", "research")},
                 test_obs=np.concatenate([t["obs"].reshape(-1, N_OBS)[::50] for t in tests]),
                 test_act=np.concatenate([t["act"].reshape(-1, N_ACT)[::50] for t in tests]))
        print(f"saved runs/ppo_{name}.pt")

    else:  # report: every trained agent vs simple rules, on test markets in several snapshots
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        logs = sorted(RUNS.glob("ppo_*_log.npz"))
        assert logs, "train an agent first"
        rows = (len(logs) + 4) // 5
        fig, ax = plt.subplots(rows, 5, figsize=(20, 3.4 * rows), squeeze=False)
        for a_ in ax.ravel()[len(logs):]:
            a_.axis("off")
        for a_, f in zip(ax.ravel(), logs):
            name, h = f.name.removeprefix("ppo_").removesuffix("_log.npz"), np.load(f)
            profit, risk, cost = h["test_profit"], h["test_risk"], h["test_research"].mean()  # (snapshots, traders, M)
            mean, rk = profit.mean((0, 2)), np.sqrt((risk**2).mean(0))
            se = np.sqrt((profit.var(2) / profit.shape[2]).sum(0)) / len(profit)
            plain, push = slice(2, 2 + len(RULE_SIZES)), slice(2 + len(RULE_SIZES), None)
            print(f"== {name}: {len(profit)} snapshots x {profit.shape[2]} test markets, research costs {cost:.2f} a market")
            for label, j in [("PPO", 0), ("median forecaster", 1), *((f"forecaster size {z}", 2 + i) for i, z in enumerate(RULE_SIZES)),
                             *((f"one-line rule {z}", push.start + i) for i, z in enumerate(PUSH_SIZES))]:
                print(f"   {label:20s} net {mean[j] - cost:+.2f} +- {se[j]:.2f}, risk {rk[j]:.1f} | by snapshot {(profit[:, j].mean(1) - cost).round(1)}")
            for label, k in (("plain forecaster", plain), ("one-line rule", push)):
                d = profit[:, 0] - at_risk(rk[0], rk[k], profit[:, k].swapaxes(0, 1))  # on the same markets
                print(f"   {label} at PPO's risk: net {at_risk(rk[0], rk[k], mean[k]) - cost:+.2f}; PPO minus it:"
                      f" {d.mean():+.2f} +- {np.sqrt((d.var(1) / d.shape[1]).sum()) / len(d):.2f}")
            # What it learned: each action regressed on the (standardised) features.
            X = h["test_obs"]
            X = (X - X.mean(0)) / (X.std(0) + 1e-9)
            for j, what in enumerate(["valuation shift", "log size multiplier"]):
                y = h["test_act"][:, j]
                coef = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]
                top3 = np.argsort(-np.abs(coef[1:]))[:3]
                print(f"   {what}: mean {y.mean():+.3f}, s.d. {y.std():.3f}; biggest drivers: "
                      + ", ".join(f"{FEATURES[k]} {coef[1 + k]:+.3f}" for k in top3))
            prof = h["profit"]
            w = min(10, len(prof))
            a_.plot(prof, color="tab:blue", alpha=0.3, label="each iteration")
            a_.plot(np.arange(w - 1, len(prof)), np.convolve(prof, np.ones(w) / w, "valid"), color="tab:blue", label="10-iteration average")
            a_.axhline(mean[1], color="black", ls="--", lw=1, label="median forecaster (tests)")
            a_.axhline(mean[0], color="tab:red", ls="--", lw=1, label="PPO (tests)")
            a_.set_title(name)
            a_.set_xlabel("PPO iteration (400 markets each)")
            a_.set_ylabel("profit per market, before research")
        ax[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "phase4_ppo.png", dpi=120)
        print("chart saved to figures/phase4_ppo.png")
