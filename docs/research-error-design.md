# Research error: design

Status: **approved (2026-11-22). Step 1 built (order book, see "Step 1 result"). Step 3 built
(2026-12-22) with one change: research no longer evolves (see "Step 3"). Step 2 not started.**

## Problem

An estimate is the truth plus one error fixed for the whole market. So it moves exactly with the truth
whatever it cost, and a trader that remembers its first estimate can remove much of the error (all of
it in the current market, where every event opens at 50%). Paying for research must buy both the level
and the moves, and nothing a trader can work out from its own past may improve on what it bought.

## Approaches

| approach | error removed from memory, at tick 5 / 20 / 100 / 180 | verdict |
|---|---|---|
| today: fixed error | 36% / 35% / 29% / 11% | broken |
| error drifts, half-life 20 ticks | 31% / 16% / 2% / 0% | still leaks; drifting faster can leak more (27% at tick 20 from history alone at 1 tick) |
| **noisy looks, best guess (proposed)** | 0% / 0% / 0% / 0% | leak-free by construction |

Share of squared error removed by a fitted attacker that sees the trader's whole history, the public
opening and the news times. Tested out of sample on 30,000 markets; a throwaway test, with no trading.

## The rule

1. **A look.** Each tick a researcher sees the hidden lead as it was 2 ticks earlier, plus fresh normal
   noise. Half the noise variance is shared by everyone in the market, as now.
2. **The estimate.** The exact chance of YES given all its looks so far, the public opening and the
   public news times. Given the news times the lead is linear and normal, so a Kalman filter is exact:
   `p = sum over k of Binom(k; left, 0.02) * Phi(m / sqrt(P + left + 25k))`, with m and P the filter's
   mean and variance of the lead now.
3. **The price of research.** The look's s.d. is `3.73 * (0.25 / spend) * exp(2z)` lead points. 3.73
   gives a $0.25 forecaster today's average error (0.057). The form keeps the approved cost curve and
   the effect of luck z. No spend still means no research trading.
4. **The public opening** becomes the exact chance given a public look at the start (s.d. 3.07 points,
   which keeps its 0.3 of log-odds noise). Today's is the truth shifted by noise, which isn't a best
   guess.
5. **News traders** get one look at a jump, at once, with the same noise. They shrink it by how
   reliable it is and apply it to the level implied by the last price. They never see the true change.
6. **Unchanged:** the truth, scoring, insiders, retail and makers. Makers get no research in this change.

## What research buys

| spend a market | error today | error proposed | share of the truth's 10-tick moves seen: today | proposed | jump learned at once |
|---|---|---|---|---|---|
| none | - | 0.246 | - | 0% | - |
| $0.025 | 0.132 | 0.140 | 67% | 3% | 2% |
| $0.0625 | 0.091 | 0.096 | 68% | 11% | 10% |
| $0.25 | 0.057 | 0.057 | 68% | 40% | 64% |
| $1 | 0.044 | 0.043 | 68% | 62% | 97% |
| $2.50 | 0.041 | 0.040 | 68% | 66% | 99% |

Error is the root mean square distance from the true probability over all ticks.

## What it changes, knowingly

- Forecasters are better early (error 0.048 against 0.059 in the first 10 ticks) and worse late
  (0.090 against 0.067 in the last 20), since the same doubt about the lead matters more near the end.
- A crowd of 15 is slightly less accurate (0.053 against 0.050).
- Either can move maker profit and the price gap in either direction. No economics was run while
  choosing this, so that it couldn't be tuned to a result.
- It assumes a researcher knows how good its own research is.
- A trader can still improve on its research with prices and other wallets. That is real information.

## Checks, written before the code

1. The fitted attacker removes under 2% of squared error at 5, 20, 100 and 180 ticks, with a spread
   start and with a known 50% start.
2. Estimates and the opening match outcomes within 4 standard errors at 200, 100, 10 and 1 ticks left.
3. No research equals the public view. Error falls, and moves seen rise, at every step up in spend.
4. No future information: changing the lead from tick s changes no forecaster before s + 2, and no
   news trader before the jump has landed.
5. YES and NO mirror exactly, expected profit equals real profit, money balances, and the order book
   stays under 5x slower (the filters add an estimated 0.8 s a generation before optimising).
6. Planted bugs (no delay, fixed error, noise left out of P, unshrunk jumps) each fail a check.

## Step 1 result

Built in `arena/events.py` (`chance`, the opening) and `arena/ecology.py` (`estimates`, `jump_move`).

- All checks pass: 18 event, 17 book and 36 role checks, 7 of them new.
- Six planted bugs were each caught: no delay, a fixed error, noise left out of the doubt, unshrunk
  jumps, news traders reading the true move, and unshared noise.
- The first planting found that no check caught the last two, so two checks were added.
- One check was corrected: the opening is 0.3 of log-odds off on 10-90c events, where it was set; it is
  0.32 over all events.
- The current market's 36 reference results are unchanged.
- Speed: 1.39x the current market (gate limit 5x; it was 0.69x).

Not a gate (gate 2's setting, 6 seeds, 37000-37005, a market):

| | before | after |
|---|---|---|
| makers | -34.0 +- 2.5 | -16.9 +- 4.0 |
| news traders | +36.3 +- 2.0 | +25.2 +- 1.3 |
| forecasters | +93.0 +- 5.2 | +87.8 +- 5.1 |
| retail | -76.3 +- 0.7 | -79.7 +- 1.5 |
| price gap | 0.078 | 0.083 |

## Steps, each needing its own yes

1. **Order book:** build the rule test-first, rerun the checks of stages 1-3, stop and report
   (about an hour). No search and no gate.
2. **Decide on gate 3:** whether makers need research at all, and what to do about retail's limit and
   sizes, cartels and time left (the audit's open list). Then seal one gate on unused seeds.
3. **Current market:** the same rule with a known 50% start and the exact probability, which also
   fixes the README's other known issue. Forecasters would then see news times, and the Kalman trader
   needs a new job, since there would be no fixed error to learn. Phases 2-4 rerun (about 8 hours).

## Step 3: the current market

Approved 2026-12-22.

**The rule.** As above, with every event starting at a known 50% and two differences:

- **No delay.** The 2-tick delay leaves room for the order book's news traders; this market has none.
  On frozen populations, prices absorbed 2% of a jump after one tick with the delay and 64-69% without.
  Profit scores were about as noisy either way (standard error 0.3-0.5 a market on 600 markets,
  against 0.03 on 1,000 with the old rule).
- **The gene is the look's noise** (s.d. in lead points), and a market's research costs
  `PRICE x 3.73 / noise`. So PRICE is what the design's research costs, in dollars. (Its average error is 0.057 with the
  order book's delay. Without the delay it turned out to be 0.053.)

**Why the price can't just be carried over.** Under the old rule 4x the research added $0.30-0.50 a
market to one forecaster's gross profit. Under the new one it adds $25-35, for about $2, when the
others stay as they are. What a whole evolving population does is not known.

**How PRICE is chosen** (written before any run):

1. Run 100 generations at each PRICE in 0.2, 0.6, 2 and 6, on seeds 900 and 901, which nothing else
   uses. No PPO, no watchers and no hunting.
2. A price qualifies if, over generations 50-99 on both seeds:
   - forecasters average 5-60% of the bots, and there is never a generation without one;
   - their median noise is at least a factor of 2 inside its limits (0.05 and 500);
   - that median has settled: generations 50-74 and 75-99 differ by less than a factor of 1.5.
3. Of those, take the one whose forecasters' average error is closest to 0.057, the old market's.
4. If none qualifies, stop and rethink. Don't add conditions or prices to get a pass.

**The Kalman trader is retired.** Its job was to learn a fixed error, which no longer exists. Mixing the
estimate with the price instead would only shrink the position: `size x (mix - price)` with
`mix = w x estimate + (1 - w) x price` is `w x size x (estimate - price)`.

### Result of the sweep (2026-12-22): no price qualifies

Generations 50-99, seeds 900 / 901:

| PRICE | forecasters, average share | generations without any | price gap now | why it fails |
|---|---|---|---|---|
| 0.2 | 56% / 66% | 2 / 0 | 0.140 / 0.149 | extinction, share, noise at its limit |
| 0.6 | 40% / 25% | 2 / 3 | 0.136 / 0.178 | extinction |
| 2 | 62% / 62% | 0 / 0 | 0.174 / 0.195 | share, never settles |
| 6 | 21% / 48% | 1 / 1 | 0.201 / 0.200 | extinction |

**Why: an arms race.** Research pays by being better than the other forecasters', not by being good. So
each line buys more and trades bigger, profits after research fall to nothing, the forecasters die back
or die out, and prices drift up to 49 cents from the truth. A few newcomers with cheap research then
earn a fortune, multiply, and the race starts again, every 20-50 generations. It happens at every price
tried, so a fifth price isn't the answer.

**The change.** What the arena asks about being copied doesn't need research to evolve. So every
forecaster gets the design's look (3.73 lead points; average error 0.053 here, 0.057 with the order book's delay) for a fixed $0.60 a market,
about what evolved forecasters paid before ($0.58-0.71). Size, strategy and numbers still evolve. The
race stays available (`arena.evolve --race`) as a result of its own.

**The one test of it** (written before the run): 100 generations on seeds 910 and 911, unused so far. It
passes if, over generations 50-99 on both, forecasters average 5-60% of the bots and never die out.
There is nothing to tune. If it fails, stop and ask.

**Result: it passes.** Over generations 50-99:

| seed | forecasters, average (lowest-highest) | price gap now | forecaster profit after research | news priced in after 1 tick |
|---|---|---|---|---|
| 910 | 30% (15-45%) | 0.035 | +0.79 | 63% |
| 911 | 28% (11-41%) | 0.037 | +0.88 | 63% |

The boom-and-bust is milder: the fewer forecasters there are, the more each earns (correlation -0.71 and
-0.76). An extra run with watchers (seed 910) looks the same: 26% (13-40%), gap 0.036.

### Found on the way: a one-line rule beats everything (2026-12-22)

On the trial population (seed 910, 100 generations), a forecaster that **bids twice as far from the last
price as its estimate says** nets +9 to +19 a market on 400 markets in each of three snapshots, where a
plain forecaster nets about 0. Real and expected profit agree, so it isn't a scoring fault.

First guess, wrong: that averaging many cautious estimates makes the price under-react. If so, the rule
would earn nothing when all forecasters share the same noise. It earned more (+28 and +33).

What does explain most of it, by switching momentum bots off (300 markets, snapshots 1 and 3, noise
half shared as usual): +18.5 falls to +3.6, and +20.1 to +3.1. With all noise shared as well (snapshot 1)
it is -3.5. Momentum bots' orders push the price away from what forecasters believe. Forecasters earn
money correcting that, and a trader that reacts harder takes it from them. Evolution can't find the rule
because the genome has no gene for it.

So PPO is compared with two simple rules at equal risk, plain forecasters and this one
(`ppo.one_line`). That was decided before the five-seed rerun trained any agent.
