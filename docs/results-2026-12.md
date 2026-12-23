# Detailed results, December 2026

Phases 1-4 rerun on the corrected market, with five separate populations instead of three (seeds 0-4).
What changed and why: [research-error-design.md](research-error-design.md), step 3. The old numbers:
[results-2026-11.md](results-2026-11.md).

Words used below:

- **Profit** is per market. Each trade is valued at the true probability when it was made, which takes
  out the luck of how the event ended. "After research" takes off the $0.60 that research costs.
- **Risk** is the standard deviation of real profit between markets, in dollars. Over several snapshots it is
  the root mean square of each one's.
- **+-** is one standard error over test markets.

## What evolves (`arena/evolve.py`, 1,000 generations)

Generations 500-999. Every forecaster buys the same research, so only sizes, strategies and numbers evolve.

| population | forecasters, average (lowest-highest) | forecaster's typical profit after research | price gap when set |
|---|---|---|---|
| 0 | 26% (5-45%) | +0.37 | 0.040 |
| 1 | 27% (5-48%) | +0.33 | 0.037 |
| 2 | 28% (8-46%) | +0.36 | 0.036 |
| 3 | 28% (12-53%) | +0.35 | 0.036 |
| 4 | 27% (7-52%) | +0.34 | 0.038 |

- "Typical" is the median generation. Averages are higher (0.77 to 7.72), because now and then a herd of
  trend bots loses a fortune to a few forecasters in a single generation.
- The fewer forecasters there are, the more each earns (correlation -0.23 to -0.69).
- After one tick, prices contain 63% of the news.
- With wallet watchers allowed, the picture is the same. Copiers and faders are each about half a percent of the bots.

![Population 0](../figures/phase2.png)

**When research quality evolves too, it becomes an arms race.** Forecasters outspend each other until
profits vanish and they die back or out, and the price drifts up to 49 cents from the truth. It happened
at all four research prices tried. That is why research is fixed (`--race` turns it back on).

## Fees (300 generations, generations 100-299)

| fee a share | price gap when set, populations 0-4 | forecasters' typical size |
|---|---|---|
| none | 0.036 0.036 0.038 0.036 0.038 | 69-77 |
| 0.2c | 0.093 0.093 0.077 0.088 0.085 | 28-34 |
| 1c | 0.120 0.135 0.139 0.127 0.139 | 11 |

A 0.2c fee more than doubles the pricing error in every population, and 1c more than triples it. The fee
eats the small corrections forecasters live on, so they trade less.

## The trained trader, PPO (`arena/ppo.py`)

Trained for 150 iterations (60,000 markets) in each of ten populations, then tested on 1,000 new markets
in each of five snapshots of its population. The two simple rules are read off at PPO's own risk, by
interpolating between sizes. (The plain forecaster needs sizes of 200-400 to take that much risk; bots in the
population may only use 100.) Profit after research:

| population | PPO's risk | plain forecaster | PPO | one-line rule |
|---|---|---|---|---|
| 0 | 21.2 | +1.19 | +10.17 | +10.94 |
| 1 | 21.1 | +0.37 | +7.46 | +8.07 |
| 2 | 17.6 | +0.30 | +4.64 | +5.42 |
| 3 | 19.5 | +0.24 | +6.86 | +9.12 |
| 4 | 21.6 | +0.53 | +10.12 | +10.25 |
| 0, with watchers | 19.3 | +0.01 | +6.47 | +6.61 |
| 1, with watchers | 20.5 | +0.19 | +6.86 | +7.76 |
| 2, with watchers | 20.1 | +0.77 | +8.78 | +8.74 |
| 3, with watchers | 18.9 | +0.07 | +6.30 | +6.78 |
| 4, with watchers | 19.5 | -0.30 | +7.55 | +6.69 |

PPO's standard errors are 0.17-0.22. Its difference from the rule, on the same markets, is known to 0.05-0.10.

- **The rule:** bid twice as far from the last price as your estimate says (`ppo.one_line`). It beats
  PPO in eight of ten populations, ties in one (2, with watchers) and loses in one (4, with watchers).
- **Where the money comes from:** trend bots' orders push the price away from what forecasters believe.
  Forecasters earn money correcting that. A trader that reacts harder takes it from them. Without trend
  bots most of the profit goes
  ([how that was checked](research-error-design.md#found-on-the-way-a-one-line-rule-beats-everything-2026-12-22)).
- PPO was still improving slowly when training stopped, so longer training might close the gap.

## Being copied (`arena/hunt.py`)

Ten bots are pointed at PPO's wallet. Each holds a quarter of its position, one tick late, so together they
copy 2.5 times what it holds. Then the same ten bet against it instead. 1,000 markets, the same ones each
time. The trader's profit is after research.

| population | left alone | copied | bet against | each copier | each bot betting against |
|---|---|---|---|---|---|
| 0 | +6.11 | +10.91 | +1.82 | -0.79 | -1.59 |
| 1 | +6.37 | +9.93 | +3.02 | -0.09 | -1.87 |
| 2 | +10.59 | +25.32 | -0.31 | -2.99 | -2.57 |
| 3 | +5.92 | +11.91 | +0.84 | -0.97 | -2.01 |
| 4 | +9.31 | +17.45 | +2.30 | -1.42 | -2.23 |

The bots' standard errors are 0.10-0.11, so population 1's copiers can't be told from break-even.

![What does being copied cost?](../figures/copying.png)

**What counts is how much is copied, not by how many.** One bot copying a quarter of the position and ten
copying a fortieth each give the same result. The copiers' profit together, and what the trader gains:

| copied in all, times the position | 0 | 1 | 2 | 3 | 4 | the trader gains |
|---|---|---|---|---|---|---|
| 0.25 | +0.33 | +0.80 | -0.25 | +0.45 | +0.31 | +0.35 to +1.30 |
| 0.5 | +0.42 | +1.41 | -1.07 | +0.59 | +0.25 | +0.69 to +2.63 |
| 1 | -0.14 | +2.02 | -4.48 | -0.04 | -1.00 | +1.39 to +5.42 |
| 2.5 | -7.88 | -0.95 | -29.91 | -9.66 | -14.18 | +3.55 to +14.73 |

(Columns 0-4 are populations. Standard errors: 0.1, 0.2, 0.4 and 1.0-1.1 by row.) So copying a little earns
a little in four of five populations, and copying a lot loses. The trader gains either way.

- **Why copying helps the trader.** Copiers buy just after it buys, which pushes the price its way before it
  sells. For every 100 shares it buys, the next tick's price rises 0.5-1.2c when left alone and 1.7-3.4c when
  copied, and falls 0.6-1.1c when bet against (slopes of a regression). Its profit from opening positions
  barely changes. It loses less when closing them.
- **So heavy copying doesn't last.** Ten copiers planted in an evolving population were gone after one or two
  generations in all ten runs. Without planting, bots that watch wallets rarely find PPO's.
- **Betting against its whole position** hurts it, but costs the attackers too, so evolution has no reason to
  keep them. **Betting against each of its latest trades** at full size backfires: the trader earns the same or
  more (+0.14 to +43.62) and each attacker loses 29 to 67.
- **Its edge didn't fade.** Over 200 generations the frozen PPO's typical profit (before research) went
  from 6.5-8.8 in the first 25 to 6.4-8.4 in the last 25.
- **What was dropped.** The planted runs were meant to include a control, the same copiers following another
  wallet. The copiers died so fast that only 2 of 200 comparisons could be made, so it isn't used.

**This reverses November's result.** There, ten fixed copiers like these cut the trader's profit by 16%, 5%
and 19% (standard error under 1%) and earned +0.33, +0.26 and +0.44 each (November's code and populations,
rerun). The -37% and -22% reported then were for groups of about 70 copiers that had evolved. Which part of
the fix flipped it wasn't tested.

## Copying the leaderboard (`arena/wallets.py`)

One bot with no research copies the average position of the ten wallets with the most profit. The forecaster
is dropped into the same markets instead, and pays for its research. 2,000 markets.

| population | copier (risk) | plain forecaster (risk) |
|---|---|---|
| 0 | +0.48 (6.0) | -0.08 (12.6) |
| 1 | +0.71 (7.7) | +0.64 (14.0) |
| 2 | +0.93 (8.8) | +0.47 (15.2) |
| 3 | +0.24 (6.1) | +0.21 (13.1) |
| 4 | +0.65 (7.0) | +0.52 (13.5) |

Standard errors are 0.05-0.06 for the copier and 0.17-0.21 for the forecaster. So one small copier does at
least as well as paying for research, at about half the risk. Copying only the top wallet lost money or about
broke even in four of five populations.

## What to be careful about

- Copiers here use market orders with no price limit, and always trade one tick late. A copier that
  refused to chase the price might do better. That hasn't been tried.
- The simple rules were run at only a few sizes, and their profit at PPO's risk is read off straight lines
  between them. That can shift a close result: in watcher population 2, adding a size moved the rule from
  +8.74 to +8.81, against PPO's +8.78. That one is counted as a tie.
- Standard errors cover the luck of the test markets. Differences between populations are larger, so look
  at all five.
- The market maker is a formula with money to lose, and trading is free by default. The
  [order-book market](order-book-design.md) is meant to be more realistic, but it hasn't passed its tests.

## Reproduce

The runs were made on GitHub Actions from the branch `rerun-2026-12` (`.github/rerun.sh`). Run files
aren't in the repo. With them in `runs/`:

- `python -m arena.ppo report`, `arena.decay report` and `arena.hunt report` print the tables and draw the charts;
- `python -m arena.hunt pop_watch` (then `pop_watch_seed1` to `4`) reruns the copying tests;
- `python -m arena.wallets` reruns the leaderboard test.

The copying and leaderboard tests were rerun on this code after a review, on new markets. The numbers barely moved.
