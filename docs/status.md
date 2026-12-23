# Where this stands (2026-12-22)

A note to pick the work up from. Results: [results-2026-12.md](results-2026-12.md). Designs:
[research-error-design.md](research-error-design.md) and [order-book-design.md](order-book-design.md).

## Done

1. **Research fix on the current (LMSR) market.** Research is noisy looks at the hidden lead, the true
   probability is exact, and every random stream is separate. Research quality no longer evolves, because
   that became an arms race.
2. **Phases 2-4 rerun on five seeds.** Being copied helps the trader, and copying
   pays only in small amounts; a one-line rule beats PPO in eight of ten populations.
3. **One check command,** `python -m arena.check` (about 20 seconds, saves no results).
4. **Order book, stages 1-2** passed. **Stage 3 failed its third gate** on two of seven conditions: one
   maker can profitably undercut the rest, and makers' profit where no institution trades is too noisy.

## To do, in order

1. **Order book: decide how makers' spreads are chosen.** Undercutting may stop paying about where
   makers' profit reaches zero, so let makers evolve and see if they settle there. Stages 4-5 wait for this.
2. **Copiers with a price limit** (current market): do large ones still lose?
3. **Live viewer** ([live-viewer-design.md](live-viewer-design.md)): a cartoon view of one market
   slowed down, with its order book, and the populations evolving. A 2D browser page was chosen; video
   and 3D come later. About half a day, and doesn't depend on 1-2.

## Before letting anyone else's bot in

A trading function is handed the true probabilities (`truth`) and the research object, because test oracles
need them. The bots here don't use them. A bot from outside must not be given either.

## Rules for this work

- Seeds already used: 1000s, 2000s, 5000-7999, 9000s, 10000-15001, 30000-37005, 40000-43013.
  Gates use new ones. Current market: 0-4, 900-901, 910-911.
- `python -m arena.evolve` runs 1000 generations and overwrites `runs/pop.npz`. `python -m arena.ecology search` overwrites `runs/stage3_setting.npz`.
- Checks: `python -m arena.check`, and `--full` for bigger samples and the order book (2-5 minutes).
- Data: Kalshi's API isn't used (its terms don't allow it). Recheck Polymarket's terms before any
  commercial use. Downloaded data stays in `data/`, which isn't committed.
- Not-a-gate numbers (gate 2's setting, seeds 37000-37005, a market): makers -16.9 +- 4.0, news
  traders +25.2, forecasters +87.8, retail -79.7, price gap 0.083.
