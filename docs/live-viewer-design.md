# Live viewer: design

Status: **approved (2026-11-23), not built.** Scheduled for later; see [status.md](status.md).

## Why

To watch the ecology while it runs: who is winning, and how. It's for understanding the bots and for
demo recordings. The look is a cartoon in the style of explainer videos about evolution: little
creatures you can follow, smooth motion, charts that grow as you watch. The characters are our own.

## What you see

**Population panel.** Each trader type is a colour. The share of each type grows or shrinks as a
smooth stacked chart, one step a generation. At the end of a generation winners split in two and
losers fade.

**Market panel**, one market slowed down (about 1-20 ticks a second, with play, pause and speed):

- Each bot is a creature in its type's colour. A trade is a creature walking up to the stall.
- The price is a big dial or bar, with the true probability as a ghost marker beside it.
- **Order book:** bids and asks are creatures queuing on the two sides of a counter at their prices;
  a trade is two of them meeting in the middle.
- **Current (LMSR) market:** it has no book, so the panel is the price against the truth, with each
  trade marked by who made it.

Each generation the population panel updates and one market from that generation replays next to it,
while the next generation is computed.

## Approaches

| approach | verdict |
|---|---|
| **1. Live 2D in the browser:** Python runs the simulation and streams it to a local web page that draws the creatures | **chosen:** live, interactive, can be screen-recorded |
| 2. Rendered video (Manim or Blender) | later: closest to a polished explainer video, but not live |
| 3. Live 3D in the browser (three.js) | later: about twice the work of 1 |

The data feed from 1 is what 2 and 3 would use, so neither throws 1 away.

## How

- **Feed:** each generation, the type shares and profits, plus a full record of one market: price,
  truth and every trade with who made it. The order book already records one market's ticks with
  `ecology.run(..., trace=True)`. The current market needs a one-market record added to `simulate`.
- **Link:** a small local server using only Python's standard library, streaming to one HTML page
  with no build step and no new dependencies.
- **Order of work:** the order-book market panel first (it can replay a single market today), then
  the current market's populations. Order-book populations come once stage 4 exists.

## Rules

- **Every animated trade is a real recorded trade.** The animation never invents or smooths away what
  the simulation did.
- **Watching changes no result:** the current market's 36 reference results and every check stay
  identical, and the viewer never overwrites anything in `runs/`.
- It runs locally and is read-only.

## Size

About half a day for a first version of the current market's view, and about two hours more for the
order-book counter.
