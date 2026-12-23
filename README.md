# Prediction Arena

**Can a trader keep its edge when everyone can see its trades?**

On Polymarket, every trade is public. If you find a good strategy, anyone can watch your wallet and
copy it. This project tests what happens next, using simulated prediction markets full of trading
bots that compete, die out and evolve.

A simulation can do something real markets can't: it knows the true probability of every event. So it
can tell skill from luck.

**The answer so far: yes. In this simulated market, being copied helps the trader. Copying a little pays a
little, and copying a lot loses money.**

![The trader's profit when left alone, copied and bet against, in five populations](figures/copying.png)

## How it works

1. **An event.** A hidden score moves up and down at random, like the lead in a match. If it ends
   above zero, YES pays $1. Otherwise YES pays nothing.
2. **A market.** Bots buy and sell YES shares between $0 and $1. The price is the crowd's guess at the
   probability.
3. **The bots.** Each starts every market with $100.

   | bot | what it does |
   |---|---|
   | forecaster | pays for research, then trades when the price looks wrong |
   | trend bot | follows or bets against recent price moves |
   | watcher | copies or bets against another trader's wallet |
   | punter | trades at random; its losses are what the others compete for |

4. **Evolution.** After 400 markets the worst 20 of the 100 strategy bots are replaced by slightly
   changed copies of better ones. Then it starts again, for 1,000 generations.
5. **The test.** Drop in a trained AI trader (PPO, a reinforcement-learning method), let the others
   copy it, and see what it still earns. Everything is repeated in five separate populations.

## What I found

**1. Being copied helps.** Copiers buy just after the trader buys. That pushes the price up before the trader
sells. With ten bots each copying a quarter of its position, the trader earned 1.6 to 2.4 times as much in all
five populations.

**2. Copying only works in small amounts.** Those ten bots lost money in four populations and about broke even
in the fifth. Copying a quarter of the position in total earned a little in four of five. When I planted ten
copiers in the evolving populations, they were gone after one or two generations.

**3. Betting against it hurts both sides.** When the ten bots held the opposite position, the trader lost half
to all of its profit, but they lost money too.

**4. The AI trader isn't that clever.** It earns far more than a plain forecaster. But a one-line rule,
"bid twice as far from the last price as your estimate says", does a bit better at the same risk:

| profit per market, after research | population 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| plain forecaster | $1.19 | $0.37 | $0.30 | $0.24 | $0.53 |
| AI trader (PPO) | $10.17 | $7.46 | $4.64 | $6.86 | $10.12 |
| one-line rule | **$10.94** | **$8.07** | **$5.42** | **$9.12** | **$10.25** |

(These five populations evolved without watchers, so they aren't the five in the chart. Across all ten, the
rule won eight, tied one and lost one.)

**5. Even a small fee makes prices worse.** Without fees, the price is about 4 cents from the truth. A fee
of 0.2 cents a share makes that about 9 cents, and a 1 cent fee about 13.

All the details: [results from December 2026](docs/results-2026-12.md).

## What to be careful about

- **It's a simulation.** Copiers here always trade one step late and never refuse a bad price. Smarter
  copiers might do better.
- **An earlier version said the opposite.** In [November](docs/results-2026-11.md), copying hurt the trader. That
  version had a flaw: bots could work out the true probability from their own first estimate. I fixed it and
  ran everything again.
- **A more realistic market isn't ready.** The version with a real order book
  [failed its latest test](docs/order-book-design.md#third-gate-failed-close-2026-12-22), on two of seven
  conditions.

## Run it

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # macOS/Linux: .venv/bin/pip
.venv/Scripts/activate                          # macOS/Linux: source .venv/bin/activate

python -m arena.check                 # is everything working? (about 20 seconds)
python -m arena.evolve --watchers     # evolve a population (about 30 minutes)
python -m arena.ppo train pop_watch   # train the AI trader in it (about 15 minutes)
python -m arena.hunt pop_watch        # copy it, and bet against it (about 5 minutes)
python -m arena.hunt report           # draw the chart above
```

That makes population 0. For the others, add `--seed 1` to `arena.evolve` and use `pop_watch_seed1`, and so on.

## Where things are

| | |
|---|---|
| `arena/` | the code: `market.py`, then `evolve.py`, `ppo.py` and `hunt.py` for the experiments above |
| `docs/` | [detailed results](docs/results-2026-12.md), designs, and [what's next](docs/status.md) |
| `figures/` | charts |
| `arena/events.py`, `book.py`, `ecology.py` | a more realistic market with an order book, [still being built](docs/order-book-design.md) |

## Data

The order-book market's small traders are modelled on two openly licensed files (CC BY 4.0), which
aren't in the repo. `arena/retail_data.py` says where to get them.

- B. Qin and R. Yang, [Polymarket-v1 Database](https://huggingface.co/datasets/TimeSeventeen/Polymarket-v1)
  ([paper](https://arxiv.org/abs/2606.04217)): July 2024 on-chain fills. Only aggregates are used here.
- C. G. Kurg, [Displayed depth and the realized cost of size on Polymarket](https://zenodo.org/records/24292871)
  (Vultax Research Note 2026-017): used to check the cleaning of the first.
