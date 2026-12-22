"""Every module's checks in one command. It never trains anything and writes no files.

    python -m arena.check          # quick: the current market and its bots
    python -m arena.check --full   # bigger samples, plus the order book (a few minutes)
"""
import argparse
import importlib
import io
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout

QUICK = ["market", "measure", "evolve", "wallets", "ppo", "hunt", "decay"]
SLOW = ["events", "book", "ecology"]


def run(name, quick):
    out, start = io.StringIO(), time.time()
    module, error = importlib.import_module(f"arena.{name}"), ""
    try:
        with redirect_stdout(out):
            module.run_checks() if name in SLOW else module.check(quick)
    except (Exception, SystemExit) as e:
        error = f"{type(e).__name__}: {e}"
    return name, error, time.time() - start, out.getvalue()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    full = ap.parse_args().full
    failed, start = [], time.time()
    with ProcessPoolExecutor(4) as pool:
        for job in as_completed([pool.submit(run, name, not full) for name in (SLOW if full else []) + QUICK]):
            name, error, took, out = job.result()
            print(f"{'FAIL' if error else 'ok  '} {name:8s} {took:4.0f}s  {error}", flush=True)
            if error:
                failed.append(name)
                print(out)
    print(f"{'FAILED: ' + ', '.join(failed) if failed else 'all checks passed'} in {time.time() - start:.0f}s")
    raise SystemExit(bool(failed))
