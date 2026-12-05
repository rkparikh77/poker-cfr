"""Every number in the README.

    python experiments.py          # ~2 min; writes results/*.json, results/*.png, web/strategy.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from solvers import ExternalSamplingMCCFR, TabularCFR, best_response_value, exploitability, run
from tree import build, uniform, values
from validate import lockstep, openspiel_exploitability

os.makedirs("results", exist_ok=True)
os.makedirs("web", exist_ok=True)


def kuhn_checks():
    t = build("kuhn")
    s = TabularCFR(t, "cfr+")
    for _ in range(20000):
        s.step()
    avg = s.average()
    k = {key: i for i, key in enumerate(t.infoset_keys)}
    bet = lambda key: float(avg[k[key], 1])
    alpha = bet("J|")
    out = {
        "iterations": 20000,
        "exploitability": exploitability(t, avg),
        "value_player1": float(values(t, avg)[0]),
        "theory_value_player1": -1 / 18,
        "p1_bets_jack": alpha, "p1_bets_queen": bet("Q|"), "p1_bets_king": bet("K|"),
        "king_to_jack_bet_ratio": bet("K|") / alpha if alpha > 1e-6 else None,
        "p1_calls_with_queen_after_check_bet": bet("Q|pb"), "theory_queen_call": alpha + 1 / 3,
        "p2_bluffs_jack_after_check": bet("J|p"),
    }
    print("Kuhn:", {a: round(b, 4) if isinstance(b, float) else b for a, b in out.items()})
    return out


def leduc_curves(iters=4000):
    t = build("leduc")
    og, km, leaves = lockstep(t, "leduc")
    curves, finals = {}, {}
    for v in ("cfr", "cfr+", "lcfr", "dcfr"):
        s = TabularCFR(t, v)
        curves[v] = run(t, s, iters, log_every=20)
        finals[v] = s.average()
        print(f"Leduc {v:5s}: exploitability {curves[v][-1][2]:.2e} after {iters} iterations, {curves[v][-1][1]:.1f}s")
    m = ExternalSamplingMCCFR(t)
    curves["mccfr"] = run(t, m, 40 * iters, log_every=800)
    print(f"Leduc mccfr: exploitability {curves['mccfr'][-1][2]:.2e} after {40*iters} iterations, {curves['mccfr'][-1][1]:.1f}s")
    best = finals["dcfr"]
    check = {v: {"mine": exploitability(t, finals[v]), "openspiel": openspiel_exploitability(og, km, finals[v])} for v in finals}
    return t, curves, best, check, leaves


def exploit_study(t, nash):
    """Exact EV (chips per hand, averaged over both seats) against fixed, readable opponents."""
    L = t.legal
    keys = t.infoset_keys

    def make(rule):
        s = np.zeros(L.shape)
        for i, k in enumerate(keys):
            s[i, rule(k, L[i])] = 1.0
        return s

    def strong(k):
        cards = k.split("|")[0]
        return cards[0] == "K" or cards[0] == cards[1]

    opponents = {
        "calling station (always calls)": make(lambda k, l: 1),
        "maniac (raises whenever allowed)": make(lambda k, l: 2 if l[2] else 1),
        "rock (bets only K or a pair, folds J to a bet)": make(
            lambda k, l: (2 if l[2] else 1) if strong(k) else (0 if l[0] and k[0] == "J" else 1)),
        "random": uniform(t),
    }
    mine0, mine1 = t.infoset_player == 0, t.infoset_player == 1

    def ev(me, opp):                     # me plays both seats once
        as_p1 = values(t, np.where(mine0[:, None], me, opp))[0]
        as_p2 = -values(t, np.where(mine1[:, None], me, opp))[0]
        return 0.5 * (as_p1 + as_p2)

    rows = []
    for name, opp in opponents.items():
        br = np.where(mine0[:, None], best_response_value(t, opp, 0)[1], best_response_value(t, opp, 1)[1])
        rows.append({"opponent": name, "nash_ev": ev(nash, opp), "best_response_ev": ev(br, opp),
                     "best_response_exploitability": exploitability(t, br)})
        print(f"  vs {name:48s} Nash {rows[-1]['nash_ev']:+.3f}  best response {rows[-1]['best_response_ev']:+.3f}"
              f"  (BR itself exploitable by {rows[-1]['best_response_exploitability']:.3f})")
    return rows


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    style = {"cfr": ("#9498a0", "CFR (2007)"), "cfr+": ("#efb118", "CFR+ (2014)"), "lcfr": ("#ff725c", "Linear CFR (2019)"),
             "dcfr": ("#4269d0", "Discounted CFR (2019)"), "mccfr": ("#3ca951", "Monte Carlo CFR, external sampling")}
    for v, (c, lab) in style.items():
        it, sec, e = zip(*curves[v])
        if v != "mccfr":
            axes[0].loglog(it, e, color=c, lw=2, label=lab)
        axes[1].loglog(np.maximum(sec, 1e-3), e, color=c, lw=2, label=lab)
    if os.path.exists("results/deep_cfr.json"):
        d = json.load(open("results/deep_cfr.json"))
        axes[1].loglog([r["seconds"] for r in d], [r["exploitability"] for r in d], "o--", color="#a463f2", lw=2, label="Deep CFR (neural nets)")
    axes[0].set_xlabel("iterations"); axes[1].set_xlabel("wall-clock seconds (laptop CPU)")
    for ax in axes:
        ax.set_ylabel("exploitability (chips per hand)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, which="both")
    axes[0].set_title("Leduc poker: distance from Nash equilibrium", fontsize=11, loc="left")
    axes[1].set_title("Same race, measured in time", fontsize=11, loc="left")
    h, l = axes[1].get_legend_handles_labels()            # the left chart's lower-left corner is empty
    axes[0].legend(h, l, frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig("results/convergence.png", dpi=160)


if __name__ == "__main__":
    kuhn = kuhn_checks()
    t, curves, best, check, leaves = leduc_curves()
    print("OpenSpiel cross-check:", {v: {a: f"{b:.3e}" for a, b in d.items()} for v, d in check.items()})
    rows = exploit_study(t, best)
    json.dump({"kuhn": kuhn, "leduc_final": {v: c[-1] for v, c in curves.items()}, "openspiel_check": check,
               "leduc_leaves_checked": leaves, "exploit_study": rows, "nash_exploitability": exploitability(t, best)},
              open("results/results.json", "w"), indent=2)
    json.dump(curves, open("results/curves.json", "w"))
    # the browser bot plays this strategy: {infoset key: [P(fold), P(check/call), P(bet/raise)]}
    json.dump({k: [round(float(p), 4) for p in best[i]] for i, k in enumerate(t.infoset_keys)},
              open("web/strategy.json", "w"))
    plot(curves)
