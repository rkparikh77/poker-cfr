"""The CFR family and best response, vectorized over the compiled tree.

  cfr     vanilla CFR (Zinkevich et al., 2007), simultaneous updates, uniform averaging
  cfr+    CFR+ (Tammelin, 2014): regrets floored at 0, alternating updates, linear averaging
  lcfr    Linear CFR (Brown & Sandholm, 2019): regrets and average both weighted by iteration t
  dcfr    Discounted CFR (Brown & Sandholm, 2019), alpha = 1.5, beta = 0, gamma = 2
  mccfr   external-sampling Monte Carlo CFR (Lanctot et al., 2009): one sampled traversal
          per player per iteration, so each iteration is far cheaper but noisier

"Counterfactual" values weight each node by the probability that the *other* player and
chance reach it; regret of an action is how much better it would have done than the
current strategy, summed over every node in the information set.
"""
from __future__ import annotations

import time

import numpy as np

from tree import CHANCE, TERMINAL, Tree, edge_probs, reaches, uniform, values


def regret_matching(regret: np.ndarray, legal: np.ndarray) -> np.ndarray:
    pos = np.where(legal, np.maximum(regret, 0.0), 0.0)
    tot = pos.sum(1, keepdims=True)
    return np.where(tot > 0, pos / np.where(tot > 0, tot, 1), legal / legal.sum(1, keepdims=True))


def infoset_action_values(t: Tree, sigma: np.ndarray, player: int):
    """For every infoset of `player`: counterfactual value of each action and of the current strategy,
    plus the player's own reach (needed for the average strategy)."""
    v = values(t, sigma)
    sign = 1.0 if player == 0 else -1.0
    r = reaches(t, sigma)
    cf_reach = r[1 - player] * r[2]
    dec = np.nonzero(t.player == player)[0]
    I = t.infoset[dec]
    q = np.zeros(t.legal.shape)
    own = np.zeros(len(t.infoset_keys))
    for a in range(t.legal.shape[1]):
        ch = t.children[dec, a]
        ok = ch >= 0
        np.add.at(q[:, a], I[ok], cf_reach[dec[ok]] * sign * v[ch[ok]])
    np.add.at(own, I, r[player][dec])
    return q, own


class TabularCFR:
    def __init__(self, t: Tree, variant: str = "cfr+"):
        self.t, self.variant = t, variant
        self.regret = np.zeros(t.legal.shape)
        self.strat_sum = np.zeros(t.legal.shape)
        self.sigma = uniform(t)
        self.it = 0

    def _update(self, players):
        t, it = self.t, self.it
        for p in players:
            q, own = infoset_action_values(t, self.sigma, p)
            mask = t.infoset_player == p
            ev = (q * self.sigma).sum(1, keepdims=True)
            inst = np.where(t.legal, q - ev, 0.0)
            if self.variant == "dcfr":                                  # discount old regrets first
                pos, neg = it ** 1.5 / (it ** 1.5 + 1), 0.5
                self.regret[mask] *= np.where(self.regret[mask] > 0, pos, neg)
            w = it if self.variant == "lcfr" else 1.0
            self.regret[mask] += w * inst[mask]
            if self.variant == "cfr+":
                self.regret[mask] = np.maximum(self.regret[mask], 0)
            aw = {"cfr": 1.0, "cfr+": it, "lcfr": it, "dcfr": it ** 2}[self.variant]
            self.strat_sum[mask] += aw * own[mask, None] * self.sigma[mask]
            if self.variant != "cfr":                                   # alternating: next player sees the new strategy
                self.sigma[mask] = regret_matching(self.regret[mask], t.legal[mask])
        if self.variant == "cfr":
            self.sigma = regret_matching(self.regret, t.legal)

    def step(self):
        self.it += 1
        self._update([0, 1])

    def average(self):
        s = np.where(self.t.legal, self.strat_sum, 0.0)
        tot = s.sum(1, keepdims=True)
        return np.where(tot > 0, s / np.where(tot > 0, tot, 1), uniform(self.t))


class ExternalSamplingMCCFR:
    """One sampled traversal per player per iteration. Recursive, but each traversal only
    explores the traverser's own actions fully and samples chance and the opponent."""

    def __init__(self, t: Tree, seed: int = 0):
        self.t = t
        self.regret = np.zeros(t.legal.shape)
        self.strat_sum = np.zeros(t.legal.shape)
        self.rng = np.random.default_rng(seed)
        self.it = 0
        self.nodes_touched = 0

    def _sigma(self, I):
        return regret_matching(self.regret[I:I + 1], self.t.legal[I:I + 1])[0]

    def _walk(self, n, p):
        t = self.t
        self.nodes_touched += 1
        if t.player[n] == TERMINAL:
            return t.utility[n] if p == 0 else -t.utility[n]
        if t.player[n] == CHANCE:
            kids = t.chance_children[n]
            return self._walk(kids[self.rng.integers(len(kids))], p)
        I = t.infoset[n]
        s = self._sigma(I)
        acts = np.nonzero(t.legal[I])[0]
        if t.player[n] == p:
            q = np.zeros(len(s))
            for a in acts:
                q[a] = self._walk(t.children[n, a], p)
            ev = (s * q).sum()
            self.regret[I, acts] += q[acts] - ev
            return ev
        self.strat_sum[I] += s                                          # opponent node: update its average
        a = self.rng.choice(len(s), p=s)
        return self._walk(t.children[n, a], p)

    def step(self):
        self.it += 1
        for p in (0, 1):
            self._walk(0, p)

    def average(self):
        s = np.where(self.t.legal, self.strat_sum, 0.0)
        tot = s.sum(1, keepdims=True)
        return np.where(tot > 0, s / np.where(tot > 0, tot, 1), uniform(self.t))


def best_response_value(t: Tree, sigma: np.ndarray, br: int):
    """Value to player `br` of a best response against sigma, and that best-response strategy.
    Resolved one depth level at a time, deepest first: every infoset's nodes share one depth,
    so all of an infoset's action values are known before its choice is made."""
    pr = edge_probs(t, sigma)
    r = reaches(t, sigma)
    w = r[1 - br] * r[2]                                                # weight of each history in its infoset
    sign = 1.0 if br == 0 else -1.0
    v = np.where(t.player == TERMINAL, sign * t.utility, 0.0)
    choice = np.zeros(len(t.infoset_keys), dtype=int)
    for d in range(t.depth.max() - 1, -1, -1):
        level = np.nonzero(t.depth == d)[0]
        mine = level[t.player[level] == br]
        if len(mine):
            I = t.infoset[mine]
            q = np.full((len(t.infoset_keys), t.legal.shape[1]), 0.0)
            for a in range(t.legal.shape[1]):
                ch = t.children[mine, a]
                ok = ch >= 0
                np.add.at(q[:, a], I[ok], w[mine[ok]] * v[ch[ok]])
            q = np.where(t.legal, q, -np.inf)
            best = q.argmax(1)
            touched = np.unique(I)
            choice[touched] = best[touched]
            v[mine] = v[t.children[mine, choice[I]]]
        nxt = np.nonzero(t.depth == d + 1)[0]                           # chance and opponent: expectation
        nxt = nxt[t.player[t.parent[nxt]] != br]
        np.add.at(v, t.parent[nxt], pr[nxt] * v[nxt])
    strat = np.zeros(t.legal.shape)
    strat[np.arange(len(choice)), choice] = 1.0
    mask = t.infoset_player == br
    return v[0], np.where(mask[:, None], strat, sigma)


def exploitability(t: Tree, sigma: np.ndarray) -> float:
    """Average of the two best-response values: 0 exactly at a Nash equilibrium (OpenSpiel's definition)."""
    return 0.5 * (best_response_value(t, sigma, 0)[0] + best_response_value(t, sigma, 1)[0])


def run(t: Tree, solver, iters: int, log_every: int = 1):
    """Train and return [(iteration, seconds, exploitability)] measured on the average strategy."""
    hist, clock = [], 0.0
    for i in range(1, iters + 1):
        t0 = time.perf_counter()
        solver.step()
        clock += time.perf_counter() - t0
        if i % log_every == 0 or i == iters:
            hist.append((i, clock, exploitability(t, solver.average())))
    return hist
