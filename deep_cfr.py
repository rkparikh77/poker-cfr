"""Deep CFR (Brown, Lerer, Gross & Sandholm, 2019) on Leduc poker.

Tabular CFR keeps one row of regrets per information set, which is impossible in real poker.
Deep CFR replaces the table with neural networks that see a feature vector of the infoset:

  advantage net (one per player)  infoset features -> regret of each action
  strategy net                    infoset features -> average strategy

Each iteration: sample external-sampling traversals using regret matching on the current
advantage nets, store the sampled regrets in a reservoir buffer, then retrain the advantage
nets from scratch on that buffer, weighting each sample by its iteration (Linear CFR).
At the end the strategy net is trained on the strategies seen at opponent nodes.

Leduc is small enough that the exact answer is known, so the cost of approximating with
networks can be measured exactly, which is the point of running it here.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from solvers import exploitability, regret_matching
from tree import CHANCE, TERMINAL, Tree, build

torch.set_num_threads(4)


def features(t: Tree) -> np.ndarray:
    """32 numbers per Leduc infoset: private rank, board rank, pair flag, the betting so far."""
    X = np.zeros((len(t.infoset_keys), 32), np.float32)
    for i, k in enumerate(t.infoset_keys):
        cards, hist = k.split("|")
        X[i, "JQK".index(cards[0])] = 1
        X[i, 3 + "-JQK".index(cards[1])] = 1
        X[i, 7] = float(cards[0] == cards[1])
        for r, h in enumerate(hist.split("/")):
            for j, c in enumerate(h[:4]):
                X[i, 8 + r * 12 + j * 3 + "-cr".index(c)] = 1
            for j in range(len(h), 4):
                X[i, 8 + r * 12 + j * 3] = 1
    return X


def mlp(out=3, width=128):
    return nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, out))


class Reservoir:
    def __init__(self, cap, dim, seed):
        self.x = np.zeros((cap, 32), np.float32)
        self.y = np.zeros((cap, dim), np.float32)
        self.w = np.zeros(cap, np.float32)
        self.n, self.cap = 0, cap
        self.rng = np.random.default_rng(seed)

    def add(self, x, y, w):
        if self.n < self.cap:
            i = self.n
        else:
            i = self.rng.integers(self.n + 1)
            if i >= self.cap:
                self.n += 1
                return
        self.x[i], self.y[i], self.w[i] = x, y, w
        self.n += 1

    def data(self):
        m = min(self.n, self.cap)
        return self.x[:m], self.y[:m], self.w[:m]


def train(net, x, y, w, mask, steps, bs=2048, lr=1e-3):
    """Weighted MSE on legal actions only; retrained from scratch each time as in the paper."""
    for p in net.parameters():
        if p.dim() > 1:
            nn.init.kaiming_uniform_(p, a=5 ** 0.5)
        else:
            nn.init.zeros_(p)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    x, y, w, mask = map(torch.from_numpy, (x, y, w / w.mean(), mask))
    for _ in range(steps):
        idx = torch.randint(0, len(x), (min(bs, len(x)),))
        err = ((net(x[idx]) - y[idx]) ** 2 * mask[idx]).sum(1)
        loss = (w[idx] * err).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


class DeepCFR:
    def __init__(self, t: Tree, traversals=1000, steps=400, cap=400_000, seed=0):
        self.t, self.K, self.steps = t, traversals, steps
        self.X = features(t)
        self.xt = torch.from_numpy(self.X)
        self.legal = t.legal.astype(np.float32)
        self.adv_nets = [mlp(), mlp()]
        self.adv_mem = [Reservoir(cap, 3, seed), Reservoir(cap, 3, seed + 1)]
        self.strat_mem = Reservoir(cap, 3, seed + 2)
        self.rng = np.random.default_rng(seed)
        self.sigma = regret_matching(np.zeros(t.legal.shape), t.legal)
        self.it = 0

    @torch.no_grad()
    def _refresh_sigma(self):
        """All 288 infosets fit in one batch, so the nets are queried once per iteration."""
        adv = np.stack([n(self.xt).numpy() for n in self.adv_nets]).astype(np.float64)   # float32 rows miss sum-to-1
        own = self.t.infoset_player
        self.sigma = regret_matching(adv[own, np.arange(len(own))], self.t.legal)

    def _walk(self, n, p):
        t = self.t
        if t.player[n] == TERMINAL:
            return t.utility[n] if p == 0 else -t.utility[n]
        if t.player[n] == CHANCE:
            kids = t.chance_children[n]
            return self._walk(kids[self.rng.integers(len(kids))], p)
        I = t.infoset[n]
        s = self.sigma[I]
        if t.player[n] == p:
            acts = np.nonzero(t.legal[I])[0]
            q = np.zeros(3)
            for a in acts:
                q[a] = self._walk(t.children[n, a], p)
            ev = (s * q).sum()
            self.adv_mem[p].add(self.X[I], np.where(t.legal[I], q - ev, 0.0), self.it)
            return ev
        self.strat_mem.add(self.X[I], s, self.it)
        return self._walk(t.children[n, self.rng.choice(3, p=s)], p)

    def step(self):
        self.it += 1
        for p in (0, 1):
            for _ in range(self.K):
                self._walk(0, p)
            x, y, w = self.adv_mem[p].data()
            train(self.adv_nets[p], x, y, w, self._legal_mask(x), self.steps)
            self._refresh_sigma()

    def _legal_mask(self, x):
        """Legal actions of each stored sample, found by looking its infoset up from its feature row."""
        if not hasattr(self, "_row"):
            self._row = {r.tobytes(): i for i, r in enumerate(self.X)}
        return self.legal[[self._row[r.tobytes()] for r in x]]

    def average_strategy(self, steps=2000):
        net = mlp()
        x, y, w = self.strat_mem.data()
        train(net, x, y, w, self._legal_mask(x), steps)
        with torch.no_grad():
            logits = net(self.xt).numpy()
        s = np.where(self.t.legal, np.maximum(logits, 0), 0.0)
        tot = s.sum(1, keepdims=True)
        return np.where(tot > 0, s / np.where(tot > 0, tot, 1), self.t.legal / self.t.legal.sum(1, keepdims=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--traversals", type=int, default=1000)
    ap.add_argument("--eval", type=int, nargs="+", default=[10, 25, 50, 100, 150])
    a = ap.parse_args()
    t = build("leduc")
    d = DeepCFR(t, traversals=a.traversals)
    log, t0 = [], time.time()
    for i in range(1, a.iters + 1):
        d.step()
        if i in a.eval:
            avg = d.average_strategy()                 # score and save the same network's strategy
            log.append({"iteration": i, "seconds": round(time.time() - t0, 1), "exploitability": exploitability(t, avg),
                        "samples": int(min(d.adv_mem[0].n, d.adv_mem[0].cap))})
            print(log[-1], flush=True)
            json.dump(log, open("results/deep_cfr.json", "w"), indent=2)
            np.save("results/deep_cfr_strategy.npy", avg)
