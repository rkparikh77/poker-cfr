"""Compile a game into flat arrays, so CFR and best response run as vectorized NumPy
passes over the whole tree instead of slow recursive Python.

Nodes are stored in breadth-first order, so every node's children come after it and all
nodes at one depth are contiguous. Every information set's nodes sit at the same depth
(perfect recall), which lets best response resolve one depth level at a time.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from games import GAMES

A = 3                     # max actions at any decision node (fold, call, raise)
CHANCE, TERMINAL = 2, 3   # node "player" codes; 0 and 1 are the two players


@dataclass
class Tree:
    player: np.ndarray        # (N,) 0/1 decision, 2 chance, 3 terminal
    parent: np.ndarray        # (N,) -1 for the root
    edge: np.ndarray          # (N,) slot (0..A-1) in the parent's action array, or chance index
    chance_p: np.ndarray      # (N,) probability of the chance edge leading here (1 otherwise)
    depth: np.ndarray         # (N,)
    infoset: np.ndarray       # (N,) infoset id for decision nodes, -1 otherwise
    utility: np.ndarray       # (N,) utility to player 0 at terminals
    children: np.ndarray      # (N, A) child node per action slot, -1 if illegal
    legal: np.ndarray         # (I, A) bool, legal actions of each infoset
    infoset_player: np.ndarray  # (I,)
    infoset_keys: list        # (I,) human-readable key, e.g. "KQ|cr/"
    chance_children: list     # per chance node: list of child ids
    states: list              # the game states, for validation and feature building

    @property
    def n(self):
        return len(self.player)


def build(game: str) -> Tree:
    root = GAMES[game]()
    player, parent, edge, chance_p, depth, infoset, util, kids, ckids, states = [], [], [], [], [], [], [], [], [], []
    keys, key_id, legal, iplayer = [], {}, [], []
    q = deque([(root, -1, -1, 1.0, 0)])
    while q:
        s, par, e, cp, d = q.popleft()
        nid = len(player)
        states.append(s)
        parent.append(par); edge.append(e); chance_p.append(cp); depth.append(d)
        kids.append([-1] * A); ckids.append([])
        if par >= 0:
            if player[par] == CHANCE:
                ckids[par].append(nid)
            else:
                kids[par][e] = nid
        if s.is_terminal():
            player.append(TERMINAL); infoset.append(-1); util.append(s.returns()[0])
            continue
        if s.is_chance():
            player.append(CHANCE); infoset.append(-1); util.append(0.0)
            for i, (o, p) in enumerate(s.chance_outcomes()):
                q.append((s.child(o), nid, i, p, d + 1))
            continue
        p = s.player()
        k = s.infoset(p)
        if k not in key_id:
            key_id[k] = len(keys); keys.append(k); iplayer.append(p)
            m = [False] * A
            for a in s.legal_actions():
                m[a] = True
            legal.append(m)
        player.append(p); infoset.append(key_id[k]); util.append(0.0)
        for a in s.legal_actions():
            q.append((s.child(a), nid, a, 1.0, d + 1))
    t = Tree(np.array(player), np.array(parent), np.array(edge), np.array(chance_p), np.array(depth),
             np.array(infoset), np.array(util, dtype=np.float64), np.array(kids), np.array(legal, dtype=bool),
             np.array(iplayer), keys, ckids, states)
    assert all(t.depth[t.infoset == i].min() == t.depth[t.infoset == i].max() for i in range(len(keys)))
    return t


def uniform(t: Tree) -> np.ndarray:
    return t.legal / t.legal.sum(1, keepdims=True)


def edge_probs(t: Tree, sigma: np.ndarray) -> np.ndarray:
    """Probability of the edge from each node's parent to the node under strategy sigma."""
    pr = t.chance_p.copy()
    dec = (t.parent >= 0)
    dec[dec] &= t.player[t.parent[dec]] < 2
    pr[dec] = sigma[t.infoset[t.parent[dec]], t.edge[dec]]
    return pr


def reaches(t: Tree, sigma: np.ndarray):
    """Reach probability of every node split into (player 0, player 1, chance) parts."""
    r = np.ones((3, t.n))
    pr = edge_probs(t, sigma)
    owner = np.full(t.n, 2)
    has_parent = t.parent >= 0
    owner[has_parent] = np.minimum(t.player[t.parent[has_parent]], 2)
    for lv in _levels(t)[1:]:                     # BFS order: a whole depth level at once
        r[:, lv] = r[:, t.parent[lv]]
        r[owner[lv], lv] *= pr[lv]
    return r


def values(t: Tree, sigma: np.ndarray) -> np.ndarray:
    """Expected utility to player 0 at every node when both players follow sigma."""
    pr = edge_probs(t, sigma)
    v = np.where(t.player == TERMINAL, t.utility, 0.0)
    for lv in _levels(t)[:0:-1]:                  # deepest level first
        np.add.at(v, t.parent[lv], pr[lv] * v[lv])
    return v


def _levels(t: Tree):
    if not hasattr(t, "_lv"):
        t._lv = [np.nonzero(t.depth == d)[0] for d in range(t.depth.max() + 1)]
    return t._lv
