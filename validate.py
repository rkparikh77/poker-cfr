"""Check my game engines and my exploitability against OpenSpiel.

1. Walk my tree and OpenSpiel's in lockstep: same chance outcomes, same players, same legal
   actions and the same payoff at every one of the leaves.
2. Map OpenSpiel's information sets onto mine (OpenSpiel keeps suits apart, I merge them,
   so this map is many-to-one) and convert any strategy of mine into an OpenSpiel policy,
   so OpenSpiel can score it independently.
"""
from __future__ import annotations

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import exploitability as os_expl

from games import OPENSPIEL_NAMES
from tree import CHANCE, TERMINAL, Tree


def lockstep(t: Tree, game: str):
    g = pyspiel.load_game(OPENSPIEL_NAMES[game])
    key_map = {}                                  # OpenSpiel infostate string -> my infoset id
    stack = [(0, g.new_initial_state())]
    leaves = 0
    while stack:
        n, s = stack.pop()
        if t.player[n] == TERMINAL:
            assert s.is_terminal(), "terminal mismatch"
            assert abs(s.returns()[0] - t.utility[n]) < 1e-9, (t.states[n].__dict__, s.returns())
            leaves += 1
            continue
        if t.player[n] == CHANCE:
            assert s.is_chance_node()
            outs = s.chance_outcomes()
            mine = [(t.states[n].chance_outcomes()[i][0], t.chance_p[c]) for i, c in enumerate(t.chance_children[n])]
            assert [o for o, _ in outs] == [o for o, _ in mine] and np.allclose([p for _, p in outs], [p for _, p in mine])
            for (o, _), c in zip(outs, t.chance_children[n]):
                stack.append((c, s.child(o)))
            continue
        p = t.player[n]
        assert s.current_player() == p
        legal = list(np.nonzero(t.legal[t.infoset[n]])[0])
        assert s.legal_actions() == legal, (t.infoset_keys[t.infoset[n]], s.legal_actions(), legal)
        k = s.information_state_string(p)
        assert key_map.setdefault(k, t.infoset[n]) == t.infoset[n], "an OpenSpiel infoset maps to two of mine"
        for a in legal:
            stack.append((t.children[n, a], s.child(a)))
    return g, key_map, leaves


def to_openspiel(g, key_map: dict, sigma: np.ndarray):
    pol = os_policy.TabularPolicy(g)
    for k, row in pol.state_lookup.items():
        width = pol.action_probability_array.shape[1]        # Kuhn has 2 actions, my arrays are padded to 3
        pol.action_probability_array[row] = sigma[key_map[k], :width]
    return pol


def openspiel_exploitability(g, key_map, sigma):
    return os_expl.exploitability(g, to_openspiel(g, key_map, sigma))
