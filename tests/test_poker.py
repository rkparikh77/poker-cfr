"""Tests for the engines, the solvers, the OpenSpiel cross-check and the browser engine.

    python -m pytest tests -q
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deep_cfr import features
from solvers import ExternalSamplingMCCFR, TabularCFR, exploitability
from tree import build, uniform, values
from validate import lockstep, openspiel_exploitability


@pytest.fixture(scope="module")
def kuhn():
    t = build("kuhn")
    s = TabularCFR(t, "cfr+")
    for _ in range(5000):
        s.step()
    return t, s.average()


def test_trees_match_openspiel_everywhere():
    for g, leaves in (("kuhn", 30), ("leduc", 5520)):
        t = build(g)
        _, _, n = lockstep(t, g)          # asserts players, legal actions and payoffs node by node
        assert n == leaves


def test_kuhn_reaches_known_equilibrium(kuhn):
    t, avg = kuhn
    assert exploitability(t, avg) < 1e-3
    assert abs(values(t, avg)[0] - (-1 / 18)) < 1e-3        # known value of Kuhn poker for player 1


def test_kuhn_bluffs_without_being_told(kuhn):
    t, avg = kuhn
    k = {key: i for i, key in enumerate(t.infoset_keys)}
    jack, king = avg[k["J|"], 1], avg[k["K|"], 1]
    assert 0.01 < jack < 1 / 3 + 1e-3                     # bets its worst card sometimes...
    assert abs(king - 3 * jack) < 0.01                     # ...exactly a third as often as its best
    assert avg[k["Q|"], 1] < 0.01                          # never bets the middle card first


@pytest.mark.parametrize("variant", ["cfr", "cfr+", "lcfr", "dcfr"])
def test_exploitability_agrees_with_openspiel(variant):
    t = build("leduc")
    og, km, _ = lockstep(t, "leduc")
    s = TabularCFR(t, variant)
    for _ in range(30):
        s.step()
    a = s.average()
    assert abs(exploitability(t, a) - openspiel_exploitability(og, km, a)) < 1e-9


def test_cfr_variants_improve_on_uniform():
    t = build("leduc")
    base = exploitability(t, uniform(t))
    for solver, iters in ((TabularCFR(t, "dcfr"), 200), (ExternalSamplingMCCFR(t), 5000)):   # MCCFR samples one hand per step
        for _ in range(iters):
            solver.step()
        assert exploitability(t, solver.average()) < base / 5


def test_deep_cfr_features_identify_every_infoset():
    X = features(build("leduc"))
    assert len({r.tobytes() for r in X}) == len(X)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_engine_matches_python():
    t = build("leduc")
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(3000):                                  # random full hands through the Python engine
        cards = [int(c) for c in rng.permutation(6)[:3]]
        s = t.states[0].child(cards[0]).child(cards[1])
        steps = []
        while not s.is_terminal():
            if s.is_chance():
                s = s.child(cards[2])
                continue
            p, legal = s.player(), s.legal_actions()
            a = int(rng.choice(legal))
            steps.append({"action": a, "expect": {"p": p, "legal": legal, "key": s.infoset(p)}})
            s = s.child(a)
        cases.append({"cards": cards, "steps": steps, "returns": [int(x) if float(x).is_integer() else x for x in s.returns()]})
    path = os.path.join(ROOT, "tests", "leduc_cases.json")
    json.dump(cases, open(path, "w"))
    out = subprocess.run(["node", os.path.join(ROOT, "tests", "js_parity.mjs")], capture_output=True, text=True)
    os.remove(path)
    assert out.returncode == 0, out.stderr
