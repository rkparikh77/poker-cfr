"""Kuhn and Leduc poker, written from scratch.

Both follow OpenSpiel's rules and action numbering exactly, so the trees can be checked
node by node against OpenSpiel (see validate.py):

  Kuhn   3 cards (J, Q, K), ante 1, one bet of 1. Actions: 0 = check/fold, 1 = bet/call.
  Leduc  6 cards (J, Q, K in two suits), ante 1, two betting rounds with a public board
         card dealt between them, raises of 2 then 4, at most 2 raises per round.
         Actions: 0 = fold, 1 = check/call, 2 = bet/raise. A pair with the board wins,
         otherwise the higher card; equal ranks split.

A state is immutable; `child(action)` returns a new one. Chance nodes deal cards.
"""
from __future__ import annotations

RANKS = "JQK"


class KuhnState:
    def __init__(self, cards=(), actions=""):
        self.cards, self.actions = cards, actions          # actions: 'p' = pass, 'b' = bet

    def is_chance(self):
        return len(self.cards) < 2

    def chance_outcomes(self):
        left = [c for c in range(3) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def is_terminal(self):
        return self.actions in ("pp", "bp", "bb", "pbp", "pbb")

    def player(self):
        return len(self.actions) % 2

    def legal_actions(self):
        return [0, 1]

    def child(self, a):
        if self.is_chance():
            return KuhnState(self.cards + (a,), self.actions)
        return KuhnState(self.cards, self.actions + "pb"[a])

    def returns(self):
        h = self.actions
        if h in ("bp", "pbp"):                               # someone folded to a bet
            winner = len(h) % 2                              # the player who did not fold
            return (1.0, -1.0) if winner == 0 else (-1.0, 1.0)
        stake = 2.0 if "b" in h else 1.0
        w = 1.0 if self.cards[0] > self.cards[1] else -1.0
        return (w * stake, -w * stake)

    def infoset(self, p):
        return f"{RANKS[self.cards[p]]}|{self.actions}"


class LeducState:
    RAISE = (2, 4)
    MAX_RAISES = 2

    def __init__(self, cards=(), board=None, rounds=("", ""), contrib=(1, 1), folded=None):
        self.cards, self.board, self.rounds = cards, board, rounds
        self.contrib, self.folded = contrib, folded

    # --- helpers ---------------------------------------------------------------
    @property
    def rnd(self):
        return 0 if self.board is None else 1

    def _round_over(self, h):
        if not h or h[-1] == "f":
            return False
        return h in ("cc",) or (len(h) >= 2 and h[-1] == "c" and "r" in h)

    # --- interface -------------------------------------------------------------
    def is_chance(self):
        if len(self.cards) < 2:
            return True
        return self.board is None and self._round_over(self.rounds[0]) and self.folded is None

    def chance_outcomes(self):
        used = set(self.cards) | ({self.board} if self.board is not None else set())
        left = [c for c in range(6) if c not in used]
        return [(c, 1.0 / len(left)) for c in left]

    def is_terminal(self):
        return self.folded is not None or (self.board is not None and self._round_over(self.rounds[1]))

    def player(self):
        return len(self.rounds[self.rnd]) % 2

    def legal_actions(self):
        h = self.rounds[self.rnd]
        owed = self.contrib[0] != self.contrib[1]
        acts = [0] if owed else []                           # fold only when facing a bet
        acts.append(1)
        if h.count("r") < self.MAX_RAISES:
            acts.append(2)
        return acts

    def child(self, a):
        if self.is_chance():
            if len(self.cards) < 2:
                return LeducState(self.cards + (a,), None, self.rounds, self.contrib)
            return LeducState(self.cards, a, self.rounds, self.contrib)
        p, r = self.player(), self.rnd
        c = list(self.contrib)
        if a == 0:
            return LeducState(self.cards, self.board, self.rounds, self.contrib, folded=p)
        if a == 1:
            c[p] = max(c)
        else:
            c[p] = max(c) + self.RAISE[r]
        rounds = list(self.rounds)
        rounds[r] += "fcr"[a]
        return LeducState(self.cards, self.board, tuple(rounds), tuple(c))

    def returns(self):
        c0, c1 = self.contrib
        if self.folded is not None:
            return (-c0, float(c0)) if self.folded == 0 else (float(c1), -c1)
        b = self.board // 2
        r0, r1 = self.cards[0] // 2, self.cards[1] // 2
        s0 = 100 + r0 if r0 == b else r0                     # a pair with the board beats any high card
        s1 = 100 + r1 if r1 == b else r1
        if s0 == s1:
            return (0.0, 0.0)
        return (float(c1), -float(c1)) if s0 > s1 else (-float(c0), float(c0))

    def infoset(self, p):
        board = RANKS[self.board // 2] if self.board is not None else "-"
        return f"{RANKS[self.cards[p] // 2]}{board}|{self.rounds[0]}/{self.rounds[1]}"


GAMES = {"kuhn": KuhnState, "leduc": LeducState}
OPENSPIEL_NAMES = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}
