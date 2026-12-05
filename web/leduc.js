// Leduc poker engine, a line-for-line port of LeducState in games.py.
// Kept separate from the page so tests/js_parity.mjs can check it against Python.
export const RANKS = "JQK";
const RAISE = [2, 4], MAX_RAISES = 2;

export function newHand(cards) {          // cards: [p0, p1, board] as ids 0..5, rank = id >> 1
  return { cards, board: null, rounds: ["", ""], contrib: [1, 1], folded: null };
}
const rnd = s => (s.board === null ? 0 : 1);
const roundOver = h => !!h && h.at(-1) !== "f" && (h === "cc" || (h.length >= 2 && h.at(-1) === "c" && h.includes("r")));

export function needsBoard(s) { return s.board === null && s.folded === null && roundOver(s.rounds[0]); }
export function isTerminal(s) { return s.folded !== null || (s.board !== null && roundOver(s.rounds[1])); }
export function toAct(s) { return s.rounds[rnd(s)].length % 2; }

export function legal(s) {
  const h = s.rounds[rnd(s)], acts = [];
  if (s.contrib[0] !== s.contrib[1]) acts.push(0);
  acts.push(1);
  if ((h.match(/r/g) || []).length < MAX_RAISES) acts.push(2);
  return acts;
}

export function act(s, a) {
  const p = toAct(s), r = rnd(s), c = [...s.contrib], rounds = [...s.rounds];
  if (a === 0) return { ...s, folded: p };
  c[p] = a === 1 ? Math.max(...c) : Math.max(...c) + RAISE[r];
  rounds[r] += "fcr"[a];
  return { ...s, rounds, contrib: c };
}

export function dealBoard(s) { return { ...s, board: s.cards[2] }; }

export function returns(s) {
  const [c0, c1] = s.contrib;
  if (s.folded !== null) return s.folded === 0 ? [-c0, c0] : [c1, -c1];
  const b = s.board >> 1, r0 = s.cards[0] >> 1, r1 = s.cards[1] >> 1;
  const s0 = r0 === b ? 100 + r0 : r0, s1 = r1 === b ? 100 + r1 : r1;
  if (s0 === s1) return [0, 0];
  return s0 > s1 ? [c1, -c1] : [-c0, c0];
}

export function infoset(s, p) {
  const board = s.board === null ? "-" : RANKS[s.board >> 1];
  return `${RANKS[s.cards[p] >> 1]}${board}|${s.rounds[0]}/${s.rounds[1]}`;
}
