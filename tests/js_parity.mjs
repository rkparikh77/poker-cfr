// Replays every Leduc hand in tests/leduc_cases.json (written by test_poker.py from the Python
// engine) through the JavaScript engine and checks legal actions, infoset keys and payoffs.
import { readFileSync } from "node:fs";
import * as L from "../web/leduc.js";

const cases = JSON.parse(readFileSync(new URL("./leduc_cases.json", import.meta.url)));
let checked = 0;
for (const c of cases) {
  let s = L.newHand(c.cards);
  for (const step of c.steps) {
    if (L.needsBoard(s)) s = L.dealBoard(s);
    const got = { p: L.toAct(s), legal: L.legal(s), key: L.infoset(s, L.toAct(s)) };
    if (JSON.stringify(got) !== JSON.stringify(step.expect)) throw new Error(`mismatch ${JSON.stringify({ c, got, step })}`);
    s = L.act(s, step.action);
  }
  if (L.needsBoard(s)) s = L.dealBoard(s);
  if (!L.isTerminal(s) || JSON.stringify(L.returns(s)) !== JSON.stringify(c.returns))
    throw new Error(`terminal mismatch ${JSON.stringify({ c, got: L.returns(s) })}`);
  checked++;
}
console.log(`js parity ok: ${checked} hands`);
