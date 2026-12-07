# poker-cfr: Game-Theoretic Poker AI: CFR, Discounted CFR and Deep CFR from Scratch

**Self-play algorithms for imperfect-information games that converge to a Nash equilibrium and learn to bluff on their own: six counterfactual regret minimization (CFR) variants, including neural Deep CFR, verified against DeepMind's OpenSpiel.**

A poker bot that teaches itself to bluff. Counterfactual regret minimization (CFR), its modern variants and the neural-network version (Deep CFR), all written from scratch and checked against DeepMind's OpenSpiel.

**[Play it in your browser](https://rkparikh77.github.io/poker-cfr/)**: heads-up Leduc hold'em against the trained bot. After every hand it shows its probability for each move, and stamps the hands where it bluffed.

![Exploitability of five CFR variants and Deep CFR on Leduc poker](results/convergence.png)

## Highlights

- **Near-exact Nash equilibrium:** Discounted CFR reaches 1.4e-5 chips/hand exploitability on Leduc hold'em in 3.7 s on a laptop CPU, 1,200x closer to equilibrium than vanilla CFR at the same cost.
- **Independently verified:** game trees checked node by node against OpenSpiel and every exploitability scored by OpenSpiel's own best-response code.
- **Algorithms:** CFR, CFR+, Linear CFR, Discounted CFR (DCFR), Monte Carlo CFR (external sampling) and Deep CFR with neural regret and strategy networks.
- **Emergent bluffing:** on Kuhn poker the learned strategy matches the analytical equilibrium (game value -1/18, bluff ratios to 4 decimals).
- **Systems:** game tree compiled to arrays, under 1 ms per CFR iteration in vectorized NumPy; playable bot in the browser.

## Results

**Kuhn poker** (3 cards, 1 bet). Nobody tells the bot to bluff; the equilibrium it finds matches the textbook one:

| | Learned (CFR+, 20,000 iterations) | Theory |
|---|---|---|
| Value of the game for player 1 | −0.05556 | −1/18 = −0.05556 |
| Bets the king ÷ bets the jack | 3.0004 | exactly 3 |
| Calls a bet holding the queen | 0.5581 | jack-bluff rate + 1/3 = 0.5580 |
| Second player bluffs the jack after a check | 0.3333 | 1/3 |
| Exploitability | 7e-6 chips per hand | 0 |

**Leduc poker** (6 cards, 2 betting rounds, a public card; 9,457 game-tree nodes, 288 information sets). Exploitability is how many chips per hand a perfect counter-strategy would win against the bot; 0 is a Nash equilibrium. Random play is 2.37.

| Algorithm | Iterations | Wall time (laptop CPU) | Exploitability |
|---|---|---|---|
| CFR (2007) | 4,000 | 3.7 s | 1.6e-2 |
| Linear CFR (2019) | 4,000 | 3.7 s | 1.9e-3 |
| CFR+ (2014) | 4,000 | 3.8 s | 2.4e-5 |
| **Discounted CFR (2019)** | 4,000 | 3.7 s | **1.4e-5** |
| Monte Carlo CFR, external sampling | 160,000 | 36 s | 3.8e-2 |
| Deep CFR (neural networks) | 300 | 5.1 min | 2.5e-1 |

- **Every exploitability above is independently confirmed by OpenSpiel.** My engines are checked node by node against OpenSpiel's Kuhn and Leduc (every chance outcome, legal action and payoff at all 5,520 Leduc leaves), and each final strategy is converted into an OpenSpiel policy and scored by OpenSpiel's own best-response code. The two agree to every printed digit.
- **Discounting old regrets is a 1,000x win.** Same tree, same time per iteration; Discounted CFR ends 1,200 times closer to equilibrium than the 2007 algorithm.
- **Fast because the tree is compiled.** The game is flattened into arrays once, and each CFR iteration is a handful of NumPy passes over all 9,457 nodes: under 1 ms per iteration in pure Python.
- **Deep CFR pays for generality.** Deep CFR replaces the regret table with neural networks, which is what makes CFR work on real poker where tables are impossible. On Leduc, where the exact answer is known, its approximation error can be measured. It gets about 9 times closer to equilibrium than random play (0.25 vs 2.37 chips per hand) in 5 minutes, then plateaus once its 400,000-sample replay buffer is full, about 18,000 times further from equilibrium than the table. That gap is the price of generalizing across situations instead of memorizing each one.

## Nash vs exploitative play

An equilibrium bot never loses on average, but it also does not try to punish bad players. Exact expected values (chips per hand, averaged over both seats) against four fixed opponents:

| Opponent | Equilibrium bot wins | Best possible counter-strategy wins | That counter-strategy can itself be beaten by |
|---|---|---|---|
| Calling station (always calls) | +0.64 | +1.47 | 4.02 |
| Maniac (raises whenever allowed) | +0.34 | +2.37 | 1.33 |
| Rock (bets only K or a pair) | +0.13 | +1.05 | 3.22 |
| Random | +0.71 | +2.37 | 3.42 |

The equilibrium bot is safe: it beats every one of them. The tailored counter-strategies win 2 to 7 times more against their target, but each one is badly exploitable in turn. That trade-off, safety against profit, is the central tension in game-playing AI.

## How it works

- **Games** (`games.py`): Kuhn and Leduc from scratch, using OpenSpiel's rules and action numbering. Leduc information sets merge the two suits, which never matter, so there are 288 instead of OpenSpiel's 936.
- **Compiled tree** (`tree.py`): breadth-first arrays of players, parents, chance probabilities, information sets and payoffs. Reach probabilities go down one depth level at a time and values go back up the same way.
- **Solvers** (`solvers.py`): one vectorized implementation covers CFR, CFR+, Linear CFR and Discounted CFR (they differ in how regrets and the average are weighted). Monte Carlo CFR samples one hand per traversal. Best response resolves one depth level at a time; this works because every information set's nodes sit at the same depth.
- **Deep CFR** (`deep_cfr.py`): a 32-number feature vector per information set (cards, board, betting so far), two advantage networks retrained from scratch every iteration on a 400,000-sample reservoir, and a strategy network trained at the end, with linear iteration weighting as in the paper.
- **Browser bot** (`web/`): the Discounted CFR strategy exported as a 288-entry JSON table, played by a JavaScript port of the Leduc engine. The port is tested against the Python engine on 3,000 random hands.

## Run it

```bash
pip install -r requirements.txt
python experiments.py          # Kuhn checks, Leduc curves, OpenSpiel cross-check, exploit study (~2 min)
python deep_cfr.py --iters 300 --eval 10 25 50 100 200 300
python -m pytest tests -q      # 10 tests, including the browser engine against Python (needs Node)
python -m http.server --directory web    # play locally
```

## Caveats

- Kuhn and Leduc are research toy games. Real no-limit hold'em has about 10^160 decision points; that is why Pluribus needed abstraction, depth-limited search and far more compute. Nothing here plays real poker.
- One run per algorithm. Tabular CFR is deterministic; Monte Carlo CFR and Deep CFR depend on the random seed.
- Deep CFR uses small networks and modest sampling to fit a laptop. The paper's settings would do better; the point here is that the gap can be measured exactly.
- The browser bot samples from its strategy, so a short session says little. Over many hands it cannot lose in expectation, up to its 0.00001-chip exploitability.

## Resume line

Implemented CFR, CFR+, Linear/Discounted CFR, Monte Carlo CFR and Deep CFR from scratch, reaching 1.4e-5 chips/hand exploitability on Leduc poker (verified against DeepMind's OpenSpiel), and deployed the self-taught bluffing bot as a playable web app.

## References

- [An Introduction to Counterfactual Regret Minimization](https://modelai.gettysburg.edu/2013/cfr/cfr.pdf) (Neller & Lanctot)
- [Solving Imperfect-Information Games via Discounted Regret Minimization](https://arxiv.org/abs/1809.04040) (Brown & Sandholm, 2019)
- [Deep Counterfactual Regret Minimization](https://arxiv.org/abs/1811.00164) (Brown, Lerer, Gross & Sandholm, 2019)
- [Pluribus](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/) (Meta AI) · [OpenSpiel](https://github.com/google-deepmind/open_spiel)

Project idea from Volkan's "5 AI projects I'd build if I was actually serious".
