# Window Length and the Label Floor in a Toy Active Learning Loop

On synthetic active-learning sessions, a sweep of the window length of an entropy-stability stop rule shows the labels it buys, the labels bought after hindsight convergence, and how often it stops too early.

Inspired by Koul et al., Learning When to Stop: A Convergence-Predictor Cascade with Cold-Start Exits for Industrial Active Learning (arXiv:2612.37991). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/windowed-stop-rule-sweep-7991/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of simulated sessions | 60 |
| Labels bought per iteration (batch size) | 20 |
| Fraction converged at iteration 0 (hindsight) | 0.317 |
| Mean labels to hindsight earliest safe stop (labels) | 71.0 |
| Mean labels bought, window W=1 (labels) | 25.333 |
| Fraction stopped too early, window W=1 | 0.533 |
| Mean labels bought, window W=5 (labels) | 123.0 |
| Fraction stopped too early, window W=5 | 0.117 |
| Labels bought after convergence, W=5 (labels) | 58.667 |
| Labels for sessions converged at start, W=5 | 100.0 |
| Mean labels bought, window W=8 (labels) | 207.0 |
| Fraction stopped too early, window W=8 | 0.0 |

- In this toy run of 60 synthetic sessions, a fraction of 0.32 had already converged at iteration 0 by the hindsight label, and the mean labels to the hindsight earliest safe stop was 71.0.
- Sessions already converged at iteration 0 still paid a label floor that grew with the window, from 20.0 labels at W=1 to 160.0 labels at W=8, which matches the batch of 20 times W.
- The shortest window bought the fewest labels (25.3 at W=1) but stopped 0.53 of sessions while they still disagreed with the reference.
- At W=5 the rule bought 123.0 labels on average, 58.7 of them after hindsight convergence, and the false stop fraction fell to 0.12.
- At W=8 no session stopped too early (false stop 0.00), but mean labels rose to 207.0, with 136.0 bought after hindsight convergence.

## Limits

- This is one toy run of 60 sessions on synthetic data the code generates, using logistic regression and uncertainty sampling only, so the numbers may shift with other seeds or settings.
- The hindsight convergence label uses the toy's own reference model and threshold, so convergence and false stops are defined only within this setup.
- It does not use the paper's data or setup and is not a test of the paper's method. It only illustrates the idea in a simplified form.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
