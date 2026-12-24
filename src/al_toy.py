"""Toy active-learning simulator on synthetic data (illustration only).

Each session is one synthetic binary text-classification stand-in:
- a corpus of Gaussian feature vectors with noisy logistic labels,
- a warm-start label set of random size (iteration 0),
- then T_MAX iterations, each buying BATCH labels by uncertainty sampling,
  refitting a logistic regression and rescoring the whole corpus.

Pure Python standard library (no numpy): features are stored column-wise
so the inner loops stay fast enough for the full demo to run in seconds.

Inspired by Koul et al., Learning When to Stop: A Convergence-Predictor
Cascade with Cold-Start Exits for Industrial Active Learning
(arXiv:2612.37991). All sizes, thresholds and the definition of the
hindsight label below are this toy's own choices.
"""

import heapq
import math
import random
from operator import eq, mul

CORPUS = 3000      # documents scored at every iteration
DIM = 5            # feature dimension
BATCH = 20         # human labels bought per iteration
T_MAX = 15         # labeling budget in iterations (toy choice)
LAMBDA = 1.0       # L2 strength of the logistic regression
AGREE = 0.97       # decision agreement that counts as converged (toy choice)
TAU = 0.05         # relative entropy spread allowed inside the window


def sigmoid(z):
    """Numerically safe logistic function."""
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def linear_scores(cols, w):
    """Return w[0]*x_0 + ... + w[DIM-1]*x_{DIM-1} + w[-1] for every point.

    cols holds one list per feature; the last entry of w is the bias.
    """
    z = [w[-1]] * len(cols[0])
    for wk, col in zip(w[:-1], cols):
        z = [zi + wk * ci for zi, ci in zip(z, col)]
    return z


def solve_linear(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [list(row) + [bi] for row, bi in zip(A, b)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f != 0.0:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def fit_logreg(cols, y, w=None, lam=LAMBDA, steps=25):
    """L2 regularized logistic regression fit by Newton steps.

    cols: list of DIM feature columns, y: list of 0/1 labels.
    A bias is appended as the last weight and gets only a tiny penalty.
    w: optional starting weights (warm start); the objective is strictly
    convex, so the optimum does not depend on the start.
    """
    n = len(y)
    d = len(cols) + 1
    feats = list(cols) + [[1.0] * n]
    pairs = [(a, b) for a in range(d) for b in range(a, d)]
    prods = []
    for a, b in pairs:
        if b == d - 1:
            prods.append(feats[a])
        else:
            prods.append(list(map(mul, feats[a], feats[b])))
    reg = [lam] * (d - 1) + [1e-3]
    w = [0.0] * d if w is None else list(w)

    for _ in range(steps):
        p = [sigmoid(v) for v in linear_scores(cols, w)]
        r = [pi - yi for pi, yi in zip(p, y)]
        s = [pi * (1.0 - pi) for pi in p]
        grad = [sum(map(mul, r, feats[a])) + reg[a] * w[a] for a in range(d)]
        H = [[0.0] * d for _ in range(d)]
        for (a, b), q in zip(pairs, prods):
            h = sum(map(mul, s, q))
            if a == b:
                h += reg[a]
            H[a][b] = h
            H[b][a] = h
        step = solve_linear(H, grad)
        w = [wi - si for wi, si in zip(w, step)]
        if max(abs(v) for v in step) < 1e-8:
            break
    return w


def mean_entropy(p):
    """Average binary prediction entropy over the corpus (in nats)."""
    lo, hi = 1e-12, 1.0 - 1e-12
    log = math.log
    tot = 0.0
    for v in p:
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        tot -= v * log(v) + (1.0 - v) * log(1.0 - v)
    return tot / len(p)


def simulate_session(seed):
    """Run one synthetic session for the full budget and log what a stop rule sees.

    Returns a dict with:
      ents   mean corpus entropy at iterations 0..T_MAX
      agree  decision agreement of each iteration's model with the final model
      t_conv first iteration from which agreement stays at or above AGREE
             (the toy's hindsight label of the earliest safe stop)
      n0     warm-start label count
    """
    rng = random.Random(seed)

    # Ground-truth labeling rule with label noise (logistic link).
    w_true = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(v * v for v in w_true))
    w_true = [4.0 * v / norm for v in w_true]
    b_true = rng.gauss(0.0, 0.5)
    cols = [[rng.gauss(0.0, 1.0) for _ in range(CORPUS)] for _ in range(DIM)]
    z_true = linear_scores(cols, w_true + [b_true])
    y = [1.0 if rng.random() < sigmoid(v) else 0.0 for v in z_true]

    # Warm start: a random labeled subset whose size is log-uniform.
    # Large warm starts give sessions that may be stable at iteration 0.
    n0 = int(round(math.exp(rng.uniform(math.log(10), math.log(1500)))))
    lab_idx = rng.sample(range(CORPUS), n0)
    labeled = [False] * CORPUS
    for i in lab_idx:
        labeled[i] = True

    w = None
    ents, decisions = [], []
    for t in range(T_MAX + 1):
        sub_cols = [[col[i] for i in lab_idx] for col in cols]
        sub_y = [y[i] for i in lab_idx]
        w = fit_logreg(sub_cols, sub_y, w)
        p = [sigmoid(v) for v in linear_scores(cols, w)]
        ents.append(mean_entropy(p))
        decisions.append([pi > 0.5 for pi in p])
        if t == T_MAX:
            break
        # Uncertainty sampling: label the unlabeled points closest to p = 0.5.
        cand = [i for i in range(CORPUS) if not labeled[i]]
        pick = heapq.nsmallest(BATCH, cand, key=lambda i: abs(p[i] - 0.5))
        for i in pick:
            labeled[i] = True
            lab_idx.append(i)

    # Hindsight label: compare every iteration with the end-of-budget model.
    final = decisions[-1]
    agree = [sum(map(eq, d, final)) / CORPUS for d in decisions]
    t_conv = T_MAX
    for t in range(T_MAX, -1, -1):
        if agree[t] >= AGREE:
            t_conv = t
        else:
            break
    return {"ents": ents, "agree": agree, "t_conv": t_conv, "n0": n0}


def windowed_stop(ents, W, tau=TAU):
    """Simple windowed entropy-stability rule (toy version).

    Fires at the first iteration t >= W where the mean entropies of
    iterations t-W..t all lie within a band of width tau times their mean.
    It can never fire before iteration W. If it never fires, the session
    runs to the end of the budget.
    """
    for t in range(W, T_MAX + 1):
        win = ents[t - W:t + 1]
        if max(win) - min(win) <= tau * (sum(win) / len(win)):
            return t
    return T_MAX
