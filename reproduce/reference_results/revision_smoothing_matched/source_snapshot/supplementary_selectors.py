"""Small, controlled alternatives to the default continuous Pareto selector.

These routines are exploratory comparisons, not changes to the default method.
The exhaustive search is deliberately limited to at most two distinct columns;
its finite grid optimum must not be described as a continuous/global optimum.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from pareto_fde_discovery import EPS, ParetoFDEOptimizer


class ExhaustiveTwoTermGridOptimizer(ParetoFDEOptimizer):
    """Enumerate every declared order-grid subset for one or two columns.

    Temporal branches remain separate, with alpha=1 an independent candidate.
    Integer spatial anchors 1 and 2, admitted by continuous DE, are included.
    The same normalized ridge, variance score and duplicate-order penalty as
    the continuous optimizer are used. Exact duplicate columns are excluded.
    Gram matrices vectorize the small ridge systems without changing their
    definition. Candidates returned are re-evaluated by the ordinary optimizer.
    """
    def __init__(self, bank, train_idx, val_idx, config):
        super().__init__(bank, train_idx, val_idx, config)
        if config.cmax > 2:
            raise ValueError("ExhaustiveTwoTermGridOptimizer requires cmax <= 2")
        if config.ridge <= 0:
            raise ValueError("This exhaustive Gram solver requires positive ridge")
        lo, hi = bank.beta_grid[[0, -1]]
        self.grid = np.unique(np.r_[bank.beta_grid, [b for b in (1., 2.) if lo <= b <= hi]])
        self.evaluated_subsets = 0

    def optimize_fixed_pattern(self, p_tuple, *, seed):
        del seed  # Exhaustive enumeration is deterministic for the supplied split.
        p_tuple = tuple(p_tuple)
        if len(p_tuple) not in (1, 2):
            raise ValueError("Only one- and two-column supports are enumerated")
        blocks = [np.column_stack([self.bank.library((p,), (b,))[:, 0]
                                   for b in self.grid]) for p in p_tuple]
        X = np.column_stack(blocks)
        tr, va = X[self.train_idx], X[self.val_idx]
        norms = np.linalg.norm(tr, axis=0)
        norms[norms == 0] = 1.
        tr, va = tr / norms, va / norms
        gram, gram_v = tr.T @ tr, va.T @ va
        ngrid = len(self.grid)
        if len(p_tuple) == 1:
            i = np.arange(ngrid)
            j = None
            penalties = np.zeros(ngrid)
        else:
            i, j0 = np.meshgrid(np.arange(ngrid), np.arange(ngrid), indexing="ij")
            i, j0 = i.ravel(), j0.ravel()
            if p_tuple[0] == p_tuple[1]:
                keep = i < j0  # distinct subsets, remove swapped duplicates
                i, j0 = i[keep], j0[keep]
            j = ngrid + j0
            gap = np.abs(self.grid[i] - self.grid[j0])
            penalties = (self.config.duplicate_penalty * np.maximum(
                0., 1. - gap / max(self.config.duplicate_beta_gap, EPS))
                if p_tuple[0] == p_tuple[1] else np.zeros_like(gap))
        mode_models = []
        for mode in self.bank.available_alpha_modes():
            best_score, best_orders = np.inf, None
            for alpha in self.bank.alpha_grid_for_mode(mode):
                y = self.bank.target(float(alpha), alpha_mode=mode)
                yt, yv = y[self.train_idx], y[self.val_idx]
                rhs, rhs_v = tr.T @ yt, va.T @ yv
                a = gram[i, i] + self.config.ridge
                if j is None:
                    ci = rhs[i] / a
                    sse = yv @ yv - 2*ci*rhs_v[i] + ci*ci*gram_v[i, i]
                else:
                    d, b = gram[j, j] + self.config.ridge, gram[i, j]
                    det = a*d-b*b
                    ci, cj = (d*rhs[i]-b*rhs[j])/det, (a*rhs[j]-b*rhs[i])/det
                    sse = (yv @ yv - 2*(ci*rhs_v[i]+cj*rhs_v[j])
                           + ci*ci*gram_v[i, i]+2*ci*cj*gram_v[i, j]+cj*cj*gram_v[j, j])
                rel = np.maximum(sse / len(yv), np.finfo(float).tiny) / (np.var(yv)+EPS)
                score = np.log10(rel) + penalties
                k = int(np.argmin(score))
                self.evaluated_subsets += len(score)
                if score[k] < best_score:
                    best_score = score[k]
                    betas = (self.grid[i[k]],) if j is None else (self.grid[i[k]], self.grid[j[k]-ngrid])
                    best_orders = float(alpha), betas
            alpha, betas = best_orders
            result = self.evaluate(alpha, p_tuple, betas, alpha_mode=mode)
            result.backend = "exhaustive-order-grid"
            mode_models.append(result)
        return min(mode_models, key=lambda m: (m.objective, m.val_rel_mse)).canonicalized()


def stability_consensus(models):
    """Choose a modal discrete structure; take coordinatewise median orders.

    Each canonicalized model votes for (powers, temporal branch, identity flags).
    Ties prefer fewer terms and then lower median validation score. No truth,
    order-error tolerance or unobserved field enters this prespecified rule.
    This aggregates independently fitted width/split replicas; it is not a
    proof of support consistency or a replacement for order identifiability.
    Returns the reference model, median alpha/betas and voting diagnostics.
    """
    if not models:
        raise ValueError("At least one model is required")
    groups = defaultdict(list)
    for model in models:
        rec = model.canonicalized()
        key = (rec.p_tuple, rec.alpha_mode, tuple(abs(b) < 1e-10 for b in rec.beta_tuple))
        groups[key].append(rec)
    winner = min(groups, key=lambda k: (-len(groups[k]), len(k[0]),
                 float(np.median([m.val_rel_mse for m in groups[k]])), repr(k)))
    chosen = groups[winner]
    return (chosen[0], float(np.median([m.alpha for m in chosen])),
            tuple(np.median([m.beta_tuple for m in chosen], axis=0)),
            {"winning_votes": len(chosen), "total_votes": len(models),
             "distinct_structures": len(groups),
             "votes": [{"powers": list(k[0]), "branch": k[1], "identity": list(k[2]),
                        "count": len(v)} for k, v in sorted(groups.items(), key=lambda kv: repr(kv[0]))]})
