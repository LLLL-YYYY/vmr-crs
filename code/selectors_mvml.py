"""Training-only selectors. The ReliefF routines reconstruct the archived description."""
import numpy as np
from scipy.spatial.distance import cdist


def neighbors(query, reference, count, self_query=False):
    distances = cdist(query, reference, metric="sqeuclidean")
    if self_query:
        np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :count]


def gated_order(order, correlation, threshold):
    kept, discarded = [], []
    for index in order:
        target = kept if np.all(np.abs(correlation[index, kept]) < threshold) else discarded
        target.append(index)
    return np.asarray(kept + discarded)


def relief_scores(x, y, query_ids, count):
    distances = cdist(x[query_ids], x, metric="sqeuclidean")
    distances[np.arange(len(query_ids)), query_ids] = np.inf
    close = np.argsort(distances, axis=1, kind="stable")[:, :count]
    same = y[close] == y[query_ids, None, :]
    different = ~same
    weights = (different / np.maximum(different.sum(axis=1, keepdims=True), 1)
               - same / np.maximum(same.sum(axis=1, keepdims=True), 1))
    differences = np.abs(x[close] - x[query_ids, None, :])
    return np.einsum("nk,nkd->d", weights.sum(axis=2), differences) / len(query_ids)


def relief_select(x, y, groups, budget, cfg, mode):
    query_ids = np.random.default_rng(cfg["seed"]).choice(
        len(x), size=min(len(x), cfg["relief_queries"]), replace=False
    )
    count = min(cfg["relief_neighbors"], len(x) - 1)
    if mode == "flat_relief":
        scores = relief_scores(x, y, query_ids, count)
    else:
        scores = np.zeros(x.shape[1])
        for view in np.unique(groups):
            columns = groups == view
            raw = relief_scores(x[:, columns], y, query_ids, count)
            if raw.std() > 0:
                scores[columns] = (raw - raw.mean()) / raw.std()
    order = np.argsort(-scores, kind="stable")
    if mode != "relief_no_gate":
        order = gated_order(order, x.T @ x / len(x), cfg["pearson_threshold"])
    return order[:budget]


def pair_pool(gram, groups, partners):
    """For each feature, retain its strongest cross-view partners by |correlation|."""
    eligible = groups[:, None] != groups
    magnitudes = np.where(eligible, np.abs(gram), -np.inf)
    top = np.argsort(-magnitudes, axis=1, kind="stable")[:, :partners]
    starts = np.broadcast_to(np.arange(len(groups))[:, None], top.shape)
    valid = eligible[starts, top]
    return np.unique(np.sort(np.column_stack([starts[valid], top[valid]]), axis=1), axis=0)


def pair_gains(gram, cross, pairs, floor):
    left, right = pairs.T
    aa = gram[left, left]
    bb = gram[right, right]
    ab = gram[left, right]
    min_eig = (aa + bb - np.hypot(aa - bb, 2 * ab)) / 2
    gains = np.full(len(pairs), -np.inf)
    valid = min_eig > floor
    a = cross[left[valid]]
    b = cross[right[valid]]
    aa, bb, ab = aa[valid], bb[valid], ab[valid]
    gains[valid] = np.sum(
        bb[:, None] * a**2 - 2 * ab[:, None] * a * b + aa[:, None] * b**2,
        axis=1,
    ) / (aa * bb - ab**2)
    return gains


def projection_select(x, y, groups, budget, cfg, use_pairs=True):
    """Residualize against selected features, then compete singles with pairs per slot."""
    z = x / np.sqrt(len(x))
    targets = (y - y.mean(axis=0)) / np.sqrt(len(x))
    gram, cross = z.T @ z, z.T @ targets
    floor = cfg["conditional_eigenvalue_floor"]
    pairs = pair_pool(gram, groups, cfg["partners_per_feature"])
    chosen, trace = [], []
    available = np.ones(x.shape[1], dtype=bool)
    while len(chosen) < budget:
        variance = np.diag(gram).copy()
        valid = available & (variance > floor)
        singles = np.full(x.shape[1], -np.inf)
        singles[valid] = (cross[valid] ** 2).sum(axis=1) / variance[valid]
        best = int(np.argmax(singles))
        block = [best]
        if not np.isfinite(singles[best]):
            # Spend remaining budget deterministically when all remaining columns are dependent.
            chosen.extend(np.flatnonzero(available)[:budget - len(chosen)].tolist())
            break
        if use_pairs and budget - len(chosen) >= 2:
            usable_pairs = pairs[valid[pairs].all(axis=1)]
            if len(usable_pairs):
                gains = pair_gains(gram, cross, usable_pairs, floor)
                pair_index = int(np.argmax(gains))
                if gains[pair_index] / 2 > singles[best] + 1e-12:
                    block = usable_pairs[pair_index].tolist()
        trace.append(block.copy())
        for index in block:
            direction = gram[:, index] / np.sqrt(gram[index, index])
            response = cross[index] / np.sqrt(gram[index, index])
            gram -= np.outer(direction, direction)
            cross -= np.outer(direction, response)
            available[index] = False
            chosen.append(index)
    return np.asarray(chosen), trace
