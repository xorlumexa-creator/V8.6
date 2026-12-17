"""LOGE growth: skeletons from engineering targets, without a language model.

grow()  space colonization: a tree grows from a root toward attractor points (load points, mounts, outlets). Radii follow the pipe model
        (Murray's law: r_parent^n = sum r_child^n; n = 3 for flow, ~2-2.5 for structure), so branches thicken toward the root.
morph() interpolates two skeletons with the same topology (design variations).
"""
import numpy as np
from scipy.spatial import cKDTree


def grow(root, attractors, step=4.0, influence=30.0, kill=5.0, max_iter=500, tip_radius=1.0, exponent=3.0, root_dir=None, trunk=0.0, seed=0):
    rng = np.random.default_rng(seed)
    root = np.asarray(root, float)
    att = np.asarray(attractors, float).reshape(-1, 3).copy()
    if not len(att):
        raise ValueError("no attractors")
    nodes, parent = [root], [-1]
    if trunk > 0:                                                            # a straight trunk first (e.g. out of a mounting face)
        d = np.asarray(root_dir if root_dir is not None else [0, 0, 1.0], float)
        d /= np.linalg.norm(d)
        for i in range(1, int(trunk // step) + 1):
            nodes.append(root + d * step * i)
            parent.append(len(nodes) - 2)
    for _ in range(max_iter):
        if not len(att):
            break
        P = np.array(nodes)
        tree = cKDTree(P)
        dist, near = tree.query(att)
        # nothing within the influence radius: grow toward the closest attractors anyway (otherwise a tree starting far away never starts)
        active = dist < max(influence, float(dist.min()) * 1.05)
        # attractors already within the kill distance of a node are consumed
        att_keep = dist >= kill
        if not np.any(active & att_keep):
            att = att[att_keep]
            break
        pull = {}
        for a, ni in zip(att[active & att_keep], near[active & att_keep]):
            v = a - P[ni]
            dv = max(float(np.linalg.norm(v)), 1e-12)
            pull.setdefault(ni, []).append((v / dv, dv))
        added = 0
        for ni, vs in pull.items():
            d = np.sum([u for u, _ in vs], axis=0)
            if np.linalg.norm(d) < 0.5 * len(vs):
                # the pulls (largely) cancel, e.g. attractors on opposite sides of the tip: steering to their mean never gets within the kill
                # distance of either and the tip oscillates until max_iter. Grow toward the nearest one instead.
                d = min(vs, key=lambda t: t[1])[0]
            d = d / np.linalg.norm(d)
            new = P[ni] + d * step
            if np.min(np.linalg.norm(P - new, axis=1)) < 0.45 * step:
                continue
            nodes.append(new)
            parent.append(ni)
            P = np.vstack([P, new])
            added += 1
        if added == 0 and len(att):
            # stalled: the attractors' nearest nodes are interior nodes whose growth direction is already taken. Extend from the nearest LEAF instead.
            has_child = set(p for p in parent if p >= 0)
            leaf_ids = [i for i in range(len(nodes)) if i not in has_child]
            Pn = np.array(nodes)
            lt = cKDTree(Pn[leaf_ids])
            ld, lnear = lt.query(att)
            tgt = {}
            for a, li in zip(att, lnear):
                tgt.setdefault(leaf_ids[li], []).append(a)
            for ni, targets in tgt.items():
                tg = min(targets, key=lambda t: float(np.linalg.norm(t - Pn[ni])))      # nearest target, not the mean (see above)
                d = tg - Pn[ni]
                if np.linalg.norm(d) < 1e-9:
                    continue
                d /= np.linalg.norm(d)
                new = Pn[ni] + d * step
                if np.min(np.linalg.norm(np.array(nodes) - new, axis=1)) < 0.45 * step:       # never revisit a place that already has a node
                    continue
                nodes.append(new)
                parent.append(ni)
                added += 1
        dist2 = cKDTree(np.array(nodes)).query(att)[0]
        att = att[dist2 >= kill]
        if added == 0:
            break
    n = len(nodes)
    children = [[] for _ in range(n)]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)
    r = np.zeros(n)
    for i in range(n - 1, -1, -1):                                          # parents always have smaller indices than children
        r[i] = tip_radius if not children[i] else sum(r[c] ** exponent for c in children[i]) ** (1.0 / exponent)
    # compress chains: skeleton nodes at the root, junctions and leaves; the points in between become the `via` of one branch
    key = [i for i in range(n) if i == 0 or len(children[i]) != 1]
    nid = {i: f"n{k}" for k, i in enumerate(key)}
    out_nodes = {nid[i]: {"pos": [round(float(v), 4) for v in nodes[i]], "r": round(float(r[i]), 4)} for i in key}
    branches = {}
    for i in key:
        for c in children[i]:
            chain, cur = [], c
            while len(children[cur]) == 1:
                chain.append(cur)
                cur = children[cur][0]
            bid = f"b{len(branches) + 1}"
            br = {"a": nid[i], "b": nid[cur], "r_a": round(float(r[c]), 4) if not chain else round(float(r[chain[0]]), 4), "r_b": round(float(r[cur]), 4), "role": "support"}
            br["r_a"] = round(float(r[i]) if i == 0 else float(r[c]), 4)
            if chain:
                br["via"] = [[round(float(v), 4) for v in nodes[j]] for j in chain]
            branches[bid] = br
    return {"nodes": out_nodes, "branches": branches, "blend_mm": 2.0}, {"nodes": n, "unreached_attractors": int(len(att)), "leaves": int(sum(1 for c in children if not c))}


def morph(spec_a, spec_b, t):
    """Linear blend of two skeleton dicts with the same node and branch ids: positions, radii and wall."""
    a, b = spec_a["skeleton"] if "skeleton" in spec_a else spec_a, spec_b["skeleton"] if "skeleton" in spec_b else spec_b
    if set(a["nodes"]) != set(b["nodes"]) or set(a["branches"]) != set(b["branches"]):
        raise ValueError("morphing needs the same node and branch ids in both designs")
    out = {"nodes": {}, "branches": {}, "blend_mm": (1 - t) * a.get("blend_mm", 2.0) + t * b.get("blend_mm", 2.0)}
    for k in a["nodes"]:
        na, nb = a["nodes"][k], b["nodes"][k]
        d = {"pos": [float((1 - t) * x + t * y) for x, y in zip(na["pos"], nb["pos"])]}
        if "r" in na and "r" in nb:
            d["r"] = (1 - t) * na["r"] + t * nb["r"]
        out["nodes"][k] = d
    for k in a["branches"]:
        ba, bb = a["branches"][k], b["branches"][k]
        d = dict(ba)
        for f in ("r_a", "r_b", "wall"):
            if f in ba and f in bb:
                d[f] = (1 - t) * ba[f] + t * bb[f]
        out["branches"][k] = d
    return out
