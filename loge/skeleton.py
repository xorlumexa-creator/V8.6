"""LOGE skeleton: the editable engineering source of truth of an organic part.

Nodes (junctions, mounts, hubs, endpoints) and branches (supports, channels, ribs) with a radius function along each branch.
Nothing here is geometry: the solid is generated from it (engine.py) and can be regenerated locally after an edit. Every branch keeps its
identity, parameters and a content hash, so an edit says exactly which branches changed.
"""
import copy
import hashlib
import json
import math
import re

import networkx as nx
import numpy as np

MIN_R = 0.05
ROLES = ("support", "channel", "rib", "main", "arm", "strut")


class SkeletonError(ValueError):
    pass


class Skeleton:
    def __init__(self, nodes, branches, blend_mm=2.0):
        self.nodes = {str(k): dict(v) for k, v in nodes.items()}
        self.branches = {str(k): dict(v) for k, v in branches.items()}
        self.blend_mm = float(blend_mm)
        self.errors, self.warnings = self.validate()

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d):
        sk = d.get("skeleton", d)
        return cls(sk["nodes"], sk["branches"], sk.get("blend_mm", d.get("blend_mm", 2.0)))

    def to_dict(self):
        return {"nodes": copy.deepcopy(self.nodes), "branches": copy.deepcopy(self.branches), "blend_mm": self.blend_mm}

    def copy(self):
        return Skeleton(copy.deepcopy(self.nodes), copy.deepcopy(self.branches), self.blend_mm)

    # ------------------------------------------------------------------ geometry description
    def pos(self, nid):
        return np.array(self.nodes[nid]["pos"], float)

    def radii(self, bid):
        b = self.branches[bid]
        ra = b.get("r_a", self.nodes[b["a"]].get("r"))
        rb = b.get("r_b", self.nodes[b["b"]].get("r"))
        return float(ra), float(rb)

    def path(self, bid):
        b = self.branches[bid]
        pts = [self.pos(b["a"])] + [np.array(p, float) for p in b.get("via", [])] + [self.pos(b["b"])]
        return pts

    def segments(self, bid):
        """[(p0, p1, r0, r1)]: the branch as a chain of round cones, radius interpolated by arc length."""
        pts = self.path(bid)
        ra, rb = self.radii(bid)
        lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        tot = max(sum(lens), 1e-9)
        out, acc = [], 0.0
        for i, L in enumerate(lens):
            r0 = ra + (rb - ra) * acc / tot
            acc += L
            r1 = ra + (rb - ra) * acc / tot
            out.append((pts[i], pts[i + 1], r0, r1))
        return out

    def wall(self, bid):
        return float(self.branches[bid].get("wall", 0.0) or 0.0)

    def length(self, bid):
        return float(sum(np.linalg.norm(s[1] - s[0]) for s in self.segments(bid)))

    def volume_estimate(self, bid):
        v = 0.0
        for p0, p1, r0, r1 in self.segments(bid):
            h = float(np.linalg.norm(p1 - p0))
            v += math.pi * h / 3.0 * (r0 * r0 + r0 * r1 + r1 * r1)
        return v

    def branch_bbox(self, bid, margin=0.0):
        pts, rmax = np.array(self.path(bid)), max(self.radii(bid))
        return pts.min(axis=0) - rmax - margin, pts.max(axis=0) + rmax + margin

    def bbox(self, margin=0.0):
        lo, hi = None, None
        for bid in self.branches:
            a, b = self.branch_bbox(bid, margin)
            lo = a if lo is None else np.minimum(lo, a)
            hi = b if hi is None else np.maximum(hi, b)
        return lo, hi

    def branch_hash(self, bid):
        b = self.branches[bid]
        key = {"b": b, "pa": self.nodes[b["a"]]["pos"], "pb": self.nodes[b["b"]]["pos"], "ra": self.radii(bid), "k": self.blend_mm}
        return hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:10]

    def hash(self):
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True, default=float).encode()).hexdigest()[:12]

    def graph(self):
        g = nx.Graph()
        for nid, n in self.nodes.items():
            g.add_node(nid, **n)
        for bid, b in self.branches.items():
            g.add_edge(b["a"], b["b"], id=bid, role=b.get("role", "support"), length=self.length(bid))
        return g

    # ------------------------------------------------------------------ validation
    def validate(self):
        errs, warns = [], []
        if not self.nodes or not self.branches:
            errs.append("the skeleton needs at least one branch")
            return errs, warns
        for nid, n in self.nodes.items():
            p = n.get("pos")
            if not (isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)):
                errs.append(f"node {nid}: pos must be three numbers")
        if errs:
            return errs, warns
        for bid, b in self.branches.items():
            if b.get("a") not in self.nodes or b.get("b") not in self.nodes:
                errs.append(f"branch {bid}: unknown node ({b.get('a')} -> {b.get('b')})")
                continue
            try:
                ra, rb = self.radii(bid)
            except Exception:
                errs.append(f"branch {bid}: radius missing (set r_a/r_b on the branch or r on its nodes)")
                continue
            if not (ra > 0 and rb > 0):
                errs.append(f"branch {bid}: radii must be positive")
                continue
            if min(ra, rb) < MIN_R:
                errs.append(f"branch {bid}: radius below {MIN_R} mm")
            if self.length(bid) < 1e-6:
                errs.append(f"branch {bid}: zero length")
            w = self.wall(bid)
            if w and w >= min(ra, rb):
                errs.append(f"branch {bid}: wall {w} must be smaller than the radius {min(ra, rb)}")
            for p0, p1, r0, r1 in self.segments(bid):
                if abs(r0 - r1) >= 0.98 * np.linalg.norm(p1 - p0) and np.linalg.norm(p1 - p0) > 0:
                    warns.append(f"branch {bid}: radius changes faster than the length allows (cone slope >= 45 deg): it will look like a sphere")
                    break
        if errs:
            return errs, warns
        g = self.graph()
        comps = list(nx.connected_components(g))
        if len(comps) > 1:
            warns.append(f"the skeleton has {len(comps)} disconnected parts: {[sorted(c) for c in comps]}")
        if self.blend_mm < 0:
            errs.append("blend_mm must be >= 0")
        return errs, warns

    def ok(self):
        return not self.errors


# ====================================================================================================== edit operations
def _scale(sk, bid, f):
    b = sk.branches[bid]
    ra, rb = sk.radii(bid)
    b["r_a"], b["r_b"] = ra * f, rb * f
    if b.get("wall"):
        b["wall"] = b["wall"] * f


def apply_ops(sk, ops):
    """Apply structured edits to a COPY. Returns (new_skeleton, changed_branch_ids, removed_branch_ids, notes). Raises SkeletonError on bad ops."""
    new, notes, changed, removed = sk.copy(), [], set(), set()
    for op in ops:
        t = op.get("op")
        if t in ("scale_radius", "set_radius", "set_wall", "remove_branch", "set_role") and op.get("branch") not in new.branches:
            raise SkeletonError(f"{t}: unknown branch {op.get('branch')!r} (branches: {sorted(new.branches)})")
        if t == "scale_radius":
            f = float(op["factor"])
            if f <= 0:
                raise SkeletonError("factor must be positive")
            _scale(new, op["branch"], f)
            changed.add(op["branch"])
            notes.append(f"branch {op['branch']}: radius x{f:g}")
        elif t == "scale_all":
            f = float(op["factor"])
            roles = op.get("role")
            for bid, b in new.branches.items():
                if roles is None or b.get("role") == roles:
                    _scale(new, bid, f)
                    changed.add(bid)
            notes.append(f"all {roles or ''} branches: radius x{f:g}")
        elif t == "set_radius":
            b = new.branches[op["branch"]]
            if "r_a" in op:
                b["r_a"] = float(op["r_a"])
            if "r_b" in op:
                b["r_b"] = float(op["r_b"])
            changed.add(op["branch"])
            notes.append(f"branch {op['branch']}: radius set")
        elif t == "set_wall":
            new.branches[op["branch"]]["wall"] = float(op["wall"])
            changed.add(op["branch"])
        elif t == "set_role":
            new.branches[op["branch"]]["role"] = op["role"]
        elif t == "add_node":
            if op["id"] in new.nodes:
                raise SkeletonError(f"node {op['id']} exists")
            new.nodes[op["id"]] = {"pos": [float(v) for v in op["pos"]], **({"r": float(op["r"])} if "r" in op else {})}
            notes.append(f"node {op['id']} added")
        elif t == "move_node":
            if op["id"] not in new.nodes:
                raise SkeletonError(f"unknown node {op['id']!r}")
            p = np.array(new.nodes[op["id"]]["pos"], float)
            p = np.array(op["pos"], float) if "pos" in op else p + np.array(op["delta"], float)
            new.nodes[op["id"]]["pos"] = [float(v) for v in p]
            for bid, b in new.branches.items():
                if op["id"] in (b["a"], b["b"]):
                    changed.add(bid)
            notes.append(f"node {op['id']} moved")
        elif t == "add_branch":
            bid = op.get("id") or f"b{len(new.branches) + 1}"
            while bid in new.branches:
                bid += "_"
            for k in ("from", "to"):
                if op.get(k) not in new.nodes:
                    raise SkeletonError(f"add_branch: unknown node {op.get(k)!r} (nodes: {sorted(new.nodes)})")
            br = {"a": op["from"], "b": op["to"], "role": op.get("role", "support")}
            for k in ("r_a", "r_b", "wall", "via"):
                if k in op:
                    br[k] = op[k]
            new.branches[bid] = br
            changed.add(bid)
            notes.append(f"branch {bid} added between {op['from']} and {op['to']}")
        elif t == "remove_branch":
            del new.branches[op["branch"]]
            removed.add(op["branch"])
            notes.append(f"branch {op['branch']} removed")
        elif t == "set_blend":
            new.blend_mm = float(op["blend_mm"])
            changed |= set(new.branches)
        else:
            raise SkeletonError(f"unknown op {t!r}")
    new.errors, new.warnings = new.validate()
    if new.errors:
        raise SkeletonError("the edit makes the skeleton invalid: " + "; ".join(new.errors))
    return new, sorted(changed & set(new.branches)), sorted(removed), notes


def affected_bbox(old, new, changed, removed, margin):
    """Where the solid can change: old and new extent of every changed/removed branch, grown by the blend distance."""
    boxes = []
    for bid in changed:
        if bid in old.branches:
            boxes.append(old.branch_bbox(bid, margin))
        if bid in new.branches:
            boxes.append(new.branch_bbox(bid, margin))
    for bid in removed:
        if bid in old.branches:
            boxes.append(old.branch_bbox(bid, margin))
    if not boxes:
        return None
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


# ====================================================================================================== chat commands (no LLM needed for the common ones)
_NUM = r"(\d+(?:\.\d+)?)"


def _find_branch(text, sk):
    t = text.lower()
    for bid in sorted(sk.branches, key=len, reverse=True):
        if re.search(r"\b" + re.escape(bid.lower()) + r"\b", t):
            return bid
    role_words = {"main": ("main",), "support": ("support",), "channel": ("channel", "duct", "pipe", "tube"), "rib": ("rib",), "arm": ("arm",), "strut": ("strut",)}
    for role, words in role_words.items():
        if any(w in t for w in words):
            cands = [bid for bid, b in sk.branches.items() if b.get("role") == role or role in bid.lower()]
            if cands:
                return max(cands, key=lambda i: sk.length(i)) if len(cands) > 1 and "main" in t else cands[0]
    return None


def parse_command(text, sk):
    """Common edits as structured ops. Returns a list of ops, or None when the sentence needs the language model."""
    t = text.lower().strip()
    m = re.search(r"\b(increase|enlarge|grow|thicken|widen|decrease|reduce|shrink|thin|lighten)\b.*?\b(radius|diameter|thickness|size)\b.*?" + _NUM + r"\s*%", t) or \
        re.search(r"\b(increase|enlarge|grow|thicken|widen|decrease|reduce|shrink|thin)\b.*?" + _NUM + r"\s*%.*?\b(radius|diameter|thickness|size)\b", t)
    if m:
        verb = m.group(1)
        pct = float([g for g in m.groups() if g and re.fullmatch(r"\d+(\.\d+)?", g)][0])
        up = verb in ("increase", "enlarge", "grow", "thicken", "widen")
        f = 1 + pct / 100.0 if up else 1 - pct / 100.0
        if "all" in t.split() or "everything" in t:
            return [{"op": "scale_all", "factor": f}]
        bid = _find_branch(t, sk)
        return [{"op": "scale_radius", "branch": bid, "factor": f}] if bid else None
    m = re.search(r"add (?:a )?(?:branch|support|rib|strut|arm|channel)?\s*(?:between|from)\s+(\w+)\s+(?:and|to)\s+(\w+)", t)
    if m and m.group(1) in sk.nodes and m.group(2) in sk.nodes:
        return [{"op": "add_branch", "from": m.group(1), "to": m.group(2)}]
    m = re.search(r"(?:remove|delete)\s+(?:the\s+)?(?:branch\s+)?(\w+)", t)
    if m and m.group(1) in sk.branches:
        return [{"op": "remove_branch", "branch": m.group(1)}]
    m = re.search(r"move\s+(?:node\s+)?(\w+)\s+(?:by\s+)?\(?\s*(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)", t)
    if m and m.group(1) in sk.nodes:
        return [{"op": "move_node", "id": m.group(1), "delta": [float(m.group(2)), float(m.group(3)), float(m.group(4))]}]
    return None
