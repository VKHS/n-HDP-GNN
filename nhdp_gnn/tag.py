"""Large synthetic text-attributed graphs ("TAG"): every node is a short synthetic document.

A TAG here is a graph whose nodes carry text.  Each node has a document (a list of words of an invented language), a
class (the label to predict), a topic, a community and a super-community, all of them known, so that every stage of
n-HDP-GNN can be checked against the truth.  The graph is drawn in the order the nested HDP assumes (docs/METHOD.md),
with words in place of Gaussian features:

    topics           K* = classes x topics_per_class; the class shares follow ``imbalance``, a class's topics are equal
    super-community  G_s ~ Dirichlet(a1 beta)                      its shares of the K* topics
    community        G_j ~ Dirichlet(a0 G_s(j))                    small a0: nearly one topic per community
    node             topic z_i ~ G_j(i), class y_i = class of z_i
    document         n_i words (negative binomial); a word comes from the topic with probability w_i (Beta around
                     ``on_topic``) and from the background otherwise.  A topic word belongs with probability ``stray``
                     to the document's second, random topic; it is drawn from the class's or from the topic's lexicon
    edges            exactly round(nodes x degree / 2), endpoints in proportion to a heavy-tailed propensity.  A share
                     ``noise`` joins two nodes of the whole graph at random; of the others, a share ``between`` joins
                     two communities of one super-community and the rest stay inside a community

The community shares are rescaled by iterative proportional fitting, so that the topics keep their intended totals.
Node numbers are shuffled: they carry no information.  The model gets TF-IDF features of the documents and the edges;
it never sees topic, community or super-community.

A graph is named after what differs from the reference, joined by "+": ``tag`` is the reference, ``tag+noise=0.4``
has 40% random edges, ``tag+words=10+noise=0.4`` short documents as well.  ``load_dataset(name, seed=...)`` returns it.

    python -m nhdp_gnn.tag tag+noise=0.4 --seed 0                  # its numbers and its SHA-256
    python -m nhdp_gnn.tag tag --seed 0 --out graph.npz            # write it to a file
    python -m nhdp_gnn.tag --check graph.npz                       # draw it again and compare
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
from scipy import sparse

from .utils import dirichlet

PREFIX = "tag"


@dataclass(frozen=True)
class TagSpec:
    """The reference graph; docs/TAG.md says how its values were fixed (before any run of the method)."""

    nodes: int = 20_000
    degree: float = 6.0                # mean degree, 2 x edges / nodes
    classes: int = 10
    topics_per_class: int = 4
    community_size: float = 100.0      # mean nodes per community
    communities_per_super: int = 10
    a1: float = 8.0                    # concentration of a super-community's topic shares around the global ones
    a0: float = 0.3                    # concentration of a community's topic shares around its super-community's
    imbalance: float = 3.0             # largest / smallest class share
    noise: float = 0.10                # share of the edges that join two random nodes of the whole graph
    between: float = 0.15              # share of the other edges that join two communities of a super-community
    tail: float = 3.0                  # power-law exponent of the degree propensity (capped at 20 x its minimum)
    vocab: int = 500
    words: float = 50.0                # mean words per document
    on_topic: float = 0.30             # mean share of a document's words that come from a topic
    stray: float = 0.25                # share of the topic words that come from the document's second, random topic

    @property
    def topics(self) -> int:
        return self.classes * self.topics_per_class

    @property
    def edges(self) -> int:
        return int(round(self.nodes * self.degree / 2))

    @property
    def communities(self) -> int:
        return max(2, int(round(self.nodes / self.community_size)))

    @property
    def supers(self) -> int:
        return max(2, int(round(self.communities / self.communities_per_super)))


@dataclass
class TagGraph:
    spec: TagSpec
    seed: int
    edges: np.ndarray                  # (E, 2) int32, every undirected edge once, smaller end first, sorted
    kind: np.ndarray                   # (E,) int8: 0 inside a community, 1 between two of a super-community, 2 random
    y: np.ndarray                      # (N,) class
    topic: np.ndarray                  # (N,) planted topic, 0..K*-1
    community: np.ndarray              # (N,) planted community
    super_of: np.ndarray               # (J,) super-community of a community
    doc_ptr: np.ndarray                # (N + 1,) the words of node i are doc_word[doc_ptr[i]:doc_ptr[i + 1]]
    doc_word: np.ndarray               # word numbers, see ``vocabulary``

    _ARRAYS = (("edges", "<i4"), ("kind", "<i1"), ("y", "<i2"), ("topic", "<i2"), ("community", "<i4"),
               ("super_of", "<i4"), ("doc_ptr", "<i8"), ("doc_word", "<i2"))

    @property
    def num_nodes(self) -> int:
        return int(self.y.shape[0])

    @property
    def name(self) -> str:
        return spec_name(self.spec)

    def sha256(self) -> str:
        """Fingerprint of the whole graph: every array above, in a fixed order and number format."""
        h = hashlib.sha256()
        for name, kind in self._ARRAYS:
            a = np.ascontiguousarray(getattr(self, name).astype(kind))
            h.update(f"{name}{a.shape}".encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def edge_index(self) -> np.ndarray:
        """(2, 2E) int64, both directions, in the order ``nhdp_gnn.data.undirected`` gives."""
        s = np.concatenate([self.edges[:, 0], self.edges[:, 1]]).astype(np.int64)
        d = np.concatenate([self.edges[:, 1], self.edges[:, 0]]).astype(np.int64)
        order = np.lexsort((d, s))
        return np.stack([s[order], d[order]])

    def counts(self) -> sparse.csr_matrix:
        """(N, V) word counts."""
        n = self.num_nodes
        rows = np.repeat(np.arange(n), np.diff(self.doc_ptr))
        m = sparse.coo_matrix((np.ones(rows.size, dtype=np.float64), (rows, self.doc_word.astype(np.int64))),
                              shape=(n, self.spec.vocab)).tocsr()
        m.sum_duplicates()
        return m

    def features(self) -> np.ndarray:
        """TF-IDF of the documents: (1 + log tf) x (log((1 + N) / (1 + df)) + 1), rows of unit length, float32."""
        c = self.counts()
        df = np.bincount(c.indices, minlength=self.spec.vocab)
        idf = np.log((1.0 + self.num_nodes) / (1.0 + df)) + 1.0
        c.data = (1.0 + np.log(c.data)) * idf[c.indices]
        norm = np.sqrt(np.asarray(c.multiply(c).sum(1)).ravel())
        out = np.zeros(c.shape, dtype=np.float32)
        rows = np.repeat(np.arange(self.num_nodes), np.diff(c.indptr))
        out[rows, c.indices] = (c.data / np.maximum(norm, 1e-12)[rows]).astype(np.float32)
        return out

    def text(self, i: int) -> str:
        words = vocabulary(self.spec.vocab)
        return " ".join(words[w] for w in self.doc_word[self.doc_ptr[i]:self.doc_ptr[i + 1]])

    def summary(self) -> dict:
        """What the draw looks like: sizes, homophily, purity of the planted communities, document lengths."""
        s, d = self.edges.T
        same = self.y[s] == self.y[d]
        size = np.bincount(self.community)
        top = np.zeros(size.size)
        np.maximum.at(top, self.community, np.zeros(self.num_nodes))
        table = np.zeros((size.size, self.spec.classes))
        np.add.at(table, (self.community, self.y), 1.0)
        n_cls = np.bincount(self.y, minlength=self.spec.classes)
        deg = np.bincount(self.edges.ravel(), minlength=self.num_nodes)
        words = np.diff(self.doc_ptr)
        return {"name": self.name, "seed": self.seed, "nodes": self.num_nodes, "edges": int(self.edges.shape[0]),
                "mean_degree": float(deg.mean()), "max_degree": int(deg.max()), "isolated_nodes": int((deg == 0).sum()),
                "classes": self.spec.classes, "topics": self.spec.topics, "communities": int(size.size),
                "super_communities": int(self.super_of.max()) + 1,
                "class_share_max_over_min": float(n_cls.max() / max(n_cls.min(), 1)),
                "smallest_class_nodes": int(n_cls.min()),
                "edge_homophily": float(same.mean()),
                "edge_homophily_by_kind": {k: float(same[self.kind == i].mean()) if (self.kind == i).any() else None
                                           for i, k in enumerate(("community", "super", "random"))},
                "edge_share_by_kind": {k: float((self.kind == i).mean())
                                       for i, k in enumerate(("community", "super", "random"))},
                "community_class_purity": float(table.max(1).sum() / self.num_nodes),
                "words": int(words.sum()), "words_mean": float(words.mean()), "words_min": int(words.min()),
                "words_max": int(words.max()), "sha256": self.sha256()}


# ----------------------------------------------------------------------------- names
def _number(text: str, like):
    return int(float(text)) if isinstance(like, int) else float(text)


def is_tag(name: str) -> bool:
    return name == PREFIX or name.startswith(PREFIX + "+")


def parse_name(name: str) -> TagSpec:
    """``tag+noise=0.4+words=10`` -> the reference with these two values changed."""
    if not is_tag(name):
        raise ValueError(f"not a TAG name: {name!r}")
    defaults, change = TagSpec(), {}
    for part in name.split("+")[1:]:
        key, sep, value = part.partition("=")
        if not sep or key not in {f.name for f in fields(TagSpec)}:
            raise ValueError(f"{name!r}: {part!r} is not <knob>=<value> with a knob of TagSpec")
        change[key] = _number(value, getattr(defaults, key))
    return replace(defaults, **change)


def spec_name(spec: TagSpec) -> str:
    """The name of a specification: the values that differ from the reference, in the order of the fields."""
    ref = asdict(TagSpec())
    return "+".join([PREFIX] + [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in asdict(spec).items() if v != ref[k]])


# ----------------------------------------------------------------------------- the draw
def vocabulary(size: int) -> list[str]:
    """``size`` different invented words (two or three syllables), the same for every graph."""
    rng = np.random.default_rng(20250818)
    on, nuc, end = "b d f g k l m n p r s t v z br dr gl kr pl st tr".split(), "a e i o u ai or en".split(), \
        ["", "", "", "n", "s", "l", "r", "x"]
    out, seen = [], set()
    while len(out) < size:
        w = "".join(on[rng.integers(len(on))] + nuc[rng.integers(len(nuc))] for _ in range(rng.integers(2, 4)))
        w += end[rng.integers(len(end))]
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _community_sizes(spec: TagSpec, rng) -> np.ndarray:
    """Log-normal sizes (sigma 0.5) that sum to the number of nodes, none below 5 nodes."""
    w = np.exp(0.5 * rng.standard_normal(spec.communities))
    floor = min(5, spec.nodes // spec.communities)
    size = floor + np.floor((spec.nodes - floor * spec.communities) * w / w.sum()).astype(np.int64)
    size[np.argsort(-w, kind="stable")[: spec.nodes - size.sum()]] += 1
    return size


def _topic_shares(spec: TagSpec, rng, size: np.ndarray, super_of: np.ndarray) -> np.ndarray:
    """(J, K*) topic shares of the communities, with the intended topic totals (iterative proportional fitting)."""
    cls = spec.imbalance ** (-np.arange(spec.classes) / max(spec.classes - 1, 1))
    beta = np.repeat(cls / cls.sum(), spec.topics_per_class) / spec.topics_per_class
    Gs = np.stack([dirichlet(spec.a1 * beta, rng) for _ in range(int(super_of.max()) + 1)])
    Gj = np.stack([dirichlet(spec.a0 * np.maximum(Gs[s], 1e-9), rng) for s in super_of])
    M = size[:, None] * (Gj + 1e-6)
    for _ in range(300):
        M *= spec.nodes * beta / M.sum(0)
        M *= (size / M.sum(1))[:, None]
    return M / M.sum(1, keepdims=True)


def _pick(cum: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.minimum(np.searchsorted(cum, u, side="right"), cum.size - 1)


def _edges(spec: TagSpec, rng, community: np.ndarray, super_of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exactly ``spec.edges`` different edges.  Nodes are ordered by (super-community, community) here."""
    n = community.size
    theta = np.minimum((1.0 - rng.random(n)) ** (-1.0 / (spec.tail - 1.0)), 20.0)
    cum = np.cumsum(theta)
    low = np.concatenate([[0.0], cum])
    c_first = np.searchsorted(community, np.arange(super_of.size + 1))
    s_first = c_first[np.searchsorted(super_of, np.arange(super_of.max() + 2))]
    c_lo, c_hi = low[c_first[:-1]], low[c_first[1:]]
    s_lo, s_hi = low[s_first[:-1]], low[s_first[1:]]
    target, keys, kinds = spec.edges, np.zeros(0, np.int64), np.zeros(0, np.int8)
    for _ in range(200):
        m = int(1.3 * (target - keys.size)) + 1000
        a = _pick(cum, rng.random(m) * cum[-1])
        c, s = community[a], super_of[community[a]]
        u_kind, u_between, u = rng.random(m), rng.random(m), rng.random(m)
        other = (s_hi[s] - s_lo[s]) - (c_hi[c] - c_lo[c])         # weight of the super-community's other communities
        kind = np.where(u_kind < spec.noise, 2, np.where((u_between < spec.between) & (other > 0), 1, 0))
        t = s_lo[s] + u * other                                   # skip the node's own community
        t = np.where(t >= c_lo[c], t + (c_hi[c] - c_lo[c]), t)
        pos = np.where(kind == 2, u * cum[-1], np.where(kind == 1, t, c_lo[c] + u * (c_hi[c] - c_lo[c])))
        b = _pick(cum, pos)
        ok = a != b
        key = np.minimum(a, b)[ok] * np.int64(n) + np.maximum(a, b)[ok]
        keys, kinds = np.concatenate([keys, key]), np.concatenate([kinds, kind[ok].astype(np.int8)])
        first = np.sort(np.unique(keys, return_index=True)[1])[:target]    # keep the first draw of every edge
        keys, kinds = keys[first], kinds[first]
        if keys.size == target:
            return np.stack([keys // n, keys % n], axis=1), kinds
    raise ValueError(f"{spec_name(spec)}: {target} different edges do not fit (communities too small for the degree)")


def _documents(spec: TagSpec, rng, topic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(doc_ptr, doc_word)."""
    n, V, K, L = topic.size, spec.vocab, spec.topics, spec.classes
    rank = rng.permutation(V)
    background = 1.0 / (rank + 2.7) ** 1.05                       # Zipf-Mandelbrot
    lexicon = np.stack([background / background.sum()]
                       + [dirichlet(np.full(V, 0.05), rng) for _ in range(L + K)])     # background, classes, topics
    cdf = np.cumsum(lexicon, axis=1)
    cdf /= cdf[:, -1:]
    length = np.maximum(3, rng.negative_binomial(5, 5.0 / (5.0 + spec.words), size=n))
    ptr = np.concatenate([[0], np.cumsum(length)])
    node = np.repeat(np.arange(n), length)
    share = rng.beta(8.0 * spec.on_topic, 8.0 * (1.0 - spec.on_topic), size=n)
    second = rng.integers(K, size=n)
    m = node.size
    k = np.where(rng.random(m) < spec.stray, second[node], topic[node])
    source = np.where(rng.random(m) < 0.5, 1 + k // spec.topics_per_class, 1 + L + k)
    source = np.where(rng.random(m) < share[node], source, 0)
    word = _pick((cdf + np.arange(1 + L + K)[:, None]).ravel(), source + rng.random(m)) - V * source
    return ptr, np.clip(word, 0, V - 1)


def generate(spec: TagSpec | str = TagSpec(), seed: int = 0) -> TagGraph:
    """Draw the graph; the same specification and seed always give the same graph."""
    spec = parse_name(spec) if isinstance(spec, str) else spec
    streams = [np.random.default_rng([int(seed), i]) for i in range(5)]     # sizes+shares, topics, edges, text, order
    size = _community_sizes(spec, streams[0])
    super_of = np.sort(np.arange(spec.communities) % spec.supers)
    community = np.repeat(np.arange(size.size), size)
    shares = _topic_shares(spec, streams[0], size, super_of)
    cdf = np.cumsum(shares, axis=1)
    u = streams[1].random(spec.nodes)
    topic = np.empty(spec.nodes, dtype=np.int64)
    for a in range(0, spec.nodes, 100_000):
        part = slice(a, a + 100_000)
        topic[part] = np.minimum((u[part, None] > cdf[community[part]]).sum(1), spec.topics - 1)
    edges, kind = _edges(spec, streams[2], community, super_of)
    ptr, word = _documents(spec, streams[3], topic)

    new = streams[4].permutation(spec.nodes)                      # node i of the draw becomes node new[i]
    old = np.argsort(new)
    e = np.sort(new[edges], axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    length = np.diff(ptr)[old]
    out_ptr = np.concatenate([[0], np.cumsum(length)])
    take = np.repeat(ptr[:-1][old] - out_ptr[:-1], length) + np.arange(word.size)
    topic = topic[old]
    return TagGraph(spec, int(seed), e[order].astype(np.int32), kind[order], (topic // spec.topics_per_class),
                    topic, community[old], super_of, out_ptr, word[take])


# ----------------------------------------------------------------------------- files
def save(graph: TagGraph, path) -> None:
    """One compressed .npz with the arrays, the specification and the vocabulary (no pickled objects)."""
    arrays = {k: getattr(graph, k).astype(t) for k, t in TagGraph._ARRAYS}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, spec=np.array(json.dumps(asdict(graph.spec), sort_keys=True)),
                        seed=np.int64(graph.seed), vocabulary=np.array(vocabulary(graph.spec.vocab)),
                        sha256=np.array(graph.sha256()))


def load(path) -> TagGraph:
    with np.load(path, allow_pickle=False) as z:
        spec = TagSpec(**json.loads(str(z["spec"])))
        g = TagGraph(spec, int(z["seed"]), *(z[k].astype(np.int64) if k not in ("edges", "kind") else z[k]
                                             for k, _ in TagGraph._ARRAYS))
        if g.sha256() != str(z["sha256"]):
            raise ValueError(f"{path}: the arrays do not match the stored SHA-256")
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default=PREFIX, help="e.g. tag or tag+noise=0.4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the graph to this .npz file")
    ap.add_argument("--check", type=Path, help="read this .npz file, draw its graph again and compare the two")
    args = ap.parse_args(argv)
    if args.check:
        stored = load(args.check)
        again = generate(stored.spec, stored.seed)
        same = stored.sha256() == again.sha256()
        print(f"{args.check}: {stored.name} seed {stored.seed}, "
              + ("the new draw is identical" if same else "THE NEW DRAW DIFFERS") + f" ({stored.sha256()[:16]})")
        return 0 if same else 1
    g = generate(args.name, args.seed)
    print(json.dumps(g.summary(), indent=1))
    if args.out:
        save(g, args.out)
        print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
