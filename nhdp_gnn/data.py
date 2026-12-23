"""Dataset loading: Cora, Citeseer, PubMed, Amazon Photo/Computers, ogbn-arxiv/products/proteins, synthetic graphs.

Everything is returned as numpy arrays in a ``GraphData``; edges are undirected
(both directions stored), without self-loops and without duplicates.
Bag-of-words features (Planetoid, Amazon) are row-normalised.
ogbn-proteins has no node features; they are the mean of the 8-dimensional
features of incident edges (the usual OGB practice).

Planetoid and Amazon graphs are read from the original raw files (the files
PyTorch Geometric downloads, stored in the same directory layout), with the same
processing as PyG's ``Planetoid`` and ``Amazon`` datasets; tests/test_torch.py
checks the equality.  They therefore load without PyTorch, so stages A and B run
on real graphs in a numpy-only environment.  The pickled Planetoid files are
read with an unpickler that only admits the numpy/scipy classes they contain.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import pickle
import shutil
import sys
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tag import generate, is_tag

PLANETOID = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
AMAZON = {"photo": "Photo", "computers": "Computers"}
OGB = ("ogbn-arxiv", "ogbn-products", "ogbn-proteins")
PLANETOID_URL = "https://github.com/kimiyoung/planetoid/raw/master/data"      # as in PyG
AMAZON_URL = "https://github.com/shchur/gnn-benchmark/raw/master/data/npz"   # as in PyG
# SHA-256 of the raw files behind the published runs.  A file with another content is refused, so that a changed or
# damaged download cannot pass for the same dataset; NHDP_ANY_DATA=1 reads it anyway.
RAW_SHA256 = {
    "amazon_electronics_computers.npz": "736ba1d9fd85eac2da83a5ad25c463f04b0031a6ca01563f90a7099d9e8ffb2c",
    "amazon_electronics_photo.npz": "bdb1feb8e6ff42ee44024b04479145029c563fd42fc31bff80af20887ba0439a",
    "ind.citeseer.allx": "2ac30345d95c9ec933a817ee0bdd6a5f077f8c184a20e696910192d534414668",
    "ind.citeseer.ally": "f704b2d986dde6c2669934de1f3ae5696a6cf9455c0f6b2646a2d135ea0a1c95",
    "ind.citeseer.graph": "d79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7",
    "ind.citeseer.test.index": "2af990671580b6b2df5d158d1038f8292e30c9cd821b5453f399659b25b723d4",
    "ind.citeseer.tx": "539a8906a2da97628d212f2fdd668c109a8b3f0d36574b59e5d3fd5b5303da21",
    "ind.citeseer.ty": "55e5bd1ba1e733a04598753ad1a8d57957f4b8f89e74519f41f4f4938767e4ce",
    "ind.citeseer.x": "d20de19150741e555de0ed037195630fc194114ebc7fd72ced62810148aa22f6",
    "ind.citeseer.y": "8ba87e515d8e3ee3cf52f6d2c5b86aa73f11ecad825a808455209ec26cd54924",
    "ind.cora.allx": "9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543",
    "ind.cora.ally": "2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71",
    "ind.cora.graph": "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d",
    "ind.cora.test.index": "297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875",
    "ind.cora.tx": "b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a",
    "ind.cora.ty": "41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad",
    "ind.cora.x": "23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab",
    "ind.cora.y": "94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1",
    "ind.pubmed.allx": "508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e",
    "ind.pubmed.ally": "0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e",
    "ind.pubmed.graph": "5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9",
    "ind.pubmed.test.index": "b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5",
    "ind.pubmed.tx": "4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d",
    "ind.pubmed.ty": "ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd",
    "ind.pubmed.x": "fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33",
    "ind.pubmed.y": "e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3",
}


@dataclass
class GraphData:
    name: str
    x: np.ndarray                         # (N, F) float32
    y: np.ndarray                         # (N,) int64, or (N, L) float32 for multi-label
    edge_index: np.ndarray                # (2, E) int64, undirected, no self-loops
    num_classes: int
    multilabel: bool = False
    official_split: tuple | None = None   # OGB (train, val, test) masks
    public_split: tuple | None = None     # Planetoid public split masks
    community: np.ndarray | None = None   # planted communities (synthetic graphs only)
    topic: np.ndarray | None = None       # planted topics (synthetic text-attributed graphs only, see tag.py)
    sha256: str | None = None             # fingerprint of the drawn graph (tag.py)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def metric(self) -> str:
        return "rocauc" if self.multilabel else "acc"


def undirected(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    src, dst = np.asarray(edge_index, dtype=np.int64)
    s = np.concatenate([src, dst])
    d = np.concatenate([dst, src])
    keep = s != d
    key = np.unique(s[keep] * np.int64(num_nodes) + d[keep])
    return np.stack([key // num_nodes, key % num_nodes])


def _row_normalise(x: np.ndarray) -> np.ndarray:
    x = x - min(0.0, float(x.min()))
    s = x.sum(1, keepdims=True)
    return (x / np.maximum(s, 1.0)).astype(np.float32)


def _masks(n: int, idx_dict) -> tuple:
    out = []
    for key in ("train", "valid", "test"):
        m = np.zeros(n, dtype=bool)
        m[np.asarray(idx_dict[key]).reshape(-1)] = True
        out.append(m)
    return tuple(out)


def _fetch(url: str, path: Path) -> Path:
    """Download ``url`` to ``path`` unless it exists (atomic rename, so no partial files remain), and check it."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.part")
        with urllib.request.urlopen(url, timeout=300) as response, open(tmp, "wb") as fh:
            shutil.copyfileobj(response, fh)
        os.replace(tmp, path)
    return _checked(path)


def _checked(path: Path) -> Path:
    """``path`` if its content is that of the published runs (``RAW_SHA256``)."""
    want = RAW_SHA256.get(path.name)
    if want is None or os.environ.get("NHDP_ANY_DATA", "") not in ("", "0"):
        return path
    have = hashlib.sha256(path.read_bytes()).hexdigest()
    if have != want:
        raise ValueError(f"{path} is not the file of the published runs: SHA-256 {have[:16]}..., expected {want[:16]}... "
                         "Delete it to download it again, or set NHDP_ANY_DATA=1 to use it as it is.")
    return path


# (module, name) pairs that occur in the Planetoid pickles, in Python 2 and 3 spellings
_PICKLE_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse", "csr_matrix"),
    ("collections", "defaultdict"),
    ("__builtin__", "object"), ("builtins", "object"), ("__builtin__", "list"), ("builtins", "list"),
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
    ("_codecs", "encode"),     # bytes in protocol-2 pickles written by Python 3 (no code execution)
}


class _DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _PICKLE_ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset file")
        if module.startswith("numpy.core") and importlib.util.find_spec("numpy._core") is not None:
            module = "numpy._core" + module[len("numpy.core"):]      # numpy >= 2
        if module == "scipy.sparse.csr":
            module = "scipy.sparse"
        return super().find_class(module, name)


def _dense32(m) -> np.ndarray:
    return np.asarray(m.todense() if hasattr(m, "todense") else m, dtype=np.float32)


def read_planetoid(root: str | Path, name: str):
    """Features, labels, raw edge list and public split, processed as PyG's ``read_planetoid_data``."""
    raw = Path(root) / "planetoid" / PLANETOID[name] / "raw"
    items = {}
    for part in ("x", "tx", "allx", "y", "ty", "ally", "graph"):
        with open(_fetch(f"{PLANETOID_URL}/ind.{name}.{part}", raw / f"ind.{name}.{part}"), "rb") as fh:
            items[part] = _DatasetUnpickler(fh, encoding="latin1").load()
    test_index = np.loadtxt(_fetch(f"{PLANETOID_URL}/ind.{name}.test.index", raw / f"ind.{name}.test.index"),
                            dtype=np.int64).reshape(-1)
    tx, allx = _dense32(items["tx"]), _dense32(items["allx"])
    y, ty, ally = _dense32(items["y"]), _dense32(items["ty"]), _dense32(items["ally"])
    sorted_test = np.sort(test_index)
    if name == "citeseer":       # isolated test nodes: test indices are not consecutive
        n_ext = int(test_index.max() - test_index.min()) + 1
        tx_ext = np.zeros((n_ext, tx.shape[1]), dtype=np.float32)
        tx_ext[sorted_test - test_index.min()] = tx
        ty_ext = np.zeros((n_ext, ty.shape[1]), dtype=np.float32)
        ty_ext[sorted_test - test_index.min()] = ty
        tx, ty = tx_ext, ty_ext
    x = np.concatenate([allx, tx])
    x[test_index] = x[sorted_test]
    labels = np.concatenate([ally, ty]).argmax(1).astype(np.int64)
    labels[test_index] = labels[sorted_test]
    n = labels.shape[0]
    graph = items["graph"]
    rows = np.fromiter((u for u, nbrs in graph.items() for _ in nbrs), dtype=np.int64)
    cols = np.fromiter((v for nbrs in graph.values() for v in nbrs), dtype=np.int64)
    if rows.size and max(rows.max(), cols.max()) >= n:
        raise ValueError(f"{name}: edge endpoint outside the {n} nodes")
    masks = []
    for idx in (np.arange(y.shape[0]), np.arange(y.shape[0], min(y.shape[0] + 500, n)), test_index):
        m = np.zeros(n, dtype=bool)
        m[idx] = True
        masks.append(m)
    return x, labels, np.stack([rows, cols]), tuple(masks)


def read_amazon(root: str | Path, name: str):
    """Binary features, labels and raw edge list, processed as PyG's ``read_npz``."""
    import scipy.sparse as sp

    file = f"amazon_electronics_{name}.npz"
    path = _fetch(f"{AMAZON_URL}/{file}", Path(root) / "amazon" / AMAZON[name] / "raw" / file)
    with np.load(path, allow_pickle=False) as f:
        x = sp.csr_matrix((f["attr_data"], f["attr_indices"], f["attr_indptr"]),
                          shape=tuple(f["attr_shape"])).toarray().astype(np.float32)
        adj = sp.csr_matrix((f["adj_data"], f["adj_indices"], f["adj_indptr"]), shape=tuple(f["adj_shape"])).tocoo()
        labels = np.asarray(f["labels"]).astype(np.int64)
    x[x > 0] = 1.0
    return x, labels, np.stack([adj.row, adj.col]).astype(np.int64)


def _interactive() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, OSError):
        return False


@contextmanager
def _ogb_compat():
    """Work around two behaviours of ogb 1.3.6, the latest release.

    * It calls ``torch.load`` on its own processed files without ``weights_only``.
      From torch 2.6 the default is ``weights_only=True``, which refuses the pickled
      PyG objects.  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD applies only to calls that do
      not pass ``weights_only``, so PyG's own loads are unaffected.
    * It asks on stdin before downloading more than 1 GB (ogbn-products), which
      raises EOFError in batch and torchrun jobs.  Without a terminal the download
      goes ahead; interactive sessions keep the prompt.
    """
    try:
        import ogb.nodeproppred.dataset_pyg as ogb_pyg
    except ImportError:
        ogb_pyg = None
    env_key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    old_env = os.environ.get(env_key)
    old_decide = getattr(ogb_pyg, "decide_download", None)
    os.environ[env_key] = "1"
    if old_decide is not None and not _interactive():
        def _decide(url):
            print(f"downloading {url} (no terminal to confirm)", flush=True)
            return True
        ogb_pyg.decide_download = _decide
    try:
        yield
    finally:
        if old_decide is not None:
            ogb_pyg.decide_download = old_decide
        if old_env is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = old_env


def add_random_edges(edge_index: np.ndarray, num_nodes: int, share: float, seed: int) -> np.ndarray:
    """All edges of the graph and as many new random ones that these make up ``share`` of the result."""
    if not 0.0 <= share < 1.0:
        raise ValueError(f"noise must lie in [0, 1), not {share}")
    m = edge_index.shape[1] // 2
    extra = int(round(m * share / (1.0 - share)))
    have = set((edge_index[0] * np.int64(num_nodes) + edge_index[1]).tolist())
    rng, new = np.random.default_rng([int(seed), 7]), []
    while len(new) < extra:
        for a, b in rng.integers(num_nodes, size=(extra - len(new), 2)).tolist():
            if a != b and a * num_nodes + b not in have:
                have.update((a * num_nodes + b, b * num_nodes + a))
                new.append((a, b))
    return undirected(np.concatenate([edge_index, np.array(new, dtype=np.int64).reshape(-1, 2).T], axis=1), num_nodes)


def load_dataset(name: str, root: str = "data", synthetic: dict | None = None, seed: int = 0) -> GraphData:
    """``seed`` draws the synthetic text-attributed graphs (names ``tag``, ``tag+noise=0.4``, ..., see tag.py), so that
    every seed of a sweep is another graph; ``synthetic = {"seed": s}`` fixes the graph instead.  It also draws the
    random edges of a real graph with noise: ``cora+noise=0.4`` is Cora with so many random edges added that they
    make up 40% of all edges.  Nothing else depends on it."""
    if is_tag(name):
        extra = dict(synthetic or {})
        g = generate(name, int(extra.pop("seed", seed)))
        if extra:
            raise ValueError(f"{name}: put the knobs in the name (tag+knob=value), not in synthetic={extra}")
        return GraphData(name, g.features(), g.y, g.edge_index(), g.spec.classes, community=g.community,
                         topic=g.topic, sha256=g.sha256())
    name = name.lower()
    if "+" in name:
        base, _, knob = name.partition("+")
        key, _, value = knob.partition("=")
        if key != "noise" or base == "synthetic":
            raise ValueError(f"{name!r}: a real graph takes one knob, <graph>+noise=<share of random edges>")
        g = load_dataset(base, root)
        g.name, g.edge_index = name, add_random_edges(g.edge_index, g.num_nodes, float(value), seed)
        return g
    if name == "synthetic":
        from .synthetic import hierarchical_sbm

        g = hierarchical_sbm(**(synthetic or {}))
        return GraphData(name, g["x"], g["y"], undirected(g["edge_index"], g["x"].shape[0]),
                         int(g["num_classes"]), community=g["community"])

    if name in PLANETOID or name in AMAZON:
        if name in PLANETOID:
            x, y, ei, public = read_planetoid(root, name)
        else:
            (x, y, ei), public = read_amazon(root, name), None
        x = _row_normalise(x)
        return GraphData(name, x, y, undirected(ei, x.shape[0]), int(y.max()) + 1, public_split=public)

    if name in OGB:
        from ogb.nodeproppred import PygNodePropPredDataset

        with _ogb_compat():
            ds = PygNodePropPredDataset(name=name, root=f"{root}/ogb")
            data = ds[0]
            idx = ds.get_idx_split()
        n = int(data.num_nodes)
        split = _masks(n, {k: v.numpy() for k, v in idx.items()})
        ei = undirected(data.edge_index.numpy(), n)
        if name == "ogbn-proteins":
            ea = data.edge_attr.numpy().astype(np.float64)
            dst = data.edge_index.numpy()[1]
            x = np.stack([np.bincount(dst, weights=ea[:, c], minlength=n) for c in range(ea.shape[1])], axis=1)
            x /= np.maximum(np.bincount(dst, minlength=n), 1)[:, None]
            y = data.y.numpy().astype(np.float32)
            return GraphData(name, x.astype(np.float32), y, ei, y.shape[1], multilabel=True, official_split=split)
        x = data.x.numpy().astype(np.float32)
        y = data.y.numpy().reshape(-1).astype(np.int64)
        return GraphData(name, x, y, ei, int(y.max()) + 1, official_split=split)

    raise ValueError(f"unknown dataset {name!r}")
