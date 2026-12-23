"""What the network costs a distributed run: the bytes of a message on the wire, the time of a collective under the
latency-bandwidth model, and who sends how many bytes to whom in one training step.

Wire. On 1000BASE-T Ethernet with IPv4 and TCP, as Linux sends by default (timestamps on), a segment of a 1500-byte
packet carries ``mss = 1500 - 20 (IP) - 20 (TCP) - 12 (timestamp option) = 1448`` bytes of data, and the frame
occupies 1538 byte times on the cable: 14 bytes of Ethernet header, 4 of frame check sequence, 8 of preamble and
start-of-frame delimiter and 12 of inter-frame gap around the 1500-byte packet. The most data one TCP connection can
carry over a 1 Gbit/s link is therefore 1448/1538 of the line rate, 941.5 Mbit/s, and every segment costs
``FRAME_OVERHEAD = 90`` bytes of wire time beyond its data. The receiver answers with acknowledgements, 90 byte times
each, about one per two segments.

Collectives. Hockney's model times a message of n bytes between two nodes as ``alpha + n * beta``: a start-up time
and a time per byte (Hockney 1994). Collectives combine messages; the expressions below are those of Thakur,
Rabenseifner & Gropp (2005) for a switched network in which every node has one full-duplex port and messages between
different pairs do not slow each other, the model under which the 14-node star with one switch has been described.
``alpha`` and ``beta`` are per message and per byte of data; the computation of a reduction is left out (it costs a
few nanoseconds per byte on a CPU, against 8.5 ns per byte on the wire). The ring all-reduce, which gloo uses by
default (``gloo/allreduce.cc``: an unspecified algorithm is the ring), sends 2(p-1)/p of the buffer from every rank,
the least that some process of any all-reduce algorithm must send (Patarasuk & Yuan 2009), in 2(p-1) steps.

To the byte. gloo's TCP transport sends three 48-byte protocol headers per message (its "send ready" and the header in
front of the data from the sender, its "receive ready" from the receiver; ``gloo/transport/tcp/pair.h``), and its
algorithms fix which messages each rank sends. ``gloo_ring_allreduce``, ``gloo_broadcast``, ``gloo_all_to_all`` and
``gloo_barrier`` follow ``gloo/allreduce.cc`` (``ring``), ``broadcast.cc``, ``alltoall.cc`` and ``barrier.cc``;
``WireLedger`` adds them up for a program. What a process then really wrote into its TCP connections is in the
kernel's record of each (``netcounters.own_tcp``), and the two are equal, byte for byte (docs/NETWORK.md, "The smoke
test"; ``tests/test_wire_ledger.py`` over loopback).

Traffic of a step. In a data-parallel training step DistributedDataParallel all-reduces the gradients, one ring
all-reduce per bucket; gloo's ring sends from rank r to rank r-1 (``sendRank = (size + rank - 1) % size``). With a
halo (``nhdp_gnn.halo``) every rank also sends, before each message-passing layer after the first, the rows of its
boundary nodes to every rank that has them in its halo, and receives the same number of gradient rows back in the
backward pass. ``halo_rows`` counts those rows from the partition, exactly as ``halo.plan_halo`` does; ``step_matrix``
turns them, with the gradient buckets, into the bytes each rank sends each other rank in one step.

References: Hockney, Parallel Computing 20(3) 389-398, 1994, doi:10.1016/S0167-8191(06)80021-9; Thakur, Rabenseifner
& Gropp, IJHPCA 19(1) 49-66, 2005, doi:10.1177/1094342005051521; Patarasuk & Yuan, JPDC 69(2) 117-124, 2009,
doi:10.1016/j.jpdc.2008.09.002.
"""
from __future__ import annotations

import math

import numpy as np

# --- the wire --------------------------------------------------------------------------------------------------------
ETH_HEADER = 14
ETH_FCS = 4
ETH_PREAMBLE_SFD = 8
ETH_IFG = 12
IPV4_HEADER = 20
TCP_HEADER = 20
TCP_TIMESTAMPS = 12        # option 10 bytes, padded to 12 (RFC 7323)
LINE_OVERHEAD = ETH_FCS + ETH_PREAMBLE_SFD + ETH_IFG       # 24: beyond the header the kernel counts in skb->len


def mss(mtu: int = 1500, timestamps: bool = True) -> int:
    """TCP data per segment of an ``mtu``-byte IPv4 packet."""
    return mtu - IPV4_HEADER - TCP_HEADER - (TCP_TIMESTAMPS if timestamps else 0)


def frame_overhead(mtu: int = 1500, timestamps: bool = True) -> int:
    """Byte times of wire per TCP segment beyond its data: IP and TCP headers, Ethernet header and FCS, preamble and
    start-of-frame delimiter, inter-frame gap (90 at the defaults)."""
    return (mtu - mss(mtu, timestamps)) + ETH_HEADER + ETH_FCS + ETH_PREAMBLE_SFD + ETH_IFG


FRAME_OVERHEAD = frame_overhead()
ACK_FRAME = IPV4_HEADER + TCP_HEADER + TCP_TIMESTAMPS + ETH_HEADER + ETH_FCS + ETH_PREAMBLE_SFD + ETH_IFG   # 90


def segments(payload: int, mtu: int = 1500, timestamps: bool = True) -> int:
    return int(math.ceil(payload / mss(mtu, timestamps))) if payload > 0 else 0


def wire_bytes(payload: int, mtu: int = 1500, timestamps: bool = True) -> int:
    """Byte times one direction of the cable spends on ``payload`` bytes of TCP data sent in full segments."""
    return payload + segments(payload, mtu, timestamps) * frame_overhead(mtu, timestamps)


def goodput_bps(rate_bps: float = 1e9, mtu: int = 1500, timestamps: bool = True) -> float:
    """The most TCP data per second one direction of a link carries (941.5 Mbit/s on 1 GbE at the defaults)."""
    m = mss(mtu, timestamps)
    return rate_bps * m / (m + frame_overhead(mtu, timestamps))


def beta_wire(rate_bps: float = 1e9, mtu: int = 1500, timestamps: bool = True) -> float:
    """Seconds per byte of data on a saturated link (8.497 ns on 1 GbE at the defaults)."""
    return 8.0 / goodput_bps(rate_bps, mtu, timestamps)


# --- what gloo sends, to the byte -------------------------------------------------------------------------------------
GLOO_HEADER = 48                # one protocol header of gloo's TCP transport
GLOO_MAX_SEGMENT = 1 << 20      # an all-reduce's largest segment


def gloo_header_bytes(sent: int, received: int) -> int:
    """gloo's protocol headers that a rank sends for the messages it sends and receives."""
    return GLOO_HEADER * (2 * sent + received)


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def gloo_ring_allreduce(nbytes: int, elem: int, p: int, rank: int) -> tuple[int, int, int]:
    """(data bytes sent, messages sent, messages received) of ``rank`` in gloo's ring all-reduce of ``nbytes`` bytes of
    ``elem``-byte elements. The buffer is cut into p chunks of at least two segments each, no segment above 1 MiB; the
    last chunks can be short or empty, and an empty segment is not sent. In the reduce-scatter a rank passes on every
    chunk but its own, in the all-gather every chunk but its neighbour's."""
    if p < 2 or nbytes <= 0:
        return 0, 0, 0
    largest = elem * max(1, GLOO_MAX_SEGMENT // elem)
    n_seg = _round_up(max(-(-nbytes // largest), 2 * p), p)
    seg = _round_up(-(-nbytes // n_seg), elem)
    per_chunk = n_seg // p
    lengths = [max(0, min(seg, nbytes - i * seg)) for i in range(n_seg)]
    data = [sum(lengths[c * per_chunk:(c + 1) * per_chunk]) for c in range(p)]
    count = [sum(1 for x in lengths[c * per_chunk:(c + 1) * per_chunk] if x) for c in range(p)]

    def passes_on(r: int, what: list[int]) -> int:
        return 2 * sum(what) - what[r] - what[(r - 1) % p]

    return passes_on(rank, data), passes_on(rank, count), passes_on((rank + 1) % p, count)


def gloo_broadcast(nbytes: int, p: int, rank: int, root: int = 0) -> tuple[int, int, int]:
    """(data bytes sent, messages sent, messages received) of ``rank`` in gloo's binomial-tree broadcast."""
    if p < 2:
        return 0, 0, 0
    v, dim = (rank - root) % p, _lg(p)
    mask, sent, received = (1 << dim) - 1, 0, 0
    for i in range(dim):
        mask ^= 1 << i
        if v & mask or (v ^ (1 << i)) >= p:
            continue
        if v & (1 << i):
            received += 1
        else:
            sent += 1
    return sent * nbytes, sent, received


def gloo_all_to_all(nbytes: int, p: int) -> tuple[int, int, int]:
    """The same for an all-to-all in which every rank holds ``nbytes`` bytes, 1/p of them for each rank."""
    return (p - 1) * (nbytes // p), p - 1, p - 1


def gloo_barrier(p: int) -> tuple[int, int, int]:
    """The same for gloo's dissemination barrier: ceil(lg p) empty messages each way."""
    return 0, _lg(p), _lg(p)


class WireLedger:
    """What one rank's calls to gloo must write into its TCP connections, call by call: ``payload`` (the data of the
    messages it sends) and ``headers`` (gloo's protocol headers), in bytes. ``uncounted`` names calls that the ledger
    cannot count (collectives of pickled objects)."""

    def __init__(self, rank: int, world: int):
        self.rank, self.world = rank, world
        self.reset()

    def reset(self) -> None:
        self.payload, self.headers, self.calls, self.uncounted = 0, 0, {}, []

    def _add(self, kind: str, data: int, sent: int, received: int) -> None:
        self.payload += int(data)
        self.headers += gloo_header_bytes(sent, received)
        self.calls[kind] = self.calls.get(kind, 0) + 1

    def allreduce(self, nbytes: int, elem: int) -> None:
        self._add("all_reduce", *gloo_ring_allreduce(int(nbytes), int(elem), self.world, self.rank))

    def broadcast(self, nbytes: int, root: int = 0) -> None:
        self._add("broadcast", *gloo_broadcast(int(nbytes), self.world, self.rank, root))

    def all_to_all(self, nbytes: int) -> None:
        self._add("all_to_all", *gloo_all_to_all(int(nbytes), self.world))

    def barrier(self) -> None:
        self._add("barrier", *gloo_barrier(self.world))

    def exchange(self, sent_bytes: list[int], received: int) -> None:
        """Point-to-point messages: one of ``sent_bytes[i]`` bytes to each of some ranks, ``received`` from others."""
        self._add("exchange", sum(sent_bytes), len(sent_bytes), received)

    def ddp_rebuild(self, tensors: int, buckets: int) -> None:
        """What DistributedDataParallel sends by itself, once, before its second step: it cuts its gradient buckets
        anew, in the order in which the first backward pass finished the ``tensors`` gradients, and rank 0 broadcasts
        that order and the sizes of the ``buckets`` as 32-bit integers (``Reducer::sync_bucket_indices`` in
        ``torch/csrc/distributed/c10d/reducer.cpp``)."""
        self.broadcast(4 * (tensors + 1))
        self.broadcast(4 * buckets)

    def skip(self, what: str) -> None:
        if what not in self.uncounted:
            self.uncounted.append(what)

    def window(self, used: dict) -> dict:
        """The ledger since its last ``reset`` next to what was counted meanwhile (``used``, from
        ``netcounters.delta``): ``expected_bytes``, what this rank's calls must write (None after a call that the
        ledger cannot count); ``written_bytes``, what the process wrote into its TCP connections, which must be equal;
        the segments of these connections, and the packets and bytes that the interface sent, which on a node of its
        own are the same segments."""
        return {"expected_bytes": None if self.uncounted else self.payload + self.headers,
                "written_bytes": used.get("own_written_bytes"), "gloo_header_bytes": self.headers,
                "calls": dict(self.calls), "uncounted": list(self.uncounted),
                "segments": used.get("own_segments"), "resent_segments": used.get("own_resent_segments"),
                "interface_packets": used.get("tx_packets"), "interface_bytes": used.get("tx_bytes")}


# --- collectives (seconds) -------------------------------------------------------------------------------------------
def _lg(p: int) -> int:
    return int(math.ceil(math.log2(p))) if p > 1 else 0


def ring_allreduce(n: float, p: int, alpha: float, beta: float) -> float:
    """Reduce-scatter then all-gather around a ring: 2(p-1) alpha + 2(p-1)/p n beta."""
    if p <= 1:
        return 0.0
    return 2 * (p - 1) * alpha + 2 * (p - 1) / p * n * beta


def recursive_doubling_allreduce(n: float, p: int, alpha: float, beta: float) -> float:
    """lg p (alpha + n beta) for p a power of two; otherwise the r = p - 2^floor(lg p) extra ranks first hand their
    vectors to a partner and get the result back at the end, two more steps of (alpha + n beta)."""
    if p <= 1:
        return 0.0
    p0 = 1 << int(math.floor(math.log2(p)))
    steps = int(math.log2(p0)) + (0 if p == p0 else 2)
    return steps * (alpha + n * beta)


def rabenseifner_allreduce(n: float, p: int, alpha: float, beta: float) -> float:
    """Recursive-halving reduce-scatter and recursive-doubling all-gather: 2 lg p alpha + 2(p-1)/p n beta for p a
    power of two; Thakur et al. (2005, Sect. 5.1) give about (3 + 2 floor(lg p)) alpha + 4 n beta otherwise."""
    if p <= 1:
        return 0.0
    if p & (p - 1) == 0:
        return 2 * math.log2(p) * alpha + 2 * (p - 1) / p * n * beta
    return (3 + 2 * math.floor(math.log2(p))) * alpha + 4 * n * beta


def binomial_broadcast(n: float, p: int, alpha: float, beta: float) -> float:
    """ceil(lg p) (alpha + n beta)."""
    return _lg(p) * (alpha + n * beta)


def flat_broadcast(n: float, p: int, alpha: float, beta: float) -> float:
    """The root sends the whole buffer to each of the p-1 others through its one port: (p-1)(alpha + n beta)."""
    return max(p - 1, 0) * (alpha + n * beta)


def ring_allgather(n: float, p: int, alpha: float, beta: float) -> float:
    """(p-1) alpha + (p-1)/p n beta, n the gathered size."""
    return max(p - 1, 0) * alpha + (p - 1) / p * n * beta if p > 1 else 0.0


def pairwise_alltoall(n: float, p: int, alpha: float, beta: float) -> float:
    """p-1 exchange steps of n/p bytes each: (p-1)(alpha + n/p beta), n the bytes per rank."""
    return max(p - 1, 0) * (alpha + n / p * beta) if p > 1 else 0.0


ALLREDUCE = {"ring": ring_allreduce, "recursive doubling": recursive_doubling_allreduce,
             "Rabenseifner": rabenseifner_allreduce}


def crossover_bytes(p: int, alpha: float, beta: float) -> float:
    """The size at which a ring all-reduce spends as long on its 2(p-1) start-ups as on its bytes: p alpha / beta.
    Below it the all-reduce is bound by latency."""
    return p * alpha / beta


def exchange_time(matrix: np.ndarray, alpha: float, beta: float) -> float:
    """A lower bound on the time of one exchange in which rank i sends matrix[i, j] bytes to rank j, all at once:
    every node has one full-duplex port, so the busiest port, sending or receiving, sets the pace; one start-up."""
    m = np.asarray(matrix, dtype=float)
    if m.size == 0 or not m.any():
        return 0.0
    np.fill_diagonal(m, 0.0)
    return alpha + float(max(m.sum(1).max(), m.sum(0).max())) * beta


# --- traffic of a step -----------------------------------------------------------------------------------------------
def halo_rows(edge_index: np.ndarray, parts: np.ndarray, p: int | None = None) -> np.ndarray:
    """s[i, q]: the rows rank i sends rank q in one forward halo exchange, the number of distinct nodes of part i
    with an edge into part q (``halo.plan_halo``'s ``send[q]``). The backward exchange sends s[i, q] rows from q to
    i. ``edge_index`` holds directed edges, both directions of an undirected graph."""
    parts = np.asarray(parts, dtype=np.int64)
    p = int(parts.max()) + 1 if p is None else p
    src, dst = np.asarray(edge_index[0], dtype=np.int64), np.asarray(edge_index[1], dtype=np.int64)
    cut = parts[src] != parts[dst]
    key = np.unique(src[cut] * p + parts[dst[cut]])
    s = np.zeros((p, p), dtype=np.int64)
    np.add.at(s, (parts[key // p], key % p), 1)
    return s


def ring_matrix(p: int, bucket_bytes) -> np.ndarray:
    """Bytes each rank sends each other rank in one step's gradient all-reduce (gloo's ring: rank r to rank r-1)."""
    m = np.zeros((p, p))
    if p > 1:
        per = sum(2.0 * (p - 1) / p * b for b in bucket_bytes)
        for r in range(p):
            m[r, (r - 1) % p] += per
    return m


def halo_matrix(rows: np.ndarray, width: int, exchanges: int, dtype_bytes: int = 4) -> np.ndarray:
    """Bytes each rank sends each other rank for the halo in one step: forward rows i -> q and backward gradient rows
    q -> i, ``exchanges`` times."""
    rows = np.asarray(rows, dtype=float)
    return exchanges * width * dtype_bytes * (rows + rows.T)


def step_matrix(p: int, bucket_bytes, rows: np.ndarray | None = None, width: int = 0, exchanges: int = 0,
                dtype_bytes: int = 4) -> np.ndarray:
    m = ring_matrix(p, bucket_bytes)
    if rows is not None and exchanges:
        m = m + halo_matrix(rows, width, exchanges, dtype_bytes)
    return m


def step_time(p: int, bucket_bytes, alpha: float, beta: float, rows: np.ndarray | None = None, width: int = 0,
              exchanges: int = 0, dtype_bytes: int = 4) -> dict:
    """Projected network time of one training step: one ring all-reduce per gradient bucket, and per halo exchange a
    forward and a backward exchange, each bounded below by ``exchange_time``. Returns the parts and the total."""
    grad = sum(ring_allreduce(b, p, alpha, beta) for b in bucket_bytes)
    halo = 0.0
    if rows is not None and exchanges and p > 1:
        fwd = np.asarray(rows, dtype=float) * width * dtype_bytes
        halo = exchanges * (exchange_time(fwd, alpha, beta) + exchange_time(fwd.T, alpha, beta))
    return {"gradient_s": grad, "halo_s": halo, "total_s": grad + halo}


def stage_b_messages(K: int, d: int) -> list[int]:
    """Bytes of the all-reduces of one n-HDP iteration (float64), in the order ``nhdp.fit_nhdp`` makes them: the ELBO
    (from the second iteration on), then the four global statistics of ``_sum_stats``, one all-reduce each
    (``distributed.np_allreduce`` reduces the entries of its dict one by one): Nk (K), Sx (K x d), Sxx (K x d) and
    the stick counts (K)."""
    return [8, 8 * K, 8 * K * d, 8 * K * d, 8 * K]
