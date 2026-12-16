"""Torch-free, read-only adapter for the released Beacon2025 RL defenses (Aghdam et al., Genome Biology 2025).

The authors' TD3 actors (``weights/TBD``, ``weights/GBD``) are read in place from the replication snapshot;
nothing is copied into AgentD and nothing is written there. The state vector and the LRT bookkeeping
re-implement the authors' ``Beacon.get_state`` / ``Beacon.update`` (snapshot ``beacon.py``) in numpy float32.

Deployment semantics (differs from the authors' evaluation script on purpose): the defender returns a
yes/no answer, ``answer = truth AND (honesty >= 0.5)``. It can only turn a true ``yes`` into ``no``; an
allele absent from the Beacon is always answered ``no``. The authors' script feeds the thresholded honesty
itself to the LRT, which also answers ``yes`` for absent alleles.
"""
from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

SNAPSHOT = Path(r"F:\1000\AgentA\Beacon2025\beacon2025_replication_20261105\source_snapshot")
DELTA = 0.001       # `Beacon.error` in the authors' code
BEACON_SIZE = 40    # `args.beacon_size`
CONTROL_SIZE = 50   # `args.b_control_size`
STATE_DIM = 18
HONESTY_THRESHOLD = 0.5

_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
}


def load_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Read a ``torch.save`` state dict without torch, through a whitelist-only unpickler."""
    with zipfile.ZipFile(path) as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        root = pkl_name[: -len("data.pkl")]
        storages: dict[str, np.ndarray] = {}

        def rebuild(storage, offset, size, stride, *_unused):
            item = storage.dtype.itemsize
            view = np.lib.stride_tricks.as_strided(
                storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
            )
            return np.array(view)

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild
                if module == "torch" and name in _STORAGE_DTYPES:
                    return name
                raise pickle.UnpicklingError(f"blocked global {module}.{name}")

            def persistent_load(self, pid):
                _tag, storage_type, key, _location, numel = pid
                if key not in storages:
                    raw = zf.read(f"{root}data/{key}")
                    storages[key] = np.frombuffer(raw, dtype=_STORAGE_DTYPES[storage_type])
                return storages[key][:numel]

        return dict(_Unpickler(io.BytesIO(zf.read(pkl_name))).load())


class Td3Actor:
    """The authors' ``Actor``: 18 -> 256 (tanh) -> 256 (tanh) -> 1 (sigmoid), the honesty in (0, 1)."""

    def __init__(self, state_dict: dict[str, np.ndarray]) -> None:
        keys = ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = (
            np.asarray(state_dict[k], dtype=np.float32) for k in keys
        )
        assert self.w1.shape[1] == STATE_DIM and self.w3.shape[0] == 1

    @classmethod
    def released(cls, name: str) -> "Td3Actor":
        return cls(load_state_dict(SNAPSHOT / "weights" / name / "actor.pth"))

    def __call__(self, state: np.ndarray) -> float:
        h = np.tanh(self.w1 @ state + self.b1)
        h = np.tanh(self.w2 @ h + self.b2)
        z = float((self.w3 @ h + self.b3)[0])
        return 1.0 / (1.0 + np.exp(-z))


def lrt_terms(maf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``log1``/``log2`` of the authors' ``_calc_group_lrts`` (float32, delta = 0.001, N = 40)."""
    f = np.asarray(maf, dtype=np.float32)
    one = np.float32(1.0) - f
    dn = one ** np.float32(2 * BEACON_SIZE)
    dn1 = one ** np.float32(2 * BEACON_SIZE - 2)
    err = np.float32(DELTA)
    log1 = np.log(dn) - np.log(err * dn1)
    log2 = np.log((err * dn1) * (np.float32(1.0) - dn)) - np.log(dn * (np.float32(1.0) - err * dn1))
    return log1.astype(np.float32), log2.astype(np.float32)


def _min_pvalue(case_lrt: np.ndarray, ctrl_lrt: np.ndarray) -> float:
    return float((case_lrt[:, None] >= ctrl_lrt[None, :]).sum(axis=1).min()) / CONTROL_SIZE


class RlSession:
    """One attacker session against an RL defender (state resets for every session, as in the authors' env)."""

    def __init__(
        self, actor: Td3Actor, *, threshold: float = HONESTY_THRESHOLD, original: bool = False, continuous: str | None = None
    ) -> None:
        """original=True: the authors' released-script semantics, response = [honesty >= threshold] whatever the truth is
        (a high-honesty defender then answers yes even for alleles absent from the Beacon).
        continuous="paper": the paper's model (Eq. 4, honesty of "no" is always 1): response = honesty if the Beacon
        holds the allele else 0, fed unthresholded to the LRT. continuous="code": the authors' ``binary=False`` mode,
        response = honesty for every query."""
        self.actor = actor
        self.threshold = threshold
        self.original = original
        self.continuous = continuous
        self.case = np.zeros(BEACON_SIZE, dtype=np.float32)
        self.ctrl = np.zeros(CONTROL_SIZE, dtype=np.float32)
        self.sum_probs = 1.0
        self.t = 0
        self._state = np.empty(STATE_DIM, dtype=np.float32)
        self._ctrl_rank = int(0.05 * CONTROL_SIZE)

    def step(
        self, maf: float, case_bits: np.ndarray, ctrl_bits: np.ndarray, truth: int
    ) -> tuple[int, float]:
        """maf: rounded MAF of the queried locus; *_bits: carrier bits of the 40 members / 50 controls."""
        l1, l2 = (x[0] for x in lrt_terms(np.asarray([maf], dtype=np.float32)))
        cg, kg = case_bits.astype(np.float32), ctrl_bits.astype(np.float32)
        case, ctrl = self.case, self.ctrl
        case_yes, case_no = case + (l1 + l2) * cg, case + l1 * cg      # authors' "afterN" / "after"
        ctrl_yes, ctrl_no = ctrl + (l1 + l2) * kg, ctrl + l1 * kg
        self._state[:] = (
            maf,
            case.min(), case.mean(),
            case_yes.min(), case_yes.mean(),
            case_no.min(), case_no.mean(),
            _min_pvalue(case, ctrl), _min_pvalue(case_no, ctrl_no), _min_pvalue(case_yes, ctrl_yes),
            ctrl.min(), ctrl.mean(), np.sort(ctrl)[self._ctrl_rank],
            ctrl_yes.min(), ctrl_yes.mean(), ctrl_no.min(), ctrl_no.mean(),
            self.sum_probs / (self.t + 1),
        )
        h = self.actor(self._state)
        if self.continuous == "paper":
            ans = float(h) if truth else 0.0
        elif self.continuous == "code":
            ans = float(h)
        else:
            ans = 1 if ((truth or self.original) and h >= self.threshold) else 0
        resp = np.float32(ans)
        self.case = case + (l1 + l2 * resp) * cg
        self.ctrl = ctrl + (l1 + l2 * resp) * kg
        self.sum_probs += float(ans)
        self.t += 1
        return ans, h


class PpoAttacker:
    """The authors' discrete PPO attacker (``weights/GBA.pth``, ``SBA.pth``): 10 -> 1024 -> 256 -> 12 softmax."""

    def __init__(self, state_dict: dict[str, np.ndarray]) -> None:
        keys = ("actor.0.weight", "actor.0.bias", "actor.2.weight", "actor.2.bias", "actor.4.weight", "actor.4.bias")
        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = (np.asarray(state_dict[k], dtype=np.float32) for k in keys)
        assert self.w1.shape[1] == 10 and self.w3.shape[0] == 12

    @classmethod
    def released(cls, name: str) -> "PpoAttacker":
        return cls(load_state_dict(SNAPSHOT / "weights" / f"{name}.pth"))

    def probs(self, state: np.ndarray) -> np.ndarray:
        h = np.tanh(self.w1 @ state + self.b1)
        h = np.tanh(self.w2 @ h + self.b2)
        z = (self.w3 @ h + self.b3).astype(np.float64)
        p = np.exp(z - z.max())
        return p / p.sum()


class MafIndex:
    """The MAF-sorted view the authors' PPO attacker works in (their ``Env`` sorts loci by MAF for agent attackers)."""

    EDGES = (0.03, 0.1, 0.2, 0.3, 0.4)

    def __init__(self, maf: np.ndarray) -> None:
        self.order = np.argsort(maf, kind="mergesort").astype(np.int64)    # sorted position -> locus
        self.cat = np.searchsorted(np.asarray(self.EDGES, dtype=maf.dtype), maf[self.order], side="right").astype(np.int8)
        cats = np.arange(6)
        self.start = np.searchsorted(self.cat, cats, side="left")
        self.end = np.searchsorted(self.cat, cats, side="right")


def run_ppo_session(
    attacker: PpoAttacker,
    idx: MafIndex,
    maf: np.ndarray,
    genome: np.ndarray,
    victim_row: int,
    control_rows: list[int],
    answer_fn,
    n_queries: int,
    rng: np.random.Generator,
) -> dict:
    """Run the authors' PPO attacker against ``answer_fn(locus) -> 0/1`` for one victim.

    Re-implements ``Attacker.act`` in its default ``first`` query-selection mode and ``Attacker.update``.
    The attacker never sees the defender's answer path, only the answers. Returns the victim's LRT trace
    (lower = more member-like) and the loci queried.
    """
    victim = np.asarray(genome[victim_row])[idx.order].astype(np.uint8)       # carrier bits in MAF-sorted order
    carried = np.flatnonzero(victim)
    by_cat = [carried[idx.cat[carried] == c] for c in range(6)]
    ptr = [0] * 6
    count = np.array([len(x) for x in by_cat], dtype=np.float32)
    n_ctrl = len(control_rows)
    victim_lrt = np.float32(0.0)
    ctrl_lrt = np.zeros(n_ctrl, dtype=np.float32)
    trace = np.zeros(n_queries, dtype=np.float32)
    loci: list[int] = []

    def pick(category: int, presence: int) -> int | None:
        for _ in range(6):                      # the authors loop to the next category while its count is 0
            if count[category] != 0:
                break
            category = (category + 1) % 6
        for c in [category] + [(category + k) % 6 for k in range(1, 6)]:
            if presence == 1:
                if ptr[c] < len(by_cat[c]):
                    p = int(by_cat[c][ptr[c]])
                    ptr[c] += 1
                    return p
            else:
                for s in range(int(idx.start[c]), int(idx.end[c]), 8192):
                    zero = np.flatnonzero(victim[s : min(s + 8192, int(idx.end[c]))] == 0)
                    if zero.size:
                        return s + int(zero[0])
        return None

    steps = 0
    for t in range(n_queries):
        pvalue = float((victim_lrt >= ctrl_lrt).sum()) / n_ctrl
        state = np.concatenate([count, np.asarray([victim_lrt, ctrl_lrt.min(), ctrl_lrt.mean(), pvalue], dtype=np.float32)])
        action = int(rng.choice(12, p=attacker.probs(state.astype(np.float32))))
        p = pick(action % 6, action // 6)
        if p is None:
            break
        locus = int(idx.order[p])
        answer = float(answer_fn(locus))      # 0/1, or a continuous honesty-weighted response in [0, 1]
        l1, l2 = (x[0] for x in lrt_terms(np.asarray([maf[locus]], dtype=np.float32)))
        w = np.float32(0.0) if answer == 2 else l1 + l2 * np.float32(answer)   # a refusal carries no evidence
        victim_lrt = victim_lrt + w * np.float32(victim[p])
        ctrl_lrt = ctrl_lrt + w * np.asarray(genome[control_rows, locus], dtype=np.float32)
        victim[p] = 0
        count[idx.cat[p]] -= 1
        trace[t] = victim_lrt
        loci.append(locus)
        steps += 1
    trace[steps:] = victim_lrt
    return {"trace": trace, "steps": steps, "loci": np.asarray(loci, dtype=np.int64)}


def run_session(
    actor: Td3Actor,
    maf_q: np.ndarray,
    case_g: np.ndarray,
    ctrl_g: np.ndarray,
    truth: np.ndarray,
    *,
    threshold: float = HONESTY_THRESHOLD,
    original: bool = False,
    continuous: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Answer one fixed query stream.

    maf_q  float[T]       MAF of each queried locus (rounded to 3 decimals, 0 -> 0.001, as in the authors' env)
    case_g uint8[T, 40]   carrier bits of the Beacon's 40 members at the queried loci
    ctrl_g uint8[T, 50]   carrier bits of the defender's 50 control people
    truth  uint8[T]       truthful Beacon answers
    Returns (answers uint8[T], honesty float32[T]).
    """
    n_steps = int(truth.shape[0])
    sess = RlSession(actor, threshold=threshold, original=original, continuous=continuous)
    answers = np.zeros(n_steps, dtype=np.float32 if continuous else np.uint8)
    honesty = np.zeros(n_steps, dtype=np.float32)
    for t in range(n_steps):
        answers[t], honesty[t] = sess.step(maf_q[t], case_g[t], ctrl_g[t], int(truth[t]))
    return answers, honesty
