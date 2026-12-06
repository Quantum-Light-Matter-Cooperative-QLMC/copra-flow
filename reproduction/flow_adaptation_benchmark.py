#!/usr/bin/env python3
"""Retraining-free adaptation of COPRA Flow to new spectrographic measurements.

The published network was trained on TG-FROG only. This script keeps it frozen and uses it
for twelve measurement schemes it has never seen, by changing the sampler alone:

    v_m(x, s, T) ~ v_prior(x, s)
                   + 1/(1-s) * Sigma_s J^H (J Sigma_s J^H + sigma^2 I)^-1 [T - mu A_m(E_prior)]

``v_prior`` is the trained velocity with the measurement averaged out, ``A_m`` the forward
model of the new measurement, ``J`` its Jacobian at the network's own guess ``E_prior`` and
``Sigma_s = sigma_0^2 (1-s)^2 I``. The second term is a Kalman update, evaluated matrix-free
by conjugate gradients. The derivation is in ``docs/flow_adaptation.md``.

Three ways of obtaining ``v_prior`` from a network that always expects a TG trace are run:
    "prior"    the network is fed the TG trace of its own guess, iterated at fixed (x, s);
               no information from the new measurement enters the first term
    "bank"     the trained velocity averaged over real TG traces of nearby training shards
    "refresh"  stand-in TG trace built from the corrected estimate (alternating scheme)

MEASUREMENT SCHEMES (the family of the COPRA paper, Geib et al., Optica 2019)
    FROG: TG (control), SHG, PG | iFROG: SHG, THG, SD | TDP: SHG | MIIPS: SHG, THG, SD
    chirp scan: SHG, THG, SD (pure group-delay-dispersion scan, defined in this file)

ALGORITHMS COMPARED
    COPRA, COPRA + Hann smoothing (all schemes); PnP-COPRA (FROG schemes); PCGPA, PIE and
    Levenberg-Marquardt (SHG-FROG); line-search FROG (GPU port of the authors' MATLAB code,
    Krook & Pasiskevicius, Zenodo 10.5281/zenodo.15534369; FROG schemes); frozen flow with
    naive reuse; v_prior only; correction only; adapted flow.

DATA: the published validation shards (17 pulse families). For TG-FROG the stored trace and
stored COPRA result are used. For every new scheme the trace is simulated from the stored
true pulse with 1 % noise and COPRA is run on it. The single trust setting per scheme is
chosen on training shards only; every reported number comes from validation shards.

USAGE (Linux, one GPU, many CPU cores; workers are started with ``fork``)
    uv run python reproduction/flow_adaptation_benchmark.py
    COPRA_FLOW_FAST_DEBUG=1 uv run python reproduction/flow_adaptation_benchmark.py

Settings: ``flow_adaptation_settings.py``. Outputs: ``runs/flow_adaptation/results_v5.json``,
``results_v5_with_line_search.json`` and three figures. A scheme or algorithm that fails is
skipped with a message instead of stopping the run.
"""
from flow_adaptation_settings import *      # noqa: F401,F403  (all settings, see that file)

# ----------------------------------- imports ------------------------------------------
import os, sys, json, time, math, random, hashlib, subprocess, itertools, warnings, traceback
import multiprocessing as mp
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import torch

warnings.filterwarnings("ignore")
WORK = Path(WORK_DIR); WORK.mkdir(parents=True, exist_ok=True)
try:
    REPO = Path(__file__).resolve().parents[1]          # run from a checkout: use it
except NameError:                                        # pasted into a notebook cell: clone below
    REPO = WORK / "copra-flow"
if not (REPO / "src" / "pnp_copra").exists():
    REPO = WORK / "copra-flow"
T_START = time.time()

def log(msg):
    print(f"[{time.time() - T_START:7.0f}s] {msg}", flush=True)

# ----------------------------------- repository ---------------------------------------
if not (REPO / "src" / "pnp_copra").exists():
    log("cloning the COPRA Flow repository ...")
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Quantum-Light-Matter-Cooperative-QLMC/copra-flow",
                    str(REPO)], check=True)
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from pnp_copra.pulse_catalog import sample_pulse_specs, PulseSpec, make_pypret_pulse
from pnp_copra.retrieval import (make_context, make_initial_guess, run_copra, run_abhi_pnp,
                                 field_from_spectrum, align_and_pulse_mae,
                                 estimate_time_window_from_measured_trace)
from pnp_copra.flow_matching.metrics import (aligned_pulse_mae, align_field_to_target,
                                             hann_denoise_time)
from pnp_copra.flow_matching.model import FlowMatchingModel
from pnp_copra.flow_matching.config import ModelConfig
from pnp_copra.checkpoints import load_checkpoint
from pypret import FourierTransform, PNPS, Pulse, Retriever
import pypret.pnps as _pypret_pnps

GRID_N, GRID_DT, NOISE, WL0 = 256, 2.5e-15, 0.01, 800e-9

# ----------------------------------- chirp-scan operator ------------------------------
# d-scan with an ideal compressor: the scanned parameter is the group-delay dispersion (GDD)
# applied to the pulse before the nonlinear crystal.  Registered once with pypret so that COPRA
# can retrieve from it exactly like from any other scheme.
if "chirpscan" in _pypret_pnps._PNPS_CLASSES:
    ChirpScan = _pypret_pnps._PNPS_CLASSES["chirpscan"]["shg"]
else:
    class ChirpScan(_pypret_pnps.CollinearPNPS):
        method = "chirpscan"
        parameter_name = "gdd"
        parameter_unit = "s^2"
        def __init__(self, pulse, process):
            super().__init__(pulse, process)
        def mask(self, gdd):
            return np.exp(0.5j * gdd * self.ft.w ** 2)

def scheme_setup(scheme, ft):
    """-> (pypret method, nonlinear process, extra keyword arguments, scanned parameter array)."""
    process, method = scheme.split("-")
    n = ft.N
    if method in ("frog", "ifrog"):
        return method, process, {}, np.asarray(ft.t).copy()
    if method == "tdp":
        return method, process, dict(center=TDP_CENTER_M, width=TDP_WIDTH_M), np.asarray(ft.t).copy()
    if method == "miips":
        return method, process, dict(alpha=MIIPS_ALPHA, gamma=MIIPS_GAMMA_S), \
               np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    if method == "chirpscan":
        return method, process, {}, np.linspace(-CHIRP_GDD_MAX_S2, CHIRP_GDD_MAX_S2, n)
    raise ValueError(f"unknown scheme {scheme}")

SCHEME_LABEL = {s: s.split("-")[0].upper() + "-" + {"frog": "FROG", "ifrog": "iFROG", "tdp": "TDP",
                "miips": "MIIPS", "chirpscan": "chirp scan"}[s.split("-")[1]] for s in SCHEMES}

# ----------------------------------- pulses: the published dataset --------------------
def stable_int_hash(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)

DATA_ROOT = Path(DATA_DIR)
if len(list((DATA_ROOT / "shards").glob("*.npz"))) < 10000:
    from huggingface_hub import snapshot_download
    log("downloading the published dataset (about 3.8 GB) and extracting it ...")
    snapshot_download("atal-narayan/copra-flow-tg-frog", repo_type="dataset", revision="v0.2", local_dir=str(DATA_ROOT))
    _r = subprocess.run([sys.executable, "extract.py"], cwd=str(DATA_ROOT), capture_output=True, text=True)
    if _r.returncode != 0:
        raise RuntimeError("dataset extraction failed:\n" + _r.stdout[-2000:] + _r.stderr[-2000:])

split = json.loads((REPO / "reproduction" / "selections" / "synthetic_split.json").read_text())

def load_shard(uid):
    """One shard = one true pulse, its noisy TG trace and 30 reconstruction candidates.
    Returns the true pulse, the final COPRA candidate (the start used in the published benchmark),
    the stored TG trace and the pulse family."""
    with np.load(DATA_ROOT / "shards" / f"{uid}.npz", allow_pickle=False) as z:
        kinds = np.asarray([str(k) for k in z["source_kind"]])
        idx = np.flatnonzero(kinds == "copra_final")
        if len(idx) != 1:
            raise RuntimeError(f"shard {uid}: expected exactly one 'copra_final' candidate, found {len(idx)}")
        fam = json.loads(str(z["metadata_json"])).get("family", "_".join(uid.split("_")[2:-1]))
        return (np.asarray(z["target_field"], np.complex128), np.asarray(z["source_fields"][int(idx[0])], np.complex128),
                np.asarray(z["measured_trace"], np.float64), str(fam))

_rng = np.random.default_rng(SEED)
_perm = _rng.permutation(len(split["train"]))
cal_uids = [split["train"][i] for i in _perm[:N_CAL]]                                       # training shards
bank_uids = [split["train"][i] for i in _perm[N_CAL:N_CAL + N_BANK]] if "bank" in GRID_STANDIN else []   # other training shards
test_uids = list(split["val"])                                                              # all validation shards
N_VAL_ALL, SUB_ROWS = len(test_uids), None      # SUB_ROWS: positions of the chosen shards in the full validation list
if N_TEST is not None and N_TEST < N_VAL_ALL:
    if N_TEST >= 34:
        # same share of every pulse family as in the full validation split, and never fewer than 2 shards per family
        def _family_of(uid):
            with np.load(DATA_ROOT / "shards" / f"{uid}.npz", allow_pickle=False) as z:
                return str(json.loads(str(z["metadata_json"])).get("family", "_".join(uid.split("_")[2:-1])))
        _vf = np.asarray([_family_of(u) for u in test_uids])
        _names = sorted(set(_vf))
        _exact = {f: (_vf == f).sum() * N_TEST / N_VAL_ALL for f in _names}
        _take = {f: max(2, int(math.floor(_exact[f]))) for f in _names}
        for f in sorted(_names, key=lambda f: _exact[f] - math.floor(_exact[f]), reverse=True):
            if sum(_take.values()) >= N_TEST: break
            if _take[f] < (_vf == f).sum(): _take[f] += 1
        _r = np.random.default_rng(SEED + 1)
        SUB_ROWS = np.sort(np.concatenate([_r.permutation(np.flatnonzero(_vf == f))[:_take[f]] for f in _names]))
        test_uids = [test_uids[i] for i in SUB_ROWS]
    else:
        test_uids = [test_uids[i] for i in np.random.default_rng(SEED + 1).permutation(len(test_uids))[:N_TEST]]
UIDS = cal_uids + test_uids
log(f"reading {len(cal_uids)} calibration shards (training split) and {len(test_uids)} test shards (validation split) ...")
_loaded = [load_shard(u) for u in UIDS]
TARGET = np.stack([l[0] for l in _loaded]); TG_COPRA = np.stack([l[1] for l in _loaded])
TG_TRACE = np.stack([l[2] for l in _loaded]); FAMILY = np.asarray([l[3] for l in _loaded])
del _loaded
N_PULSES = len(UIDS)
CAL_IDX, TEST_IDX = np.arange(N_CAL), np.arange(N_CAL, N_PULSES)
LM_PULSES = min(LM_PULSES, len(TEST_IDX))
CLASSICAL_SUBSET = len(TEST_IDX) if CLASSICAL_SUBSET is None else min(CLASSICAL_SUBSET, len(TEST_IDX))
_fam = {}
for _f in FAMILY[TEST_IDX]:
    _fam[_f] = _fam.get(_f, 0) + 1
PULSE_SOURCE = (f"{len(TEST_IDX)} of the 1,000 published validation shards (one true pulse each), "
                f"{len(_fam)} pulse families; trust setting chosen on {N_CAL} training shards")
log(f"test set: {PULSE_SOURCE}")
log(f"test shards per family: {dict(sorted(_fam.items()))}")
if N_TEST is None and (len(TEST_IDX) != 1000 or len(_fam) != 17):
    raise RuntimeError("the test set is not the full published validation split (1,000 shards, 17 families); stopping.")
if SUB_ROWS is not None and (len(_fam) != 17 or min(_fam.values()) < 2):
    raise RuntimeError("the test subset does not cover all 17 pulse families with at least 2 shards each; stopping.")
if set(cal_uids) & set(test_uids):
    raise RuntimeError("calibration and test shards overlap; stopping.")
if (set(bank_uids) & set(test_uids)) or (set(bank_uids) & set(cal_uids)):
    raise RuntimeError("the TG data bank overlaps the test or calibration shards; stopping.")

# ----------------------------------- measurement simulation (CPU) ---------------------
def build_measurement(field, scheme, seed):
    """Noisy trace of one stored true pulse for one measurement scheme, following the dataset's
    generation protocol: pulse scaled to unit peak, trace scaled to unit peak, 1 % Gaussian noise
    on the intensity, negative values clipped."""
    process, method = scheme.split("-")
    np.random.seed(int(seed)); random.seed(int(seed))
    ft = FourierTransform(GRID_N, dt=GRID_DT)
    pulse = Pulse(ft, WL0)
    field = np.asarray(field, dtype=np.complex128)
    pulse.field = field / float(np.max(np.abs(field)))
    original_spectrum = pulse.spectrum.copy()
    m, p, kw, par = scheme_setup(scheme, ft)
    pnps = PNPS(pulse, m, p, **kw)
    pnps.calculate(pulse.spectrum, par)
    meas = pnps.trace
    meas.data = meas.data / float(np.max(meas.data))
    std = float(meas.data.max()) * NOISE
    meas.data += std * np.random.normal(size=meas.data.shape)
    meas.data = np.maximum(meas.data, 0.0)
    time_window = estimate_time_window_from_measured_trace(meas.data, par, ft.t) if method == "frog" else None
    return ft, original_spectrum, pnps, meas, time_window

def _normalised(ft, clean, scale, spectrum):
    raw = field_from_spectrum(ft, spectrum)
    if not np.all(np.isfinite(raw)) or not np.any(np.abs(raw) > 0):
        return np.full(clean.shape, np.nan, dtype=np.complex128)
    return (align_and_pulse_mae(clean, raw)[1] / scale).astype(np.complex128)

def _retrieve_one(args):
    uid, field, scheme, maxiter, slow_baselines = args
    seed = 42 + stable_int_hash(uid) % 1_000_000
    ft, original_spectrum, pnps, meas, time_window = build_measurement(field, scheme, seed)
    clean = field_from_spectrum(ft, original_spectrum)
    scale = float(np.sqrt(np.mean(np.abs(clean) ** 2))) + 1e-30
    guess = make_initial_guess(ft)
    out = dict(target=(clean / scale).astype(np.complex128),
               trace=np.asarray(meas.data, dtype=np.float64).copy())
    spectrum, _, _ = run_copra(pnps, meas, guess, maxiter=maxiter)
    out["copra"] = _normalised(ft, clean, scale, spectrum)
    nan = np.full(clean.shape, np.nan, dtype=np.complex128)
    if scheme.endswith("-frog"):
        try:
            sp, _, _ = run_abhi_pnp(pnps, meas, guess, time_window, maxiter=maxiter)
            out["pnp_copra"] = _normalised(ft, clean, scale, sp)
        except Exception as exc:
            out["pnp_copra"] = nan; out["pnp_copra_err"] = f"{type(exc).__name__}: {exc}"[:200]
    if scheme == "shg-frog":
        for algo in ("pcgpa", "pie"):                     # pypret's GPA crashes on a bug inside pypret
            if not slow_baselines:
                out[algo] = nan; continue
            try:
                r = Retriever(pnps, algo, maxiter=maxiter, logging=False, verbose=False)
                r.retrieve(meas, guess.copy())
                out[algo] = _normalised(ft, clean, scale, r._result.spectrum.copy())
            except Exception as exc:
                out[algo] = nan; out[algo + "_err"] = f"{type(exc).__name__}: {exc}"[:200]
    return out

def _lm_one(args):
    uid, field, scheme, nfev = args
    seed = 42 + stable_int_hash(uid) % 1_000_000
    ft, original_spectrum, pnps, meas, _ = build_measurement(field, scheme, seed)
    clean = field_from_spectrum(ft, original_spectrum)
    scale = float(np.sqrt(np.mean(np.abs(clean) ** 2))) + 1e-30
    try:
        r = Retriever(pnps, "lm", maxfev=int(nfev) * 2 * GRID_N, logging=False, verbose=False)
        r.retrieve(meas, make_initial_guess(ft).copy())
        return _normalised(ft, clean, scale, r._result.spectrum.copy())
    except Exception:
        return np.full(clean.shape, np.nan, dtype=np.complex128)

def run_pool(fn, tasks, workers, label):
    out, t0 = [], time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, item in enumerate(pool.imap(fn, tasks, chunksize=1), 1):
            out.append(item)
            if k % max(1, len(tasks) // 4) == 0 or k == len(tasks):
                el = time.time() - t0
                log(f"   {label}: {k}/{len(tasks)}, elapsed {el/60:.1f} min, "
                    f"remaining ~{el/k*(len(tasks)-k)/60:.1f} min")
    return out

def build_scheme(scheme):
    if scheme == "tg-frog":
        # the model's own measurement: use the stored traces and the stored final COPRA result,
        # exactly as the published benchmark does (no new simulation, no new retrieval)
        log("TG-FROG: using the stored traces and stored final COPRA reconstructions from the dataset")
        return dict(target=TARGET, trace=TG_TRACE, copra=TG_COPRA)
    cache = WORK / f"v5_{scheme}_{N_PULSES}_{COPRA_MAXITER}_{CLASSICAL_SUBSET}_{SEED}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        log(f"{SCHEME_LABEL[scheme]}: loaded cached traces and classical retrievals")
        return {k: z[k] for k in z.files}
    full = WORK / f"v5_{scheme}_{N_CAL + N_VAL_ALL}_{COPRA_MAXITER}_{N_VAL_ALL}_{SEED}.npz"
    if SUB_ROWS is not None and CLASSICAL_SUBSET == len(TEST_IDX) and full.exists():
        # an earlier run on all validation shards already has these shards: every shard's trace and retrievals
        # depend only on that shard, so taking its rows gives exactly what a fresh run would compute
        z = np.load(full, allow_pickle=False)
        rows = np.concatenate([np.arange(N_CAL), N_CAL + SUB_ROWS])
        data = {k: z[k][rows] for k in z.files}
        np.savez(cache, **data)
        log(f"{SCHEME_LABEL[scheme]}: reused the traces and classical retrievals of the earlier all-shards run")
        return data
    workers = max(1, (os.cpu_count() or 2) - 1)
    log(f"{SCHEME_LABEL[scheme]}: simulating {N_PULSES} noisy traces from the stored true pulses and running "
        f"the classical algorithms ({COPRA_MAXITER} iterations) on {workers} CPU workers ...")
    slow = set(range(N_CAL, N_CAL + CLASSICAL_SUBSET))
    out = run_pool(_retrieve_one, [(UIDS[i], TARGET[i], scheme, COPRA_MAXITER, i in slow) for i in range(N_PULSES)],
                   workers, SCHEME_LABEL[scheme])
    data = {k: np.stack([o[k] for o in out]) for k in out[0] if not k.endswith("_err")}
    for k in sorted({k for o in out for k in o if k.endswith("_err")}):
        msgs = [o[k] for o in out if k in o]
        log(f"   {k[:-4].upper()} failed on {len(msgs)}/{len(out)} pulses; first error: {msgs[0]}")
    np.savez(cache, **data)
    return data

def build_lm(scheme):
    cache = WORK / f"v5_lm_{scheme}_{LM_PULSES}_{LM_NFEV}_{N_PULSES}_{SEED}.npy"
    if cache.exists():
        return np.load(cache)
    full = WORK / f"v5_lm_{scheme}_{N_VAL_ALL}_{LM_NFEV}_{N_CAL + N_VAL_ALL}_{SEED}.npy"
    if SUB_ROWS is not None and LM_PULSES == len(TEST_IDX) and full.exists():
        arr = np.load(full)[SUB_ROWS]; np.save(cache, arr)
        log(f"{SCHEME_LABEL[scheme]}: reused the Levenberg-Marquardt results of the earlier all-shards run")
        return arr
    log(f"{SCHEME_LABEL[scheme]}: Levenberg-Marquardt on {LM_PULSES} test shards "
        f"({LM_NFEV} Jacobian evaluations each; this is the slow one) ...")
    out = run_pool(_lm_one, [(UIDS[i], TARGET[i], scheme, LM_NFEV) for i in TEST_IDX[:LM_PULSES]],
                   min(LM_WORKERS, os.cpu_count() or 1), "LM")
    arr = np.stack(out); np.save(cache, arr)
    return arr

# ----------------------------------- overall progress and time-left tracker -----------
class Progress:
    """Prints, after every stage, how much of the whole run is done and roughly how long is left.
    It starts from rough per-stage guesses (minutes) and rescales them with the speed actually
    measured on this machine, separately for each kind of work."""
    def __init__(self):
        self.est, self.act = {}, {}
    def plan(self, name, minutes):
        self.est[name] = 60.0 * float(minutes)
    def done(self, name, seconds):
        if name in self.est:
            self.act[name] = float(seconds); self.report(name)
    def skip(self, name):
        self.est.pop(name, None)
    def left(self):
        ratio = {}
        for kind in {k.split(":")[0] for k in self.est}:
            pairs = [(self.est[k], v) for k, v in self.act.items() if k.startswith(kind + ":") and v > 5 and self.est[k] > 0]
            if pairs:
                ratio[kind] = sum(a for _, a in pairs) / sum(e for e, _ in pairs)
        allp = [(self.est[k], v) for k, v in self.act.items() if v > 5 and self.est[k] > 0]
        overall = sum(a for _, a in allp) / sum(e for e, _ in allp) if allp else 1.0
        return sum(e * ratio.get(k.split(":")[0], overall) for k, e in self.est.items() if k not in self.act)
    def report(self, name=""):
        rem = self.left()
        clock = time.strftime("%H:%M", time.localtime(time.time() + rem))
        print(f"    >>> PROGRESS: {len(self.act)}/{len(self.est)} stages finished ({name} took {self.act.get(name, 0)/60:.1f} min) | "
              f"elapsed {(time.time() - T_START)/3600:.2f} h | about {rem/3600:.2f} h left | expected to finish around {clock} "
              f"(session clock; the estimate sharpens as stages complete)", flush=True)

N_CPU = os.cpu_count() or 1
N_WORKERS = max(1, N_CPU - 1)
log(f"CPU cores on this runtime: {N_CPU} (the classical retrievals use {N_WORKERS} parallel workers)")
if not FAST_DEBUG and N_CPU < 16 and not ALLOW_FEW_CPUS:
    raise RuntimeError(
        f"This runtime has only {N_CPU} CPU cores. The classical retrievals (COPRA and the other algorithms on "
        f"{N_PULSES} shards x {len(SCHEMES)} schemes) would take days here; the earlier runs used a 48-core runtime. "
        "Switch to a runtime with many CPU cores (check with !nproc), or set ALLOW_FEW_CPUS = True to run anyway.")
PROG = Progress()
_scale = (N_PULSES / 1060.0) * (47.0 / N_WORKERS) * (COPRA_MAXITER / 400.0)
for _s in SCHEMES:
    PROG.plan("retrievals:" + _s, 0.2 if _s == "tg-frog" else (70 if _s == "shg-frog" else (14 if _s == "pg-frog" else 2.5)) * _scale)
if RUN_LM:
    for _s in LM_SCHEMES:
        if _s in SCHEMES: PROG.plan("levenberg-marquardt:" + _s, 105 * (len(TEST_IDX) / 1000.0) * (16.0 / max(1, min(LM_WORKERS, N_CPU))))
for _s in SCHEMES:
    PROG.plan("flow:" + _s, (1.0 if _s == "tg-frog" else (7.0 if "bank" in GRID_STANDIN else 4.0)) * N_PULSES / 1060.0)
if RUN_LSF:
    for _s in LSF_SCHEMES:
        if _s in SCHEMES: PROG.plan("line-search:" + _s, 100 * (len(TEST_IDX) / 1000.0) * (LSF_MAX_ITERS / 2000.0))
log(f"planned stages: {len(PROG.est)}; first rough estimate of the whole run: {PROG.left()/3600:.1f} h "
    "(a guess until the first stages have been timed)")

# all CPU work happens before CUDA is touched, so forked workers are safe
DATA, LM_FIELDS = {}, {}
for sch in list(SCHEMES):
    try:
        _t = time.time()
        DATA[sch] = build_scheme(sch)
        PROG.done("retrievals:" + sch, time.time() - _t)
    except Exception as exc:
        log(f"{SCHEME_LABEL[sch]}: SKIPPED, simulation or COPRA failed ({type(exc).__name__}: {exc})")
        SCHEMES.remove(sch)
        for _k in ("retrievals:", "flow:", "levenberg-marquardt:", "line-search:"): PROG.skip(_k + sch)
if RUN_LM:
    for sch in LM_SCHEMES:
        if sch in SCHEMES:
            try:
                _t = time.time()
                LM_FIELDS[sch] = build_lm(sch)
                PROG.done("levenberg-marquardt:" + sch, time.time() - _t)
            except Exception as exc:
                log(f"LM on {SCHEME_LABEL[sch]} skipped ({type(exc).__name__}: {exc})")
                PROG.skip("levenberg-marquardt:" + sch)

# ----------------------------------- frozen network -----------------------------------
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if CKPT_PATH is None:
    from huggingface_hub import hf_hub_download
    try:
        CKPT_PATH = hf_hub_download("atal-narayan/copra-flow", "copra-flow.pt", revision="v0.2",
                                    local_dir=str(WORK / "ckpt"))
    except Exception as exc:
        log(f"revision v0.2 not available ({type(exc).__name__}); using the default revision")
        CKPT_PATH = hf_hub_download("atal-narayan/copra-flow", "copra-flow.pt",
                                    local_dir=str(WORK / "ckpt"))
ckpt = load_checkpoint(CKPT_PATH)
model = FlowMatchingModel(ModelConfig(**ckpt["configs"]["model"]))
model.load_state_dict(ckpt["model"])
model = model.to(DEV).eval()
for p in model.parameters():
    p.requires_grad_(False)
USE_SOURCE = bool(getattr(model, "condition_on_source", False))
TRACE_TRANSFORM = str((ckpt["configs"].get("dataset", {}) or {}).get("trace_transform", "sqrt")).lower()
log(f"frozen network loaded on {DEV}; condition_on_source={USE_SOURCE}, "
    f"trace transform={TRACE_TRANSFORM}; parameters stay frozen throughout")

# ----------------------------------- differentiable measurement operators -------------
class SchemeOperator:
    """Torch copy of the pypret forward model of one scheme, batched and differentiable.
    The parameter-dependent spectral mask is read from pypret itself."""
    def __init__(self, scheme, cdtype=torch.complex128):
        n, dt = GRID_N, GRID_DT
        ft = FourierTransform(n, dt=dt)
        m, p, kw, par = scheme_setup(scheme, ft)
        pn = PNPS(Pulse(ft, WL0), m, p, **kw)
        mask = np.stack([np.asarray(pn._get_tmp(v)[0]).copy() for v in par])
        c = lambda a: torch.as_tensor(np.asarray(a), dtype=cdtype, device=DEV)
        t, w = np.asarray(ft.t), np.asarray(ft.w)
        dw, k = 2.0 * np.pi / (n * dt), np.arange(n)
        t0, w0 = t[0], w[0]
        self.fr = c(dt * n / (2 * np.pi) * np.exp(1j * k * t0 * dw))
        self.fs = c(np.exp(1j * t * w0))
        self.br = c(np.exp(-1j * k * t0 * dw))
        self.bs = c(dw * np.exp(-1j * t * w0))
        self.mask = c(mask)                                   # (parameter, frequency)
        self.collinear = isinstance(pn, _pypret_pnps.CollinearPNPS)
        self.process, self.scheme, self.ft, self.par, self.cdtype = p, scheme, ft, par, cdtype
        self.pnps_args = (m, p, kw)
    def forward(self, x):
        return self.fr * torch.fft.ifft(self.fs * x, dim=-1)
    def backward(self, x):
        return self.bs * torch.fft.fft(self.br * x, dim=-1)
    def trace(self, field):
        """field: (B, N) complex time-domain pulse -> (B, parameter, frequency) intensity."""
        spec = self.forward(field.to(self.cdtype))
        a = self.backward(self.mask.unsqueeze(0) * spec.unsqueeze(1))
        a2 = a.real ** 2 + a.imag ** 2
        if self.collinear:
            sk = {"shg": lambda: a * a, "thg": lambda: a * a * a, "sd": lambda: a2 * a}[self.process]()
        else:
            ek = self.backward(spec).unsqueeze(1)
            sk = {"shg": lambda: a * ek, "pg": lambda: a2 * ek,
                  "tg": lambda: a.conj() * ek * ek}[self.process]()
        sn = self.forward(sk)
        return sn.real ** 2 + sn.imag ** 2

def check_operator(op):
    ft = FourierTransform(GRID_N, dt=GRID_DT)
    pulse = Pulse(ft, WL0)
    pulse.field = TARGET[-1] / np.abs(TARGET[-1]).max()
    m, p, kw = op.pnps_args
    ref = np.array(PNPS(pulse, m, p, **kw).calculate(pulse.spectrum.copy(), op.par), dtype=np.float64)
    mine = op.trace(torch.as_tensor(np.asarray(pulse.field), dtype=torch.complex128,
                                    device=DEV)[None])[0].cpu().numpy()
    err = float(np.abs(mine - ref).max() / np.abs(ref).max())
    if not err < 1e-6:
        raise RuntimeError(f"torch operator disagrees with pypret (relative difference {err:.2e})")
    return err

OPS = {}
for sch in list(dict.fromkeys(["tg-frog"] + SCHEMES)):
    try:
        OPS[sch] = SchemeOperator(sch)
        log(f"operator check {SCHEME_LABEL.get(sch, sch):<18}: max relative difference to pypret = "
            f"{check_operator(OPS[sch]):.1e}")
    except Exception as exc:
        log(f"{SCHEME_LABEL.get(sch, sch)}: SKIPPED, operator check failed ({type(exc).__name__}: {exc})")
        OPS.pop(sch, None)
        if sch in SCHEMES:
            SCHEMES.remove(sch)
if "tg-frog" not in OPS:
    raise RuntimeError("the TG operator is needed for the stand-in trace; cannot continue")
TG_OP = OPS["tg-frog"]

# the stored TG traces must equal our own simulation of the stored true pulses, up to the 1 % noise
with torch.no_grad():
    _j = TEST_IDX[:64]
    _sim = TG_OP.trace(torch.as_tensor(TARGET[_j], dtype=torch.complex128, device=DEV))
    _sim = (_sim / _sim.flatten(1).amax(dim=1).view(-1, 1, 1)).cpu().numpy()
    _dev = float(np.sqrt(np.mean((_sim - TG_TRACE[_j]) ** 2)))
log(f"stored TG traces vs our simulation of the stored pulses: RMS difference {_dev:.4f} (expected about 0.01, the noise)")
if not _dev < 0.02:
    raise RuntimeError("our forward model does not reproduce the dataset's TG traces; stopping.")

def to_cplx(x):
    x = x.to(torch.float64)
    return torch.complex(x[:, 0], x[:, 1])

def trace_of(x, op):      # (B, 2, N) real channels -> (B, M, N) float64
    return op.trace(to_cplx(x))

def _jvp_fd(x, v, op):
    eps = 1e-4 * (x.flatten(1).norm(dim=1) / (v.flatten(1).norm(dim=1) + 1e-300)).view(-1, 1, 1)
    return (trace_of(x + eps * v, op) - trace_of(x - eps * v, op)) / (2 * eps)

def _jvp_func(x, v, op):
    return torch.func.jvp(lambda y: trace_of(y, op), (x,), (v,))[1]

def _pick_jvp():
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(2, 2, GRID_N, generator=g, dtype=torch.float64).to(DEV)
    v = torch.randn(2, 2, GRID_N, generator=g, dtype=torch.float64).to(DEV)
    try:
        a, b = _jvp_func(x, v, TG_OP), _jvp_fd(x, v, TG_OP)
        if float((a - b).norm() / b.norm()) < 1e-4:
            return _jvp_func, "forward-mode autodiff"
    except Exception:
        pass
    return _jvp_fd, "central differences"
JVP, _jvp_name = _pick_jvp()
log(f"Jacobian-vector products: {_jvp_name}")

# ----------------------------------- conditioning traces ------------------------------
def preprocess(trace):
    t = trace / (trace.flatten(1).abs().amax(dim=1).view(-1, 1, 1) + 1e-30)
    t = t.clamp_min(0.0)
    if TRACE_TRANSFORM == "sqrt":
        t = t.sqrt()
    elif TRACE_TRANSFORM == "log1p":
        t = torch.log1p(100.0 * t) / math.log1p(100.0)
    return t.unsqueeze(1).to(torch.float32)

@torch.no_grad()
def tg_standin(x, gen, noise=None):
    """TG trace the current estimate would produce: the only kind of trace the network reads.
    `noise`: a fixed noise pattern to reuse (prior loop); otherwise fresh noise is drawn."""
    t = trace_of(x, TG_OP)
    t = t / (t.flatten(1).amax(dim=1).view(-1, 1, 1) + 1e-30)
    if noise is not None:
        t = t + noise
    elif STANDIN_NOISE > 0:
        t = t + STANDIN_NOISE * torch.randn(t.shape, generator=gen, dtype=t.dtype,
                                            device="cpu").to(t.device)
    return preprocess(t)

# ----------------------------------- TG data bank (prior averaged over real TG traces) -
# v_prior(x_s, s) is the average of the network's velocity over TG traces T drawn from p(T | x_s).
# Here that average is taken over real TG traces of training shards: shard i has a true pulse a_i, a
# COPRA start c_i and a stored TG trace A_i, so its flow path is p_i(s) = (1 - s) c_i + s a_i.  The
# shards whose path point p_i(s) lies closest to the current point x_s get the largest weights.
# The distance ignores a constant phase and a time shift, because a TG trace does not change under either.
BANK_DIAG = []       # per run: (effective number of neighbours, nearest distance / |x_s|), averaged over steps
if bank_uids:
    log(f"reading the TG data bank: {len(bank_uids)} training shards (disjoint from the calibration and test shards) ...")
    _b = [load_shard(u) for u in bank_uids]
    BANK_F1 = torch.fft.fft(torch.as_tensor(np.stack([l[0] for l in _b]), dtype=torch.complex64, device=DEV), dim=-1)  # true pulses
    BANK_F0 = torch.fft.fft(torch.as_tensor(np.stack([l[1] for l in _b]), dtype=torch.complex64, device=DEV), dim=-1)  # COPRA starts
    BANK_COND = torch.cat([preprocess(torch.as_tensor(np.stack([l[2] for l in _b[a:a + 200]]), dtype=torch.float64, device=DEV))
                           for a in range(0, len(_b), 200)])                                                             # stored TG traces
    del _b
    log(f"TG data bank ready: {BANK_COND.shape[0]} stored TG traces; {BANK_K} nearest averaged per flow step")

@torch.no_grad()
def bank_velocity(x, t, s, src32):
    """Weighted average of the frozen network's velocity over the stored TG traces of the nearest bank shards."""
    xc = torch.complex(x[:, 0], x[:, 1])
    FX = torch.fft.fft(xc, dim=-1)
    nx = (xc.abs() ** 2).sum(-1)
    d2 = []
    for a in range(0, BANK_F0.shape[0], BANK_CHUNK):
        P = (1.0 - s) * BANK_F0[a:a + BANK_CHUNK] + s * BANK_F1[a:a + BANK_CHUNK]          # path points (in frequency)
        npn = (P.abs() ** 2).sum(-1) / P.shape[-1]
        cc = torch.fft.ifft(FX[:, None, :] * P.conj()[None], dim=-1).abs().amax(-1)       # best overlap over all time shifts
        d2.append(nx[:, None] + npn[None] - 2.0 * cc)
    d2 = torch.cat(d2, dim=1).clamp_min(0.0)
    K = min(BANK_K, d2.shape[1])
    dk, ik = torch.topk(d2, K, dim=1, largest=False)
    w = torch.softmax(-(dk - dk[:, :1]) / (BANK_TEMP * dk[:, :1].clamp_min(1e-12)), dim=1)
    B = x.shape[0]
    xr, tr, cr = x.repeat_interleave(K, 0), t.repeat_interleave(K, 0), BANK_COND[ik.reshape(-1)]
    sr = src32.repeat_interleave(K, 0) if USE_SOURCE else None
    v = torch.cat([model(xr[a:a + BANK_NET_CHUNK], tr[a:a + BANK_NET_CHUNK], cr[a:a + BANK_NET_CHUNK],
                         source=None if sr is None else sr[a:a + BANK_NET_CHUNK])
                   for a in range(0, B * K, BANK_NET_CHUNK)])
    BANK_DIAG.append((float((1.0 / (w ** 2).sum(1)).mean()), float((dk[:, 0].sqrt() / nx.sqrt().clamp_min(1e-12)).mean())))
    return (w.view(B, K, 1, 1) * v.view(B, K, *v.shape[1:])).sum(1)

# ----------------------------------- Kalman-style correction --------------------------
def kalman_correction(x_hat, T, op, sig, prior_var, cg_iters=CG_ITERS):
    """z = Sigma J^T (J Sigma J^T + sig^2 I)^-1 [T - mu A(x_hat)] with Sigma = prior_var * I,
    computed as the solution of (I/prior_var + J^T J/sig^2) z = J^T r / sig^2 by CG."""
    with torch.enable_grad():
        xg = x_hat.detach().clone().requires_grad_(True)
        f = trace_of(xg, op)
        fd = f.detach()
        mu = ((T * fd).flatten(1).sum(1) / (fd * fd).flatten(1).sum(1).clamp_min(1e-300))
        mu = mu.clamp_min(0.0).view(-1, 1, 1)
        r = T - mu * fd
        JT = lambda u: torch.autograd.grad(f, xg, grad_outputs=mu * u, retain_graph=True)[0]
        J = lambda v: mu * JVP(x_hat.detach(), v, op)
        H = lambda v: v / prior_var + JT(J(v)) / sig ** 2
        dot = lambda a, b: (a * b).flatten(1).sum(1).view(-1, 1, 1)
        b = JT(r) / sig ** 2
        z = torch.zeros_like(b)
        res, p = b.clone(), b.clone()
        rs = dot(res, res)
        for _ in range(cg_iters):
            hp = H(p)
            alpha = rs / dot(p, hp).clamp_min(1e-300)
            z = z + alpha * p
            res = res - alpha * hp
            rs_new = dot(res, res)
            p = res + (rs_new / rs.clamp_min(1e-300)) * p
            rs = rs_new
    z = z.detach()
    return torch.where(torch.isfinite(z), z, torch.zeros_like(z))

# ----------------------------------- flow samplers -------------------------------------
PRIOR_DIAG = []      # relative change of the prior guess per inner round, averaged over a run

@torch.no_grad()
def run_flow(src, T, op, mode, hp=None, steps=FLOW_STEPS, seed=0):
    """mode: 'given'   - feed the measured trace itself (native for TG, naive reuse otherwise)
             'v0'      - stand-in TG trace only, no correction
             'adapted' - stand-in plus the Kalman-style correction on the new measurement
    hp['standin']: 'refresh' - stand-in from the source, then from the corrected estimate
                   'prior'   - stand-in from the network's own guess, inner loop at every step
                   'bank'    - no stand-in: velocity averaged over stored TG traces of the nearest training shards"""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = src.to(torch.float32).clone()
    src32 = x.clone()
    standin = (hp or {}).get("standin", "source")
    prior_loop = mode != "given" and standin == "prior"
    use_bank = mode != "given" and standin == "bank"
    net = lambda xx, tt, cc: model(xx, tt, cc, source=src32 if USE_SOURCE else None)
    cond = preprocess(T) if mode == "given" else (None if (prior_loop or use_bank) else tg_standin(src, gen))
    refresh = mode == "adapted" and standin == "refresh"
    if prior_loop:
        fixed_noise = STANDIN_NOISE * torch.randn((x.shape[0], GRID_N, GRID_N), generator=gen,
                                                  dtype=torch.float64).to(x.device)
        e_prior = x.clone()                      # first guess of the clean pulse: the point itself
        diag = torch.zeros(PRIOR_ROUNDS)
    for i in range(steps):
        s = i / steps
        t = torch.full((x.shape[0],), s, device=x.device, dtype=x.dtype)
        if prior_loop:
            # x and s stay frozen; only the stand-in changes.  The new measurement is not used here.
            for k in range(PRIOR_ROUNDS):
                e_new = x + (1.0 - s) * net(x, t, tg_standin(e_prior, gen, noise=fixed_noise))
                diag[k] += float(((e_new - e_prior).flatten(1).norm(dim=1)
                                  / e_prior.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()) / steps
                e_prior = e_new
            x1 = e_prior
        elif use_bank:
            # the new measurement is not used here either: only x, s and the training shards' TG traces
            x1 = x + (1.0 - s) * bank_velocity(x, t, s, src32)
        else:
            x1 = x + (1.0 - s) * net(x, t, cond)
        if mode == "adapted":
            prior_var = (hp["sig0"] * (1.0 - s)) ** 2 + 1e-4
            z = kalman_correction(x1.double(), T, op, hp["sig"], prior_var)
            x1 = x1 + z.to(x1.dtype)                 # the new measurement enters here, once
            if refresh and (i + 1) % REFRESH_EVERY == 0:
                cond = tg_standin(x1, gen)
        v = (x1 - x) / (1.0 - s)
        x = x + v / steps
    if prior_loop:
        PRIOR_DIAG.append(diag.numpy().copy())
    return x

@torch.no_grad()
def refine_without_flow(src, T, op, hp, rounds=8):
    x = src.double().clone()
    for _ in range(rounds):
        x = x + kalman_correction(x, T, op, hp["sig"], hp["sig0"] ** 2)
    return x

# ----------------------------------- line-search FROG (GPU port of the authors' code) -
@torch.no_grad()
def lsf_retrieve(T, op32, max_iters, seed=0, label=""):
    """Line-search FROG, ported from the authors' LSF_retrieve.m (Krook & Pasiskevicius, Zenodo
    10.5281/zenodo.15534369) and batched over shards and lines on the GPU.  Kept from the original:
    the starting guess (delay marginal of the trace, scaled into the unit disc by a random factor),
    the direction vectors and the two end points on the disc boundary (selectPoints), the line search
    with its random number (1-12) of non-improving reductions (falsifyLine, including its final
    selection as written), the choice of the best of the parallel lines, the 'heuristic' step, the
    slope test every 5 iterations, the sigma check with random restarts, the stop rule and the
    thresholds (5e-5, 1e-5, 1e-6).  Changed: the error function uses this benchmark's forward model
    for the scheme (the authors state that this is how other geometries are handled), single
    precision, and a safety limit of LSF_LOCAL_CAP reductions in one line search.
    T: (B, delay, frequency) measured trace.  Returns (fields (B, N) complex, info dict)."""
    B, N, L = T.shape[0], T.shape[-1], LSF_LINES
    g = torch.Generator(device="cpu").manual_seed(seed)
    rand = lambda *sh: torch.rand(*sh, generator=g).to(DEV)
    randn = lambda *sh: torch.randn(*sh, generator=g).to(DEV)
    Tm = T.to(torch.float32)
    tt = (Tm * Tm).flatten(1).sum(1)

    def err(fields, sidx):
        """Normalised FROG error G' of fields (P, N), each against the trace of shard sidx (P,)."""
        out = torch.empty(fields.shape[0], device=DEV)
        for a in range(0, fields.shape[0], LSF_CHUNK):
            S = op32.trace(fields[a:a + LSF_CHUNK]).to(torch.float32)
            S = S / S.flatten(1).amax(1).clamp_min(1e-37).view(-1, 1, 1)     # G' does not depend on the scale; avoids underflow
            si = sidx[a:a + LSF_CHUNK]
            ts = (Tm[si] * S).flatten(1).sum(1); ss = (S * S).flatten(1).sum(1).clamp_min(1e-30)
            out[a:a + LSF_CHUNK] = ((tt[si] - ts * ts / ss).clamp_min(0.0) / tt[si]).sqrt()
        return out

    # low-pass filter of the sigma check (2-D Gaussian, cut at its half maximum)
    cc = torch.arange(-N // 2, N // 2, device=DEV, dtype=torch.float32)
    Gf = torch.exp(-2.77 * ((cc[:, None] / math.ceil(N / 3)) ** 2 + (cc[None, :] / math.ceil(N / 3)) ** 2))
    Gf = torch.where(Gf < 0.5, torch.zeros_like(Gf), Gf)
    q = N // 4
    def std2(z):
        z = z.flatten(1); m = z.mean(1, keepdim=True)
        return ((z - m).abs() ** 2).sum(1).div(z.shape[1] - 1).sqrt()
    def check_sigma(fields, sidx):
        S = op32.trace(fields).to(torch.float32)
        S = S / S.flatten(1).amax(1).clamp_min(1e-37).view(-1, 1, 1)
        mu = ((Tm[sidx] * S).flatten(1).sum(1) / (S * S).flatten(1).sum(1).clamp_min(1e-30)).view(-1, 1, 1)
        psi = Tm[sidx] - mu * S
        lp = torch.fft.ifft2(torch.fft.fftshift(Gf * torch.fft.fftshift(torch.fft.fft2(psi), dim=(-2, -1)), dim=(-2, -1)))
        floor = (std2(lp[:, :q, :q]) + std2(lp[:, :q, -q:]) + std2(lp[:, -q:, :q]) + std2(lp[:, -q:, -q:])) / 4
        return lp.abs().flatten(1).amax(1) / floor.clamp_min(1e-30)

    # starting guess: 'sum(trace, 1)' in the authors' layout = the delay marginal; scaled into the disc
    x = Tm.sum(2).to(torch.complex64)
    mx = x.abs().amax(1, keepdim=True)
    x = torch.where(mx > 1, x / mx * rand(B, 1), x)
    allidx = torch.arange(B, device=DEV)
    xe = err(x, allidx)
    best, best_err = x.clone(), xe.clone()
    xl, xm, xr = x.clone(), x.clone(), x.clone()
    xle, xme, xre = xe.clone(), xe.clone(), xe.clone()
    hist = torch.zeros(B, 5, device=DEV)
    checking = torch.zeros(B, dtype=torch.bool, device=DEV)
    best_sigma = torch.full((B,), 100.0, device=DEV)
    n_pert = torch.zeros(B, dtype=torch.long, device=DEV)
    done = torch.zeros(B, dtype=torch.bool, device=DEV)
    used = torch.full((B,), max_iters, dtype=torch.long, device=DEV)
    t0 = time.time()

    for it in range(1, max_iters + 1):
        idx = torch.nonzero(~done).flatten()
        A = idx.numel()
        if A == 0:
            break
        xa = x[idx]
        if it > 1:                                          # 'heuristic': x was not the best of the four
            e3 = torch.stack([xle[idx], xme[idx], xre[idx]], 1)
            m3 = e3.amin(1)
            not_best = torch.minimum(m3, xe[idx]) != xe[idx]
            alt = torch.where((m3 == xle[idx])[:, None], xl[idx], torch.where((m3 == xme[idx])[:, None], xm[idx], xr[idx]))
            xa = torch.where(not_best[:, None], alt, xa)
        # ---- selectPoints: random unit directions, end points where one element reaches the disc boundary
        d = torch.complex(torch.sign(randn(A, L, N)) * rand(A, L, N), torch.sign(randn(A, L, N)) * rand(A, L, N))
        d = d / d.abs().clamp_min(1e-12)
        xg = xa[:, None, :].expand(A, L, N)
        bq = xg.real * d.real + xg.imag * d.imag
        disc = (bq * bq - (xg.real ** 2 + xg.imag ** 2 - 1.0)).clamp_min(0.0).sqrt()
        s1 = (-bq + disc).amin(-1, keepdim=True)
        s2 = -(-bq - disc).abs().amin(-1, keepdim=True)
        l_, r_ = xg + s1 * d, xg + s2 * d
        m_ = 0.5 * (l_ + r_)
        pair = idx[:, None].expand(A, L)
        le = err(l_.reshape(-1, N), pair.reshape(-1)).view(A, L)
        re = err(r_.reshape(-1, N), pair.reshape(-1)).view(A, L)
        me = err(m_.reshape(-1, N), pair.reshape(-1)).view(A, L)
        xcur = xg.clone()
        ce = err(xa, idx)[:, None].expand(A, L).clone()
        # ---- falsifyLine, all lines at once
        red = torch.ceil(12 * rand(A, L)).clamp_min(1)
        stall = torch.zeros(A, L, device=DEV)
        active = torch.ones(A, L, dtype=torch.bool, device=DEV)
        early = torch.zeros(A, L, dtype=torch.bool, device=DEV)
        new_last, ne_last = m_.clone(), me.clone()
        for _ in range(LSF_LOCAL_CAP):
            if not bool(active.any()):
                break
            caseL = (le < re) & (le < me)
            caseR = (~caseL) & (re < le) & (re < me)
            caseM = ~(caseL | caseR)
            mleft = caseM & ((l_ - m_).abs().pow(2).sum(-1) >= (m_ - r_).abs().pow(2).sum(-1))
            mright = caseM & ~mleft
            cand = torch.where((caseL | mleft)[..., None], 0.5 * (l_ + m_), 0.5 * (m_ + r_))
            ne = torch.zeros(A, L, device=DEV)
            ne[active] = err(cand[active], pair[active])
            imp = active & torch.where(caseL, ne < le, torch.where(caseR, ne < re, ne < me))
            xcur = torch.where(imp[..., None], cand, xcur); ce = torch.where(imp, ne, ce)
            shL = active & (caseL | (mleft & imp))            # xr <- xm, xm <- new
            shR = active & (caseR | (mright & imp))           # xl <- xm, xm <- new
            rpl = active & mleft & ~imp                        # xl <- new
            rpr = active & mright & ~imp                       # xr <- new
            r_n = torch.where(shL[..., None], m_, torch.where(rpr[..., None], cand, r_)); re_n = torch.where(shL, me, torch.where(rpr, ne, re))
            l_n = torch.where(shR[..., None], m_, torch.where(rpl[..., None], cand, l_)); le_n = torch.where(shR, me, torch.where(rpl, ne, le))
            sh = shL | shR
            m_ = torch.where(sh[..., None], cand, m_); me = torch.where(sh, ne, me)
            l_, r_, le, re = l_n, r_n, le_n, re_n
            new_last = torch.where(active[..., None], cand, new_last); ne_last = torch.where(active, ne, ne_last)
            early_now = active & ((le == me) | (re == me))     # the line has shrunk to a point: return as is
            stall = torch.where(imp, torch.zeros_like(stall), stall + active.float())
            fin = active & ~early_now & (stall >= red)
            early = early | early_now
            active = active & ~early_now & ~fin
        # final selection of falsifyLine (as written in the authors' code; skipped on an early return)
        mn = torch.stack([ce, ne_last, le, me, re]).amin(0)
        sel_l = (~early) & (mn == le)
        sel_m = (~early) & ~sel_l & (mn == me)
        sel_n = (~early) & ~sel_l & ~sel_m & (mn == ne_last)
        xcur = torch.where(sel_l[..., None], l_, torch.where(sel_m[..., None], m_, torch.where(sel_n[..., None], new_last, xcur)))
        ce = torch.where(sel_l, le, torch.where(sel_m, me, torch.where(sel_n, ne_last, ce)))
        # ---- best of the parallel lines
        j = ce.argmin(1); ar = torch.arange(A, device=DEV)
        x[idx], xl[idx], xm[idx], xr[idx] = xcur[ar, j], l_[ar, j], m_[ar, j], r_[ar, j]
        xe[idx], xle[idx], xme[idx], xre[idx] = ce[ar, j], le[ar, j], me[ar, j], re[ar, j]
        better = xe[idx] < best_err[idx]
        best[idx] = torch.where(better[:, None], x[idx], best[idx])
        best_err[idx] = torch.where(better, xe[idx], best_err[idx])
        hist[idx, (it - 1) % 5] = xe[idx]
        # ---- every 5th iteration: slope test, sigma check, restart or stop
        if it % 5 == 0:
            slope = ((hist[idx, 4] - hist[idx, 0]) / 4.0).abs()
            checking[idx] = checking[idx] | (slope < 5e-5)
            if LSF_SIGMA_CHECK:
                c = idx[checking[idx]]
                if c.numel():
                    best_sigma[c] = torch.minimum(best_sigma[c], check_sigma(x[c], c))
            if it > 49:
                pert = (slope < 1e-5) & (best_sigma[idx] > 5) if LSF_SIGMA_CHECK else torch.zeros(A, dtype=torch.bool, device=DEV)
                stop = (~pert) & (slope < 1e-6)
                pi = idx[pert]
                if pi.numel():
                    width = (N * randn(pi.numel(), 1) * 0.3).abs().clamp_min(1e-3)
                    env = rand(pi.numel(), 1) * torch.exp(-2.77 * (cc[None, :] / width) ** 2)
                    keep = (n_pert[pi] % 3 == 0)[:, None]
                    phase = torch.where(keep, torch.angle(x[pi]), randn(pi.numel(), N))
                    x[pi] = torch.polar(env, phase)
                    n_pert[pi] += 1; checking[pi] = False
                si = idx[stop]
                done[si] = True; used[si] = it
        if it % max(1, max_iters // 8) == 0 or it == max_iters:
            el = time.time() - t0
            log(f"      {label} iteration {it}/{max_iters}: {int((~done).sum())}/{B} shards still running, "
                f"median G' {best_err.median():.4f}, this batch at most {el / it * (max_iters - it) / 60:.1f} min more")
    out = best / best.abs().amax(1, keepdim=True).clamp_min(1e-30)
    info = dict(stopped_by_rule=int(done.sum()), hit_limit=int((~done).sum()), mean_iterations=float(used.float().mean()),
                mean_error=float(best_err.mean()), mean_restarts=float(n_pert.float().mean()))
    return out.cpu().numpy().astype(np.complex128), info

def build_lsf(sch):
    """Line-search FROG on every test shard of one scheme, in cached batches."""
    op32 = SchemeOperator(sch, cdtype=torch.complex64)
    nt = len(TEST_IDX)
    fields = np.full((nt, GRID_N), np.nan, dtype=np.complex128)
    infos, t0, n_batches = [], time.time(), math.ceil(nt / LSF_BATCH)
    for b, a in enumerate(range(0, nt, LSF_BATCH)):
        cache = WORK / f"v5_lsf_{sch}_{a}_{LSF_BATCH}_{LSF_MAX_ITERS}_{LSF_LINES}_{int(LSF_SIGMA_CHECK)}_{nt}_{SEED}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False); f = z["fields"]; info = json.loads(str(z["info"]))
        else:
            j = TEST_IDX[a:a + LSF_BATCH]
            T = torch.as_tensor(DATA[sch]["trace"][j], dtype=torch.float32, device=DEV)
            f, info = lsf_retrieve(T, op32, LSF_MAX_ITERS, seed=SEED + a, label=f"{SCHEME_LABEL[sch]} batch {b + 1}/{n_batches},")
            np.savez(cache, fields=f, info=np.asarray(json.dumps(info)))
            el = time.time() - t0
            log(f"   line-search FROG, {SCHEME_LABEL[sch]}: batch {b + 1}/{n_batches} finished, "
                f"about {el / (b + 1) * (n_batches - b - 1) / 60:.1f} min left for this scheme")
        fields[a:a + len(f)] = f; infos.append(info)
    agg = dict(stopped_by_rule=sum(i["stopped_by_rule"] for i in infos), hit_limit=sum(i["hit_limit"] for i in infos),
               mean_iterations=float(np.mean([i["mean_iterations"] for i in infos])),
               mean_restarts=float(np.mean([i["mean_restarts"] for i in infos])))
    del op32
    return fields, agg

# ----------------------------------- evaluation helpers -------------------------------
def to_dev(a):
    a = np.asarray(a)
    return torch.as_tensor(np.stack([a.real, a.imag], axis=-2), dtype=torch.float64, device=DEV)

def to_np(x):
    x = x.detach().double().cpu().numpy()
    return x[:, 0] + 1j * x[:, 1]

def mae_vs_target(est, target):
    out = np.full(len(est), np.nan)
    for i in range(len(est)):
        if np.all(np.isfinite(est[i])) and np.any(np.abs(est[i]) > 0):
            out[i] = aligned_pulse_mae(target[i], est[i])
    return out

def batched(fn, d, idx):
    outs = []
    for a in range(0, len(idx), BATCH):
        j = idx[a:a + BATCH]
        src = to_dev(d["copra"][j])
        T = torch.as_tensor(d["trace"][j], dtype=torch.float64, device=DEV)
        outs.append(to_np(fn(src, T)))
    return np.concatenate(outs)

@torch.no_grad()
def trace_misfit(est, T, op):
    out = []
    est = np.nan_to_num(est)
    for a in range(0, len(est), BATCH):
        f = trace_of(to_dev(est[a:a + BATCH]), op)
        t = torch.as_tensor(T[a:a + BATCH], dtype=torch.float64, device=DEV)
        mu = ((t * f).flatten(1).sum(1) / (f * f).flatten(1).sum(1).clamp_min(1e-300)).view(-1, 1, 1)
        out.append(((t - mu * f).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1)).cpu().numpy())
    return np.concatenate(out)

def summarize(x):
    x = np.asarray(x, dtype=float); ok = np.isfinite(x)
    n = int(ok.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    return float(x[ok].mean()), (float(x[ok].std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0), n

from scipy.stats import wilcoxon

def paired(base, new):
    """Gain of `new` over `base` on the pulses where both exist (positive = `new` is better)."""
    d = np.asarray(base) - np.asarray(new)
    ok = np.isfinite(d)
    mean, se, n = summarize(d)
    p = float("nan")
    if ok.sum() > 5 and np.any(d[ok] != 0):
        p = float(wilcoxon(d[ok], alternative="greater").pvalue)
    return dict(gain=mean, gain_se=se, n=n, p=p,
                frac_better=float(np.mean(d[ok] > 0)) if ok.any() else float("nan"))

# ----------------------------------- main loop -----------------------------------------
OURS, NAIVE, V0, CORR = ("Adapted flow, refresh stand-in", "Frozen flow, naive reuse",
                         "v0 only, source stand-in (ablation)", "Correction only, no flow (ablation)")
CONS, V0P = "Adapted flow, prior loop (consistent)", "Prior loop only, no correction (ablation)"
BANK, V0B = "Adapted flow, TG data-bank prior", "Data bank only, no correction (ablation)"
_sub = "" if CLASSICAL_SUBSET >= len(TEST_IDX) else f" (first {CLASSICAL_SUBSET} test shards)"
CLASSICAL = [("pnp_copra", "PnP-COPRA"), ("pcgpa", "PCGPA" + _sub), ("pie", "PIE" + _sub)]
PER_SHARD, PER_SHARD_ALL = {}, {}
GRID = [dict(sig=a, sig0=b, standin=c)
        for a, b, c in itertools.product(GRID_SIG, GRID_SIG0, GRID_STANDIN)]
RESULTS, EXAMPLES = {}, {}

for sch in list(SCHEMES):
    try:
        _t_stage = time.time()
        d, op, lab = DATA[sch], OPS[sch], SCHEME_LABEL[sch]
        tgt = d["target"]
        log(f"===== {lab} =====")
        native = sch == "tg-frog"      # the network's own geometry: nothing to adapt
        best = {}                                  # best settings for each stand-in version
        for hp in ([] if native else GRID):
            e = mae_vs_target(batched(lambda s, T: run_flow(s, T, op, "adapted", hp), d, CAL_IDX),
                              tgt[CAL_IDX])
            score = float(np.nanmean(e)) + 10.0 * float(np.mean(~np.isfinite(e)))
            if hp["standin"] not in best or score < best[hp["standin"]][1]:
                best[hp["standin"]] = (hp, score)
        for name, (hp, score) in best.items():
            log(f"   {name:<8} stand-in, settings chosen on calibration pulses: {hp} (calibration MAE {score:.4f})")
        best_hp = best["refresh"][0] if "refresh" in best else None
        cons_hp = best["prior"][0] if "prior" in best else None
        bank_hp = best["bank"][0] if "bank" in best else None

        tt, nt = tgt[TEST_IDX], len(TEST_IDX)
        nan_fields = lambda: np.full(tt.shape, np.nan, dtype=np.complex128)
        est = {"COPRA": d["copra"][TEST_IDX]}
        est["COPRA + Hann smoothing"] = np.stack(
            [hann_denoise_time(f) if np.all(np.isfinite(f)) else f for f in est["COPRA"]]).astype(np.complex128)
        for key, name in CLASSICAL:
            if key in d:
                est[name] = d[key][TEST_IDX]
        if sch in LM_FIELDS:
            f = nan_fields(); f[:LM_PULSES] = LM_FIELDS[sch]
            est["Levenberg-Marquardt" + ("" if LM_PULSES >= nt else f" (first {LM_PULSES} test shards)")] = f
        naive_key = "COPRA Flow (native, as published)" if native else NAIVE
        est[naive_key] = batched(lambda s, T: run_flow(s, T, op, "given"), d, TEST_IDX)
        if not native:
            est[CORR] = batched(lambda s, T: refine_without_flow(s, T, op, best_hp), d, TEST_IDX)
            est[V0] = batched(lambda s, T: run_flow(s, T, op, "v0"), d, TEST_IDX)
            est[OURS] = batched(lambda s, T: run_flow(s, T, op, "adapted", best_hp), d, TEST_IDX)
            if cons_hp is not None:
                est[V0P] = batched(lambda s, T: run_flow(s, T, op, "v0", cons_hp), d, TEST_IDX)
                PRIOR_DIAG.clear()
                est[CONS] = batched(lambda s, T: run_flow(s, T, op, "adapted", cons_hp), d, TEST_IDX)
                dg = np.mean(PRIOR_DIAG, axis=0)
                log("   prior loop, mean relative change of the guess per inner round: "
                    + ", ".join(f"round {k+1}: {v:.3f}" for k, v in enumerate(dg))
                    + (f"  (shrink factor ~{dg[1]/max(dg[0],1e-12):.2f}; below 1 means the loop settles)"
                       if len(dg) > 1 else ""))
            if bank_hp is not None:
                est[V0B] = batched(lambda s, T: run_flow(s, T, op, "v0", bank_hp), d, TEST_IDX)
                BANK_DIAG.clear()
                est[BANK] = batched(lambda s, T: run_flow(s, T, op, "adapted", bank_hp), d, TEST_IDX)
                bd = np.mean(BANK_DIAG, axis=0)
                log(f"   TG data bank: on average {bd[0]:.1f} of the {BANK_K} nearest training shards carry the weight; "
                    f"the nearest one is {bd[1]:.2f} of the pulse's own size away (0 = identical, about 1.4 = unrelated)")
        flow_key = naive_key if native else OURS       # the flow result that counts for this scheme

        mae = {k: mae_vs_target(v, tt) for k, v in est.items()}
        rows = {}
        for k in est:
            mean, se, n = summarize(mae[k])
            attempted = int(np.sum(np.any(np.isfinite(est[k]), axis=1))) if "first" in k else nt
            rows[k] = dict(mae=mean, se=se, n=n, failed=max(0, attempted - n),
                           vs_copra=paired(mae["COPRA"], mae[k]),
                           trace_misfit=float(np.nanmean(np.where(
                               np.isfinite(mae[k]), trace_misfit(est[k], d["trace"][TEST_IDX], op), np.nan))))
        extra = {} if native else {"naive reuse": paired(mae[naive_key], mae[OURS]),
                                   "v0 only": paired(mae[V0], mae[OURS])}
        if CONS in est:
            extra["CONSISTENT (prior loop) vs refresh stand-in"] = paired(mae[OURS], mae[CONS])
            extra["CONSISTENT (prior loop) vs naive reuse"] = paired(mae[naive_key], mae[CONS])
            extra["CONSISTENT (prior loop) vs COPRA"] = paired(mae["COPRA"], mae[CONS])
        if BANK in est:
            extra["DATA BANK vs COPRA"] = paired(mae["COPRA"], mae[BANK])
            extra["DATA BANK vs naive reuse"] = paired(mae[naive_key], mae[BANK])
            extra["DATA BANK vs refresh stand-in"] = paired(mae[OURS], mae[BANK])
            if CONS in est:
                extra["DATA BANK vs prior loop"] = paired(mae[CONS], mae[BANK])
        others = [k for k in est if k not in (OURS, V0, CORR, CONS, V0P, BANK, V0B, naive_key)]
        best_other = min(others, key=lambda k: rows[k]["mae"] if np.isfinite(rows[k]["mae"]) else 1e9)
        extra[f"best classical algorithm ({best_other})"] = paired(mae[best_other], mae[flow_key])
        if CONS in est:
            extra[f"CONSISTENT (prior loop) vs best classical ({best_other})"] = paired(mae[best_other], mae[CONS])
        if BANK in est:
            extra[f"DATA BANK vs best classical ({best_other})"] = paired(mae[best_other], mae[BANK])
        PER_SHARD[sch] = {k: mae[k] for k in ("COPRA", naive_key, OURS, CONS, BANK) if k in mae}
        PER_SHARD_ALL[sch] = dict(mae)
        RESULTS[sch] = dict(label=lab, hp=best_hp, hp_consistent=None if native else cons_hp,
                            hp_bank=None if native else bank_hp,
                            rows=rows, extra=extra, naive_key=naive_key,
                            best_classical=best_other, flow_key=flow_key, native=native)
        gain = mae["COPRA"] - mae[flow_key]
        pick = int(np.argsort(np.nan_to_num(gain, nan=-1e9))[len(gain) // 2])
        EXAMPLES[sch] = dict(target=tt[pick], copra=est["COPRA"][pick], ours=est[flow_key][pick])

        print()
        print(f"  {lab}, {nt} validation shards, one true pulse each   (aligned MAE on RMS-normalised fields, lower is better)")
        print(f"  {'method':<46}{'MAE':>9}{'+/-SE':>8}{'n':>5}{'gain vs COPRA':>17}{'better on':>11}{'p':>10}{'trace misfit':>14}{'failed':>8}")
        for k, r in rows.items():
            c = r["vs_copra"]
            gs = "" if k == "COPRA" else f"{c['gain']:+.4f}+/-{c['gain_se']:.4f}"
            fs = "" if k == "COPRA" else f"{100*c['frac_better']:.0f} %"
            ps = "" if k == "COPRA" or not np.isfinite(c["p"]) else f"{c['p']:.1e}"
            if r["n"] == 0:
                print(f"  {k:<46}{'failed on every pulse (see the message above)':>60}")
                continue
            print(f"  {k:<46}{r['mae']:>9.4f}{r['se']:>8.4f}{r['n']:>5d}{gs:>17}{fs:>11}{ps:>10}{r['trace_misfit']:>14.4f}{r['failed']:>8d}")
        for label, e in extra.items():
            who = "" if label.startswith(("CONSISTENT", "DATA BANK")) else ("native flow vs " if native else "adapted flow (refresh) vs ")
            print(f"  {who}{label}: gain {e['gain']:+.4f}+/-{e['gain_se']:.4f} on {e['n']} pulses, "
                  f"better on {100*e['frac_better']:.0f} %, p={e['p']:.1e}")
        print()
    except Exception as exc:
        log(f"{SCHEME_LABEL[sch]}: SKIPPED during evaluation ({type(exc).__name__}: {exc})")
        traceback.print_exc()
        RESULTS.pop(sch, None)
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    PROG.done("flow:" + sch, time.time() - _t_stage)

# ----------------------------------- summary -------------------------------------------
def verdict(e):
    if not np.isfinite(e["gain"]):
        return "n/a"
    if e["gain"] - 2 * e["gain_se"] > 0:
        return "better"
    if e["gain"] + 2 * e["gain_se"] < 0:
        return "WORSE"
    return "no clear difference"

print("=" * 132)
print(f"Pulses: {PULSE_SOURCE}")
print("Each validation shard holds one true pulse; each new measurement is simulated from that pulse with 1 % noise.")
print("Published on these shards (TG-FROG): COPRA 0.4685, PnP-COPRA 0.4107, COPRA Flow 0.0674.")
if "tg-frog" in RESULTS:
    _tg = RESULTS["tg-frog"]["rows"]
    print(f"This run on TG-FROG              : COPRA {_tg['COPRA']['mae']:.4f}, COPRA Flow {_tg[RESULTS['tg-frog']['flow_key']]['mae']:.4f}"
          "   <- must match the published numbers when all 1,000 shards are used (a subset gives nearby values)")
print("Note from the dataset card: the validation set was used to select the released checkpoint, so it is not a fully independent test set.")
print("'better' / 'WORSE' mean the paired difference exceeds two standard errors.")
print()
print(f"{'scheme':<18}{'COPRA':>8}{'best classical':>16}{'naive reuse':>13}{'v0 only':>9}{'REFRESH':>9}{'PRIOR LOOP':>12}{'DATA BANK':>11}"
      f"   {'refresh vs COPRA':<22}{'vs best classical':<22}{'vs naive reuse':<22}{'prior loop vs refresh':<23}"
      f"{'data bank vs COPRA':<22}{'data bank vs prior loop':<24}")
for sch, R in RESULTS.items():
    r, x = R["rows"], R["extra"]
    kb = [k for k in x if k.startswith("best classical")][0]
    if R["native"]:
        print(f"{R['label']:<18}{r['COPRA']['mae']:>8.4f}{r[R['best_classical']]['mae']:>16.4f}"
              f"{'':>13}{'':>9}{r[R['flow_key']]['mae']:>9.4f}{'':>12}{'':>11}"
              f"   {verdict(r[R['flow_key']]['vs_copra']):<22}{verdict(x[kb]):<22}"
              f"(native COPRA Flow; reference, no adaptation)")
        continue
    print(f"{R['label']:<18}{r['COPRA']['mae']:>8.4f}{r[R['best_classical']]['mae']:>16.4f}"
          f"{r[R['naive_key']]['mae']:>13.4f}{r[V0]['mae']:>9.4f}{r[OURS]['mae']:>9.4f}"
          f"{(r[CONS]['mae'] if CONS in r else float('nan')):>12.4f}"
          f"{(r[BANK]['mae'] if BANK in r else float('nan')):>11.4f}"
          f"   {verdict(r[OURS]['vs_copra']):<22}{verdict(x[kb]):<22}{verdict(x['naive reuse']):<22}"
          f"{verdict(x.get('CONSISTENT (prior loop) vs refresh stand-in', dict(gain=float('nan'), gain_se=0))):<23}"
          f"{verdict(x.get('DATA BANK vs COPRA', dict(gain=float('nan'), gain_se=0))):<22}"
          f"{verdict(x.get('DATA BANK vs prior loop', dict(gain=float('nan'), gain_se=0))):<24}")
print()
new = [s for s in RESULTS if not RESULTS[s]["native"]]
for name, pick in [("COPRA", lambda R: R["rows"][OURS]["vs_copra"]),
                   ("the best classical algorithm", lambda R: [v for k, v in R["extra"].items() if k.startswith("best classical")][0]),
                   ("naive reuse of the frozen flow", lambda R: R["extra"].get("naive reuse", dict(gain=float("nan"), gain_se=0)))]:
    v = [verdict(pick(RESULTS[s])) for s in new]
    print(f"Adapted flow (refresh) vs {name}: better on {v.count('better')}, no clear difference on "
          f"{v.count('no clear difference')}, worse on {v.count('WORSE')} of {len(new)} schemes never seen in training.")
_nanp = dict(gain=float("nan"), gain_se=0)
for name, key in [("COPRA", "CONSISTENT (prior loop) vs COPRA"), ("naive reuse", "CONSISTENT (prior loop) vs naive reuse"),
                  ("the refresh version", "CONSISTENT (prior loop) vs refresh stand-in")]:
    v = [verdict(RESULTS[s]["extra"].get(key, _nanp)) for s in new]
    print(f"Adapted flow (prior loop, consistent) vs {name}: better on {v.count('better')}, no clear difference on "
          f"{v.count('no clear difference')}, worse on {v.count('WORSE')} of {len(new)} schemes never seen in training.")
for name, key in [("COPRA", "DATA BANK vs COPRA"), ("naive reuse", "DATA BANK vs naive reuse"),
                  ("the refresh version", "DATA BANK vs refresh stand-in"), ("the prior-loop version", "DATA BANK vs prior loop")]:
    v = [verdict(RESULTS[s]["extra"].get(key, _nanp)) for s in new]
    print(f"Adapted flow (TG data-bank prior) vs {name}: better on {v.count('better')}, no clear difference on "
          f"{v.count('no clear difference')}, worse on {v.count('WORSE')} of {len(new)} schemes never seen in training.")
print("=" * 132)

# per-family breakdown: mean over the new measurement schemes, test shards grouped by pulse family
_new = [s for s in PER_SHARD if not RESULTS[s]["native"]]
if _new:
    _fam_t = FAMILY[TEST_IDX]
    def _avg(key):
        rows_ = [PER_SHARD[s][key] for s in _new if key in PER_SHARD[s]]
        return np.nanmean(np.stack(rows_), axis=0) if rows_ else np.full(len(_fam_t), np.nan)
    _c, _n, _r, _p, _b = _avg("COPRA"), _avg(NAIVE), _avg(OURS), _avg(CONS), _avg(BANK)
    _t = PER_SHARD["tg-frog"][RESULTS["tg-frog"]["flow_key"]] if "tg-frog" in PER_SHARD else np.full(len(_fam_t), np.nan)
    print()
    print(f"Per pulse family, averaged over the {len(_new)} new measurement schemes (last column: native model on TG-FROG):")
    print(f"   {'family':<20}{'shards':>8}{'COPRA':>9}{'naive':>9}{'refresh':>9}{'prior loop':>12}{'data bank':>11}{'TG native':>11}")
    FAMILY_TABLE = {}
    for f in sorted(set(_fam_t)):
        m = _fam_t == f
        FAMILY_TABLE[f] = dict(n=int(m.sum()), copra=float(np.nanmean(_c[m])), naive=float(np.nanmean(_n[m])),
                               refresh=float(np.nanmean(_r[m])), prior_loop=float(np.nanmean(_p[m])),
                               data_bank=float(np.nanmean(_b[m])), tg_native=float(np.nanmean(_t[m])))
        r_ = FAMILY_TABLE[f]
        print(f"   {f:<20}{r_['n']:>8d}{r_['copra']:>9.4f}{r_['naive']:>9.4f}{r_['refresh']:>9.4f}{r_['prior_loop']:>12.4f}{r_['data_bank']:>11.4f}{r_['tg_native']:>11.4f}")
    print(f"   {'ALL':<20}{len(_fam_t):>8d}{np.nanmean(_c):>9.4f}{np.nanmean(_n):>9.4f}{np.nanmean(_r):>9.4f}{np.nanmean(_p):>12.4f}{np.nanmean(_b):>11.4f}{np.nanmean(_t):>11.4f}")
    print("=" * 132)
else:
    FAMILY_TABLE = {}

(WORK / "results_v5.json").write_text(json.dumps(
    dict(pulses=PULSE_SOURCE, n_cal=int(N_CAL), n_test=int(len(TEST_IDX)), fast_debug=FAST_DEBUG,
         settings=dict(tdp=[TDP_CENTER_M, TDP_WIDTH_M], miips=[MIIPS_ALPHA, MIIPS_GAMMA_S],
                       chirp_gdd_max=CHIRP_GDD_MAX_S2, lsf=[LSF_MAX_ITERS, LSF_LINES, LSF_SIGMA_CHECK],
                       lm=[LM_PULSES, LM_NFEV], bank=[N_BANK, BANK_K, BANK_TEMP]),
         per_family=FAMILY_TABLE, results=RESULTS), indent=2, default=float))

# ----------------------------------- figures -------------------------------------------
import matplotlib.pyplot as plt
if RESULTS:
    labs = [R["label"] for R in RESULTS.values()]
    xs = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(max(10, 1.6 * len(labs)), 4.8))
    _nan = dict(mae=np.nan, se=0.0)
    series = [("COPRA", lambda R: R["rows"]["COPRA"], "#b0b0b0"),
              ("best classical algorithm", lambda R: R["rows"][R["best_classical"]], "#707070"),
              ("frozen flow, naive reuse", lambda R: _nan if R["native"] else R["rows"][R["naive_key"]], "#E69F00"),
              ("adapted flow, staggered refresh", lambda R: _nan if R["native"] else R["rows"].get(OURS, _nan), "#56B4E9"),
              ("adapted flow, inner loop", lambda R: _nan if R["native"] else R["rows"].get(CONS, _nan), "#0072B2"),
              ("adapted flow, TG data-bank prior", lambda R: _nan if R["native"] else R["rows"].get(BANK, _nan), "#CC79A7"),
              ("native COPRA Flow (TG only, no adaptation)", lambda R: R["rows"][R["flow_key"]] if R["native"] else _nan, "#009E73")]
    w = 0.14
    for i, (name, get, col) in enumerate(series):
        off = (i - 2.5) * w if i < 6 else 0.5 * w              # the native bar sits where the adapted bars would be
        ax.bar(xs + off, [get(R)["mae"] for R in RESULTS.values()], w,
               yerr=[get(R)["se"] for R in RESULTS.values()], label=name, color=col)
    ax.set_xticks(xs); ax.set_xticklabels(labs, rotation=35, ha="right")
    ax.set_ylabel("aligned MAE (held-out pulses)"); ax.legend(fontsize=8)
    ax.set_title("One frozen TG-trained flow across measurement schemes")
    fig.tight_layout(); fig.savefig(WORK / "schemes_overview.png", dpi=150); plt.show()

    show = [s for s in ["shg-frog", "tg-frog", "pg-frog"] if s in RESULTS]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(6.2 * len(show), 4.8), squeeze=False)
        for ax, s in zip(axes[0], show):
            rows = RESULTS[s]["rows"]; names = list(rows)
            ax.barh(range(len(names)), [rows[k]["mae"] for k in names],
                    xerr=[rows[k]["se"] for k in names],
                    color=["#1f77b4" if k == RESULTS[s]["flow_key"] else "#888888" for k in names])
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
            ax.invert_yaxis(); ax.set_xlabel("aligned MAE"); ax.set_title(f"{RESULTS[s]['label']}: all algorithms")
        fig.tight_layout(); fig.savefig(WORK / "algorithms_frog.png", dpi=150); plt.show()

    t_fs = np.asarray(TG_OP.ft.t) * 1e15
    ncol = min(5, len(EXAMPLES)); nrow = math.ceil(len(EXAMPLES) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.9 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (s, ex) in zip(axes.flat, EXAMPLES.items()):
        ax.axis("on")
        ax.plot(t_fs, np.abs(ex["target"]), "k", lw=2, label="ground truth")
        for key, style, lab_ in [("copra", "C3--", "COPRA"), ("ours", "C0", "flow")]:
            if np.all(np.isfinite(ex[key])):
                ax.plot(t_fs, np.abs(align_field_to_target(ex["target"], ex[key])[1]), style, lw=1.1, label=lab_)
        ax.set_title(f"{SCHEME_LABEL[s]} (median-gain pulse)", fontsize=9); ax.set_xlabel("time (fs)")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(WORK / "example_pulses.png", dpi=150); plt.show()
log(f"main results finished. Tables: {WORK/'results_v5.json'}; figures in {WORK}")

# ----------------------------------- line-search FROG on all test shards --------------
# Runs last because it is the slowest part; everything above is already printed and saved.
if RUN_LSF and os.path.exists(LSF_AUTHORS_PULSES):
    # Check of the port on the authors' own setting: their pulses, their 128-point grid, their SHG trace formula.
    try:
        import scipy.io as _sio
        class _AuthorsSHG:
            """createProperTrace.m: delayed copy times the pulse, Fourier transform, squared magnitude."""
            def __init__(self, n):
                t = torch.linspace(-100e-15, 100e-15, n, dtype=torch.float64)
                f = torch.fft.fftfreq(n, d=float(t[1] - t[0]), dtype=torch.float64)
                self.ph = torch.exp(2j * math.pi * t[:, None] * f[None, :]).to(torch.complex64).to(DEV)   # (delay, frequency)
                self.n = n
            def trace(self, x):
                P = torch.fft.ifft(torch.fft.fft(x.to(torch.complex64), dim=-1)[:, None, :] * self.ph, dim=-1)
                return torch.fft.fftshift((torch.fft.fft(P * x[:, None, :], dim=-1) / self.n).abs() ** 2, dim=-1)
        _pb = np.asarray(_sio.loadmat(LSF_AUTHORS_PULSES)["pulses"]).T[:16]                # (16, 128)
        _op = _AuthorsSHG(_pb.shape[1])
        _x = torch.as_tensor(_pb, dtype=torch.complex64, device=DEV)
        _T = _op.trace(_x)
        _g = torch.Generator(device="cpu").manual_seed(SEED)
        _T = _T + 0.01 * _T.flatten(1).amax(1).view(-1, 1, 1) * torch.randn(_T.shape, generator=_g).to(DEV)
        log("checking the line-search FROG port on 16 of the authors' pulses (128-point grid, their SHG formula, 1 % noise) ...")
        _f, _info = lsf_retrieve(_T, _op, LSF_CHECK_ITERS, seed=SEED, label="authors' pulses,")
        _f = torch.as_tensor(_f, dtype=torch.complex64, device=DEV)
        def _angle(a, b):                      # the paper's field-error angle, after removing shift / direction / sign
            best = torch.zeros(a.shape[0], device=DEV)
            for cand in (a, a.flip(-1).conj()):
                xc = torch.fft.ifft(torch.fft.fft(b, dim=-1) * torch.fft.fft(cand, dim=-1).conj(), dim=-1).abs().amax(-1)
                best = torch.maximum(best, xc / (a.norm(dim=-1) * b.norm(dim=-1)))
            return torch.acos(best.clamp(max=1.0))
        _ang = _angle(_f, _x).cpu().numpy()
        _S = _op.trace(_f); _mu = ((_T * _S).flatten(1).sum(1) / (_S * _S).flatten(1).sum(1)).view(-1, 1, 1)
        _ge = ((_T - _mu * _S).flatten(1).norm(dim=1) / _T.flatten(1).norm(dim=1)).cpu().numpy()
        _S0 = _op.trace(_x); _mu0 = ((_T * _S0).flatten(1).sum(1) / (_S0 * _S0).flatten(1).sum(1)).view(-1, 1, 1)
        _g0 = ((_T - _mu0 * _S0).flatten(1).norm(dim=1) / _T.flatten(1).norm(dim=1)).cpu().numpy()   # G' of the TRUE pulses
        print(f"  port check on the authors' pulses: median trace error G' {np.median(_ge):.4f} "
              f"(noise floor, i.e. G' of the true pulses against the same noisy traces: {np.median(_g0):.4f}), "
              f"median field angle {np.median(_ang):.3f} rad, {int((_ang < 0.2).sum())}/16 pulses within 0.2 rad; "
              f"{_info['stopped_by_rule']} stopped by the authors' rule, {_info['hit_limit']} reached the limit")
        print("  (a working port gives a small G' and small angles here; if not, do not trust the line-search rows below)")
    except Exception as exc:
        log(f"port check on the authors' pulses skipped ({type(exc).__name__}: {exc})")

if RUN_LSF:
    LSF_NAME = "Line-search FROG (authors' algorithm, GPU port)"
    for sch in LSF_SCHEMES:
        if sch not in RESULTS:
            PROG.skip("line-search:" + sch); continue
        _t_stage = time.time()
        try:
            log(f"===== line-search FROG on {SCHEME_LABEL[sch]}: {len(TEST_IDX)} shards, up to {LSF_MAX_ITERS} iterations, "
                f"{LSF_LINES} lines, sigma check {'on' if LSF_SIGMA_CHECK else 'off'} =====")
            f_lsf, agg = build_lsf(sch)
            d, op, R = DATA[sch], OPS[sch], RESULTS[sch]
            m_lsf = mae_vs_target(f_lsf, d["target"][TEST_IDX])
            mean, se, n = summarize(m_lsf)
            allm = PER_SHARD_ALL[sch]
            R["rows"][LSF_NAME] = dict(mae=mean, se=se, n=n, failed=len(TEST_IDX) - n, vs_copra=paired(allm["COPRA"], m_lsf),
                                       trace_misfit=float(np.nanmean(np.where(np.isfinite(m_lsf), trace_misfit(f_lsf, d["trace"][TEST_IDX], op), np.nan))),
                                       lsf_run=agg)
            PER_SHARD_ALL[sch][LSF_NAME] = m_lsf
            flows = [k for k in (R["flow_key"], CONS, BANK) if k in allm]
            R["extra_lsf"] = {f"{k} vs line-search FROG": paired(m_lsf, allm[k]) for k in dict.fromkeys(flows)}
            print()
            print(f"  {SCHEME_LABEL[sch]}, all algorithms on the same {len(TEST_IDX)} validation shards")
            print(f"  {'method':<50}{'MAE':>9}{'+/-SE':>8}{'n':>6}{'trace misfit':>14}")
            for k, r in R["rows"].items():
                if r["n"]:
                    print(f"  {k:<50}{r['mae']:>9.4f}{r['se']:>8.4f}{r['n']:>6d}{r['trace_misfit']:>14.4f}")
            print(f"  line-search FROG: {agg['stopped_by_rule']} shards stopped by the authors' rule, {agg['hit_limit']} reached the "
                  f"{LSF_MAX_ITERS}-iteration limit; mean iterations {agg['mean_iterations']:.0f}; mean restarts {agg['mean_restarts']:.1f}")
            for label, e in R["extra_lsf"].items():
                print(f"  {label}: gain {e['gain']:+.4f}+/-{e['gain_se']:.4f} on {e['n']} shards, "
                      f"better on {100*e['frac_better']:.0f} %, p={e['p']:.1e}  ->  {verdict(e)}")
            print()
        except Exception as exc:
            log(f"line-search FROG on {SCHEME_LABEL[sch]} failed ({type(exc).__name__}: {exc})"); traceback.print_exc()
        PROG.done("line-search:" + sch, time.time() - _t_stage)
        (WORK / "results_v5_with_line_search.json").write_text(json.dumps(
            dict(pulses=PULSE_SOURCE, lsf=dict(max_iters=LSF_MAX_ITERS, lines=LSF_LINES, sigma_check=LSF_SIGMA_CHECK),
                 results=RESULTS), indent=2, default=float))
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
log(f"all done. Results: {WORK/'results_v5.json'}" + (f" and {WORK/'results_v5_with_line_search.json'}" if RUN_LSF else ""))
