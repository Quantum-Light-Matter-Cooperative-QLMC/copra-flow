"""Settings of the retraining-free adaptation benchmark (``flow_adaptation_benchmark.py``).

Every value is the one used for the results in ``docs/flow_adaptation.md``. Paths and the
debug switch can be set from the environment without editing this file:

    COPRA_FLOW_FAST_DEBUG=1     tiny run that only checks the plumbing
    COPRA_FLOW_DATA_DIR         where the published dataset is (downloaded there if missing)
    COPRA_FLOW_WORK_DIR         caches, results and figures
    COPRA_FLOW_CHECKPOINT       a local checkpoint instead of the published v0.2 weights
    COPRA_FLOW_LSF_PULSES       optional pulse bank of the line-search FROG authors (port check)
"""
import os


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


FAST_DEBUG      = _env_flag("COPRA_FLOW_FAST_DEBUG")   # True: tiny run (a few minutes) just to check the plumbing
SCHEMES         = ["tg-frog", "shg-frog", "pg-frog",
                   "shg-ifrog", "thg-ifrog", "sd-ifrog",
                   "shg-tdp",
                   "shg-miips", "thg-miips", "sd-miips",
                   "shg-chirpscan", "thg-chirpscan", "sd-chirpscan"]
N_TEST          = 250            # validation shards to test on, drawn evenly from all 17 pulse families (at least
                                 # 2 per family); None = ALL 1,000 published validation shards
N_CAL           = 60             # TRAINING shards used only to pick the trust setting (never test shards)
CLASSICAL_SUBSET = None          # PCGPA and PIE on ALL test shards (None); set a number to use only the first N
DATA_DIR        = os.environ.get("COPRA_FLOW_DATA_DIR", "data/copra_flow_tg_frog")   # the published dataset; downloaded here if missing
COPRA_MAXITER   = 400            # as in the COPRA Flow paper; also used for PCGPA / GPA / PIE
FLOW_STEPS      = 64
BATCH           = 100
CG_ITERS        = 8
REFRESH_EVERY   = 4
STANDIN_NOISE   = 0.01
GRID_SIG        = [0.02, 0.05, 0.15, 0.5]   # effective trace noise in the gain
GRID_SIG0       = [1.0]                     # prior spread at s = 0
GRID_STANDIN    = ["refresh", "prior", "bank"]   # all are tuned and reported separately
PRIOR_ROUNDS    = 2                         # inner rounds of the prior loop per flow step
# TG data-bank prior: v_prior is averaged over real TG traces of TRAINING shards whose flow path passes
# closest to the current point (never validation shards, never the calibration shards).
N_BANK          = 2000           # training shards in the bank (their pulse, final COPRA start and stored TG trace)
BANK_K          = 8              # nearest bank shards averaged at every flow step
BANK_TEMP       = 0.25           # weight sharpness: w ~ exp(-(d2 - d2_nearest) / (BANK_TEMP * d2_nearest))
BANK_CHUNK, BANK_NET_CHUNK = 500, 200       # GPU batching only

# measurement parameters that the COPRA paper keeps in its supplement (not available to us; these are our choices):
TDP_CENTER_M, TDP_WIDTH_M = 800e-9, 3e-9            # spectral filter in the gate arm
MIIPS_ALPHA, MIIPS_GAMMA_S = 1.5 * 3.141592653589793, 60e-15
CHIRP_GDD_MAX_S2 = 6000e-30                         # chirp scan from -6000 to +6000 fs^2

# extra algorithms
# Line-search FROG: GPU port of the authors' MATLAB code (Krook & Pasiskevicius, Zenodo 10.5281/zenodo.15534369),
# run on ALL test shards of the FROG schemes, after the main results have been printed.
RUN_LSF, LSF_SCHEMES = True, ["tg-frog", "shg-frog", "pg-frog"]
LSF_MAX_ITERS   = 2000           # iteration limit per shard (default of the authors' LSF_retrieve; their demo allows 50,000)
LSF_LINES       = 14             # parallel lines, as in the paper and the authors' demo
LSF_SIGMA_CHECK = True           # the authors' convergence check with random restarts, as in their demo
LSF_BATCH, LSF_CHUNK, LSF_LOCAL_CAP = 100, 1024, 40     # GPU batching; safety limit on one line search
LSF_AUTHORS_PULSES = os.environ.get("COPRA_FLOW_LSF_PULSES", "pulses.mat")   # optional: the authors' pulse bank; if present, the port is first
                                             # checked on 16 of their pulses with their own trace formula
LSF_CHECK_ITERS = 5000           # iteration limit for that port check; NOT shortened by FAST_DEBUG, so the debug
                                 # run already says whether the port converges (about 3 minutes on the GPU)
RUN_LM, LM_SCHEMES = True, ["shg-frog"]
LM_PULSES, LM_NFEV, LM_WORKERS = 100000, 30, 16     # Levenberg-Marquardt on ALL test shards (capped to the test-set size)

ALLOW_FEW_CPUS  = False          # the full run needs a many-core runtime (the earlier runs had 48 cores)
WORK_DIR        = os.environ.get("COPRA_FLOW_WORK_DIR", "runs/flow_adaptation")   # caches, results and figures
CKPT_PATH       = os.environ.get("COPRA_FLOW_CHECKPOINT") or None   # None: the published v0.2 weights are downloaded
SEED            = 1234

if FAST_DEBUG:
    N_TEST, N_CAL, COPRA_MAXITER, FLOW_STEPS, CG_ITERS, CLASSICAL_SUBSET, BATCH = 24, 4, 60, 8, 4, 6, 14
    GRID_SIG = [0.05, 0.5]
    LSF_MAX_ITERS, LSF_BATCH = 60, 12
    N_BANK = 64
    LM_PULSES, LM_NFEV, LM_WORKERS = 2, 2, 2
