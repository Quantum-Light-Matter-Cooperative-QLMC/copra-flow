# Retraining-free adaptation to new measurements

COPRA Flow is trained on transient-grating FROG (TG-FROG) traces. This guide demonstrates
how the same frozen network can be extended to measurement schemes beyond its training
distribution (other FROG geometries, interferometric FROG, time-domain ptychography, MIIPS
and chirp scans) with neither retraining, fine-tuning nor new training data. The extension
is confined entirely to the sampler: at every step of the flow, the learned velocity is
augmented by a correction term grounded in the physics of the new measurement.

Code: [`reproduction/flow_adaptation_benchmark.py`](../reproduction/flow_adaptation_benchmark.py)
and its settings in [`reproduction/flow_adaptation_settings.py`](../reproduction/flow_adaptation_settings.py).

## Method

### 1. What the trained flow computes

The flow moves a point from the COPRA field $x_0$ to the clean pulse $x_1$ along the
straight path

```math
x_s = (1-s)\,x_0 + s\,x_1 , \qquad s \in [0, 1].
```

The network $v_\theta(x_s, s, T)$ is trained to predict the velocity of that path,
conditioned on the measured trace $T$. At its optimum, it returns the velocity averaged over
all clean pulses compatible with the current point and the trace. Since
$x_1 - x_0 = (x_1 - x_s)/(1-s)$ along the path, this average is governed by a single
quantity, the running estimate of the clean pulse:

```math
v(x_s, s, T) = \frac{\hat E - x_s}{1-s}, \qquad \hat E = \mathbb{E}\left[\,x_1 \mid x_s, T\,\right].
```

Adapting the flow to a new measurement therefore reduces to revising $\hat E$, the expected
clean pulse, while the remainder of the flow is preserved as trained.

### 2. Separating the learned part from the measurement

Consider a measurement scheme $m$ with forward model $\mathcal{A}_m$ (pulse to trace) and
additive Gaussian noise of standard deviation $\sigma$. Bayes' rule factorizes the
distribution of the clean pulse into a term that is independent of the measurement and a
term that depends on it:

```math
p(x_1 \mid x_s, T, m) \;\propto\; p(x_1 \mid x_s)\,
\exp\!\left( -\frac{\lVert T - \mu\,\mathcal{A}_m(x_1) \rVert^2}{2\sigma^2} \right).
```

The first factor encapsulates what the network has learned about pulses and COPRA errors. It
defines the prior velocity $v_{\mathrm{prior}}$, the velocity the flow follows in the absence
of any measurement, and with it the measurement-free estimate

```math
\hat E_{\mathrm{prior}} = \mathbb{E}\left[\,x_1 \mid x_s\,\right] = x_s + (1-s)\,v_{\mathrm{prior}}(x_s, s).
```

The second factor is the forward model of the new measurement, dictated entirely by physics.
Because the absolute scale of a trace is not measured, the scalar $\mu$ denotes the
least-squares scale between the measured and the simulated trace.

### 3. The correction (a Kalman update)

Two approximations render this product tractable.

**The prior factor is approximated as a Gaussian** centered on the measurement-free
estimate, with a spread that contracts as the flow approaches the clean pulse:

```math
p(x_1 \mid x_s) \approx \mathcal{N}\!\left( \hat E_{\mathrm{prior}},\, \Sigma_s \right),
\qquad \Sigma_s = \sigma_0^2\,(1-s)^2\, I .
```

The $(1-s)^2$ scaling is inherited from the path: the remaining distance to the clean pulse
is $(1-s)(x_1 - x_0)$, whose variance scales accordingly.

**The forward model is linearized** about that estimate through a first-order Taylor
expansion, with Jacobian $J_m = \partial \mathcal{A}_m / \partial x$ evaluated at
$\hat E_{\mathrm{prior}}$:

```math
\mathcal{A}_m(x_1) \approx \mathcal{A}_m(\hat E_{\mathrm{prior}}) + J_m\,(x_1 - \hat E_{\mathrm{prior}}).
```

The product of a Gaussian prior and a Gaussian likelihood with a linear model remains
Gaussian, and its mean is the standard Kalman update of the prior mean by the trace residual:

```math
\hat E = \hat E_{\mathrm{prior}} + \Sigma_s J_m^{H}
\left( J_m \Sigma_s J_m^{H} + \sigma^2 I \right)^{-1}
\left[\, T - \mu\,\mathcal{A}_m(\hat E_{\mathrm{prior}}) \,\right].
```

Substituting this estimate into $v = (\hat E - x_s)/(1-s)$ yields the adapted velocity:

```math
v_m(x_s, s, T) \;\approx\; v_{\mathrm{prior}}(x_s, s) \;+\; \frac{1}{1-s}\,
\Sigma_s J_m^{H} \left( J_m \Sigma_s J_m^{H} + \sigma^2 I \right)^{-1}
\left[\, T - \mu\,\mathcal{A}_m(\hat E_{\mathrm{prior}}) \,\right].
```

A new measurement scheme is thereby accommodated through $\mathcal{A}_m$ alone. The matrix
is never formed explicitly: the linear system is solved by a few conjugate-gradient
iterations that rely solely on products with $J_m$ and $J_m^{H}$, furnished by automatic
differentiation of the forward model. The method is governed by a single trust setting, the
ratio $\sigma / \sigma_0$, where small values favor the new measurement and large values
favor the learned prior.

### 4. The prior velocity from a network that always expects a TG trace

Since the network is conditioned exclusively on TG traces, the prior velocity is not directly
accessible. The two are nonetheless related exactly: the prior velocity is the trained
velocity averaged over all TG traces that are plausible for the current point,

```math
v_{\mathrm{prior}}(x_s, s) = \mathbb{E}_{\,T_{\mathrm{TG}} \sim p(T_{\mathrm{TG}} \mid x_s)}
\left[\, v_\theta(x_s, s, T_{\mathrm{TG}}) \,\right].
```

Sampling plausible traces would require the prior itself, which motivates two estimates of
this average.

**Recursion (`standin="prior"`).** At fixed $x_s$ and $s$, the network is conditioned on the
TG trace of its own current estimate, perturbed by noise $\eta$ at the training level, and
the estimate is updated recursively:

```math
\hat E^{(k+1)} = x_s + (1-s)\, v_\theta\!\left( x_s,\, s,\; \mathcal{A}_{\mathrm{TG}}(\hat E^{(k)}) + \eta \right),
\qquad \hat E^{(0)} = x_s .
```

The settled value is adopted as $\hat E_{\mathrm{prior}}$, with two rounds sufficing in
practice. As the trace in this loop is constructed from the network's estimate alone, no
information from the new measurement contaminates the first term, and the measurement enters
exactly once, through the correction.

**TG data bank (`standin="bank"`).** The average is computed over real TG traces of training
shards whose own flow path passes closest to the current point, weighted by distance. The
bank contains neither validation shards nor calibration shards.

A third variant, `standin="refresh"`, constructs the stand-in trace from the corrected
estimate and refreshes it every few steps. As this allows the new measurement to leak into
the first term, it is retained for comparison only.

### 5. The sampler

Each of the 64 Euler steps proceeds as follows:

1. estimate $\hat E_{\mathrm{prior}}$ and $v_{\mathrm{prior}}$ (recursion or bank);
2. simulate the new measurement of $\hat E_{\mathrm{prior}}$ and fit the scale $\mu$;
3. solve the Kalman system by conjugate gradients to obtain the corrected estimate $\hat E$;
4. advance with $v_m = (\hat E - x_s)/(1-s)$.

The flow is initialized from a COPRA retrieval performed on the new measurement, consistent
with the published TG-FROG pipeline.

## Results

The method is evaluated on twelve schemes unseen during training, using 250 pulses of the
published validation split that span all 17 pulse families, with 1 % additive trace noise.
A single trust setting per scheme is calibrated on 60 separate training pulses, ensuring
that all 250 validation pulses remain held out. COPRA runs for 400 iterations and seeds the
flow. The table reports the aligned pulse MAE (lower is better).

| Measurement | COPRA | Best classical | Naive reuse | $v_{\mathrm{prior}}$ only | Adapted, recursion | Adapted, TG data bank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHG-FROG | 0.371 | 0.330 | 0.109 | 0.086 | **0.066** | 0.068 |
| PG-FROG | 0.476 | 0.451 | 0.068 | 0.069 | 0.046 | **0.045** |
| SHG-iFROG | 0.389 | 0.389 | 0.137 | 0.055 | **0.043** | 0.045 |
| THG-iFROG | 0.506 | 0.506 | 0.215 | 0.101 | **0.076** | 0.090 |
| SD-iFROG | 0.426 | 0.407 | 0.315 | 0.141 | 0.120 | **0.113** |
| SHG-TDP | 0.426 | 0.400 | 0.403 | 0.143 | 0.132 | **0.124** |
| SHG-MIIPS | 0.326 | 0.308 | 0.339 | 0.103 | 0.084 | **0.083** |
| THG-MIIPS | 0.240 | 0.229 | 0.326 | 0.128 | 0.112 | **0.105** |
| SD-MIIPS | 0.181 | 0.181 | 0.281 | 0.051 | **0.039** | **0.039** |
| SHG chirp scan | 0.258 | 0.258 | 0.232 | 0.046 | 0.034 | **0.033** |
| THG chirp scan | 0.308 | 0.301 | 0.208 | 0.092 | **0.082** | 0.084 |
| SD chirp scan | 0.358 | 0.346 | 0.206 | 0.069 | 0.047 | **0.046** |
| **Mean over new schemes** | 0.356 | 0.342 | 0.237 | 0.090 | **0.073** | **0.073** |
| TG-FROG (native COPRA Flow, same 250 pulses) | 0.470 | 0.470 | | | 0.075 | |

"Best classical" denotes the lowest error among COPRA, COPRA with Hann smoothing, PnP-COPRA,
PCGPA, PIE and Levenberg-Marquardt, wherever the algorithm supports the scheme. "Naive reuse"
feeds the new trace to the frozen network as though it were a TG trace. The adapted flow
lowers the error across all twelve schemes, by 79 % on average relative to both COPRA and
the best classical algorithm, and its mean over the new schemes (0.073) is on par with the
native TG model on the same pulses (0.075).

These results are derived from simulated measurements. The spectral filter of the TDP
scheme, the MIIPS phase amplitude and period, and the chirp-scan range reflect our own
choices (see `flow_adaptation_settings.py`), and the chirp-scan operator is defined in the
benchmark script, as pypret's d-scan is not publicly available. Validation on experimental
traces of the new schemes remains to be carried out.

## Run it

The benchmark requires Linux with one GPU and many CPU cores, as the classical baselines run
in forked worker processes (the reference run used 48 cores).

```bash
# plumbing check, a few minutes
COPRA_FLOW_FAST_DEBUG=1 uv run python reproduction/flow_adaptation_benchmark.py

# full benchmark
uv run python reproduction/flow_adaptation_benchmark.py
```

The published dataset (about 3.8 GB) and the v0.2 weights are downloaded on first use.
Retrievals of the classical algorithms are cached, allowing an interrupted run to resume.

| Environment variable | Meaning | Default |
| --- | --- | --- |
| `COPRA_FLOW_FAST_DEBUG` | `1` for the tiny plumbing run | off |
| `COPRA_FLOW_DATA_DIR` | dataset location | `data/copra_flow_tg_frog` |
| `COPRA_FLOW_WORK_DIR` | caches, results, figures | `runs/flow_adaptation` |
| `COPRA_FLOW_CHECKPOINT` | local checkpoint | published v0.2 weights |
| `COPRA_FLOW_LSF_PULSES` | pulse bank of the line-search FROG authors, for the port check | `pulses.mat` |

Outputs in the work directory: `results_v5.json` (every scheme, every algorithm, paired
statistics), `results_v5_with_line_search.json`, `schemes_overview.png`,
`algorithms_frog.png` and `example_pulses.png`.

## Using it for your own measurement

Extending the method to a new measurement requires only a differentiable forward model
(pulse to trace) in PyTorch. `SchemeOperator` in the benchmark script illustrates the pattern
for thirteen schemes, while `kalman_correction` and `run_flow` implement Sections 3 to 5.
