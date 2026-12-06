# COPRA Flow: Trace-Conditioned Flow Refinement for Robust Ultrafast Pulse Retrieval

COPRA Flow reconstructs ultrafast laser pulses from transient-grating
frequency-resolved optical gating (TG-FROG) measurements. It starts with a
complex electric field retrieved by COPRA, then uses a learned flow model to
refine the field, guided by the measured trace.

This repository includes everything needed to generate synthetic training
data, train the model, and reconstruct pulses from new measurements.

**Downloads:** [trained model](https://huggingface.co/atal-narayan/copra-flow)
and [training dataset](https://huggingface.co/datasets/atal-narayan/copra-flow-tg-frog)
are available on Hugging Face. See the [download guide](docs/downloads.md)
for versioned downloads, checksums, and dataset extraction.

Citable `v0.2` releases:

| Resource | DOI |
| --- | --- |
| Code archive | [10.5281/zenodo.24445042](https://doi.org/10.5281/zenodo.24445042) |
| Model checkpoint | [10.57967/hf/11789](https://doi.org/10.57967/hf/11789) |
| Synthetic dataset | [10.57967/hf/11790](https://doi.org/10.57967/hf/11790) |

## Pulse evolution

Watch COPRA Flow refine representative synthetic pulses. The left panels show
amplitude and the right panels show phase; dashed curves show the target pulse.
The animation parameter `t` is flow time.

Phase is hidden below **5% of each curve's peak amplitude**, recalculated
at each frame to suppress unstable phase in low-amplitude regions.

**Gaussian and double pulses**

[![COPRA Flow evolution for Gaussian and double pulses](assets/videos/featured/gaussian-pulses.gif)](assets/videos/featured/gaussian-pulses.mp4)

[Full-resolution MP4](assets/videos/featured/gaussian-pulses.mp4)

**SPM, pulse train, and biexponential pulses**

[![COPRA Flow evolution for SPM, pulse train, and biexponential pulses](assets/videos/featured/non-gaussian-pulses.gif)](assets/videos/featured/non-gaussian-pulses.mp4)

[Full-resolution MP4](assets/videos/featured/non-gaussian-pulses.mp4)

[Browse all video assets](assets/videos/README.md).

## Getting started

Use Python 3.10–3.12; Python 3.12 is recommended. Install with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/Quantum-Light-Matter-Cooperative-QLMC/copra-flow.git
cd copra-flow
uv sync --locked
uv run copra-flow --help
```

The installation includes PyTorch and the `pypret` physics library. CPU and
Apple Silicon are supported out of the box. For an NVIDIA GPU, follow the
[CUDA setup instructions](docs/training.md#reference-training) first.

## Reconstruct a pulse

You need a trained checkpoint and a TG-FROG measurement. The training dataset
is not needed for inference. Install the Hugging Face CLI and download the
checkpoint:

```bash
uv tool install huggingface_hub
hf download atal-narayan/copra-flow copra-flow.pt --revision v0.2 --local-dir checkpoints
```

Start with a synthetic measurement:

```bash
uv run copra-flow example --out data/example.npz
uv run copra-flow infer --checkpoint checkpoints/copra-flow.pt \
  --input data/example.npz --out-dir runs/example
```

The command runs COPRA followed by 64 flow refinement steps. It saves:

- `prediction.npz`: the initial and refined complex fields, measured and
  reconstructed traces, and physical axes.
- `metrics.json`: trace agreement metrics and run settings.

For an experimental measurement in wavelength-delay text format, prepare it
first, then run inference:

```bash
uv run copra-flow prepare --input measurement.txt --out data/prepared.npz
uv run copra-flow infer --checkpoint checkpoints/copra-flow.pt \
  --input data/prepared.npz --out-dir runs/measurement
```

No ground-truth pulse is required. Inputs use a 256-point temporal grid with
2.5 fs spacing. See [measurement formats](docs/data_format.md) for the required
text and NPZ layouts, and the [inference guide](docs/inference.md) for options
such as refining an existing COPRA field.

## Train your own model

Download and extract the dataset (approximately 3.8 GB):

```bash
hf download atal-narayan/copra-flow-tg-frog --repo-type dataset \
  --revision v0.2 --local-dir data/flow_matching_10k
python data/flow_matching_10k/extract.py
```

Alternatively, generate it yourself:

```bash
uv run copra-flow generate --out-dir data/flow_matching_10k --workers 4
```

The default dataset contains 10,000 pulses from 17 pulse families, with 30
reconstruction candidates per pulse. Generation uses 1% trace noise and 400
COPRA iterations per pulse, so allow time for it to finish. You can rerun the
same command to resume interrupted generation.

Train using the supplied split of 9,000 training pulses and 1,000 validation
pulses:

```bash
uv run copra-flow train --data-dir data/flow_matching_10k \
  --split-file reproduction/selections/synthetic_split.json \
  --out-dir runs/copra-flow --amp
```

Training defaults to 50 epochs, a batch size of 64, and the AdamW optimizer
with a learning rate of 0.0003. Mixed precision is used on CUDA; CPU and Apple
MPS use full precision. Each run saves its settings, training history, and
`checkpoints/best.pt` and `checkpoints/last.pt` inside the output directory.
Use `best.pt` for inference.

The [training guide](docs/training.md) covers smaller runs, custom datasets,
and configuration options. Use a new output directory when changing dataset
generation settings or starting another training run.

## Evaluate the model

To evaluate the model on the synthetic validation set:

```bash
uv run python reproduction/synthetic_benchmark.py \
  --checkpoint checkpoints/copra-flow.pt --data-dir data/flow_matching_10k \
  --out-dir runs/benchmark
```

The benchmark evaluates the fixed 1,000-pulse validation set, saves predictions,
and calculates pulse and trace metrics. The table below lists the results
presented in the paper.

| Method | Mean pulse MAE ↓ | Mean trace SSIM ↑ |
| --- | ---: | ---: |
| COPRA | 0.4685 | 0.9709 |
| PnP-COPRA | 0.4107 | 0.9462 |
| COPRA + direct Hann | 0.3345 | 0.8207 |
| COPRA Flow | 0.0674 | 0.9103 |

These results use the validation partition that selected the checkpoint.
PnP-COPRA uses in-loop Hann smoothing with a 1% relative trace-SSIM
backtracking tolerance, selected on a fixed 50-pulse pilot. Its benchmark
runner and saved results are described in the [PnP-COPRA guide](docs/pnp_copra.md).
See [paper results and evaluation](docs/reproducibility.md) for the experimental
results and metric definitions.

## Adapt to a new measurement without retraining

COPRA Flow is trained on TG-FROG, yet the same frozen network can be extended to measurement
schemes beyond its training distribution: SHG- and PG-FROG, interferometric FROG, time-domain
ptychography, MIIPS and chirp scans. The extension requires neither retraining nor new
training data, and is confined entirely to the sampler.

The flow transports a point $x_s = (1-s)\,x_0 + s\,x_1$ from the COPRA field $x_0$ to the
clean pulse $x_1$, with a velocity governed by a single quantity, the running estimate of
the clean pulse:

```math
v(x_s, s, T) = \frac{\hat E - x_s}{1-s}, \qquad \hat E = \mathbb{E}\left[\,x_1 \mid x_s, T\,\right].
```

For a measurement $m$ with forward model $\mathcal{A}_m$ and noise $\sigma$, Bayes' rule
factorizes the distribution of the clean pulse into what the network has learned and what
has been measured:

```math
p(x_1 \mid x_s, T, m) \;\propto\; p(x_1 \mid x_s)\,
\exp\!\left( -\frac{\lVert T - \mu\,\mathcal{A}_m(x_1) \rVert^2}{2\sigma^2} \right).
```

The measurement enters through the second factor alone. Approximating the first factor as a
Gaussian centered on the measurement-free estimate
$\hat E_{\mathrm{prior}} = x_s + (1-s)\,v_{\mathrm{prior}}$ with spread
$\Sigma_s = \sigma_0^2 (1-s)^2 I$, and linearizing $\mathcal{A}_m$ about that estimate with
Jacobian $J_m$, yields a Kalman update of the estimate and, with it, the adapted velocity:

```math
v_m(x_s, s, T) \;\approx\; v_{\mathrm{prior}}(x_s, s) \;+\; \frac{1}{1-s}\,
\Sigma_s J_m^{H} \left( J_m \Sigma_s J_m^{H} + \sigma^2 I \right)^{-1}
\left[\, T - \mu\,\mathcal{A}_m(\hat E_{\mathrm{prior}}) \,\right].
```

A new measurement scheme is thereby accommodated through $\mathcal{A}_m$ alone. The system
is solved matrix-free by conjugate gradients, leveraging automatic differentiation of the
forward model for the products with $J_m$.

Since the network is conditioned on a TG trace, the prior velocity is not directly
accessible. It is, however, exactly the trained velocity averaged over the TG traces that
are plausible for the current point:

```math
v_{\mathrm{prior}}(x_s, s) = \mathbb{E}_{\,T_{\mathrm{TG}} \sim p(T_{\mathrm{TG}} \mid x_s)}
\left[\, v_\theta(x_s, s, T_{\mathrm{TG}}) \,\right].
```

We estimate this average in two ways: recursively, by conditioning the network on the TG
trace of its own estimate at fixed $x_s$ and $s$,

```math
\hat E^{(k+1)} = x_s + (1-s)\, v_\theta\!\left( x_s,\, s,\; \mathcal{A}_{\mathrm{TG}}(\hat E^{(k)}) + \eta \right),
\qquad \hat E^{(0)} = x_s ,
```

or empirically, by averaging over real TG traces of neighboring training pulses (a data
bank). In both cases, the new measurement informs the sampler exclusively through the
correction term.

The approach is corroborated on twelve simulated schemes unseen during training, using 250
held-out validation pulses and a single trust setting per scheme, calibrated on separate
training pulses:

| Mean pulse MAE over twelve new schemes ↓ | |
| --- | ---: |
| COPRA | 0.356 |
| Best classical algorithm per scheme | 0.342 |
| Frozen network, new trace fed as if it were TG | 0.237 |
| Prior velocity only | 0.090 |
| **Adapted flow** (recursion and data bank) | **0.073** |
| Native COPRA Flow on TG-FROG, same pulses | 0.075 |

```bash
uv run python reproduction/flow_adaptation_benchmark.py
```

The [adaptation guide](docs/flow_adaptation.md) details the full derivation, the per-scheme
results, the settings, and the requirements for extending the method to a measurement of
your own. These results are derived from simulated traces; validation on experimental traces
of the new schemes remains to be carried out.

## Where to find things

- [Source code](src/pnp_copra): dataset generation, retrieval, training, and inference.
- [Configurations](configs): settings for generation, training, and inference.
- [Benchmarks](reproduction): evaluation scripts, fixed splits, and reference results.
- [Adaptation to new measurements](docs/flow_adaptation.md): retraining-free extension of the frozen model to other measurement schemes.
- [Documentation](docs): input formats, usage guides, and scientific conventions.
- [Tests](tests): run with `uv run pytest -q`.

## License and citation

The code is available under the [MIT license](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for bundled dependencies.
The [model weights](https://huggingface.co/atal-narayan/copra-flow) use MIT;
the [synthetic dataset](https://huggingface.co/datasets/atal-narayan/copra-flow-tg-frog)
uses CC BY 4.0. Citation metadata is available in [CITATION.cff](CITATION.cff).
