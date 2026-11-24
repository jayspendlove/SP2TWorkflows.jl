# SP2TWorkflows

TOML-driven run orchestration for [SP2T.jl](https://github.com/LabPresse/SP2T.jl)
single-particle tracking: a toolkit of composable building blocks — config access,
model builders, provenance, diagnostics — plus a vanilla simulate/infer path assembled
from those same blocks. Data I/O (TIFF, raw SPAD `.bin`, TrackMate XML, frame/track
binning) comes from [SP2TExtra.jl](https://github.com/lanceXwq/SP2TExtra.jl).

The design goal is **reusability through drivers, not configuration through a
monolith**: when an experiment departs from vanilla SP2T usage (a non-standard PSF, a
different prior, extra moves via multiple dispatch — but also a different run structure
or saving scheme), you copy
[`examples/custom_driver.jl`](examples/custom_driver.jl), edit what differs, and keep
everything else — including provenance, which records the script itself alongside the
parameters. Drivers worth keeping around live in
[`examples/drivers/`](examples/drivers/).

## Quick start

```bash
julia --project=. -e 'using SP2TWorkflows; execute_inference("inference.toml")'
# or equivalently
julia --project=. examples/custom_driver.jl inference.toml
```

A minimal inference TOML (experimental SPAD data, straight from the instrument's `.bin`
files and a TrackMate export):

```toml
frames_path = "data/Enzyme3h/"            # .jld2, .tif/.tiff, .bin file or directory

[data]
roi_origin = [201, 151, 1]                # crop at read time (.bin only)
roi_size   = [64, 64]
guess_batchsize = 100                     # TrackMate ran on 100-frame-binned TIFFs

[camera]                                  # or: camera_params_path = "camera.toml"
numerical_aperture = 1.45
refractive_index = 1.515
wavelength = 0.57                         # um, emission
pixel_size = 0.1                          # um
period = 5e-5                             # s
detector_size = 64                        # pixels; scalar = square, or [nx, ny]
darkcounts = "darkcounts.jld2"            # or a scalar (photons / s / um^2)

[inference]
n_iters = 100000

[priors]
diffusion_coeff_guess = 0.5               # um^2 / s; omit to estimate it from the track guess
brightness_guess = 1e4                    # photons / s
tracks_guess_path = "tracks/Enzyme3h_Tracks.xml"

[saving]
output_dir = "results"
save_name = "enzyme3h_roi1"
```

Everything not listed is defaulted (see the schema below); **unknown keys are legal by
design**, so your driver can read its own knobs from the same file with
`config_get(cfg, "myexperiment.knob", default)`.

## The driver pattern

The vanilla path is literally this sequence; a custom driver copies it and edits
whatever the experiment needs. The model block (3) is the most common edit, but the run
itself (4 — e.g. staged sampling: nonparametric exploration, then a parametric finish)
and the saving (5 — e.g. dropping the per-run script/TOML copies when a sweep writes
thousands of result directories) are just as much yours:

```julia
using SP2T, SP2TExtra, SP2TWorkflows

prepared = prepare_inference_run("config.toml")      # 1. config + camera + data, validated
cfg, camera = prepared.cfg, prepared.camera
T = cfg.float_type

inspect_inputs(prepared)                             # 2. look before you run

detector   = build_detector(T, camera, prepared.darkcounts,           # 3. the model --
                 backend_array("gpu", UInt16.(prepared.frames)), 1;   #    swap any one
                 backend = "gpu")                                     #    builder for a
psf        = build_psf(T, camera; dims = 2)                           #    direct SP2T
brightness = build_brightness(cfg, camera, psf)                       #    constructor
msd        = build_msd(cfg, camera, 1)
tracks     = build_tracks(cfg, camera, prepared.guess; parametric = false, backend = "gpu")

chain = runMCMC(; tracks, msd, brightness, detector, psf,             # 4. run
    niters = 100_000, sizelimit = 1000,
    annealing = build_annealing(cfg, 100_000), parametric = false)

save_dir = get_save_dir(cfg); mkpath(save_dir)                        # 5. save it all
save_chain_bundle(joinpath(save_dir, "chain_1.jld2");
    chain, tracks, msd, brightness, detector, psf)
run_diagnostics(; chain, tracks, msd, brightness, save_dir)
save_run_provenance(save_dir, cfg; script = @__FILE__)
```

Extending the *model* (rather than swapping a builder) works through multiple dispatch
on types your driver owns — define a prior struct and add methods for
`SP2T.addΔlogprior₁!` / `SP2T.propose!` on `TrackChunk{T,A,<:YourPrior}`; SP2T stays
untouched and other runs are unaffected.

## TOML schema

Top-level: `FloatType` ("Float32" default | "Float64"), **`frames_path`** (required),
`camera_params_path` (when `[camera]` is not inline).

| table | key | default | notes |
|---|---|---|---|
| `[camera]` | `type` | `"spad"` | or `"emccd"` (then `offset`, `gain`, `variance` required) |
| | `numerical_aperture`, `refractive_index`, `wavelength`, `pixel_size`, `period`, `detector_size`, `darkcounts` | **required** | wavelength/pixel_size in um, period in s; `detector_size` scalar or `[nx, ny]`; `darkcounts` scalar (photons/s/um²) or JLD2 path (key `"darkcounts"`) |
| `[data]` | `bin_format`, `bin_width`, `bin_height` | `"sparse"`, 512, 512 | raw `.bin` reading |
| | `read_batchsize` | 1 | binary frames summed at read time; > 1 marks the frames prebinned |
| | `roi_origin`, `roi_size` | full frame | `[x, y(, frame)]` / `[w, h(, nframes)]`, `.bin` only |
| | `threshold` | off | zero counts above this (hot-pixel guard) |
| | `prebinned` | `false` | declare JLD2/TIFF frames pre-summed at the single batchsize |
| | `guess_batchsize` | 1 | temporal binning the TrackMate XML was tracked at |
| `[inference]` | `n_iters` | **required** | run length is always a deliberate choice |
| | `size_limit` | 1000 | saved-chain cap; see `check_chain_schedule` |
| | `parametric` | `false` | `true` fixes the emitter count at the guess count |
| | `max_n_tracks` | guess+3 or ×1.1 | candidate cap (nonparametric); 10 with no guess |
| | `batchsize` | 1 | binary frames summed per SPAD readout |
| | `batchsizes` | — | array alternative: a sweep, one chain per entry (vanilla path; SPAD only) |
| | `backend` | `"gpu"` | or `"cpu"` |
| | `annealing_T0`, `annealing_horizon`, `annealing_order` | off, `n_iters ÷ 5`, 2 | likelihood tempering via `SP2T.PolynomialAnnealing`; off unless `T0 > 1` |
| `[priors]` | `diffusion_coeff_guess` | estimated from the guess | um²/s → MSD guess `2·D·period·batchsize`; defaults to a lag-1 MSD estimate from the track guess (**required** when there is none) |
| | `brightness_guess` | **required** | photons/s from one emitter |
| | `msd_prior`, `msd_fixed` | `[2, 1e-5]`, `false` | InverseGamma; **inferred by default** |
| | `brightness_prior`, `brightness_proposal`, `brightness_fixed` | `[1, 1]`, `[10, 1]`, `false` | Gamma prior, Beta multiplicative-walk proposal (default ≈ ±10% steps; SP2T's own (1, 10) default jumps ~10× and freezes); **inferred by default** |
| | `track_prior_scale` | 10 | position-prior sd in pixels (frame-centered DNormal) |
| | `track_perturbation_size` | `pixel_size / 5` | MH step (um) — a starting point; tune it (below) |
| | `track_logonprob` | -10 | log prior probability of a candidate being on |
| | `tracks_guess_path` | none | `.jld2` (key `"tracks"`) or TrackMate `.xml`; absent → drawn from the prior |
| | `guess_min_coverage` | 0.5 | drop TrackMate tracks covering less than this fraction of frames |
| `[tracking]` | `dimensions` | 2 | 2 or 3; 3D uses `CircularGaussianLorentzian` automatically (a guess's column count wins) |
| `[saving]` | `output_dir`, `save_name` | **required** | results land in `<output_dir>/<date>_inf_<save_name>` |
| | `save_unique` | `true` | date-stamp + `_1`, `_2`… so reruns never clobber |
| | `also_save` | `[]` | extra files copied in from the frames directory |

`[simulation]` keys for `execute_simulation` are in that function's docstring.

**2D vs 3D**: give a 3-column guess (or set `tracking.dimensions = 3`) and everything —
PSF, priors, track state — follows. A 2D guess still works for 3D inference: with
`tracking.dimensions = 3`, a 2-column `.jld2` guess is padded with z = 0, and a
TrackMate export (which always carries z, 0 for 2D data) starts the 3D run in the focal
plane.

**TrackMate guesses**: SP2T requires every guess track to cover all frames NaN-free.
Fragmented tracks below `guess_min_coverage` are dropped, survivors are
gap-interpolated (`fillgaps!`), and `inspect_inputs` reports what was found, kept, and
filled — and warns when the guess lies outside the FOV (the classic symptom of a
forgotten `roi_origin` shift).

## Outputs and provenance

Each run directory contains:

- `chain_<batchsize>.jld2` — `chain`, `tracks`, `msd`, `brightness`, `detector`, `psf`
  (everything needed to analyze or `continue_inference` the run);
- `diagnostics_<batchsize>.toml` — the post-run report (below);
- **`effective_parameters.toml`** — every key the run actually read, *including
  defaults that fired* and resolved absolute paths, overlaid on the input config. This
  is the record to look back at: a short input TOML does not mean a short record. Any
  value read through `config_get`/`config_require` lands here automatically, custom
  drivers included, and the file is itself a valid config (it contains `[camera]`, so
  it also serves as a `camera_params_path`);
- a **copy of the driver script** — custom physics lives in the script, so the script
  is part of the parameters;
- `environment.txt` — date, host, Julia version, ARGS, and the git SHA (+ dirty flag)
  of SP2T, SP2TExtra, and SP2TWorkflows.

## Diagnostics

Pre-run:
- `inspect_inputs(prepared)` — what the config resolved to: frame statistics,
  darkcount map summary, guess coverage and FOV containment.
- `check_chain_schedule(n_iters, size_limit)` — warns when the chain won't end exactly
  full (SP2T halves and re-strides its storage as it fills).
- `tune_step_size("config.toml"; steps = [0.005, 0.01, 0.02, 0.04])` — short pilot
  chains sweeping `track_perturbation_size`, reporting pooled MH acceptance. SP2T uses
  a *fixed* step and only records acceptance counts, so this is how a production value
  gets chosen. Aim for ~0.25–0.45.

Post-run (`run_diagnostics`, called automatically by the vanilla path):
- acceptance ratios of every move (positions, identity swap, brightness, and the
  optional MSD-rescale and count–brightness moves);
- did-it-move checks on MSD and brightness (a stuck sampler is reported loudly);
- ESS (Geyer initial positive sequence) of MSD, brightness, and track-1 positions at
  probe frames; split-R̂ for stationarity.

## Continuing a run

```julia
continue_inference("results/2026-11-24_inf_enzyme3h_roi1", 50_000)  # more iterations, in place
```

Reads `effective_parameters.toml`, extends each `chain_<batchsize>.jld2` with
`SP2T.runMCMC!`, and bumps the recorded `n_iters`.

## Relationship to the old SP2TExtra fork

This package replaces the TOML workflow that lived in jayspendlove/SP2TExtra.jl
(`execute_spad_inference` + `SPADInferenceSpec`). Differences that matter when
migrating a config or script:

- functions drop the `spad_` prefix (`execute_inference`, `prepare_inference_run`);
  detector type is now `camera.type` ("spad"/"emccd");
- required keys shrank from ~17 to 7 (see the schema — priors/proposals/run-control now
  default, brightness and MSD are **inferred** unless `*_fixed = true`);
- `saving.chain_output_dir`/`save_location` → `saving.output_dir`;
  `priors.tracks_1bit_guess_path` → `priors.tracks_guess_path`;
  `all_inference_parameters.toml` → `effective_parameters.toml`;
- `PolyDecayAnnealing` is gone: SP2T's own `PolynomialAnnealing` now implements the
  corrected schedule, configured by the same `annealing_*` keys (chains saved by old
  runs with `PolyDecayAnnealing` embedded need the old fork checked out to load);
- `[camera]` may live inline in the run TOML; `camera_params_path` still works.
