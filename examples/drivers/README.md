# Driver shelf

Real custom drivers kept for reference and reuse. The rule: **copy, don't import** —
each file is self-contained (the `custom_driver.jl` sequence with its one experiment
baked in), so lifting one into a new experiment can never break an old one, and the
copy saved by `save_run_provenance` stays the complete record of its run.

When a driver written for an experiment turns out to be worth keeping (a pattern you'll
want again, not just that dataset's plumbing), strip the dataset-specific paths and add
it here.

| driver | what it demonstrates |
|---|---|
| [`staged_sampling.jl`](staged_sampling.jl) | editing the **run** (step 4): a nonparametric exploration stage to let the emitter count settle, then a parametric finish with the count frozen, in one chain via `runMCMC` + `runMCMC!` |

External examples (live with their data, not copied here):

- `crlb-paper/trypsin_aerolysin/inference.jl` — editing the **data loading** (step 1):
  picks one TrackMate track, cuts an explicit ROI/frame window out of a raw sparse
  `.bin` recording at read time, crops the darkcount map, and builds the guess from the
  TrackMate positions.
