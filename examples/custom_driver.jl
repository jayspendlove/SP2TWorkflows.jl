# ============================================================================
# Custom inference driver template.
#
#   julia --project=<this package or your own env> custom_driver.jl <config.toml>
#
# Copy this file next to your experiment, rename it, and edit what the experiment
# needs. The model block (step 3) is the most common edit, but every step is
# yours: the run itself (step 4 -- e.g. staged sampling, nonparametric exploration
# then a parametric finish) and the saving (step 5 -- e.g. skip the script/TOML
# copies when a sweep writes thousands of result directories) get edited almost
# as often. The philosophy: the TOML carries the standard knobs (and any keys you
# invent, read with `config_get` -- unknown keys are always legal); the SCRIPT
# carries the experiment's physics. Both are copied into every result directory
# by `save_run_provenance`, so a saved run always records exactly what produced it.
#
# The vanilla path (`execute_inference`) is this same sequence with nothing
# swapped out -- when your experiment stops being standard, start here instead of
# extending SP2TWorkflows. Real drivers worth keeping live in examples/drivers/.
# ============================================================================

using SP2T
using SP2TExtra # I/O + binning utilities (binframes, bintracks, readers)
using SP2TWorkflows

function run(toml_path::AbstractString; backend = nothing)
    # -- 1. Load the config and the inputs it names ---------------------------
    # prepare_inference_run = load_config + load_camera + load_frames +
    # load_track_guess + load_darkcounts + validation. Need to load something
    # differently (another file format, a custom guess)? Call those pieces
    # yourself and build the same NamedTuple.
    prepared = prepare_inference_run(toml_path)
    cfg, camera = prepared.cfg, prepared.camera
    T = cfg.float_type

    # Standard run-control knobs. config_get records the value used (default or
    # not) into the provenance; experiment-specific keys work the same way:
    #     myknob = config_get(cfg, "myexperiment.knob", 1.0)
    backend = something(backend, String(config_get(cfg, "inference.backend", "gpu")))
    n_iters = Int(config_require(cfg, "inference.n_iters"))
    size_limit = Int(config_get(cfg, "inference.size_limit", 1000))
    parametric = Bool(config_get(cfg, "inference.parametric", false))
    batchsize = Int(config_get(cfg, "inference.batchsize", 1)) # sweeps over several
    # batchsizes (`inference.batchsizes`, an array) are a vanilla-path feature;
    # a custom driver runs the one batchsize it is asked for.

    # -- 2. Look before you run ----------------------------------------------
    inspect_inputs(prepared)
    check_chain_schedule(n_iters, size_limit)

    # -- 3. Build the SP2T model ----------------------------------------------
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # THE MOST COMMONLY EDITED BLOCK. Each builder is independent; replace
    # exactly the one your experiment changes with a direct SP2T constructor (or
    # your own type + multiple dispatch on SP2T's update functions). Example:
    # beads on a piezo stage have a non-standard PSF, so build_psf is the one
    # line to swap. (Steps 4 and 5 are just as editable when the RUN or the
    # SAVING is what differs -- see examples/drivers/.)
    bin_b = prepared.prebinned ? 1 : batchsize
    frames = backend_array(backend,
        bin_b == 1 ? UInt16.(prepared.frames) : binframes(prepared.frames, bin_b))
    guess = bin_b == 1 ? prepared.guess : T.(bintracks(prepared.guess, bin_b))
    real_guess = prepared.guess_info.ntracks_found > 0 ? guess : nothing

    detector = build_detector(T, camera, prepared.darkcounts, frames, batchsize; backend)
    psf = build_psf(T, camera; dims = size(guess, 2))
    brightness = build_brightness(cfg, camera, psf)           # inferred by default
    msd = build_msd(cfg, camera, batchsize;                   # inferred by default;
        guess_tracks = real_guess)                            # D guess from the track if unset
    tracks = build_tracks(cfg, camera, guess; parametric, backend)
    annealing = build_annealing(cfg, n_iters)                 # off unless annealing_T0 > 1
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    # -- 4. Run ---------------------------------------------------------------
    chain = runMCMC(; tracks, msd, brightness, detector, psf,
        niters = n_iters, sizelimit = size_limit, annealing, parametric)

    # -- 5. Save: chains, diagnostics, provenance -----------------------------
    save_dir = get_save_dir(cfg)
    mkpath(save_dir)
    copy_extra_artifacts(save_dir, cfg)
    save_chain_bundle(joinpath(save_dir, "chain_$(batchsize).jld2");
        chain, tracks, msd, brightness, detector, psf)
    run_diagnostics(; chain, tracks, msd, brightness,
        save_dir, filename = "diagnostics_$(batchsize).toml")
    save_run_provenance(save_dir, cfg; script = @__FILE__)   # effective params + this script + env

    println("saved to $save_dir")
    return (; save_dir, chain, tracks, msd, brightness, detector, psf)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: julia custom_driver.jl <config.toml>")
    run(ARGS[1])
end
