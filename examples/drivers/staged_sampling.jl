# ============================================================================
# Staged sampling: nonparametric exploration, then a parametric finish.
#
#   julia --project=<your env> staged_sampling.jl <config.toml>
#
# A custom driver whose edit is the RUN (step 4), not the model: stage 1 samples
# nonparametrically for `staging.explore_iters` iterations so the emitter count
# can settle (candidates switch on/off, annealing optional); stage 2 continues
# the SAME chain with `parametric = true`, which freezes the count wherever
# stage 1 left it (SP2T's parametric sweep updates only the emitters currently
# on) and spends the remaining iterations refining positions, MSD, and
# brightness. One chain, one result directory; the stage boundary is recorded
# in the effective parameters.
#
# TOML: everything the vanilla path reads, plus
#   [staging]
#   explore_iters = 20000   # default n_iters ÷ 4; must be < inference.n_iters
# ============================================================================

using SP2T
using SP2TExtra
using SP2TWorkflows

function run(toml_path::AbstractString; backend = nothing)
    # -- 1. Load ---------------------------------------------------------------
    prepared = prepare_inference_run(toml_path)
    cfg, camera = prepared.cfg, prepared.camera
    T = cfg.float_type

    backend = something(backend, String(config_get(cfg, "inference.backend", "gpu")))
    n_iters = Int(config_require(cfg, "inference.n_iters"))
    size_limit = Int(config_get(cfg, "inference.size_limit", 1000))
    batchsize = Int(config_get(cfg, "inference.batchsize", 1))
    explore_iters = Int(config_get(cfg, "staging.explore_iters", n_iters ÷ 4))
    0 < explore_iters < n_iters || error(
        "staging.explore_iters = $explore_iters must be in (0, n_iters = $n_iters).")

    # -- 2. Look before you run ------------------------------------------------
    inspect_inputs(prepared)
    check_chain_schedule(n_iters, size_limit)

    # -- 3. Build the SP2T model (all standard) ---------------------------------
    bin_b = prepared.prebinned ? 1 : batchsize
    frames = backend_array(backend,
        bin_b == 1 ? UInt16.(prepared.frames) : binframes(prepared.frames, bin_b))
    guess = bin_b == 1 ? prepared.guess : T.(bintracks(prepared.guess, bin_b))
    real_guess = prepared.guess_info.ntracks_found > 0 ? guess : nothing

    detector = build_detector(T, camera, prepared.darkcounts, frames, batchsize; backend)
    psf = build_psf(T, camera; dims = size(guess, 2))
    brightness = build_brightness(cfg, camera, psf)
    msd = build_msd(cfg, camera, batchsize; guess_tracks = real_guess)
    tracks = build_tracks(cfg, camera, guess; parametric = false, backend) # stage 1 explores the count
    annealing = build_annealing(cfg, explore_iters) # tempering ends inside stage 1

    # -- 4. Run, in two stages ---------------------------------------------------
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    chain = runMCMC(; tracks, msd, brightness, detector, psf,
        niters = explore_iters, sizelimit = size_limit, annealing, parametric = false)
    non_final = size(chain.samples[end].tracks, 3)
    @info "stage 1 (nonparametric) done at iteration $explore_iters; emitter count now $non_final -- freezing it."

    runMCMC!(; chain, tracks, msd, brightness, detector, psf,
        niters = n_iters - explore_iters, parametric = true)
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    # -- 5. Save -----------------------------------------------------------------
    config_used!(cfg, "staging.explore_iters", explore_iters)
    config_used!(cfg, "staging.frozen_emitter_count", non_final)
    save_dir = get_save_dir(cfg)
    mkpath(save_dir)
    save_chain_bundle(joinpath(save_dir, "chain_$(batchsize).jld2");
        chain, tracks, msd, brightness, detector, psf)
    run_diagnostics(; chain, tracks, msd, brightness,
        save_dir, filename = "diagnostics_$(batchsize).toml")
    save_run_provenance(save_dir, cfg; script = @__FILE__)

    println("saved to $save_dir")
    return (; save_dir, chain, tracks, msd, brightness, detector, psf)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: julia staged_sampling.jl <config.toml>")
    run(ARGS[1])
end
