# The vanilla inference path: a thin composition of the builders. Anything nonstandard
# belongs in a custom driver (copy examples/custom_driver.jl), not in here.

"""
    prepare_inference_run(toml_path; overrides = NamedTuple()) -> NamedTuple

Load and validate everything a run needs: `(cfg, camera, frames, guess, guess_info,
darkcounts, prebinned)`. With no `priors.tracks_guess_path`, a guess is synthesized
from the prior (uniform over the FOV, constant in time), using `tracking.dimensions`
and `inference.max_n_tracks`.
"""
function prepare_inference_run(toml_path::AbstractString; overrides = NamedTuple())
    cfg = load_config(toml_path; overrides = overrides)
    camera = load_camera(cfg)
    frames = load_frames(cfg)
    darkcounts = load_darkcounts(camera)
    guess, guess_info = load_track_guess(cfg; nframes = size(frames, 3), pixel_size = camera.pixel_size)
    if guess === nothing
        dims = Int(config_get(cfg, "tracking.dimensions", 2))
        ntracks = Int(config_get(cfg, "inference.max_n_tracks", 10))
        guess = synthesize_guess(cfg.float_type, camera, size(frames, 3), dims, ntracks)
        guess_info = (ntracks_found = 0, kept = Int[], coverage = Float64[])
    end
    validate_inputs(frames, guess, darkcounts, camera)
    return (cfg = cfg, camera = camera, frames = frames, guess = guess,
        guess_info = guess_info, darkcounts = darkcounts, prebinned = frames_prebinned(cfg))
end

"""
    infer_batch(prepared, batchsize; save_dir, backend, n_iters, size_limit, parametric,
                verbose = true)

One batchsize of the vanilla path: bin frames and guess (unless the frames came in
prebinned), build the SP2T model, run `runMCMC`, save the chain bundle, and run the
post-run diagnostics.
"""
function infer_batch(prepared, batchsize::Integer; save_dir::AbstractString,
    backend::AbstractString, n_iters::Integer, size_limit::Integer, parametric::Bool,
    verbose::Bool = true)

    cfg, camera = prepared.cfg, prepared.camera
    T = cfg.float_type

    # bin_b = 1 when the frames (and guess) are already stored binned; the detector and
    # the motion model still get the true batchsize (binomial likelihood, MSD scaling).
    bin_b = prepared.prebinned ? 1 : Int(batchsize)
    raw = bin_b == 1 ? UInt16.(prepared.frames) : binframes(prepared.frames, bin_b)
    frames = backend_array(backend, raw)
    guess = bin_b == 1 ? prepared.guess : T.(bintracks(prepared.guess, bin_b))

    detector = build_detector(T, camera, prepared.darkcounts, frames, Int(batchsize); backend = backend)
    psf = build_psf(T, camera; dims = size(guess, 2))
    brightness = build_brightness(cfg, camera, psf)
    # a synthesized guess carries no motion information to estimate D from
    real_guess = prepared.guess_info.ntracks_found > 0 ? guess : nothing
    msd = build_msd(cfg, camera, Int(batchsize); guess_tracks = real_guess)
    tracks = build_tracks(cfg, camera, guess; parametric = parametric, backend = backend)
    annealing = build_annealing(cfg, n_iters)

    chain = runMCMC(
        tracks = tracks,
        msd = msd,
        brightness = brightness,
        detector = detector,
        psf = psf,
        niters = n_iters,
        sizelimit = size_limit,
        annealing = annealing,
        parametric = parametric,
    )

    chain_path = joinpath(save_dir, "chain_$(batchsize).jld2")
    save_chain_bundle(chain_path; chain, tracks, msd, brightness, detector, psf)
    run_diagnostics(; chain, tracks, msd, brightness, save_dir = save_dir,
        filename = "diagnostics_$(batchsize).toml", label = "batchsize $batchsize",
        verbose = verbose)

    return (batchsize = Int(batchsize), chain = chain, chain_path = chain_path,
        tracks = tracks, msd = msd, brightness = brightness, detector = detector, psf = psf)
end

# The usual run sets scalar `inference.batchsize`; a batchsize sweep (one chain per
# entry) sets the array `inference.batchsizes` instead, which wins when both exist.
_batchsizes(cfg::RunConfig) =
    config_haskey(cfg, "inference.batchsizes") ?
    Int.(collect(config_require(cfg, "inference.batchsizes"))) :
    [Int(config_get(cfg, "inference.batchsize", 1))]

"""
    execute_inference(toml_path; overrides = NamedTuple(), backend = nothing,
                      script = nothing, verbose = true) -> NamedTuple

The vanilla TOML-in, chains-out inference run: prepare, inspect, run one chain at
`inference.batchsize` (or one per `inference.batchsizes` entry for a sweep), save
bundles + diagnostics + provenance. `backend`
overrides `inference.backend` ("gpu" by default); pass `script = @__FILE__` from a
wrapper script so the provenance copies it. Custom experiments should copy
examples/custom_driver.jl instead of extending this function.
"""
function execute_inference(toml_path::AbstractString = "inference.toml";
    overrides = NamedTuple(), backend::Union{Nothing,AbstractString} = nothing,
    script = nothing, verbose::Bool = true)

    prepared = prepare_inference_run(toml_path; overrides = overrides)
    cfg, camera = prepared.cfg, prepared.camera

    backend = something(backend, String(config_get(cfg, "inference.backend", "gpu")))
    n_iters = Int(config_require(cfg, "inference.n_iters"))
    size_limit = Int(config_get(cfg, "inference.size_limit", 1000))
    parametric = Bool(config_get(cfg, "inference.parametric", false))
    batchsizes = _batchsizes(cfg)
    isempty(batchsizes) && error("`inference.batchsizes` must contain at least one batchsize.")
    all(>(0), batchsizes) || error("All `inference.batchsizes` values must be positive.")
    prepared.prebinned && length(batchsizes) != 1 && error(
        "prebinned frames are stored at one batchsize; `inference.batchsizes` must have exactly one entry.")

    if verbose
        inspect_inputs(prepared)
        check_chain_schedule(n_iters, size_limit)
    end

    save_dir = get_save_dir(cfg)
    mkpath(save_dir)
    verbose && println("saving to $save_dir")
    copy_extra_artifacts(save_dir, cfg)

    results = [
        infer_batch(prepared, batchsize; save_dir = save_dir, backend = backend,
            n_iters = n_iters, size_limit = size_limit, parametric = parametric,
            verbose = verbose)
        for batchsize in batchsizes
    ]

    # Last, so the effective parameters include every default the builders read.
    provenance = save_run_provenance(save_dir, cfg; script = script)

    return (save_dir = save_dir, cfg = cfg, camera = camera, results = results,
        effective_parameters_path = provenance.parameters)
end

# ---------------------------------------------------------------------------
# continuation: run a saved result directory for more iterations, in place
# ---------------------------------------------------------------------------

const CHAIN_BUNDLE_KEYS = ("chain", "tracks", "msd", "brightness", "detector", "psf")

function load_chain_bundle(chain_path::AbstractString)
    isfile(chain_path) || error("Chain file not found: $chain_path")
    return jldopen(chain_path, "r") do file
        for key in CHAIN_BUNDLE_KEYS
            haskey(file, key) || error("Expected `$chain_path` to contain key `$key`.")
        end
        (chain = file["chain"], tracks = file["tracks"], msd = file["msd"],
            brightness = file["brightness"], detector = file["detector"], psf = file["psf"])
    end
end

# Make sure the chain's last saved sample sits exactly at `iteration`, extending it with
# the current state if the run stopped between save strides.
function ensure_chain_sampled_at!(state, iteration::Integer)
    chain = state.chain
    last_saved = chain.samples[end].iteration
    iteration < last_saved && error(
        "Cannot continue from iteration $iteration: the chain already has a sample at $last_saved.")
    iteration == last_saved && return chain
    SP2T.isfull(chain) && SP2T.shrink!(chain)
    llarray = SP2T.loglikelihoodaux(state.detector)
    SP2T.extend!(chain, state.tracks, state.msd, state.brightness, llarray,
        state.detector, state.psf, iteration, SP2T.temperature(chain, iteration))
    return chain
end

"""
    continue_inference(result_dir, n_additional_iters; parametric = nothing) -> NamedTuple

Continue a saved inference result directory in place: read its
`effective_parameters.toml`, load each `chain_<batchsize>.jld2`, run
`n_additional_iters` more iterations with `SP2T.runMCMC!`, overwrite the chain files,
and bump `inference.n_iters` in the saved parameters. `parametric = nothing` reuses the
saved value.
"""
function continue_inference(result_dir::AbstractString, n_additional_iters::Integer;
    parametric::Union{Bool,Nothing} = nothing)

    n_additional_iters > 0 || error("`n_additional_iters` must be positive.")
    save_dir = abspath(result_dir)
    isdir(save_dir) || error("Result directory not found: $save_dir")
    params_path = joinpath(save_dir, "effective_parameters.toml")
    isfile(params_path) || error("No effective_parameters.toml in $save_dir")

    cfg = load_config(params_path)
    previous_n_iters = Int(config_require(cfg, "inference.n_iters"))
    updated_n_iters = previous_n_iters + Int(n_additional_iters)
    continued_parametric = something(parametric, Bool(config_get(cfg, "inference.parametric", false)))
    batchsizes = _batchsizes(cfg)

    @info "Continuing inference" result_dir = save_dir previous_n_iters n_additional_iters parametric = continued_parametric

    results = map(batchsizes) do batchsize
        chain_path = joinpath(save_dir, "chain_$(batchsize).jld2")
        state = load_chain_bundle(chain_path)
        ensure_chain_sampled_at!(state, previous_n_iters)
        runMCMC!(
            chain = state.chain,
            tracks = state.tracks,
            msd = state.msd,
            brightness = state.brightness,
            detector = state.detector,
            psf = state.psf,
            niters = n_additional_iters,
            parametric = continued_parametric,
        )
        ensure_chain_sampled_at!(state, updated_n_iters)
        save_chain_bundle(chain_path; state...)
        run_diagnostics(; state.chain, state.tracks, state.msd, state.brightness,
            save_dir = save_dir, filename = "diagnostics_$(batchsize).toml",
            label = "batchsize $batchsize, continued")
        (batchsize = batchsize, chain_path = chain_path, state...)
    end

    updated = deepcopy(cfg.config)
    set_config_value!(updated, ("inference", "n_iters"), updated_n_iters)
    set_config_value!(updated, ("inference", "parametric"), continued_parametric)
    open(params_path, "w") do io
        TOML.print(io, toml_ready_value(updated))
    end

    return (save_dir = save_dir, results = results, previous_n_iters = previous_n_iters,
        n_iters = updated_n_iters, parametric = continued_parametric,
        effective_parameters_path = params_path)
end
