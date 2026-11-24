# Builders: each one turns plain values (plus a CameraParams) into one SP2T model
# object. They are the public API a custom driver composes; each also has a
# config-reading method so the vanilla driver and custom drivers share defaults. To do
# something nonstandard, call SP2T's constructors directly in your driver instead of
# the one builder that doesn't fit -- nothing here is load-bearing.

"""
    backend_array(backend, x)

`Array(x)` for `"cpu"`, `CuArray(x)` for `"gpu"`.
"""
function backend_array(backend::AbstractString, x)
    b = lowercase(backend)
    b == "cpu" && return Array(x)
    b == "gpu" && return CuArray(x)
    error("Unsupported backend `$backend`. Use `cpu` or `gpu`.")
end

"""
    build_psf(T, camera; dims = 2)

`CircularGaussian` for 2D tracking, `CircularGaussianLorentzian` for 3D.
"""
function build_psf(::Type{T}, camera::CameraParams; dims::Integer = 2) where {T<:AbstractFloat}
    kwargs = (
        numerical_aperture = T(camera.numerical_aperture),
        refractive_index = T(camera.refractive_index),
        emission_wavelength = T(camera.wavelength),
        pixel_size = T(camera.pixel_size),
    )
    dims == 2 && return CircularGaussian{T}(; kwargs...)
    dims == 3 && return CircularGaussianLorentzian{T}(; kwargs...)
    error("`dims` must be 2 or 3, got $dims.")
end

"""
    build_detector(T, camera, darkcounts, frames, batchsize; backend = "gpu", cutoffs = (0, Inf))

`SPAD` or `EMCCD` according to `camera.type`. `frames` must already live where the run
computes (pass them through `backend_array`); `batchsize` is the number of binary
frames each SPAD readout sums (EMCCD has no batchsize and requires it to be 1).
"""
function build_detector(::Type{T}, camera::CameraParams, darkcounts, frames,
    batchsize::Integer; backend::AbstractString = "gpu", cutoffs::Tuple = (0, Inf)) where {T<:AbstractFloat}
    if camera.type === :spad
        return SPAD{T}(
            period = T(camera.period),
            pixel_size = T(camera.pixel_size),
            darkcounts = backend_array(backend, darkcounts),
            cutoffs = (T(cutoffs[1]), T(cutoffs[2])),
            readouts = frames,
            batchsize = batchsize,
        )
    elseif camera.type === :emccd
        batchsize == 1 || error("EMCCD detectors have no frame batching; use batchsizes = [1].")
        return EMCCD{T}(
            period = T(camera.period),
            pixel_size = T(camera.pixel_size),
            darkcounts = backend_array(backend, darkcounts),
            cutoffs = (T(cutoffs[1]), T(cutoffs[2])),
            readouts = frames,
            offset = camera.offset,
            gain = camera.gain,
            variance = camera.variance,
        )
    end
    error("Unsupported camera type $(camera.type).")
end

"""
    build_brightness(T, camera, psf; guess, prior = (1, 1), proposal = (10, 1), fixed = false)

`guess` is in expected photons per second from one emitter; the stored value is scaled
by `period * psf.A` to match SP2T's `addincident!` convention. Inferred by default.

The proposal is the Beta(a, b) of SP2T's multiplicative random walk (`x·ε` or `x/ε`,
`ε ~ Beta`): the default (10, 1) takes ~±10% steps. Note this deliberately differs from
`SP2T.Brightness`'s own constructor default (1, 10), whose ε ≈ 0.1 proposes ~10× jumps
that get rejected essentially always once the data constrains the brightness at all.
"""
function build_brightness(::Type{T}, camera::CameraParams, psf;
    guess::Real, prior = (1, 1), proposal = (10, 1), fixed::Bool = false) where {T<:AbstractFloat}
    return Brightness{T}(
        guess = T(guess * camera.period * psf.A),
        priorparams = (T(prior[1]), T(prior[2])),
        proposalparams = (T(proposal[1]), T(proposal[2])),
        fixed = fixed,
    )
end

build_brightness(cfg::RunConfig, camera::CameraParams, psf) = build_brightness(
    cfg.float_type, camera, psf;
    guess = Float64(config_require(cfg, "priors.brightness_guess")),
    prior = config_get(cfg, "priors.brightness_prior", [1, 1]),
    proposal = config_get(cfg, "priors.brightness_proposal", [10, 1]),
    fixed = Bool(config_get(cfg, "priors.brightness_fixed", false)),
)

"""
    build_msd(T, camera, batchsize; diffusion_coeff_guess, prior = (2, 1e-5), fixed = false, guess = nothing)

Per-coordinate mean squared displacement between consecutive (batched) frames. The
default guess is `2 * D * period * batchsize` from `diffusion_coeff_guess` (um^2/s);
pass `guess` (um^2) to set it directly. Inferred by default.
"""
function build_msd(::Type{T}, camera::CameraParams, batchsize::Integer;
    diffusion_coeff_guess::Union{Nothing,Real} = nothing, prior = (2, 1e-5),
    fixed::Bool = false, guess::Union{Nothing,Real} = nothing) where {T<:AbstractFloat}
    g = guess !== nothing ? guess :
        diffusion_coeff_guess !== nothing ? 2 * diffusion_coeff_guess * camera.period * batchsize :
        error("build_msd needs `diffusion_coeff_guess` or an explicit `guess`.")
    return MeanSquaredDisplacement{T}(
        guess = T(g),
        priorparams = (T(prior[1]), T(prior[2])),
        fixed = fixed,
    )
end

"""
    build_msd(cfg, camera, batchsize; guess_tracks = nothing)

Config-reading form. `priors.diffusion_coeff_guess` may be omitted when a real track
guess is passed as `guess_tracks` (at the run's batched time base): the guess is then
seeded by `estimate_diffusion` (lag-1 MSD of the guess), printed, and recorded in the
effective parameters. With neither, the key is required.
"""
function build_msd(cfg::RunConfig, camera::CameraParams, batchsize::Integer;
    guess_tracks::Union{Nothing,AbstractArray{<:Real,3}} = nothing)
    D = config_get(cfg, "priors.diffusion_coeff_guess", nothing)
    if D === nothing
        guess_tracks === nothing && error(
            "`priors.diffusion_coeff_guess` is required when there is no track guess to estimate it from.")
        D = estimate_diffusion(guess_tracks, camera.period * batchsize)
        @info "priors.diffusion_coeff_guess not set; using $(round(D, sigdigits = 3)) um²/s " *
              "estimated from the track guess (lag-1 MSD)."
        config_used!(cfg, "priors.diffusion_coeff_guess", D)
    end
    return build_msd(cfg.float_type, camera, batchsize;
        diffusion_coeff_guess = Float64(D),
        prior = config_get(cfg, "priors.msd_prior", [2, 1e-5]),
        fixed = Bool(config_get(cfg, "priors.msd_fixed", false)),
    )
end

"""
    build_tracks(T, camera, guess; max_ntracks, perturbation = camera.pixel_size / 5,
                 prior_scale = 10, logonprob = -10, backend = "gpu")

Track state from a dense `(frames, dims, nguesses)` guess. The position prior is an
isotropic `DNormal` centered on the detector (z centered at 0 for 3D) with standard
deviation `pixel_size * prior_scale`; `perturbation` is the Metropolis random-walk step
in micrometers (see `tune_step_size` for choosing it).
"""
function build_tracks(::Type{T}, camera::CameraParams, guess::AbstractArray{<:Real,3};
    max_ntracks::Integer, perturbation::Real = camera.pixel_size / 5,
    prior_scale::Real = 10, logonprob::Real = -10,
    backend::AbstractString = "gpu") where {T<:AbstractFloat}

    dims = size(guess, 2)
    dims in (2, 3) || error("track guess second dimension must be 2 or 3, got $dims.")
    center_xy = T.(camera.detector_size) .* T(camera.pixel_size) ./ 2
    center = dims == 2 ? T[center_xy[1], center_xy[2]] : T[center_xy[1], center_xy[2], 0]
    scale = fill(T(camera.pixel_size * prior_scale), dims)

    return Tracks{T}(
        guess = backend_array(backend, T.(guess)),
        prior = DNormal{T}(backend_array(backend, center), backend_array(backend, scale)),
        max_ntracks = max_ntracks,
        scaling = T(perturbation),
        logonprob = T(logonprob),
    )
end

"""
    build_tracks(cfg, camera, guess; parametric, backend)

Config-reading form. `inference.max_n_tracks` defaults to the number of guesses when
`parametric`, and to `max(nguesses + 3, ceil(1.1 * nguesses))` otherwise; a parametric
run always uses the guess count (a differing TOML value is ignored, with a warning).
The default `priors.track_perturbation_size` is `pixel_size / 5` -- a starting point,
not a tuned value -- and the value in force is always printed.
"""
function build_tracks(cfg::RunConfig, camera::CameraParams, guess::AbstractArray{<:Real,3};
    parametric::Bool, backend::AbstractString = "gpu")
    nguesses = size(guess, 3)
    default_max = parametric ? nguesses : max(nguesses + 3, ceil(Int, 1.1 * nguesses))
    max_ntracks = Int(config_get(cfg, "inference.max_n_tracks", default_max))
    if parametric && max_ntracks != nguesses
        @warn "parametric run: ignoring inference.max_n_tracks = $max_ntracks, using the $nguesses guess track(s)."
        max_ntracks = nguesses
        config_used!(cfg, "inference.max_n_tracks", max_ntracks)
    end
    perturbation = Float64(config_get(cfg, "priors.track_perturbation_size", camera.pixel_size / 5))
    @info "track random-walk step (priors.track_perturbation_size): $perturbation um " *
          "($(round(perturbation / camera.pixel_size, digits=3)) px)"
    return build_tracks(cfg.float_type, camera, guess;
        max_ntracks = max_ntracks,
        perturbation = perturbation,
        prior_scale = Float64(config_get(cfg, "priors.track_prior_scale", 10)),
        logonprob = Float64(config_get(cfg, "priors.track_logonprob", -10)),
        backend = backend,
    )
end

"""
    build_annealing(T; T0 = 1, horizon = nothing, order = 2, n_iters)

A likelihood-tempering schedule for `SP2T.runMCMC`'s `annealing` keyword, or `nothing`
(constant temperature 1) when `T0 <= 1`. The schedule is SP2T's own
`PolynomialAnnealing`: temperature `1 + (T0 - 1)(1 - i/horizon)^order` until `horizon`,
exactly 1 after. The horizon defaults to `n_iters ÷ 5` and must stay within
`n_iters ÷ 4`, so every tempered sample falls inside the standard burn-in quarter.
Rule of thumb for `T0`: about the per-frame signal photon count, so the tempered
per-frame log-likelihood starts out O(1).
"""
function build_annealing(::Type{T}; T0::Real = 1, horizon::Union{Nothing,Integer} = nothing,
    order::Integer = 2, n_iters::Integer) where {T<:AbstractFloat}
    T0 > 1 || return nothing
    h = something(horizon, n_iters ÷ 5)
    0 < h <= n_iters ÷ 4 || error(
        "annealing horizon = $h must be in (0, n_iters ÷ 4] = (0, $(n_iters ÷ 4)] so every " *
        "tempered sample falls inside the standard burn-in quarter.")
    order >= 1 || error("annealing order must be ≥ 1, got $order.")
    return PolynomialAnnealing{T}(T(T0), T(h), Int(order))
end

build_annealing(cfg::RunConfig, n_iters::Integer) = build_annealing(cfg.float_type;
    T0 = Float64(config_get(cfg, "inference.annealing_T0", 1.0)),
    horizon = (h = config_get(cfg, "inference.annealing_horizon", nothing);
               h === nothing ? nothing : Int(h)),
    order = Int(config_get(cfg, "inference.annealing_order", 2)),
    n_iters = n_iters,
)
