# The vanilla simulation path: Brownian tracks (or loaded ones) rendered through the
# camera model into synthetic frames, saved with full provenance so the matching
# inference TOML can point straight at the output directory. Simulated studies are the
# secondary use case; this is a direct port of the old SPAD workflow onto the shared
# config/camera/provenance layers.

function initialize_tracks(::Type{T}, camera::CameraParams, nframes::Integer, dims::Integer,
    nparticles::Integer; init_width::Real = 10, init_bounds_pixels = nothing,
    rng::AbstractRNG = Random.default_rng()) where {T<:AbstractFloat}

    tracks = Array{T}(undef, nframes, dims, nparticles)
    if init_bounds_pixels !== nothing
        xmin, xmax, ymin, ymax = init_bounds_pixels
        bounds = ((T(xmin), T(xmax)), (T(ymin), T(ymax)))
        for i in 1:nparticles, d in 1:dims
            lo, hi = d <= 2 ? bounds[d] : (zero(T), zero(T))
            tracks[1, d, i] = (lo + rand(rng, T) * (hi - lo)) * camera.pixel_size
        end
    else
        @views rand!(rng, tracks[1, :, :])
        @views tracks[1, :, :] .*= T(init_width) * camera.pixel_size
        offset = (T.(camera.detector_size) .- T(init_width)) .* camera.pixel_size ./ 2
        for d in 1:min(dims, 2)
            @views tracks[1, d, :] .+= offset[d]
        end
    end
    return tracks
end

function simulate_tracks!(rng::AbstractRNG, tracks::Array{T,3}, nominal_msd::T) where {T<:AbstractFloat}
    @views Random.randn!(rng, tracks[2:end, :, :])
    @views tracks[2:end, :, :] .*= √nominal_msd
    cumsum!(tracks, tracks, dims = 1)
    return tracks
end

function shift_tracks_into_fov!(tracks, camera::CameraParams{T}) where {T}
    buffer = T(2) * camera.pixel_size
    for i in axes(tracks, 3)
        shifted = false
        for d in 1:min(size(tracks, 2), 2)
            minval = minimum(view(tracks, :, d, i))
            maxval = maximum(view(tracks, :, d, i))
            upper = camera.detector_size[d] * camera.pixel_size
            if minval < zero(T)
                tracks[:, d, i] .+= (-minval + buffer)
                shifted = true
            elseif maxval > upper
                tracks[:, d, i] .-= (maxval - upper + buffer)
                shifted = true
            end
        end
        shifted && @info "Shifted particle $i into the field of view"
    end
    return tracks
end

function check_tracks_in_fov(tracks, camera::CameraParams{T}; throw_out_of_bounds::Bool = true) where {T}
    for i in axes(tracks, 3), d in 1:min(size(tracks, 2), 2)
        upper = camera.detector_size[d] * camera.pixel_size
        if minimum(view(tracks, :, d, i)) < zero(T) || maximum(view(tracks, :, d, i)) > upper
            msg = "Track $i is out of bounds in dimension $d."
            throw_out_of_bounds ? error(msg * " Check simulation settings or input tracks.") : @warn msg
        end
    end
    return tracks
end

"""
    prepare_simulation_run(toml_path; overrides = NamedTuple()) -> NamedTuple

Load the config and build everything `execute_simulation` renders: the camera,
darkcounts, detector, PSF, ground-truth tracks (simulated Brownian motion, or loaded
from `simulation.tracks_path`), the nominal MSD, and the scaled brightness.

`[simulation]` keys: required `n_frames`, `diffusion_coefficient` (um^2/s),
`n_particles`, `brightness_per_sec`; optional `dimensions` (2), `n_realizations` (1),
`init_width` (10 px), `init_bounds_pixels` ([xmin, xmax, ymin, ymax]), `shift` (false /
true / [dx, dy] px), `random_seed`, `throw_out_of_bounds` (true), `tracks_path`.
"""
function prepare_simulation_run(toml_path::AbstractString; overrides = NamedTuple())
    cfg = load_config(toml_path; overrides = overrides)
    T = cfg.float_type
    camera = load_camera(cfg)
    darkcounts = load_darkcounts(camera)

    nframes = Int(config_require(cfg, "simulation.n_frames"))
    dims = Int(config_get(cfg, "simulation.dimensions", 2))
    nparticles = Int(config_require(cfg, "simulation.n_particles"))
    diffusion = Float64(config_require(cfg, "simulation.diffusion_coefficient"))
    brightness_per_sec = Float64(config_require(cfg, "simulation.brightness_per_sec"))
    diffusion >= 0 || error("`simulation.diffusion_coefficient` must be nonnegative.")
    brightness_per_sec > 0 || error("`simulation.brightness_per_sec` must be positive.")

    seed = config_get(cfg, "simulation.random_seed", nothing)
    seed = seed === false ? nothing : seed
    rng = seed === nothing ? Random.default_rng() : MersenneTwister(Int(seed))

    nominal_msd = T(2 * diffusion * camera.period)
    tracks_path = config_path(cfg, "simulation.tracks_path")
    tracks = if tracks_path === nothing
        t = initialize_tracks(T, camera, nframes, dims, nparticles;
            init_width = Float64(config_get(cfg, "simulation.init_width", 10)),
            init_bounds_pixels = config_get(cfg, "simulation.init_bounds_pixels", nothing),
            rng = rng)
        simulate_tracks!(rng, t, nominal_msd)
    else
        t = T.(load_required_jld2(tracks_path, "tracks"))
        size(t) == (nframes, dims, nparticles) || error(
            "`tracks` in $tracks_path has size $(size(t)); expected ($(nframes), $(dims), $(nparticles)).")
        t
    end

    shift = config_get(cfg, "simulation.shift", false)
    if shift === true
        shift_tracks_into_fov!(tracks, camera)
    elseif shift isa AbstractVector
        length(shift) == 2 || error("`simulation.shift` vector must have length 2 (detector pixels).")
        tracks[:, 1, :] .+= T(shift[1]) * camera.pixel_size
        tracks[:, 2, :] .+= T(shift[2]) * camera.pixel_size
    elseif shift !== false
        error("`simulation.shift` must be true, false, or a length-2 vector in detector pixels.")
    end
    check_tracks_in_fov(tracks, camera;
        throw_out_of_bounds = Bool(config_get(cfg, "simulation.throw_out_of_bounds", true)))

    readouts = zeros(UInt16, camera.detector_size..., nframes)
    detector = build_detector(T, camera, darkcounts, readouts, 1; backend = "cpu")
    psf = build_psf(T, camera; dims = dims)
    brightness = T(brightness_per_sec * camera.period * psf.A)

    return (cfg = cfg, camera = camera, darkcounts = darkcounts, detector = detector,
        psf = psf, tracks = tracks, nominal_msd = nominal_msd, brightness = brightness,
        rng = rng, seed = seed)
end

"""
    execute_simulation(toml_path; overrides = NamedTuple(), script = nothing) -> NamedTuple

The vanilla TOML-in, frames-out simulation: render the expected incident photons from
the ground-truth tracks and draw camera readouts, once per `simulation.n_realizations`.
The output directory holds `frames.jld2` (or `frames_<i>.jld2`), `groundtruth.jld2`
(tracks, msd, brightness), and the usual provenance set; its
`effective_parameters.toml` contains `[camera]`, so an inference TOML can use it as its
`camera_params_path`.
"""
function execute_simulation(toml_path::AbstractString = "simulation.toml";
    overrides = NamedTuple(), script = nothing)

    prepared = prepare_simulation_run(toml_path; overrides = overrides)
    cfg = prepared.cfg

    save_dir = get_save_dir(cfg; prefix = "sim")
    mkpath(save_dir)
    println("saving simulation to $save_dir")

    means = SP2T.getincident(prepared.tracks, prepared.brightness,
        prepared.detector.darkcounts, prepared.detector.pxbounds, prepared.psf)

    n_realizations = Int(config_get(cfg, "simulation.n_realizations", 1))
    n_realizations > 0 || error("`simulation.n_realizations` must be positive.")
    frames_paths = String[]
    for i in 1:n_realizations
        SP2T.simulate_readouts!(prepared.rng, prepared.detector, means)
        path = joinpath(save_dir, n_realizations == 1 ? "frames.jld2" : "frames_$(i).jld2")
        jldsave(path; frames = prepared.detector.readouts)
        push!(frames_paths, path)
    end

    tracks_path = joinpath(save_dir, "groundtruth.jld2")
    jldsave(tracks_path;
        tracks = prepared.tracks,
        msd = prepared.nominal_msd,
        brightness = prepared.brightness,
        float_type = float_type_name(cfg.float_type))

    provenance = save_run_provenance(save_dir, cfg; script = script)

    return (save_dir = save_dir, cfg = cfg, camera = prepared.camera,
        detector = prepared.detector, psf = prepared.psf, tracks = prepared.tracks,
        nominal_msd = prepared.nominal_msd, brightness = prepared.brightness,
        frames_path = frames_paths[1], frames_paths = frames_paths,
        tracks_path = tracks_path, effective_parameters_path = provenance.parameters,
        camera_params_path = provenance.parameters)
end
