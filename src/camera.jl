# Camera description: the physical parameters every run needs, detector-type aware.
# The `[camera]` table lives inline in the run TOML, or in a separate file named by a
# top-level `camera_params_path` (a saved effective_parameters.toml works, since it
# contains `[camera]`).

Base.@kwdef struct CameraParams{T<:AbstractFloat}
    type::Symbol = :spad # :spad or :emccd
    numerical_aperture::T
    refractive_index::T
    wavelength::T # emission wavelength, micrometers
    pixel_size::T # micrometers
    period::T # frame period, seconds
    detector_size::NTuple{2,Int} # pixels; a scalar TOML value means square
    darkcounts::Union{T,String} # expected photons / s / um^2, or absolute path to a JLD2 with key "darkcounts"
    # EMCCD-only calibration (NaN for SPAD)
    offset::T = T(NaN)
    gain::T = T(NaN)
    variance::T = T(NaN)
end

_cam_require(table::AbstractDict, key::AbstractString) =
    haskey(table, key) ? table[key] : error("Missing required `[camera]` key: $key")

function parse_camera(::Type{T}, table::AbstractDict, base_dir::AbstractString) where {T<:AbstractFloat}
    type = Symbol(lowercase(string(get(table, "type", "spad"))))
    type in (:spad, :emccd) || error("`camera.type` must be \"spad\" or \"emccd\", got \"$type\".")

    raw_size = _cam_require(table, "detector_size")
    detector_size = raw_size isa AbstractVector ? (Int(raw_size[1]), Int(raw_size[2])) :
                    (Int(raw_size), Int(raw_size))

    raw_dark = _cam_require(table, "darkcounts")
    darkcounts = raw_dark isa Number ? T(raw_dark) : resolve_path(String(raw_dark), base_dir)

    emccd_field(key) = type === :emccd ? T(_cam_require(table, key)) : T(get(table, key, NaN))

    return CameraParams{T}(
        type = type,
        numerical_aperture = T(_cam_require(table, "numerical_aperture")),
        refractive_index = T(_cam_require(table, "refractive_index")),
        wavelength = T(_cam_require(table, "wavelength")),
        pixel_size = T(_cam_require(table, "pixel_size")),
        period = T(_cam_require(table, "period")),
        detector_size = detector_size,
        darkcounts = darkcounts,
        offset = emccd_field("offset"),
        gain = emccd_field("gain"),
        variance = emccd_field("variance"),
    )
end

function validate_camera(camera::CameraParams)
    for (label, v) in (
        ("numerical_aperture", camera.numerical_aperture),
        ("refractive_index", camera.refractive_index),
        ("wavelength", camera.wavelength),
        ("pixel_size", camera.pixel_size),
        ("period", camera.period),
    )
        v > 0 || error("`camera.$label` must be positive, got $v.")
    end
    all(>(0), camera.detector_size) || error("`camera.detector_size` must be positive, got $(camera.detector_size).")
    if camera.darkcounts isa Number
        camera.darkcounts >= 0 || error("scalar `camera.darkcounts` must be nonnegative, got $(camera.darkcounts).")
    else
        isfile(camera.darkcounts) || error("`camera.darkcounts` file not found: $(camera.darkcounts)")
    end
    if camera.type === :emccd
        for (label, v) in (("offset", camera.offset), ("gain", camera.gain), ("variance", camera.variance))
            isfinite(v) || error("`camera.$label` is required (and must be finite) for an EMCCD camera.")
        end
    end
    return camera
end

"""
    load_camera(cfg::RunConfig) -> CameraParams

Read `[camera]` from the run TOML, or from the file named by a top-level
`camera_params_path`. Either way, the full camera table (with the darkcounts path
resolved to an absolute path) is recorded into the effective parameters, so a saved run
is always self-contained.
"""
function load_camera(cfg::RunConfig)
    if config_haskey(cfg, "camera")
        table = config_require(cfg, "camera")
        base_dir = cfg.toml_dir
    else
        path = config_path(cfg, "camera_params_path"; required = true)
        isfile(path) || error("`camera_params_path` file not found: $path")
        camera_toml = TOML.parsefile(path)
        haskey(camera_toml, "camera") || error("No `[camera]` table in $path")
        table = camera_toml["camera"]
        base_dir = dirname(path)
    end
    camera = validate_camera(parse_camera(cfg.float_type, table, base_dir))

    # Record the materialized camera table (resolved darkcounts path included) so
    # effective_parameters.toml is usable as a camera_params_path itself.
    recorded = Dict{String,Any}(string(k) => v for (k, v) in table)
    recorded["darkcounts"] = camera.darkcounts isa Number ? table["darkcounts"] : camera.darkcounts
    recorded["type"] = string(camera.type)
    config_used!(cfg, "camera", recorded)

    return camera
end

"""
    load_darkcounts(camera::CameraParams{T}) -> Matrix{T}

The expected dark counts per pixel per frame. A scalar `camera.darkcounts` (photons /
s / um^2) is scaled by `period * pixel_size^2` and filled across the detector; a path
loads key "darkcounts" from a JLD2 file and checks its size against the detector.
"""
function load_darkcounts(camera::CameraParams{T}) where {T<:AbstractFloat}
    if camera.darkcounts isa Number
        fill_val = camera.darkcounts * camera.period * camera.pixel_size^2
        return fill(T(fill_val), camera.detector_size...)
    end
    darkcounts = T.(load_required_jld2(camera.darkcounts, "darkcounts"))
    size(darkcounts) == camera.detector_size || error(
        "darkcounts size $(size(darkcounts)) does not match `camera.detector_size` $(camera.detector_size).")
    return darkcounts
end

function load_required_jld2(path::AbstractString, key::AbstractString)
    isfile(path) || error("JLD2 file not found: $path")
    jldopen(path, "r") do file
        haskey(file, key) || error("Expected JLD2 file `$path` to contain key `$key`.")
    end
    return load(path, key)
end
