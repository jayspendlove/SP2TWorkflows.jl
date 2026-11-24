# Format-aware input loading. Experimental data goes straight from the instrument's own
# formats into a run: frames from JLD2 (key "frames"), TIFF stacks, or raw SPAD `.bin`
# recordings (file or directory, sparse or dense, with ROI cropping and read-time
# batching via SP2TExtra.readbin); the track guess from JLD2 (key "tracks") or a
# TrackMate `_Tracks.xml` export.

_islower_ext(path, exts...) = any(e -> endswith(lowercase(path), e), exts)

"""
    load_frames(cfg::RunConfig) -> frames::Array{UInt16,3}

Load the frames named by the required top-level `frames_path`. The format follows from
the path: `.jld2` (key "frames"), `.tif`/`.tiff`, or a `.bin` file / directory of `.bin`
files. `.bin` reading takes its options from the optional `[data]` table:

    bin_format     "sparse" (default) or "dense"
    bin_width      recorded frame width in pixels (default 512)
    bin_height     recorded frame height (default 512)
    read_batchsize binary frames summed per returned frame at read time (default 1).
                   A value > 1 marks the frames as prebinned: the detector still gets
                   the true batchsize, but no further binning happens in the driver.
    roi_origin     [x, y] or [x, y, frame]: first pixel / binary frame of the region
    roi_size       [w, h] or [w, h, nframes]: region size (defaults to the full frame
                   and the whole recording)
    threshold      counts above this are zeroed (hot-pixel guard; default off)

JLD2/TIFF frames are expected already cropped; `data.prebinned = true` declares them
pre-summed at the run's single batchsize.
"""
function load_frames(cfg::RunConfig)
    path = config_path(cfg, "frames_path"; required = true)
    if isdir(path) || _islower_ext(path, ".bin")
        roi_origin = config_get(cfg, "data.roi_origin", nothing)
        roi_size = config_get(cfg, "data.roi_size", nothing)
        threshold = config_get(cfg, "data.threshold", nothing)
        origin = roi_origin === nothing ? (1, 1, 1) :
                 length(roi_origin) == 2 ? (Int(roi_origin[1]), Int(roi_origin[2]), 1) :
                 (Int(roi_origin[1]), Int(roi_origin[2]), Int(roi_origin[3]))
        sz = roi_size === nothing ? nothing :
             length(roi_size) == 2 ? (Int(roi_size[1]), Int(roi_size[2])) :
             (Int(roi_size[1]), Int(roi_size[2]), Int(roi_size[3]))
        return readbin(path;
            format = Symbol(config_get(cfg, "data.bin_format", "sparse")),
            width = Int(config_get(cfg, "data.bin_width", 512)),
            height = Int(config_get(cfg, "data.bin_height", 512)),
            batchsize = Int(config_get(cfg, "data.read_batchsize", 1)),
            roiorigin = origin,
            roisize = sz,
            threshold = threshold === nothing ? typemax(Int) : Int(threshold),
        )
    elseif _islower_ext(path, ".jld2")
        return load_required_jld2(path, "frames")
    elseif _islower_ext(path, ".tif", ".tiff")
        frames, _metadata = readtiff(path)
        return frames
    end
    error("Unrecognized frames format: $path (expected .jld2, .tif/.tiff, .bin, or a directory of .bin files)")
end

frames_prebinned(cfg::RunConfig) =
    Int(config_get(cfg, "data.read_batchsize", 1)) > 1 ||
    Bool(config_get(cfg, "data.prebinned", false))

"""
    fillgaps!(x)

Replace NaN runs in a track array (frames × dims × tracks, or a single vector) with
linear interpolation between the surrounding detections; NaNs before the first / after
the last detection hold that detection's value. SP2T requires every guess track to be
NaN-free over all frames, so this runs on every TrackMate-derived guess.
"""
function fillgaps!(v::AbstractVector{<:AbstractFloat})
    idx = findall(!isnan, v)
    isempty(idx) && error("Track has no detections to interpolate from.")
    v[1:idx[1]-1] .= v[idx[1]]
    v[idx[end]+1:end] .= v[idx[end]]
    for (a, b) in zip(idx[1:end-1], idx[2:end])
        b - a == 1 && continue
        va, vb = v[a], v[b]
        for i in a+1:b-1
            v[i] = va + (vb - va) * (i - a) / (b - a)
        end
    end
    return v
end

function fillgaps!(x::AbstractArray{<:AbstractFloat,3})
    for k in axes(x, 3), d in axes(x, 2)
        fillgaps!(view(x, :, d, k))
    end
    return x
end

"""
    load_track_guess(path; nframes, dims = 2, batchsize = 1, min_coverage = 0.5,
                     origin_shift = (0.0, 0.0), float_type = Float64)
        -> (guess::Array{T,3}, info::NamedTuple)

Load an initial track guess as a dense `(nframes, dims, ntracks)` array in micrometers.

- `.jld2`: key "tracks", used as stored (must be NaN-free; a 3-column array is sliced
  to `dims` columns, and a 2-column array with `dims = 3` is padded with z = 0).
- TrackMate `.xml`: parsed with `SP2TExtra.xml2tracks` at `batchsize` (the temporal
  binning TrackMate ran at, in units of the frames being loaded), giving NaN-gapped
  tracks. Tracks covering less than `min_coverage` of the frames are dropped
  (TrackMate tracks are often fragmented -- bin coarser to get consistent tracks);
  survivors are made NaN-free with `fillgaps!`. A 2D export carries z = 0 on every
  detection, so `dims = 3` starts 3D inference from the 2D guess in the focal plane.

`origin_shift` (micrometers) is subtracted from x/y: when the frames are an ROI crop,
TrackMate's full-frame coordinates must be shifted into the ROI's frame, i.e.
`(roi_origin .- 1) .* pixel_size`.

`info` reports `ntracks_found`, the `kept` indices, and per-track `coverage` for
`inspect_inputs`.
"""
function load_track_guess(path::AbstractString; nframes::Integer, dims::Integer = 2,
    batchsize::Integer = 1, min_coverage::Real = 0.5,
    origin_shift::NTuple{2,<:Real} = (0.0, 0.0), float_type::Type{<:AbstractFloat} = Float64)

    dims in (2, 3) || error("`dims` must be 2 or 3, got $dims.")
    if _islower_ext(path, ".xml")
        raw = xml2tracks(String(path); batchsize = Int(batchsize), nframes = Int(nframes))
        tracks = raw[:, 1:dims, :]
        coverage = vec(mean(.!isnan.(view(tracks, :, 1, :)), dims = 1))
        kept = findall(>=(float(min_coverage)), coverage)
        isempty(kept) && error(
            "No TrackMate track in $path covers ≥ $(min_coverage) of the $nframes frames " *
            "(best: $(round(maximum(coverage), digits=3))). Bin to a coarser batchsize or lower `min_coverage`.")
        guess = tracks[:, :, kept]
        fillgaps!(guess)
    elseif _islower_ext(path, ".jld2")
        stored = load_required_jld2(path, "tracks")
        ndims(stored) == 3 || error("`tracks` in $path must be a 3D (frames × dims × tracks) array.")
        size(stored, 1) == nframes || error(
            "`tracks` in $path has $(size(stored, 1)) frames; expected $nframes.")
        if size(stored, 2) == 2 && dims == 3 # 2D guess, 3D inference: start in the focal plane
            stored = cat(stored, zeros(eltype(stored), size(stored, 1), 1, size(stored, 3)); dims = 2)
        end
        size(stored, 2) >= dims || error(
            "`tracks` in $path has $(size(stored, 2)) coordinates; $dims requested.")
        guess = float(stored[:, 1:dims, :])
        any(isnan, guess) && error("`tracks` in $path contains NaNs; SP2T requires NaN-free guesses.")
        coverage = ones(size(guess, 3))
        kept = collect(1:size(guess, 3))
    else
        error("Unrecognized track guess format: $path (expected .jld2 or TrackMate .xml)")
    end

    if origin_shift != (0.0, 0.0)
        guess[:, 1, :] .-= origin_shift[1]
        guess[:, 2, :] .-= origin_shift[2]
    end

    info = (ntracks_found = size(coverage, 1), kept = kept, coverage = coverage)
    return float_type.(guess), info
end

"""
    load_track_guess(cfg::RunConfig; nframes, pixel_size) -> (guess | nothing, info)

Config-driven form. `priors.tracks_guess_path` is optional: absent, returns `nothing`
and the vanilla driver synthesizes a guess from the prior. Reads
`tracking.dimensions` (2), `data.guess_batchsize` (1), `priors.guess_min_coverage`
(0.5), and shifts TrackMate coordinates by `data.roi_origin` when the frames are an
ROI crop.
"""
function load_track_guess(cfg::RunConfig; nframes::Integer, pixel_size::Real)
    path = config_path(cfg, "priors.tracks_guess_path")
    path === nothing &&
        return nothing, (ntracks_found = 0, kept = Int[], coverage = Float64[])

    roi_origin = config_get(cfg, "data.roi_origin", nothing)
    shift = roi_origin === nothing ? (0.0, 0.0) :
            (Float64(roi_origin[1] - 1) * pixel_size, Float64(roi_origin[2] - 1) * pixel_size)

    return load_track_guess(path;
        nframes = nframes,
        dims = Int(config_get(cfg, "tracking.dimensions", 2)),
        batchsize = Int(config_get(cfg, "data.guess_batchsize", 1)),
        min_coverage = Float64(config_get(cfg, "priors.guess_min_coverage", 0.5)),
        origin_shift = shift,
        float_type = cfg.float_type,
    )
end

"""
    estimate_diffusion(guess, dt) -> D̂ in um²/s

Crude lag-1 estimate of the diffusion coefficient from a `(frames × dims × tracks)`
track guess whose frame interval is `dt` seconds: the mean squared per-coordinate
increment over x and y (z is excluded -- it is often a zero pad), divided by `2 dt`.
Localization error inflates it and gap filling deflates it, so this is a seed for
`build_msd`, not a measurement; the posterior does the measuring.
"""
function estimate_diffusion(guess::AbstractArray{<:Real,3}, dt::Real)
    size(guess, 1) >= 2 || error("Cannot estimate a diffusion coefficient from a single-frame guess.")
    dt > 0 || error("`dt` must be positive.")
    s, n = 0.0, 0
    for k in axes(guess, 3), d in 1:min(2, size(guess, 2))
        x = view(guess, :, d, k)
        for i in 2:length(x)
            s += abs2(Float64(x[i]) - Float64(x[i-1]))
            n += 1
        end
    end
    D = s / n / (2dt)
    D > 0 || error("The track guess never moves, so no diffusion coefficient can be " *
                   "estimated from it; set priors.diffusion_coeff_guess explicitly.")
    return D
end

"""
    synthesize_guess(T, camera, nframes, dims, ntracks; rng = Random.default_rng())

A guess with no data behind it: each track one uniform-random position in the FOV,
constant over time (z starts at 0 for 3D). Used when no `tracks_guess_path` is given.
"""
function synthesize_guess(::Type{T}, camera::CameraParams, nframes::Integer,
    dims::Integer, ntracks::Integer; rng::AbstractRNG = Random.default_rng()) where {T<:AbstractFloat}
    fov = T.(camera.detector_size) .* camera.pixel_size
    guess = zeros(T, nframes, dims, ntracks)
    for k in 1:ntracks
        guess[:, 1, k] .= rand(rng, T) * fov[1]
        guess[:, 2, k] .= rand(rng, T) * fov[2]
    end
    return guess
end

"""
    validate_inputs(frames, guess, darkcounts, camera)

Shape/sanity checks before any sampling: frames 3D matching the detector size, guess
(frames × 2-or-3 × tracks) NaN-free on the same time base as the frames, darkcounts
matching the detector.
"""
function validate_inputs(frames, guess, darkcounts, camera::CameraParams)
    ndims(frames) == 3 || error("`frames` must be a 3D array (x, y, time).")
    (size(frames, 1), size(frames, 2)) == camera.detector_size || error(
        "`frames` size $(size(frames)[1:2]) does not match `camera.detector_size` $(camera.detector_size).")
    size(frames, 3) > 0 || error("`frames` must contain at least one frame.")

    ndims(guess) == 3 || error("track guess must be a 3D array (time, xy[z], particle).")
    size(guess, 2) in (2, 3) || error("track guess second dimension must be 2 or 3, got $(size(guess, 2)).")
    size(guess, 1) == size(frames, 3) || error(
        "track guess has $(size(guess, 1)) frames but the loaded frames have $(size(frames, 3)).")
    size(guess, 3) > 0 || error("track guess must contain at least one track.")
    any(isnan, guess) && error("track guess contains NaNs; SP2T requires NaN-free guesses.")

    size(darkcounts) == camera.detector_size || error(
        "darkcounts size $(size(darkcounts)) does not match `camera.detector_size` $(camera.detector_size).")
    return nothing
end
