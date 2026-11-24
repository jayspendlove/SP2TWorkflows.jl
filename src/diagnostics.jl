# Standard pre- and post-run checks. Pre-run: look at what the TOML resolved to before
# committing GPU hours (inspect_inputs), check the chain fill schedule, and tune the
# Metropolis step size. Post-run: acceptance ratios, did-it-move checks, ESS, and a
# simple split-R̂, printed and written next to the chains.
#
# On step size: SP2T uses a fixed, user-supplied random-walk scale
# (`Tracks.scaling`; scalar or per-frame array) and only RECORDS acceptance counts --
# `tracks.proposals.counter` (identity swaps in column 1, position updates in column 2),
# `msd.counter` (the optional rescaling move), `brightness.counter`, and
# `tracks.nemitters.counter` (the optional joint count-brightness move). There is no
# adaptation, so the default (pixel_size / 5) is a starting point and `tune_step_size`
# is how a production value gets chosen.

# ---------------------------------------------------------------------------
# chain fill schedule (ported from the SP2TExtra fork's preprocess.jl)
# ---------------------------------------------------------------------------

"""
    calculate_optimal_iterations(sizelimit, min_iters)

The smallest `n_iters >= min_iters` that leaves the saved chain exactly full: a full
chain needs `n_iters == (sizelimit - 1) * 2^k` under SP2T's halve-and-stride storage.
"""
function calculate_optimal_iterations(sizelimit::Int, min_iters::Int)
    min_iters >= sizelimit - 1 ||
        error("min_iters must be at least sizelimit - 1 ($(sizelimit - 1)) to allow one fill cycle.")
    k = 1
    while k <= 40
        total = (sizelimit - 1) * 2^k
        total >= min_iters && return total
        k += 1
    end
    error("No suitable total iterations found (min_iters too large).")
end

"""
    final_chain_length(sizelimit, niters)

Replay SP2T's halve-and-stride bookkeeping: how many samples the chain holds after
`niters` iterations with storage capped at `sizelimit`.
"""
function final_chain_length(sizelimit::Int, niters::Int)
    sizelimit >= 1 || error("sizelimit must be >= 1")
    niters >= 0 || error("niters must be >= 0")
    chain_len = 1
    iter = 0
    prev_diff = 1
    while true
        stride = chain_len == 1 ? 1 : prev_diff * (chain_len == sizelimit ? 2 : 1)
        remainder = iter % stride
        next_iter = remainder == 0 ? iter + stride : iter + (stride - remainder)
        next_iter > niters && break
        iter = next_iter
        if chain_len == sizelimit
            chain_len = ceil(Int, chain_len / 2) + 1
        else
            chain_len += 1
        end
        prev_diff = stride
    end
    return chain_len
end

"""
    check_chain_schedule(n_iters, size_limit; io = stdout)

Warn when `n_iters` will not leave the saved chain exactly full (a mid-fill chain holds
fewer samples with an uneven stride, wasting sampling effort), and suggest the nearest
chain-filling value.
"""
function check_chain_schedule(n_iters::Integer, size_limit::Integer; io = stdout)
    len = final_chain_length(Int(size_limit), Int(n_iters))
    if len != size_limit
        suggested = try
            calculate_optimal_iterations(Int(size_limit), Int(n_iters))
        catch
            nothing
        end
        @warn "n_iters = $n_iters leaves the chain at $len / $size_limit samples (not full)." *
              (suggested === nothing ? "" : " Nearest chain-filling value at or above it: $suggested.")
    else
        @printf(io, "chain schedule: %d samples, full (n_iters = %d = %d × 2^%d)\n",
            len, n_iters, size_limit - 1, round(Int, log2(n_iters / (size_limit - 1))))
    end
    return len
end

# ---------------------------------------------------------------------------
# pre-run input inspection
# ---------------------------------------------------------------------------

"""
    inspect_inputs(prepared; io = stdout)

Human-readable report of everything the config resolved to, printed before any
sampling: the camera/detector, the frames (shape and photon statistics), the darkcount
map, and the track guess (how many TrackMate trajectories were found and kept, their
coverage, and whether the guess actually lies inside the field of view -- the loudest
available alarm for a forgotten ROI shift or swapped axes).
"""
function inspect_inputs(prepared; io = stdout)
    camera, frames, darkcounts = prepared.camera, prepared.frames, prepared.darkcounts
    fov = camera.detector_size .* camera.pixel_size

    println(io, "─"^72)
    println(io, "inputs for ", prepared.cfg.toml_path)
    @printf(io, "  camera:     %s, %d × %d px, %.3g um/px (FOV %.3g × %.3g um), period %.3g s\n",
        camera.type, camera.detector_size[1], camera.detector_size[2], camera.pixel_size,
        fov[1], fov[2], camera.period)

    nframes = size(frames, 3)
    total = Float64(sum(frames))
    @printf(io, "  frames:     %d × %d × %d %s, %.3g counts/frame, max pixel count %d%s\n",
        size(frames, 1), size(frames, 2), nframes, string(eltype(frames)), total / nframes,
        Int(maximum(frames)), prepared.prebinned ? " (prebinned)" : "")

    lo, hi = extrema(darkcounts)
    med = median(darkcounts)
    hot = count(>(10 * max(med, eps())), darkcounts)
    @printf(io, "  darkcounts: %.3g – %.3g per pixel per frame (median %.3g), %d pixel(s) above 10× median\n",
        lo, hi, med, hot)

    info = prepared.guess_info
    if prepared.guess === nothing
        println(io, "  guess:      none → will be synthesized from the prior")
    else
        guess = prepared.guess
        if info.ntracks_found > length(info.kept)
            covlo, covhi = extrema(info.coverage)
            @printf(io, "  guess:      kept %d of %d trajectories (coverage ≥ threshold); coverage %.2f – %.2f\n",
                length(info.kept), info.ntracks_found, covlo, covhi)
        else
            @printf(io, "  guess:      %d trajectorie(s), %d frames, %dD\n",
                size(guess, 3), size(guess, 1), size(guess, 2))
        end
        xlo, xhi = extrema(view(guess, :, 1, :))
        ylo, yhi = extrema(view(guess, :, 2, :))
        @printf(io, "              extent x: %.2f – %.2f um, y: %.2f – %.2f um (FOV %.2f × %.2f um)\n",
            xlo, xhi, ylo, yhi, fov[1], fov[2])
        if xlo < 0 || ylo < 0 || xhi > fov[1] || yhi > fov[2]
            @warn "track guess extends outside the field of view -- check data.roi_origin " *
                  "(TrackMate coordinates are full-frame) and the x/y axis convention."
        end
    end
    println(io, "─"^72)
    return nothing
end

# ---------------------------------------------------------------------------
# post-run diagnostics
# ---------------------------------------------------------------------------

_ratio(acc, total) = total == 0 ? NaN : acc / total

"""
    acceptance_summary(tracks, msd, brightness) -> NamedTuple

Pooled Metropolis-Hastings acceptance ratios from SP2T's counters. Moves that never
proposed (e.g. the MSD rescaling move when it is off, or a fixed brightness) report
NaN.
"""
function acceptance_summary(tracks::Tracks, msd::MeanSquaredDisplacement, brightness::Brightness)
    c = tracks.proposals.counter
    nc = tracks.nemitters.counter
    return (
        track_position = _ratio(c[1, 2], c[2, 2]),
        identity_swap = _ratio(c[1, 1], c[2, 1]),
        msd_rescale = _ratio(msd.counter[1], msd.counter[2]),
        brightness = _ratio(brightness.counter[1], brightness.counter[2]),
        count_brightness = _ratio(nc[1], nc[2]),
    )
end

"""
    ess(x) -> Float64

Effective sample size of a scalar series, with Geyer's initial positive (monotone)
sequence estimator of the autocorrelation time. A constant series returns 0 (the chain
never moved); the result is capped at `length(x)`. Note the series is the SAVED chain,
which SP2T thins as it fills, so this is an ESS in saved-sample units.
"""
function ess(x::AbstractVector{<:Real})
    n = length(x)
    n < 4 && return Float64(n)
    m = mean(x)
    γ(t) = sum((x[i] - m) * (x[i+t] - m) for i in 1:n-t) / n
    γ0 = γ(0)
    (γ0 <= 0 || !isfinite(γ0)) && return 0.0
    τ = -1.0 # τ = -ρ₀ + 2 Σₖ Γₖ, Γₖ = ρ₂ₖ + ρ₂ₖ₊₁
    prev = Inf
    k = 0
    while 2k + 1 < n - 1
        Γ = (γ(2k) + γ(2k + 1)) / γ0
        Γ <= 0 && break
        Γ = min(Γ, prev) # enforce monotone decrease
        τ += 2Γ
        prev = Γ
        k += 1
    end
    return clamp(n / max(τ, 1.0 / n), 0.0, Float64(n))
end

"""
    split_rhat(x) -> Float64

Split-R̂ of a scalar series (first half vs second half). Values near 1 are consistent
with stationarity; > ~1.05 means the two halves disagree (not converged, or still
drifting). NaN when the series is constant or too short.
"""
function split_rhat(x::AbstractVector{<:Real})
    n = length(x) ÷ 2
    n < 2 && return NaN
    a = view(x, 1:n)
    b = view(x, length(x)-n+1:length(x))
    W = (var(a) + var(b)) / 2
    (W <= 0 || !isfinite(W)) && return NaN
    B = n * (mean(a) - mean(b))^2 / 2
    return sqrt((n - 1) / n + B / (n * W))
end

_fmt(x::Real) = isnan(x) ? "n/a" : @sprintf("%.3f", x)
_toml_safe(x::Real) = isnan(x) ? "n/a" : Float64(x)

"""
    run_diagnostics(; chain, tracks = nothing, msd = nothing, brightness = nothing,
                    burn_in = nothing, save_dir = nothing, filename = "diagnostics.toml",
                    label = "", io = stdout, verbose = true)

The standard post-run report: acceptance ratios (when the live `tracks`/`msd`/
`brightness` objects are given), whether MSD / brightness / positions actually moved,
their ESS, and split-R̂ over the post-burn-in samples (default burn-in: the first
quarter). Printed to `io` and, with `save_dir`, written as a TOML next to the chains.
Returns the report Dict.
"""
function run_diagnostics(; chain, tracks = nothing, msd = nothing, brightness = nothing,
    burn_in::Union{Nothing,Integer} = nothing, save_dir = nothing,
    filename::AbstractString = "diagnostics.toml", label::AbstractString = "",
    io = stdout, verbose::Bool = true)

    nsamples = length(chain.samples)
    burn = Int(something(burn_in, nsamples ÷ 4))
    post = chain.samples[burn+1:end]
    report = Dict{String,Any}(
        "n_samples" => nsamples,
        "burn_in_samples" => burn,
        "final_iteration" => chain.samples[end].iteration,
    )

    verbose && println(io, "diagnostics", isempty(label) ? "" : " ($label)",
        ": $nsamples saved samples, analyzing the $(length(post)) after burn-in")

    if tracks !== nothing && msd !== nothing && brightness !== nothing
        acc = acceptance_summary(tracks, msd, brightness)
        report["acceptance"] = Dict(string(k) => _toml_safe(v) for (k, v) in pairs(acc))
        verbose && @printf(io,
            "  acceptance: positions %s | identity swap %s | brightness %s | msd rescale %s | count-brightness %s\n",
            _fmt(acc.track_position), _fmt(acc.identity_swap), _fmt(acc.brightness),
            _fmt(acc.msd_rescale), _fmt(acc.count_brightness))
        if !isnan(acc.track_position) && !(0.1 <= acc.track_position <= 0.6)
            @warn "track position acceptance $(round(acc.track_position, digits=3)) is outside " *
                  "the usual 0.1–0.6 band; consider tune_step_size."
        end
    end

    for (name, series, fixed) in (
        ("msd", [s.diffusivity for s in post], msd !== nothing && msd.fixed),
        ("brightness", [s.brightness for s in post], brightness !== nothing && brightness.fixed),
    )
        sect = Dict{String,Any}()
        if fixed
            sect["fixed"] = true
            sect["value"] = Float64(first(series))
            verbose && @printf(io, "  %-11s fixed at %.6g\n", name * ":", first(series))
        else
            moved = length(unique(series))
            sect["unique_values"] = moved
            sect["mean"] = Float64(mean(series))
            sect["std"] = Float64(std(series))
            sect["ess"] = _toml_safe(ess(series))
            sect["split_rhat"] = _toml_safe(split_rhat(series))
            verbose && @printf(io, "  %-11s mean %.6g ± %.3g | %d unique values | ESS %.0f / %d | split-R̂ %s\n",
                name * ":", mean(series), std(series), moved, ess(series), length(series),
                _fmt(split_rhat(series)))
            moved <= 1 &&
                @warn "$name never moved over $(length(series)) post-burn-in samples -- its update is off, stuck, or the move is broken."
        end
        report[name] = sect
    end

    # Position movement/ESS for the first track at a few probe frames (samples with at
    # least one emitter; counts can vary across nonparametric samples).
    withtracks = [s for s in post if size(s.tracks, 3) >= 1]
    if !isempty(withtracks)
        nframes = size(withtracks[1].tracks, 1)
        probes = sort!(unique([1, max(1, nframes ÷ 2), nframes]))
        pos = Dict{String,Any}()
        min_ess = Inf
        for f in probes
            xs = [Float64(s.tracks[f, 1, 1]) for s in withtracks]
            ys = [Float64(s.tracks[f, 2, 1]) for s in withtracks]
            e = min(ess(xs), ess(ys))
            min_ess = min(min_ess, e)
            pos["frame_$f"] = Dict{String,Any}(
                "sd_x" => Float64(std(xs)), "sd_y" => Float64(std(ys)), "ess" => _toml_safe(e))
        end
        pos["min_ess"] = _toml_safe(min_ess)
        report["position_track1"] = pos
        verbose && @printf(io, "  positions:  track 1 posterior sd at frames %s: %s um | min ESS %.0f / %d\n",
            join(probes, "/"),
            join([@sprintf("%.3g", report["position_track1"]["frame_$f"]["sd_x"]) for f in probes], "/"),
            min_ess, length(withtracks))
    end

    counts = [size(s.tracks, 3) for s in post]
    report["emitter_count"] = Dict{String,Any}(
        "min" => minimum(counts), "max" => maximum(counts), "mean" => Float64(mean(counts)))
    verbose && length(unique(counts)) > 1 &&
        @printf(io, "  emitters:   %d – %d (mean %.2f)\n", minimum(counts), maximum(counts), mean(counts))

    if save_dir !== nothing
        path = joinpath(save_dir, filename)
        open(path, "w") do f
            TOML.print(f, report)
        end
    end
    return report
end

# ---------------------------------------------------------------------------
# step-size tuning (generalized from crlb-paper's tune_step_size.jl)
# ---------------------------------------------------------------------------

"""
    tune_step_size(toml_path; steps, batchsize = 1, n_iters = 2000, size_limit = 201,
                   backend = nothing, execute = execute_inference, output_dir = nothing)

Sweep `priors.track_perturbation_size` with short pilot chains and report the pooled MH
acceptance ratio per step, so production configs carry a step that actually mixes. Each
iteration makes one accept/reject decision per frame, so a couple of thousand
iterations pins the ratio down.

Target bands: ~0.25–0.45 with a motion model (near-Gaussian per-frame target, standard
optimal scaling); ~0.10–0.20 without one (multimodal target: good mixing needs large,
mostly-rejected jumps -- tuning to a "healthy" 35% leaves the chain stuck in one mode).

Pass a custom driver's `execute` (same signature as `execute_inference`) to tune it
instead. Pilot chains go to `<config dir>/tuning_runs` unless `output_dir` is given;
they are safe to delete once a step is chosen.
"""
function tune_step_size(toml_path::AbstractString; steps::AbstractVector{<:Real},
    batchsize::Integer = 1, n_iters::Integer = 2000, size_limit::Integer = 201,
    backend = nothing, execute = execute_inference, output_dir = nothing)

    toml_path = abspath(toml_path)
    tuning_dir = something(output_dir, joinpath(dirname(toml_path), "tuning_runs"))
    results = NamedTuple[]
    @printf("%-14s %12s %14s\n", "step (um)", "step (px)", "acceptance")
    println("-"^44)
    for step in steps
        overrides = (
            inference = (n_iters = Int(n_iters), size_limit = Int(size_limit),
                batchsizes = [Int(batchsize)]),
            priors = (track_perturbation_size = Float64(step),),
            saving = (output_dir = tuning_dir, save_name = "tune_bs$(batchsize)_step$(step)",
                save_unique = true, also_save = String[]),
        )
        res = execute(toml_path; overrides = overrides, backend = backend, verbose = false)
        entry = res.results[1]
        a = acceptance_summary(entry.tracks, entry.msd, entry.brightness).track_position
        @printf("%-14.5g %12.3f %14.4f\n", step, step / res.camera.pixel_size, a)
        push!(results, (step = Float64(step), acceptance = a))
        flush(stdout)
    end
    println("-"^44)
    println("Tuning chains in $tuning_dir -- safe to delete once a step is chosen.")
    return results
end
