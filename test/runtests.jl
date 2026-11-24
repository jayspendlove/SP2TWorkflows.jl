using Test
using TOML
using JLD2
using SP2T
using SP2TWorkflows
using SP2TWorkflows: effective_config, frames_prebinned

tmp = mktempdir()

function write_toml(path, dict)
    open(path, "w") do io
        TOML.print(io, dict)
    end
    return path
end

@testset "config layer" begin
    path = write_toml(joinpath(tmp, "cfg.toml"), Dict(
        "FloatType" => "Float64",
        "frames_path" => "frames.jld2",
        "inference" => Dict("n_iters" => 1000),
        "myexperiment" => Dict("knob" => 2.5),
    ))
    cfg = load_config(path; overrides = (inference = (n_iters = 2000,),))
    @test cfg.float_type === Float64
    @test config_require(cfg, "inference.n_iters") == 2000 # override wins
    @test config_get(cfg, "myexperiment.knob", 1.0) == 2.5 # unknown keys are legal
    @test config_get(cfg, "inference.size_limit", 1000) == 1000 # default fires
    @test_throws ErrorException config_require(cfg, "inference.missing_key")

    # the usage tracker drives the effective parameters
    @test cfg.used["inference.size_limit"] == 1000
    config_get(cfg, "inference.annealing_horizon", nothing) # nothing-valued defaults are skipped
    eff = effective_config(cfg)
    @test eff["inference"]["size_limit"] == 1000
    @test eff["inference"]["n_iters"] == 2000
    @test !haskey(eff["inference"], "annealing_horizon")

    # paths resolve against the TOML's directory
    @test config_path(cfg, "frames_path"; required = true) == joinpath(tmp, "frames.jld2")
    @test config_path(cfg, "data.other_path") === nothing
end

@testset "camera" begin
    camtable = Dict{String,Any}(
        "numerical_aperture" => 1.45, "refractive_index" => 1.515,
        "wavelength" => 0.57, "pixel_size" => 0.1, "period" => 5e-5,
        "detector_size" => 16, "darkcounts" => 100.0,
    )
    path = write_toml(joinpath(tmp, "cam.toml"), Dict(
        "frames_path" => "frames.jld2", "camera" => camtable))
    cfg = load_config(path)
    camera = load_camera(cfg)
    @test camera.type === :spad
    @test camera.detector_size == (16, 16)
    dc = load_darkcounts(camera)
    @test size(dc) == (16, 16)
    @test all(dc .≈ Float32(100.0 * 5e-5 * 0.1^2)) # scalar scaled by period * px^2
    @test cfg.used["camera"]["type"] == "spad" # recorded for provenance

    # rectangular detector + EMCCD requirements
    rect = copy(camtable)
    rect["detector_size"] = [32, 16]
    rect["type"] = "emccd"
    path2 = write_toml(joinpath(tmp, "cam2.toml"), Dict("frames_path" => "f.jld2", "camera" => rect))
    @test_throws ErrorException load_camera(load_config(path2)) # offset/gain/variance missing
    rect["offset"] = 100.0; rect["gain"] = 20.0; rect["variance"] = 16.0
    write_toml(path2, Dict("frames_path" => "f.jld2", "camera" => rect))
    camera2 = load_camera(load_config(path2))
    @test camera2.type === :emccd
    @test camera2.detector_size == (32, 16)
end

@testset "fillgaps! and TrackMate guesses" begin
    v = [NaN, 1.0, NaN, NaN, 4.0, NaN]
    fillgaps!(v)
    @test v == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]

    # a minimal TrackMate export: track 1 covers all 5 binned frames, track 2 only one
    xml = joinpath(tmp, "tracks.xml")
    open(xml, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8"?>""")
        println(io, """<Tracks nTracks="2" frameInterval="1.0" spaceUnits="um">""")
        println(io, """  <particle nSpots="5">""")
        for t in 0:4
            println(io, """    <detection t="$t" x="$(1.0 + 0.1t)" y="$(2.0 - 0.1t)" z="0.0"/>""")
        end
        println(io, """  </particle>""")
        println(io, """  <particle nSpots="1">""")
        println(io, """    <detection t="0" x="5.0" y="5.0" z="0.0"/>""")
        println(io, """  </particle>""")
        println(io, """</Tracks>""")
    end

    guess, info = load_track_guess(xml; nframes = 10, dims = 2, batchsize = 2,
        min_coverage = 0.5, float_type = Float32)
    @test size(guess) == (10, 2, 1) # fragmented track dropped
    @test info.ntracks_found == 2 && info.kept == [1]
    @test !any(isnan, guess)
    @test eltype(guess) === Float32
    @test guess[1, 1, 1] ≈ 1.0f0 && guess[2, 1, 1] ≈ 1.0f0 # batchsize-2 expansion
    @test guess[3, 1, 1] ≈ 1.1f0

    # ROI shift: TrackMate coordinates are full-frame
    shifted, _ = load_track_guess(xml; nframes = 10, dims = 2, batchsize = 2,
        min_coverage = 0.5, origin_shift = (1.0, 2.0))
    @test shifted[1, 1, 1] ≈ 0.0 atol = 1e-6
    @test shifted[1, 2, 1] ≈ 0.0 atol = 1e-6

    # jld2 guesses with NaNs are rejected outright
    badpath = joinpath(tmp, "bad_tracks.jld2")
    jldsave(badpath; tracks = [1.0 NaN; 2.0 3.0;;;])
    @test_throws ErrorException load_track_guess(badpath; nframes = 2, dims = 2)

    # 3D inference from a 2D guess: TrackMate z (always exported, 0 for 2D data) and
    # zero-padded 2-column jld2 guesses both come back as z = 0
    g3, _ = load_track_guess(xml; nframes = 10, dims = 3, batchsize = 2, min_coverage = 0.5)
    @test size(g3) == (10, 3, 1) && all(iszero, view(g3, :, 3, :))
    flatpath = joinpath(tmp, "flat_tracks.jld2")
    jldsave(flatpath; tracks = ones(4, 2, 2))
    gpad, _ = load_track_guess(flatpath; nframes = 4, dims = 3)
    @test size(gpad) == (4, 3, 2) && all(iszero, view(gpad, :, 3, :))

    # lag-1 D estimate: per-coordinate steps of ±s give MSD s^2 = 2 D dt exactly
    s, dt = 0.02, 1e-3
    walk = cumsum(repeat([s, -s], 50))
    gd = reshape([walk walk], 100, 2, 1)
    @test estimate_diffusion(gd, dt) ≈ s^2 / (2dt)
    @test_throws ErrorException estimate_diffusion(zeros(10, 2, 1), dt) # never moves
end

@testset "builders" begin
    camera = CameraParams{Float32}(
        numerical_aperture = 1.45f0, refractive_index = 1.515f0, wavelength = 0.57f0,
        pixel_size = 0.1f0, period = 5f-5, detector_size = (16, 16), darkcounts = 10.0f0)

    psf2 = build_psf(Float32, camera; dims = 2)
    psf3 = build_psf(Float32, camera; dims = 3)
    @test psf2 isa CircularGaussian{Float32}
    @test psf3 isa CircularGaussianLorentzian{Float32}

    b = build_brightness(Float32, camera, psf2; guess = 1e4)
    @test !b.fixed # inferred by default
    @test b.value ≈ Float32(1e4 * camera.period * psf2.A)

    m = build_msd(Float32, camera, 10; diffusion_coeff_guess = 1.0)
    @test !m.fixed
    @test m.value ≈ Float32(2 * 1.0 * 5e-5 * 10)

    @test build_annealing(Float32; T0 = 1, n_iters = 1000) === nothing
    ann = build_annealing(Float32; T0 = 10, n_iters = 1000)
    @test ann isa PolynomialAnnealing{Float32}
    @test SP2T.temperature(ann, 0) ≈ 10
    @test SP2T.temperature(ann, 1000) == 1
    @test_throws ErrorException build_annealing(Float32; T0 = 10, horizon = 500, n_iters = 1000)

    guess = synthesize_guess(Float32, camera, 20, 2, 3)
    @test size(guess) == (20, 2, 3)
    @test all(0 .<= guess .<= 1.6f0)
    tracks = build_tracks(Float32, camera, guess; max_ntracks = 5, backend = "cpu")
    @test tracks isa Tracks{Float32}
end

@testset "chain schedule + ess" begin
    @test calculate_optimal_iterations(101, 150) == 200 # (101-1) * 2^1
    @test final_chain_length(101, 200) == 101
    @test final_chain_length(101, 150) < 101

    x = randn(500)
    @test 250 < ess(x) <= 500 # iid should be near n
    @test ess(fill(1.0, 100)) == 0.0 # a stuck chain has no information
    @test ess(cumsum(randn(500))) < 150 # a random walk mixes slowly
    @test split_rhat(randn(500)) < 1.05
    @test isnan(split_rhat(fill(1.0, 100)))
end

@testset "simulate → infer roundtrip (CPU)" begin
    simdir = joinpath(tmp, "sim")
    mkpath(simdir)
    sim_toml = write_toml(joinpath(tmp, "sim.toml"), Dict(
        "FloatType" => "Float32",
        "camera" => Dict(
            "numerical_aperture" => 1.45, "refractive_index" => 1.515,
            "wavelength" => 0.57, "pixel_size" => 0.1, "period" => 1e-3,
            "detector_size" => 16, "darkcounts" => 1000.0,
        ),
        # ~1 signal photon per 1-bit frame: the SPAD regime (200 photons/frame would
        # saturate the binary readouts and freeze the brightness move)
        "simulation" => Dict(
            "n_frames" => 200, "diffusion_coefficient" => 0.05, "n_particles" => 1,
            "brightness_per_sec" => 1e3, "init_width" => 4, "random_seed" => 11,
        ),
        "saving" => Dict("output_dir" => simdir, "save_name" => "smoke"),
    ))
    sim = execute_simulation(sim_toml)
    @test isfile(sim.frames_path)
    @test isfile(sim.tracks_path)
    @test isfile(sim.effective_parameters_path)
    @test size(load(sim.frames_path, "frames")) == (16, 16, 200)

    # the saved effective parameters double as the camera file
    infdir = joinpath(tmp, "inf")
    mkpath(infdir)
    inf_toml = write_toml(joinpath(tmp, "inf.toml"), Dict(
        "FloatType" => "Float32",
        "frames_path" => sim.frames_path,
        "camera_params_path" => sim.effective_parameters_path,
        "inference" => Dict("n_iters" => 400, "size_limit" => 101, "parametric" => true),
        "priors" => Dict(
            "diffusion_coeff_guess" => 0.05,
            "brightness_guess" => 1e3,
            "tracks_guess_path" => sim.tracks_path,
        ),
        "saving" => Dict("output_dir" => infdir, "save_name" => "smoke"),
    ))
    res = execute_inference(inf_toml; backend = "cpu", verbose = false)
    @test length(res.results) == 1
    entry = res.results[1]
    @test length(entry.chain.samples) == 101 # exactly full
    @test entry.chain.samples[end].iteration == 400
    @test isfile(entry.chain_path)
    @test isfile(joinpath(res.save_dir, "diagnostics_1.toml"))
    @test isfile(joinpath(res.save_dir, "environment.txt"))

    # effective parameters: defaults that fired are recorded, and the file reloads
    eff = TOML.parsefile(res.effective_parameters_path)
    @test eff["priors"]["brightness_proposal"] == [10, 1]
    @test eff["priors"]["msd_fixed"] == false
    @test eff["inference"]["batchsize"] == 1
    @test haskey(eff, "camera") # inlined, usable as camera_params_path

    # the bundle reloads and brightness/msd actually moved (inferred by default)
    bundle = load(entry.chain_path)
    @test length(bundle["chain"].samples) == 101
    post = bundle["chain"].samples[26:end]
    @test length(unique([s.brightness for s in post])) > 1
    @test length(unique([s.diffusivity for s in post])) > 1

    # continuation in place
    cont = continue_inference(res.save_dir, 400)
    @test cont.n_iters == 800
    @test TOML.parsefile(cont.effective_parameters_path)["inference"]["n_iters"] == 800
    reloaded = load(entry.chain_path, "chain")
    @test reloaded.samples[end].iteration == 800
end

println("All tests passed.")
