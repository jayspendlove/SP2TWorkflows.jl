module SP2TWorkflows

# TOML-driven run orchestration for SP2T: a toolkit of composable building blocks
# (config access, model builders, provenance, diagnostics) plus a vanilla
# simulate/infer path built from those same blocks. Custom experiments copy
# examples/custom_driver.jl and swap out the block that differs, rather than
# extending a monolithic spec. See README.md.

using SP2T
import SP2TExtra
using SP2TExtra: readbin, readtiff, binframes, bintracks, xml2tracks
using CUDA
using JLD2
using TOML
using Dates
using Random
using Logging
using Statistics
using Printf

# config layer
export RunConfig, load_config, config_get, config_require, config_haskey,
    config_path, config_used!, resolve_path
# camera
export CameraParams, load_camera, load_darkcounts
# data loading
export load_frames, load_track_guess, synthesize_guess, validate_inputs, fillgaps!,
    estimate_diffusion
# builders
export backend_array, build_detector, build_psf, build_brightness, build_msd,
    build_tracks, build_annealing
# provenance
export get_unique_datadir, get_save_dir, effective_config, save_effective_parameters,
    save_environment, save_run_provenance, copy_extra_artifacts, save_chain_bundle
# diagnostics
export inspect_inputs, check_chain_schedule, tune_step_size, run_diagnostics,
    acceptance_summary, calculate_optimal_iterations, final_chain_length, ess, split_rhat
# vanilla drivers
export prepare_inference_run, execute_inference, continue_inference
export prepare_simulation_run, execute_simulation

include("config.jl")
include("camera.jl")
include("data.jl")
include("builders.jl")
include("provenance.jl")
include("diagnostics.jl")
include("inference.jl")
include("simulation.jl")

end
