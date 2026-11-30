# Provenance: with minimal TOMLs and custom driver scripts, the saved record -- not the
# input file -- is what you look back at. Every run directory gets three artifacts:
#
#   effective_parameters.toml  every key the run actually read (defaults that fired and
#                              resolved absolute paths included), merged over the input
#                              config -- rebuilt from RunConfig's usage tracker, so any
#                              custom driver that reads its knobs via config_get gets
#                              this for free. The file is itself a valid run config.
#   <driver script>            a copy of the script that produced the run, since custom
#                              physics lives in the script, not the TOML.
#   environment.txt            Julia version, host, date, ARGS, and the git state (SHA +
#                              dirty flag) of every dev'd package in the stack.

function get_unique_datadir(base_path::AbstractString, dir_name::AbstractString)
    target_path = joinpath(base_path, "$(today())_$(dir_name)")
    ispath(target_path) || return target_path
    id = 1
    while ispath("$(target_path)_$(id)")
        id += 1
    end
    return "$(target_path)_$(id)"
end

"""
    get_save_dir(cfg::RunConfig; prefix = "inf")

`<saving.output_dir>/<date>_<prefix>_<saving.save_name>` (deduplicated with `_1`, `_2`,
... on collision) when `saving.save_unique` (the default), else without the date and
deduplication. Re-running a config never clobbers a previous run's results.
"""
function get_save_dir(cfg::RunConfig; prefix::AbstractString = "inf")
    output_dir = config_path(cfg, "saving.output_dir"; required = true)
    save_name = String(config_require(cfg, "saving.save_name"))
    save_unique = Bool(config_get(cfg, "saving.save_unique", true))
    dir_name = "$(prefix)_$(save_name)"
    return save_unique ? get_unique_datadir(output_dir, dir_name) : joinpath(output_dir, dir_name)
end

"""
    effective_config(cfg::RunConfig) -> Dict

The input config overlaid with every value the run recorded as used (`cfg.used`), made
TOML-ready. Entries whose used value is `nothing` (an optional feature left off) are
skipped.
"""
function effective_config(cfg::RunConfig)
    eff = deepcopy(cfg.config)
    for key in sort!(collect(keys(cfg.used)))
        value = cfg.used[key]
        value === nothing && continue
        set_config_value!(eff, key, toml_ready_value(value, key))
    end
    return toml_ready_value(eff)
end

function save_effective_parameters(save_dir::AbstractString, cfg::RunConfig)
    path = joinpath(save_dir, "effective_parameters.toml")
    open(path, "w") do io
        TOML.print(io, effective_config(cfg))
    end
    return path
end

function _git_describe(dir::AbstractString)
    try
        sha = readchomp(pipeline(`git -C $dir rev-parse --short HEAD`; stderr = devnull))
        # -uno: only tracked files can make the running code differ from the SHA (a new
        # source file only takes effect through an `include` edit, which is tracked)
        dirty = isempty(readchomp(pipeline(`git -C $dir status --porcelain -uno`; stderr = devnull))) ? "" : " (dirty)"
        return sha * dirty
    catch
        return "git state unavailable"
    end
end

function _package_dirs()
    dirs = Tuple{String,String}[]
    for m in (SP2T, SP2TExtra, @__MODULE__)
        p = pathof(m)
        p === nothing && continue
        push!(dirs, (string(nameof(m)), dirname(dirname(p))))
    end
    return dirs
end

"""
    save_environment(save_dir, cfg; script = nothing)

Write `environment.txt`: when and where the run happened, with what code.
"""
function save_environment(save_dir::AbstractString, cfg::RunConfig; script = nothing)
    path = joinpath(save_dir, "environment.txt")
    driver = script !== nothing ? abspath(script) :
             isempty(PROGRAM_FILE) ? "(interactive session)" : abspath(PROGRAM_FILE)
    open(path, "w") do io
        println(io, "date:   ", now())
        println(io, "host:   ", gethostname())
        println(io, "julia:  ", VERSION)
        println(io, "config: ", cfg.toml_path)
        println(io, "driver: ", driver)
        println(io, "ARGS:   ", isempty(ARGS) ? "(none)" : join(ARGS, " "))
        println(io)
        println(io, "packages:")
        for (name, dir) in _package_dirs()
            println(io, "  ", name, ": ", dir, " @ ", _git_describe(dir))
        end
    end
    return path
end

"""
    save_run_provenance(save_dir, cfg; script = nothing)

Write the full provenance set into `save_dir`: `effective_parameters.toml`,
`environment.txt`, and a copy of the driver script (`script = @__FILE__` from a custom
driver; defaults to the running program). Call it at the END of a run, after every
`config_get` has fired, so the effective parameters are complete.
"""
function save_run_provenance(save_dir::AbstractString, cfg::RunConfig; script = nothing)
    mkpath(save_dir)
    params_path = save_effective_parameters(save_dir, cfg)
    env_path = save_environment(save_dir, cfg; script = script)
    source = script !== nothing ? abspath(script) :
             isempty(PROGRAM_FILE) ? nothing : abspath(PROGRAM_FILE)
    script_path = nothing
    if source !== nothing && isfile(source)
        script_path = joinpath(save_dir, basename(source))
        normpath(script_path) == normpath(source) || cp(source, script_path; force = true)
    end
    return (parameters = params_path, environment = env_path, script = script_path)
end

"""
    copy_extra_artifacts(save_dir, cfg)

Copy each file in `saving.also_save` (resolved relative to the frames location) into
the run directory -- e.g. a simulation's groundtruth.jld2, so the run is self-contained.
"""
function copy_extra_artifacts(save_dir::AbstractString, cfg::RunConfig)
    extras = config_get(cfg, "saving.also_save", String[])
    isempty(extras) && return String[]
    frames_path = config_path(cfg, "frames_path"; required = true)
    base = isdir(frames_path) ? frames_path : dirname(frames_path)
    copied = String[]
    for extra in extras
        src = resolve_path(String(extra), base)
        dst = joinpath(save_dir, basename(src))
        cp(src, dst; force = true)
        push!(copied, dst)
    end
    return copied
end

"""
    save_chain_bundle(path; chain, tracks, msd, brightness, detector, psf)

The standard JLD2 bundle: everything needed to analyze or continue a run.
"""
function save_chain_bundle(path::AbstractString; chain, tracks, msd, brightness, detector, psf)
    jldsave(path; chain, tracks, msd, brightness, detector, psf)
    return path
end
