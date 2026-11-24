# The TOML config layer. A run's configuration is the raw parsed dict wrapped in a
# RunConfig; drivers read whatever keys they need through `config_get`/`config_require`,
# so unknown keys are legal by design (an experiment can carry its own keys without
# touching this package). Every key a run actually reads -- defaults included -- is
# recorded in `cfg.used`, which is what `effective_parameters.toml` is built from: the
# provenance file lists the values the run really used, not just what the input TOML said.

struct RunConfig{T<:AbstractFloat}
    float_type::Type{T}
    toml_path::String
    toml_dir::String
    config::Dict{String,Any}
    used::Dict{String,Any} # dotted key -> value actually used by the run
end

const SUPPORTED_FLOAT_TYPES = Dict("Float32" => Float32, "Float64" => Float64)

float_type_name(::Type{T}) where {T<:AbstractFloat} = string(T)

to_dict(x) = x
to_dict(x::NamedTuple) = Dict{String,Any}(string(k) => to_dict(v) for (k, v) in pairs(x))
to_dict(x::AbstractDict) = Dict{String,Any}(string(k) => to_dict(v) for (k, v) in pairs(x))
to_dict(x::AbstractVector) = [to_dict(v) for v in x]

function deep_merge(base::Dict{String,Any}, override::Dict{String,Any})
    merged = deepcopy(base)
    for (k, v) in override
        if haskey(merged, k) && merged[k] isa AbstractDict && v isa AbstractDict
            merged[k] = deep_merge(Dict{String,Any}(merged[k]), Dict{String,Any}(v))
        else
            merged[k] = v
        end
    end
    return merged
end

"""
    load_config(toml_path; overrides = NamedTuple()) -> RunConfig

Parse a run TOML, deep-merge in-memory `overrides` (a NamedTuple or Dict mirroring the
TOML structure), and pick the run's float type from the optional top-level `FloatType`
("Float32", the default, or "Float64"). Relative paths in the config are resolved
against the TOML's own directory (see `config_path`).
"""
function load_config(toml_path::AbstractString; overrides = NamedTuple())
    toml_path = abspath(toml_path)
    isfile(toml_path) || error("Config file not found: $toml_path")
    raw = TOML.parsefile(toml_path)
    merged = deep_merge(Dict{String,Any}(raw), to_dict(overrides))

    ft_name = string(get(merged, "FloatType", "Float32"))
    haskey(SUPPORTED_FLOAT_TYPES, ft_name) || error(
        "Unsupported FloatType `$ft_name`. Supported: $(join(sort!(collect(keys(SUPPORTED_FLOAT_TYPES))), ", ")).")
    T = SUPPORTED_FLOAT_TYPES[ft_name]

    cfg = RunConfig{T}(T, toml_path, dirname(toml_path), merged, Dict{String,Any}())
    config_used!(cfg, "FloatType", ft_name)
    return cfg
end

# Walk a dotted path through nested TOML tables; returns (value, found).
function _walk(d::AbstractDict, parts)
    node = d
    for p in parts
        (node isa AbstractDict && haskey(node, p)) || return (nothing, false)
        node = node[p]
    end
    return (node, true)
end

"""
    config_used!(cfg, key, value) -> value

Record that the run used `value` for dotted `key`; it then appears in
`effective_parameters.toml`. Called automatically by `config_get`/`config_require`/
`config_path`; call it directly for derived values worth recording (e.g. a computed
MSD guess).
"""
config_used!(cfg::RunConfig, key::AbstractString, value) =
    (cfg.used[String(key)] = value; value)

"""
    config_get(cfg, "section.key", default)

Value at the dotted path in the run TOML, or `default` when absent. The value used is
recorded for provenance. Unknown/extra keys in the TOML are never an error.
"""
function config_get(cfg::RunConfig, key::AbstractString, default)
    value, found = _walk(cfg.config, split(key, '.'))
    return config_used!(cfg, key, found ? value : default)
end

"""
    config_require(cfg, "section.key")

Like `config_get` but errors, naming the key and file, when the key is absent.
"""
function config_require(cfg::RunConfig, key::AbstractString)
    value, found = _walk(cfg.config, split(key, '.'))
    found || error("Missing required TOML key `$key` in $(cfg.toml_path).")
    return config_used!(cfg, key, value)
end

config_haskey(cfg::RunConfig, key::AbstractString) = _walk(cfg.config, split(key, '.'))[2]

resolve_path(path::AbstractString, base_dir::AbstractString) =
    isabspath(path) ? normpath(path) : normpath(joinpath(base_dir, path))

"""
    config_path(cfg, "section.key"; required = false, default = nothing)

A path-valued key, resolved to an absolute path against the TOML's directory; the
resolved path is what gets recorded for provenance. Absent (or `false`) returns
`default` unless `required`.
"""
function config_path(cfg::RunConfig, key::AbstractString; required::Bool = false, default = nothing)
    value, found = _walk(cfg.config, split(key, '.'))
    if !found || value === false
        required && error("Missing required TOML key `$key` in $(cfg.toml_path).")
        return default
    end
    return config_used!(cfg, key, resolve_path(String(value), cfg.toml_dir))
end

# --- TOML write helpers (for effective_parameters.toml and continuation updates) ---

join_config_key(prefix::AbstractString, key::AbstractString) =
    isempty(prefix) ? key : "$prefix.$key"

# Convert a value into something TOML.print can write, keeping floats readable
# (Float32 round-trips through its decimal string, so 0.1 does not save as
# 0.10000000149011612).
function toml_ready_value(value, key_path::AbstractString = "")
    if value isa Type && value <: AbstractFloat
        return float_type_name(value)
    elseif value isa Symbol
        return string(value)
    elseif value isa AbstractFloat
        return value isa Float32 ? parse(Float64, string(value)) : value
    elseif value isa AbstractDict
        return Dict{String,Any}(
            string(k) => toml_ready_value(v, join_config_key(key_path, string(k)))
            for (k, v) in value
        )
    elseif value isa NamedTuple
        return Dict{String,Any}(
            string(k) => toml_ready_value(v, join_config_key(key_path, string(k)))
            for (k, v) in pairs(value)
        )
    elseif value isa Tuple || value isa AbstractVector
        return [toml_ready_value(v, key_path) for v in value]
    elseif value === nothing
        key_label = isempty(key_path) ? "a value" : "`$key_path`"
        error("Cannot save $key_label as `nothing` in TOML. Use `false` or omit the key instead.")
    else
        return value
    end
end

function set_config_value!(cfg::Dict{String,Any}, key_path::Tuple, value)
    isempty(key_path) && error("Cannot set a TOML value with an empty key path.")
    table = cfg
    for raw_key in key_path[1:end-1]
        key = String(raw_key)
        next_table = get!(table, key, Dict{String,Any}())
        if !(next_table isa AbstractDict)
            error("Cannot set `$(join(string.(key_path), "."))` because `$key` is not a TOML table.")
        end
        if !(next_table isa Dict{String,Any})
            next_table = Dict{String,Any}(string(k) => v for (k, v) in next_table)
            table[key] = next_table
        end
        table = next_table
    end
    table[String(last(key_path))] = value
    return cfg
end

set_config_value!(cfg::Dict{String,Any}, key::AbstractString, value) =
    set_config_value!(cfg, Tuple(split(key, '.')), value)
