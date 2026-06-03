function memoize_dict!(compute::Function, obj::T, dictfield::Symbol, key) where T
    dict = getfield(obj, dictfield)
    return get!(dict, key) do
        val = compute()
        dict[key] = val
        return val
    end
end

function memoize_field!(compute::Function, obj::T, field::Symbol) where T
    val = getfield(obj, field)
    if val === nothing
        val = compute()
        setfield!(obj, field, val)
    end
    return val
end

function remove_interacting_cache_entry!(problem::HFProblem, solver_key::Symbol)
    delete!(problem.cache.interacting_result, solver_key)
    delete!(problem.cache.interacting_bands, solver_key)
    delete!(problem.cache.interacting_spectrum_at_k, solver_key)
end