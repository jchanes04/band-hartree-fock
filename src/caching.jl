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
