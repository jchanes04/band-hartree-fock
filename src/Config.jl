module Config

const Default = Dict{String,Union{Float64,Int,String}}(
    "threshold" => 1e-4,
    "maxIters" => 1000,
    "kSamples" => 100,
    "nBands" => 2,
    "latticeConst" => 1
)

Current = Dict{String,Union{Float64,Int,String}}()

function get(key::String)
    if haskey(Current, key)
        return Current[key]
    elseif haskey(Default, key)
        return Default[key]
    else
        throw(key*" is not a valid option.")
    end
end

function set(key::String, val::Union{String, Float64, Int})
    # Make all string lowercase
    if !(haskey(Default, key))
        throw(key*" is not a valid option.")
    end

    # Check if the type of the variable passed matches the type
    # saved in the Default dictionary
    dtype = typeof(Default[key])
    if !isa(val, dtype)
        # If it does not match...

        # If the expected type is not a String we try to make a conversion
        if dtype !== String
            try newval = dtype(val)
                # Recall the function with the new variable with adjusted type
                return set(key, newval)
            catch InexactError
                # If the conversion is not possible
                throw("Impossible to convert data type for $key. Expected: $dtype, Got: $(typeof(val))")
            end
        end
        # Otherwise, throw an error
        throw("Invalid data type for $key. Expected: $dtype, Got: $(typeof(val))")
    else
        Current[key] = val
    end
    get(key)
end

end #module

export Config