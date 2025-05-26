module Utility
export indexIter, kValues, wavefunctionToPlaneWave, constructVfromFT, modBZ

using ..BandHartreeFock: Config

function f(((kᵢ, k), n))
    return (kᵢ, k, n)
end

function indexIter()
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    a::Float64 = Config.get("latticeConst")
    kVals = kValues()
    kIter = zip(1:kSamples, kVals)
    return Iterators.map(
        # (((kᵢ, k), n)) -> (kᵢ, k, n),
        f,
        Iterators.product(kIter, 1:nBands)
    )
end

function kValues()
    kSamples::Int = Config.get("kSamples")
    lc::Float64 = Config.get("latticeConst")
    return range(-π/lc, π/lc, kSamples + 1)[1:end-1]
end

function modBZ(k::Float64)
    lc::Float64 = Config.get("latticeConst")
    return mod(k + π/lc, 2π/lc) - π/lc
end

function wavefunctionToPlaneWave(wv::Array{Float64, 3})
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    W::Array{Float64, 2} = zeros((kSamples * nBands, kSamples * nBands))
    for kᵢ in 1:kSamples
        for k′ᵢ in 1:kSamples
            for n in 1:nBands
                W[(n-1) * kSamples + kᵢ, (n-1) * kSamples + k′ᵢ] = wv[n, kᵢ, k′ᵢ]
            end
        end
    end
    return W
end

# ftPotential has signature (k::Float64, k′::Float64) -> Float64
function constructVfromFT(ftPotential::Function)
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    lc::Float64 = Config.get("latticeConst")
    N = kSamples * nBands
    result::Array{Float64, 4} = zeros((N, N, N, N))
    for (a, (kᵢ₁, k₁)) in enumerate(indexIter())
        for (b, (kᵢ₂, k₂)) in enumerate(indexIter())
            for (c, (kᵢ₃, k₃)) in enumerate(indexIter())
                for (d, (kᵢ₄, k₄)) in enumerate(indexIter())
                    # consider BZ wrapping?
                    if kᵢ₁ == kᵢ₃ continue end
                    if kᵢ₂ == kᵢ₄ continue end
                    if mod(kᵢ₁ - kᵢ₃, 1:kSamples) != mod(kᵢ₂ - kᵢ₄, 1:kSamples) continue end
                    k = modBZ(k₁ - k₃)
                    result[a, b, c, d] = ftPotential(k)
                end
            end
        end
    end
    return result
end

end # module

export Utility