module Analysis
export occupationsFromΔ, energyFromΔ

using ..BandHartreeFock: Config, ODA, Utility
using .ODA
using .Utility
using LinearAlgebra

function occupationsFromΔ(Δ::Array{Float64, 2}, wv::Array{Float64, 3})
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

    A = inv(W) * Δ * W
    display(W)
    display(inv(W))
    println("tr")
    print(tr(A))
    result::Array{Float64, 2} = zeros((nBands, kSamples))
    # println("creating occupations")
    # println(Δ)
    for (a, (kᵢ, _, n)) in enumerate(Utility.indexIter())
        println(A[a, a])
        result[n, kᵢ] = A[a, a]
    end
    return result
end

function energyFromΔ(H0::Array{Float64, 2}, V::Array{Float64, 4}, Δ::Array{Float64, 2})
    HHF = constructHFHamiltonian(H0, V, Δ)
    pseudoH = Δ * (H0 + HHF)
    return 0.5 * tr(pseudoH)
end

end # module

export Analysis