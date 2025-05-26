module ODA

using LinearAlgebra
using ProgressBars
using ..BandHartreeFock: Config, Utility
using .Utility

export constructHFHamiltonian, solveInteracting

function constructHFHamiltonian(H0::Array{Float64, 2}, V::Array{Float64, 4}, Δ::Array{Float64, 2})
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    zeroIndex::Int = div(kSamples, 2)+1
    H::Array{Float64, 2} = zeros((kSamples * nBands, kSamples * nBands))
    entry = 0.0
    for (a, _) in enumerate(indexIter())
        for (b, _) in enumerate(indexIter())
            entry = H0[a, b]
            for (c, _) in enumerate(indexIter())
                for (d, _) in enumerate(indexIter())
                    entry += (V[a, c, b, d] - V[a, c, d, b]) * Δ[d, c]
                end
            end
            H[a, b] = entry
        end
    end
    return Hermitian(H)
end

function solveInteracting(H0::Array{Float64, 2}, V::Array{Float64, 4}, wv::Array{Float64, 3})
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    lc::Float64 = Config.get("latticeConst")
    maxIters::Int = Config.get("maxIters")
    
    W = Utility.wavefunctionToPlaneWave(wv)

    N = kSamples * nBands
    Nₑ = kSamples
    NF = zeros((N, N))
    for (a, (_, _, n)) in enumerate(indexIter())
        NF[a, a] = n == 1 ? 1 : 0
    end
    Δ = inv(W) * NF * W
    # println("Δ")
    # display(Δ)

    U::Array{Float64, 2} = zeros((N, N))
    for it in ProgressBar(1:maxIters)
        println("trace: ")
        println(tr(Δ))
        NF = Matrix(Diagonal(vcat([1.0 for x in 1:Nₑ], [0.0 for x in 1:(N-Nₑ)])))
        HHF = constructHFHamiltonian(H0, V, Δ)
        println("HHF")
        display(HHF)
        eigvs = eigvals(HHF)
        U = real.(eigvecs(HHF))
        println(eigvs)
        Udag = adjoint(U)
        Δ = U * NF * Udag
    end

    # debugging
    println("Δ")
    display(Δ)
    println("Δ²")
    display(Δ * Δ)
    println("tr")
    println(tr(Δ))
    return (Δ, U)
end

function iterateHFHamiltonian(H0::Array{Float64, 2}, NF::Array{Float64, 2}, V::Array{Float64, 4})
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    zeroIndex::Int = div(kSamples, 2)+1
    H::Array{Float64, 2} = zeros((kSamples * nBands, kSamples * nBands))
    entry = 0.0
    for (a, _) in enumerate(indexIter())
        for (b, _) in enumerate(indexIter())
            entry = H0[a, b]
            for (c, _) in enumerate(indexIter())
                if V[a, c, c, b] != 0 || V[a, c, b, c] != 0
                    println("nonzero!")
                    println(V[a, c, c, b])
                    println(V[a, c, b, c])
                end
                entry += (V[a, c, c, b] - V[a, c, b, c]) * NF[c, c]
            end
            H[a, b] = entry
        end
    end
    return H
end

end # module

export ODA