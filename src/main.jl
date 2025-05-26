include("BandHartreeFock.jl")

using Printf
using LinearAlgebra
using Plots
using ProgressBars
using .BandHartreeFock: Analysis, Config, ODA, Utility

# need to figure out how the ground state is indexed
function constructStartingΔ(groundState::Array{Float64})
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    result::Array{Float64, 2} = zeros((kSamples * nBands, kSamples * nBands))
    for (a) in enumerate(Utility.indexIter())
        for (b) in enumerate(Utility.indexIter())
            result[a, b] = groundState[a] * conj(groundState[b])
        end
    end
    return result
end

function fpEq(a::Float64, b::Float64)
    return abs(a - b) < min(abs(a), abs(b)) / 100
end

function ftPotential(k::Float64)
    # handle floating point equivalence
    if k == 0
        return 0
    end

    return 1e-7*1/(k + 1e-5)^2
end

function wavefunctions()
    # result is indexed by [band number, quasimomentum, plane wave momentum]
    kSamples::Int = Config.get("kSamples")
    nBands::Int = Config.get("nBands")
    result::Array{Float64, 3} = zeros((nBands, kSamples, kSamples))
    σk = π/10
    for (kᵢ, k) in enumerate(Utility.kValues())
        for (k′ᵢ, k′) in enumerate(Utility.kValues())
            for n in 1:nBands
                result[n, kᵢ, k′ᵢ] = exp(-(k′ - k)^2/(4*σk^2))/sqrt(sqrt(2π)*σk)
            end
        end
    end
    return result
end

kSamples = 35
nBands = 2
lc = 1
maxIters = 10
Config.set("kSamples", kSamples)
Config.set("nBands", nBands)
Config.set("latticeConst", lc)
Config.set("maxIters", maxIters)
H0Bloch::Array{Float64, 2} = zeros((kSamples * nBands, kSamples * nBands))
t = 1
println("creating H0")
# println([x for x in Utility.indexIter()])
for (a, (kᵢ, k, n)) in enumerate(Utility.indexIter())
    H0Bloch[a, a] = -(-1)^n * t * cos(k * lc)
end
wv = wavefunctions()
W = Utility.wavefunctionToPlaneWave(wv)
H0 = Matrix(Hermitian(inv(W) * H0Bloch * W))
# H0 = H0Bloch
println("H0")
display(H0)
display(adjoint(H0))

# println("det:")
# println(det(wv[1, :, :]))
V = Utility.constructVfromFT(ftPotential)
(Δ, U) = ODA.solveInteracting(H0, V, wv)

V = Utility.constructVfromFT(ftPotential)
finalEnergy = Analysis.energyFromΔ(H0, V, Δ)
println("finalEnergy: ", finalEnergy)

# x = range(-π/lc, π/lc, length=100)
# E₊ = abs.(cos.(x .* lc))
# E₋ = -abs.(cos.(x .* lc))
# plot(x, E₊)
# plot!(x, E₋)
# kVals = Utility.kValues()
# dotx = zeros(kSamples * nBands)
# doty = zeros(kSamples * nBands)
# dotα = zeros(kSamples * nBands)
# for kᵢ in 1:kSamples
#     for n in 1:nBands
#         dotx[(n - 1) * kSamples + kᵢ] = kVals[kᵢ]
#         doty[(n - 1) * kSamples + kᵢ] = (-1)^n * abs(cos(kVals[kᵢ] * lc))
#         dotα[(n - 1) * kSamples + kᵢ] = occ[n, kᵢ]
#     end
# end
# plot!(dotx, doty, seriestype=:scatter, ma=dotα)
# png("myplot")