using ITensors, Parameters, LinearAlgebra

using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, RectangularGrid, UniformMomentum, ProblemSettings, HFProblem

using .Utils

abstract type BandSelection end

struct FixedBandSelection <: BandSelection
    indices::AbstractVector{Int}
end

function compute_multiplet_indices(problem::HFProblem, band_selection::FixedBandSelection)
    return band_selection.indices
end

function extract_multiplet_block(wavefunctions::ITensor, k_vals::NTuple{2, Pair{Index, Int}}, )
    return wavefunctions * onehot(k_vals[1]) * onehot(k_vals[2])
end

function link_variable(ibandm::Index, state1::ITensor, state2::ITensor)
    state2_p = replaceind(state2, ibandm, ibandm')

    M = state1 * state2_p
    M_mat = Matrix(M, ibandm, ibandm')
    detM = det(M_mat)
    return detM / abs(detM)
end

function compute_chern_number(problem::HFProblem{D, MG, P, HT, MS}, bands::BandSelection) where
    {D, MG <: RectangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    if length(momentum_indices) != 2
        throw(ErrorException("Chern number computation is only implemented for 2D systems. Exactly one of the momentum indices must have only one possible value."))
    end
    
    ik1, ik2 = momentum_indices

    band_indices = compute_multiplet_indices(problem, bands)
    ibandm = Index(length(band_indices), "multiplet")

    energies, wavefunctions = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ik1, ik2))
    
    projector_tens = mapreduce(x -> onehot(ibandm => x[1]) * onehot(iband => x[2]), +, enumerate(band_indices))
    # Keep only bands in the currently considered multiplet
    projected_wavefunctions = projector_tens * wavefunctions

    field_matrix = Matrix{Float64}(undef, dim(ik1) - 1, dim(ik2) - 1)
    flux = 0.0
    for ik1_val in 1:dim(ik1)-1,
        ik2_val in 1:dim(ik2)-1
        ψk = projected_wavefunctions * onehot(ik1 => ik1_val) * onehot(ik2 => ik2_val)
        ψk_1 = projected_wavefunctions * onehot(ik1 => ik1_val + 1) * onehot(ik2 => ik2_val)
        ψk_2 = projected_wavefunctions * onehot(ik1 => ik1_val) * onehot(ik2 => ik2_val + 1)
        ψk_1_2 = projected_wavefunctions * onehot(ik1 => ik1_val + 1) * onehot(ik2 => ik2_val + 1)

        U_1 = link_variable(ibandm, ψk, ψk_1)
        U_2 = link_variable(ibandm, ψk, ψk_2)
        U_2_1_2 = link_variable(ibandm, ψk_2, ψk_1_2)
        U_1_1_2 = link_variable(ibandm, ψk_1, ψk_1_2)


        ang = angle(U_1 * U_2_1_2 / (U_2 * U_1_1_2))
        field_matrix[ik1_val, ik2_val] = ang
        flux += ang
    end

    return flux / (2π), field_matrix
end