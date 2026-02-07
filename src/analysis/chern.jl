using ITensors, Parameters, LinearAlgebra

using ..BandHartreeFock
using ..BandHartreeFock: AbstractPotential, HartreeTreatment, UniformGrid, UniformMomentum, ProblemSettings, HFProblem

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

function compute_chern_number(problem::HFProblem{P, HT, MS, PS}, bands::BandSelection) where
    {P <: AbstractPotential, HT <: HartreeTreatment, MS <: UniformMomentum, PS <: ProblemSettings{MG}} where
    {MG <: UniformGrid}
    @unpack momentum_indices, = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    
    # Pick which indices ik1, ik2 serve as 2D indices and which index ik0 is excluded
    if dim(ikμ1) == 1
        ik0 = ikμ1
        ik1 = ikμ2
        ik2 = ikμ3
    elseif dim(ikμ2) == 1
        ik0 = ikμ2
        ik1 = ikμ1
        ik2 = ikμ3
    elseif dim(ikμ3) == 1
        ik0 = ikμ3
        ik1 = ikμ1
        ik2 = ikμ2
    else
        throw(ErrorException("Chern number computation is only implemented for 2D systems. Exactly one of the momentum indices must have only one possible value."))
    end

    band_indices = compute_multiplet_indices(problem, bands)
    ibandm = Index(length(band_indices), "multiplet")

    energies, wavefunctions = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ikμ1, ikμ2, ikμ3))
    
    projector_tens = mapreduce(x -> onehot(ibandm => x[1]) * onehot(iband => x[2]), +, enumerate(band_indices))
    # Keep only bands in the currently considered multiplet
    projected_wavefunctions = projector_tens * wavefunctions
    # Keep only the in-plane momentum indices
    flattened_wavefunctions = projected_wavefunctions * onehot(ik0 => 1)

    flux = 0.0
    for ik1_val in 1:dim(ik1)-1,
        ik2_val in 1:dim(ik2)-1
        ψk = flattened_wavefunctions * onehot(ik1 => ik1_val) * onehot(ik2 => ik2_val)
        ψk_1 = flattened_wavefunctions * onehot(ik1 => ik1_val + 1) * onehot(ik2 => ik2_val)
        ψk_2 = flattened_wavefunctions * onehot(ik1 => ik1_val) * onehot(ik2 => ik2_val + 1)
        ψk_1_2 = flattened_wavefunctions * onehot(ik1 => ik1_val + 1) * onehot(ik2 => ik2_val + 1)

        U_1 = link_variable(ibandm, ψk, ψk_1)
        U_2 = link_variable(ibandm, ψk, ψk_2)
        U_2_1_2 = link_variable(ibandm, ψk_2, ψk_1_2)
        U_1_1_2 = link_variable(ibandm, ψk_1, ψk_1_2)

        flux += angle(U_1 * U_2_1_2 / (U_2 * U_1_1_2))
    end

    return flux / (2π)
end