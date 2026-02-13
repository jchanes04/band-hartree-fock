using ITensors, Parameters, LinearAlgebra, Random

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

# This uses the product <s1 | s2>
function link_variable(ibandm::Index, state1::ITensor, state2::ITensor)
    state1_conj = conj(replaceind(state1, ibandm, ibandm'))

    M = state1_conj * state2
    M_mat = Matrix(M, ibandm, ibandm')
    detM = det(M_mat)

    if abs(detM) < 1e-6
        @warn "Near-singular overlap" abs(detM)
    end
    return detM / abs(detM)
end

# function compute_chern_number(problem::HFProblem{D, MG, P, HT, MS}, bands::BandSelection) where
#     {D, MG <: RectangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
#     @unpack momentum_grid, = problem.settings
#     momentum_indices = get_momentum_indices(momentum_grid)

#     if length(momentum_indices) != 2
#         throw(ErrorException("Chern number computation is only implemented for 2D systems."))
#     end
    
#     ik1, ik2 = momentum_indices

#     band_indices = compute_multiplet_indices(problem, bands)
#     ibandm = Index(length(band_indices), "multiplet")

#     energies, wavefunctions = get_noninteracting_bands(problem)
#     iband = uniqueind(energies, (ik1, ik2))
    
#     projector_tens = mapreduce(x -> onehot(ibandm => x[1]) * onehot(iband => x[2]), +, enumerate(band_indices))
#     # Keep only bands in the currently considered multiplet
#     projected_wavefunctions = projector_tens * wavefunctions

#     wrap_edges = momentum_grid.domain isa LatticeBZ && momentum_grid.wrap_edges

#     wavefunctions_mat = Matrix{ITensor}(undef, dim(ik1), dim(ik2))
#     for ik1_val in eachval(ik1), ik2_val in eachval(ik2)
#         wavefunctions_mat[ik1_val, ik2_val] = projected_wavefunctions * onehots((ik1, ik2), (ik1_val, ik2_val))
#     end

#     μ1_link_vars = Matrix{ComplexF64}(undef, dim(ik1) - 1, dim(ik2))
#     for ik1_val in 1:dim(ik1)-1, ik2_val in eachval(ik2)
#         ψk = wavefunctions_mat[ik1_val, ik2_val]
#         ψk_μ1 = wavefunctions_mat[ik1_val + 1, ik2_val]

#         μ1_link_vars[ik1_val, ik2_val] = link_variable(ibandm, ψk, ψk_μ1)
#     end
#     μ2_link_vars = Matrix{ComplexF64}(undef, dim(ik1), dim(ik2) - 1)
#     for ik1_val in eachval(ik1), ik2_val in 1:dim(ik2)-1
#         ψk = wavefunctions_mat[ik1_val, ik2_val]
#         ψk_μ2 = wavefunctions_mat[ik1_val, ik2_val + 1]

#         μ2_link_vars[ik1_val, ik2_val] = link_variable(ibandm, ψk, ψk_μ2)
#     end

#     field_matrix = Matrix{Float64}(undef, dim(ik1) - ((wrap_edges ? 0 : 1)), dim(ik2) - (wrap_edges ? 0 : 1))
#     flux = 0.0
#     for ik1_val in 1:dim(ik1)-1, ik2_val in 1:dim(ik2)-1
#         # I have no idea why this works yet
#         field_prod = angle(
#             μ1_link_vars[ik1_val, ik2_val] *
#             μ2_link_vars[ik1_val + 1, ik2_val] *
#             conj(μ1_link_vars[ik1_val, ik2_val + 1]) *
#             conj(μ2_link_vars[ik1_val, ik2_val])
#         )
#         field_sum = angle(μ1_link_vars[ik1_val, ik2_val]) +
#             angle(μ2_link_vars[ik1_val + 1, ik2_val]) -
#             angle(μ1_link_vars[ik1_val, ik2_val + 1]) -
#             angle(μ2_link_vars[ik1_val, ik2_val])

#         field = (field_prod - field_sum) / 2π
#         flux += field
#         field_matrix[ik1_val, ik2_val] = field
#     end

#     if wrap_edges
#         # The two wrapping edges
#         for ik1_val in 1:dim(ik1)-1
#             ψk = wavefunctions_mat[ik1_val, dim(ik2)]
#             ψk_μ2 = wavefunctions_mat[ik1_val, 1]
#             ψk_pk1 = wavefunctions_mat[ik1_val + 1, dim(ik2)]
#             ψk_pk1_μ2 = wavefunctions_mat[ik1_val + 1, 1]

#             # Wrapping in the μ2 direction at ik1
#             U_μ2 = link_variable(ibandm, ψk, ψk_μ2)
#             # Wrapping in the μ2 direction at ik1 + 1
#             U_μ2_pk1 = link_variable(ibandm, ψk_pk1, ψk_pk1_μ2)

#             field_prod = angle(
#                 μ1_link_vars[ik1_val, dim(ik2)] *
#                 U_μ2_pk1 *
#                 conj(μ1_link_vars[ik1_val, dim(ik2)]) *
#                 conj(U_μ2)
#             )
#             field_sum = angle(μ1_link_vars[ik1_val, dim(ik2)]) +
#                 angle(U_μ2_pk1) -
#                 angle(μ1_link_vars[ik1_val, dim(ik2)]) -
#                 angle(U_μ2)

#             field = (field_prod - field_sum) / 2π
#             flux += field
#             field_matrix[ik1_val, dim(ik2)] = field
#         end
#         for ik2_val in 1:dim(ik2)-1
#             ψk = wavefunctions_mat[dim(ik1), ik2_val]
#             ψk_pk2 = wavefunctions_mat[dim(ik1), ik2_val + 1]
#             ψk_μ1 = wavefunctions_mat[1, ik2_val]
#             ψk_pk2_μ1 = wavefunctions_mat[1, ik2_val + 1]

#             # Wrapping in the μ1 direction at ik2
#             U_μ1 = link_variable(ibandm, ψk, ψk_μ1)
#             # Wrapping in the μ1 direction at ik2 + 1
#             U_μ1_pk2 = link_variable(ibandm, ψk_pk2, ψk_pk2_μ1)

#             field_prod = angle(
#                 U_μ1 *
#                 μ2_link_vars[1, ik2_val] *
#                 conj(U_μ1_pk2) *
#                 conj(μ2_link_vars[dim(ik1), ik2_val])
#             )
#             field_sum = angle(U_μ1) +
#                 angle(μ2_link_vars[1, ik2_val]) -
#                 angle(U_μ1_pk2) -
#                 angle(μ2_link_vars[dim(ik1), ik2_val])

#             field = (field_prod - field_sum) / 2π
#             flux += field
#             field_matrix[dim(ik1), ik2_val] = field
#         end

#         # Last corner point
#         ψk = wavefunctions_mat[dim(ik1), dim(ik2)]
#         ψk_μ1 = wavefunctions_mat[1, dim(ik2)]
#         ψk_μ2 = wavefunctions_mat[dim(ik1), 1]
#         ψk_μ1_μ2 = wavefunctions_mat[1, 1]

#         U_μ1 = link_variable(ibandm, ψk, ψk_μ1)
#         U_μ2 = link_variable(ibandm, ψk, ψk_μ2)
#         U_μ1_pk2 = link_variable(ibandm, ψk_μ2, ψk_μ1_μ2)
#         U_μ2_pk1 = link_variable(ibandm, ψk_μ1, ψk_μ1_μ2)

#         field_prod = angle(
#             U_μ1 *
#             U_μ2_pk1 *
#             conj(U_μ1_pk2) *
#             conj(U_μ2)
#         )
#         field_sum = angle(U_μ1) +
#             angle(U_μ2_pk1) -
#             angle(U_μ1_pk2) -
#             angle(U_μ2)

#         field = (field_prod - field_sum) / 2π
#         flux += field
#         field_matrix[dim(ik1), dim(ik2)] = field
#     end

#     return flux, field_matrix
# end

function compute_chern_number(problem::HFProblem{D, MG, P, HT, MS}, bands::BandSelection) where
    {D, MG <: RectangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    if length(momentum_indices) != 2
        throw(ErrorException("Chern number computation is only implemented for 2D systems."))
    end
    
    ik1, ik2 = momentum_indices

    band_indices = compute_multiplet_indices(problem, bands)
    ibandm = Index(length(band_indices), "multiplet")

    energies, wavefunctions = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ik1, ik2))
    
    # Project to the bands of interest
    projector_tens = mapreduce(x -> onehot(ibandm => x[1]) * onehot(iband => x[2]), +, enumerate(band_indices))
    projected_wavefunctions = projector_tens * wavefunctions

    wrap_edges = momentum_grid.domain isa LatticeBZ && momentum_grid.wrap_edges

    # Store wavefunctions in matrix form
    wavefunctions_mat = Matrix{ITensor}(undef, dim(ik1), dim(ik2))
    for ik1_val in eachval(ik1), ik2_val in eachval(ik2)
        wavefunctions_mat[ik1_val, ik2_val] = projected_wavefunctions * onehots((ik1, ik2), (ik1_val, ik2_val))
    end

    # Compute link variables U1(k) = ⟨ψ(k)|ψ(k+μ1)⟩
    μ1_link_vars = Matrix{ComplexF64}(undef, dim(ik1) - 1, dim(ik2))
    for ik1_val in 1:dim(ik1)-1, ik2_val in eachval(ik2)
        ψk = wavefunctions_mat[ik1_val, ik2_val]
        ψk_μ1 = wavefunctions_mat[ik1_val + 1, ik2_val]

        # Check if link_variable computes ⟨ψk|ψk_μ1⟩ or ⟨ψk_μ1|ψk⟩
        # The standard convention is U_μ(k) = ⟨ψ(k)|ψ(k+μ)⟩
        μ1_link_vars[ik1_val, ik2_val] = link_variable(ibandm, ψk, ψk_μ1)
    end
    
    # Compute link variables U2(k) = ⟨ψ(k)|ψ(k+μ2)⟩
    μ2_link_vars = Matrix{ComplexF64}(undef, dim(ik1), dim(ik2) - 1)
    for ik1_val in eachval(ik1), ik2_val in 1:dim(ik2)-1
        ψk = wavefunctions_mat[ik1_val, ik2_val]
        ψk_μ2 = wavefunctions_mat[ik1_val, ik2_val + 1]

        μ2_link_vars[ik1_val, ik2_val] = link_variable(ibandm, ψk, ψk_μ2)
    end

    # Initialize field matrix
    field_matrix = Matrix{Float64}(undef, dim(ik1) - ((wrap_edges ? 0 : 1)), dim(ik2) - (wrap_edges ? 0 : 1))
    flux = 0.0
    
    # Main loop for interior plaquettes
    for ik1_val in 1:dim(ik1)-1, ik2_val in 1:dim(ik2)-1
        # Standard Fukui formula: F12(k) = Im[ln(U1(k)U2(k+μ1)U1*(k+μ2)U2*(k))]
        # The product inside the ln is:
        # U1(k) * U2(k+μ1) * conj(U1(k+μ2)) * conj(U2(k))
        product = μ1_link_vars[ik1_val, ik2_val] *
                  μ2_link_vars[ik1_val + 1, ik2_val] *
                  conj(μ1_link_vars[ik1_val, ik2_val + 1]) *
                  conj(μ2_link_vars[ik1_val, ik2_val])
        
        # The flux through this plaquette
        field = angle(product) / (2π)
        
        # Alternative: field = mod(angle(product), 2π) / (2π) to ensure [0, 1)
        # But angle() returns (-π, π], so field ∈ (-0.5, 0.5]
        # We want field ∈ (-0.5, 0.5] and then round to nearest integer
        
        flux += field
        field_matrix[ik1_val, ik2_val] = field
    end

    if wrap_edges
        # Handle plaquettes at the μ2 boundary (wrapping in ik2 direction)
        for ik1_val in 1:dim(ik1)-1
            ψk = wavefunctions_mat[ik1_val, dim(ik2)]
            ψk_μ2 = wavefunctions_mat[ik1_val, 1]
            ψk_pk1 = wavefunctions_mat[ik1_val + 1, dim(ik2)]
            ψk_pk1_μ2 = wavefunctions_mat[ik1_val + 1, 1]

            # Wrapping link in μ2 direction at ik1
            U_μ2 = link_variable(ibandm, ψk, ψk_μ2)
            # Wrapping link in μ2 direction at ik1 + 1
            U_μ2_pk1 = link_variable(ibandm, ψk_pk1, ψk_pk1_μ2)

            # Product for the boundary plaquette
            product = μ1_link_vars[ik1_val, dim(ik2)] *
                      U_μ2_pk1 *
                      conj(μ1_link_vars[ik1_val, dim(ik2)]) *
                      conj(U_μ2)
            
            field = angle(product) / (2π)
            flux += field
            field_matrix[ik1_val, dim(ik2)] = field
        end
        
        # Handle plaquettes at the μ1 boundary (wrapping in ik1 direction)
        for ik2_val in 1:dim(ik2)-1
            ψk = wavefunctions_mat[dim(ik1), ik2_val]
            ψk_pk2 = wavefunctions_mat[dim(ik1), ik2_val + 1]
            ψk_μ1 = wavefunctions_mat[1, ik2_val]
            ψk_pk2_μ1 = wavefunctions_mat[1, ik2_val + 1]

            # Wrapping link in μ1 direction at ik2
            U_μ1 = link_variable(ibandm, ψk, ψk_μ1)
            # Wrapping link in μ1 direction at ik2 + 1
            U_μ1_pk2 = link_variable(ibandm, ψk_pk2, ψk_pk2_μ1)

            # Product for the boundary plaquette
            product = U_μ1 *
                      μ2_link_vars[1, ik2_val] *
                      conj(U_μ1_pk2) *
                      conj(μ2_link_vars[dim(ik1), ik2_val])
            
            field = angle(product) / (2π)
            flux += field
            field_matrix[dim(ik1), ik2_val] = field
        end

        # Handle the corner plaquette (wrapping in both directions)
        ψk = wavefunctions_mat[dim(ik1), dim(ik2)]
        ψk_μ1 = wavefunctions_mat[1, dim(ik2)]
        ψk_μ2 = wavefunctions_mat[dim(ik1), 1]
        ψk_μ1_μ2 = wavefunctions_mat[1, 1]

        U_μ1 = link_variable(ibandm, ψk, ψk_μ1)
        U_μ2 = link_variable(ibandm, ψk, ψk_μ2)
        U_μ1_pk2 = link_variable(ibandm, ψk_μ2, ψk_μ1_μ2)
        U_μ2_pk1 = link_variable(ibandm, ψk_μ1, ψk_μ1_μ2)

        # Product for the corner plaquette
        product = U_μ1 *
                  U_μ2_pk1 *
                  conj(U_μ1_pk2) *
                  conj(U_μ2)
        
        field = angle(product) / (2π)
        flux += field
        field_matrix[dim(ik1), dim(ik2)] = field
    end

    # The Chern number should be an integer
    # Round to nearest integer to handle numerical errors
    chern_number = round(Int, flux)
    
    # If still getting wrong sign, check:
    # 1. The definition of link_variable - does it compute ⟨a|b⟩ or ⟨b|a⟩?
    # 2. Try returning -flux instead of flux
    # 3. Check if wavefunctions are normalized correctly
    
    return flux, field_matrix, chern_number
end