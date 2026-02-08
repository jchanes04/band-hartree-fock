using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: CentralInteraction

function construct_density_matrix_tensor(problem::HFProblem, wavefunctions::ITensor, mixings::ITensor)
    @unpack momentum_indices, iorbs = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    iband = uniqueind(mixings, (ikμ1, ikμ2, ikμ3))

    println("Constructing density matrix...")

    iorbs_p = map(prime, iorbs)
    iband_p = prime(iband)

    folding_tens = get_folding_tensor(problem)
    ikr, ifold = get_folding_indices(problem)
    ifold_p = prime(ifold)
    ifold_pp = prime(ifold_p)

    folding_tens_relabled = replaceind(folding_tens, ifold, ifold_pp)

    diagonalize_fold_tens = ITensor(ifold, ifold_p, ifold_pp)
    for ifold_val in eachval(ifold)
        diagonalize_fold_tens += onehots((ifold, ifold_p, ifold_pp), (ifold_val, ifold_val, ifold_val))
    end

    folding_tens_diagonal = folding_tens_relabled * diagonalize_fold_tens

    ρ_unfolded = ITensor(ikμ1, ikμ2, ikμ3, iorbs..., iorbs_p...)

    for ikμ1_val in eachval(ikμ1), ikμ2_val in eachval(ikμ2), ikμ3_val in eachval(ikμ3)
        U = wavefunctions *
            onehot(ikμ1 => ikμ1_val) *
            onehot(ikμ2 => ikμ2_val) *
            onehot(ikμ3 => ikμ3_val)

        mixing_mat = sum(
            mixings[
                ikμ1 => ikμ1_val,
                ikμ2 => ikμ2_val,
                ikμ3 => ikμ3_val,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ_unfolded +=
            U * mixing_mat * U_dag *
            onehot(ikμ1 => ikμ1_val) *
            onehot(ikμ2 => ikμ2_val) *
            onehot(ikμ3 => ikμ3_val)
    end

    ρ = ρ_unfolded * folding_tens_diagonal

    println("Density matrix constructed!")
    return ρ
end

function construct_unfolded_density_matrix_tensor(problem::HFProblem, wavefunctions::ITensor, mixings::ITensor)
    @unpack iorbs, = problem.settings
    println("Constructing density matrix...")

    iorbs_p = map(prime, iorbs)

    ikr, ifold = get_folding_indices(problem)
    ifold_p = prime(ifold)
    iband = uniqueind(mixings, ikr)
    iband_p = prime(iband)

    ρ = ITensor(ikr, ifold, ifold', iorbs..., iorbs_p...)

    for ikr_val in eachval(ikr)
        U = wavefunctions * onehot(ikr => ikr_val)

        mixing_mat = sum(
            mixings[
                ikr => ikr_val,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., ifold, iband), (iorbs_p..., ifold_p, iband_p)))

        ρ +=
            U * mixing_mat * U_dag *
            onehot(ikr => ikr_val)
    end

    println("Density matrix constructed!")
    return ρ
end

# FIX LATER
# TODO: evaluate whether this is necessary?
function construct_central_interaction(ft_potential::Function, settings::ProblemSettings)
    @unpack momentum_indices, momentum_grid = settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    N1, N2, N3 = dim(ikμ1), dim(ikμ2), dim(ikμ3)

    A_array = [
        let
            wrapped = wrap_to_BZ(settings, k .- kp)
            ft_potential(norm(wrapped))
        end
        for (_, k) in get_momentum_gridpoints(momentum_grid),
            (_, kp) in get_momentum_gridpoints(momentum_grid)
    ]

    momentum_transfer_tensor = ITensor(
        reshape(A_array,
            N1, N2, N3,
            N1, N2, N3),
        ikμ1, ikμ2, ikμ3,
        ikμ1', ikμ2', ikμ3'
    )

    return CentralInteraction(
        ft_potential,
        momentum_transfer_tensor
    )
end

function compute_fock_tensor(problem::HFProblem{D, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, MG <: MomentumGrid, P <: CentralInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack momentum_indices, momentum_grid, iorbs, = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    
    println("Constructing Fock tensor...")

    momentum_conservation_tens = get_momentum_conservation_tens(problem)
    ikr, ifold = get_folding_indices(problem)
    folding_map, unfolding_map = get_folding_maps(problem)

    V_tens = problem.interaction.tensor

    result = ITensor(inds(ρ_tens)...)

    # O(# gridpoints^2) computation, could be turned into O(# reduced points * (# pseudobands)^2)
    for ikμ1_val_1 in eachval(ikμ1), ikμ2_val_1 in eachval(ikμ2), ikμ3_val_1 in eachval(ikμ3),
        ikμ1_val_3 in eachval(ikμ1), ikμ2_val_3 in eachval(ikμ2), ikμ3_val_3 in eachval(ikμ3)
        
        folded_vals_1 = get(folding_map, (ikμ1_val_1, ikμ2_val_1, ikμ3_val_1), nothing)
        folded_vals_3 = get(folding_map, (ikμ1_val_3, ikμ2_val_3, ikμ3_val_3), nothing)

        if folded_vals_1 === nothing || folded_vals_3 === nothing
            throw(ErrorException("Failed to find folded gridpoint in map"))
        end

        if folded_vals_1[1] !== folded_vals_3[1]
            continue
        end

        for ikr_val in eachval(ikr),
            alpha_2 in eachval(ifold),
            alpha_4 in eachval(ifold)

            ik_vals_4 = get(unfolding_map, (ikr_val, alpha_4), nothing)
            if ik_vals_4 === nothing
                continue
            end

            ikμ1_val_4, ikμ2_val_4, ikμ3_val_4 = ik_vals_4
            V_entry = V_tens * onehots(
                (ikμ1, ikμ2, ikμ3, ikμ1', ikμ2', ikμ3'),
                (ikμ1_val_1, ikμ2_val_1, ikμ3_val_1, ikμ1_val_4, ikμ2_val_4, ikμ3_val_4)
            )

            ρ_entries = ρ_tens * onehots((ikr, ifold, ifold'), (ikr_val, alpha_4, alpha_2))
            momentum_conservation_entry = momentum_conservation_tens * onehots(
                (ifold, ifold', ifold'', ifold'''),
                (folded_vals_1[2], alpha_2, folded_vals_3[2], alpha_4)
            )
            result += V_entry * ρ_entries * momentum_conservation_entry * onehots(
                (ikr, ifold, ifold'),
                (ikr_val, folded_vals_1[2], folded_vals_3[2])
            )
        end
    end

    println("Fock tensor constructed!")
    # TODO: check for normalization factor
    return result
end

function compute_hartree_tensor(problem::HFProblem{D, MG, P, HT}, ρ_tens::ITensor) where
    {D, MG <: MomentumGrid, P, HT <: NoHartree}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(problem::HFProblem{D, MG, P, HT}, ρ_tens::ITensor) where
    {D, MG <: MomentumGrid, P <: CentralInteraction, HT <: NeutralizingBackground}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

function compute_n_tens(problem::HFProblem{D, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, MG <: MomentumGrid, P <: CentralInteraction, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack iorbs, = problem.settings

    ρ_orb_traced = ρ_tens * mapreduce(i -> delta(i, prime(i)), *, values(iorbs))
    return ρ_orb_traced
end

function compute_hartree_tensor(problem::HFProblem{D, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, MG <: MomentumGrid, P <: CentralInteraction, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack momentum_indices, momentum_grid, iorbs, = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    
    println("Constructing Hartree tensor...")

    momentum_conservation_tens = get_momentum_conservation_tens(problem)
    ikr, ifold = get_folding_indices(problem)
    folding_map, _ = get_folding_maps(problem)

    n_tens = compute_n_tens(problem, ρ_tens)
    # We want to contract n_(alpha_4, alpha_2) so we replace the first
    # folding index with the fourth. The second folding index happens to stay the same.
    n_reindexed = replaceind(n_tens, ifold, ifold''')

    V_tens = problem.interaction.tensor

    result = ITensor(inds(ρ_tens)...)

    # O(# gridpoints^2) computation, could be turned into O(# reduced points * (# pseudobands)^2)
    for ikμ1_val_1 in eachval(ikμ1), ikμ2_val_1 in eachval(ikμ2), ikμ3_val_1 in eachval(ikμ3),
        ikμ1_val_3 in eachval(ikμ1), ikμ2_val_3 in eachval(ikμ2), ikμ3_val_3 in eachval(ikμ3)
        
        folded_vals_1 = folding_map[(ikμ1_val_1, ikμ2_val_1, ikμ3_val_1)]
        folded_vals_3 = folding_map[(ikμ1_val_3, ikμ2_val_3, ikμ3_val_3)]

        if folded_vals_1 === nothing || folded_vals_3 === nothing
            throw(ErrorException("Failed to find folded gridpoint in map"))
        end

        if folded_vals_1[1] !== folded_vals_3[1]
            continue
        end

        V_entry = V_tens * onehots(
            (ikμ1, ikμ2, ikμ3, ikμ1', ikμ2', ikμ3'),
            (ikμ1_val_1, ikμ2_val_1, ikμ3_val_1, ikμ1_val_3, ikμ2_val_3, ikμ3_val_3)
        )

        for ikr_val_2 in eachval(ikr)
            density_term = (n_reindexed * onehot(ikr => ikr_val_2)) *
                momentum_conservation_tens *
                onehots((ifold, ifold''), (folded_vals_1[2], folded_vals_3[2]))
            orbital_delta = mapreduce(i -> delta(i, prime(i)), *, values(iorbs))
            result += V_entry * density_term * orbital_delta * onehots(
                (ikr, ifold, ifold'),
                (folded_vals_1[1], folded_vals_1[2], folded_vals_3[2])
            )
        end
    end

    println("Hartree tensor constructed!")
    return result
end
