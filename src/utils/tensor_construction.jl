using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: CentralInteraction, AbstractInteraction

function construct_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    wavefunctions::ITensor,
    mixings::ITensor
) where {D, N, MG <: MomentumGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    iband = uniqueind(mixings, momentum_indices)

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

    ρ_unfolded = ITensor(momentum_indices..., iorbs..., iorbs_p...)

    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        U = wavefunctions * onehots(momentum_indices, ik_vals)

        mixing_mat = sum(
            mixings[
                [
                    ik => ik_val for (ik, ik_val) in zip(momentum_indices, ik_vals)
                ]...,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ_unfolded +=
            U * mixing_mat * U_dag *
            onehots(momentum_indices, ik_vals)
    end

    ρ = ρ_unfolded * folding_tens_diagonal

    return ρ
end

function construct_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    wavefunctions::ITensor,
    mixings::ITensor
) where {D, N, MG <: MomentumGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    iband = uniqueind(mixings, momentum_indices)

    iorbs_p = map(prime, iorbs)
    iband_p = prime(iband)

    ρ = ITensor(momentum_indices..., iorbs..., iorbs_p...)

    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        U = wavefunctions * onehots(momentum_indices, ik_vals)

        mixing_mat = sum(
            mixings[
                [
                    ik => ik_val for (ik, ik_val) in zip(momentum_indices, ik_vals)
                ]...,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ +=
            U * mixing_mat * U_dag *
            onehots(momentum_indices, ik_vals)
    end

    return ρ
end

function construct_unfolded_density_matrix_tensor(problem::HFProblem, wavefunctions::ITensor, mixings::ITensor)
    @unpack iorbs, = problem.settings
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

function construct_central_interaction(ft_potential::Function, settings::ProblemSettings)
    @unpack momentum_grid, = settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    grid_dims = map(dim, momentum_indices)

    A_array = [
        let
            wrapped = momentum_grid.domain isa LatticeBZ ?
                wrap_to_BZ(k .- kp, momentum_grid.domain) :
                k .- kp
            ft_potential(norm(wrapped))
        end
        for (_, k) in get_momentum_gridpoints(momentum_grid),
            (_, kp) in get_momentum_gridpoints(momentum_grid)
    ]

    momentum_transfer_tensor = ITensor(
        reshape(
            A_array,
            grid_dims...,
            grid_dims...
        ),
        momentum_indices...,
        momentum_indices_p...
    )

    return CentralInteraction(
        ft_potential,
        momentum_transfer_tensor
    )
end

function compute_fock_tensor(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P <: CentralInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack momentum_grid, iorbs, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    
    momentum_conservation_tens = get_momentum_conservation_tens(problem)
    ikr, ifold = get_folding_indices(problem)
    folding_map, unfolding_map = get_folding_maps(problem)

    V_tens = problem.interaction.tensor

    result = ITensor(inds(ρ_tens)...)

    # O(# gridpoints^2) computation, could be turned into O(# reduced points * (# pseudobands)^2)
    for (ik_vals_1, _) in get_momentum_gridpoints(momentum_grid),
        (ik_vals_3, _) in get_momentum_gridpoints(momentum_grid)
        
        folded_vals_1 = get(folding_map, ik_vals_1, nothing)
        folded_vals_3 = get(folding_map, ik_vals_3, nothing)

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

            V_entry = V_tens * onehots(
                (momentum_indices..., momentum_indices_p...),
                (ik_vals_1..., ik_vals_4...)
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

    return result
end

function compute_fock_tensor(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P <: CentralInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    V_tens = problem.interaction.tensor
    result = replaceinds(ρ_tens * V_tens, momentum_indices_p, momentum_indices)
    result ./= num_gridpoints

    return result
end

function compute_hartree_tensor(problem::HFProblem{D, N, MG, P, HT}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P, HT <: NoHartree}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(problem::HFProblem{D, N, MG, P, HT}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P <: CentralInteraction, HT <: NeutralizingBackground}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

function compute_n_tens(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P <: CentralInteraction, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack iorbs, = problem.settings

    ρ_orb_traced = ρ_tens * mapreduce(i -> delta(i, prime(i)), *, values(iorbs))
    return ρ_orb_traced
end

function compute_hartree_tensor(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P <: CentralInteraction, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack momentum_grid, iorbs, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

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
    for (ik_vals_1, _) in get_momentum_gridpoints(momentum_grid),
        (ik_vals_3, _) in get_momentum_gridpoints(momentum_grid)
        
        folded_vals_1 = folding_map[ik_vals_1]
        folded_vals_3 = folding_map[ik_vals_3]

        if folded_vals_1 === nothing || folded_vals_3 === nothing
            throw(ErrorException("Failed to find folded gridpoint in map"))
        end

        if folded_vals_1[1] !== folded_vals_3[1]
            continue
        end

        V_entry = V_tens * onehots(
            (momentum_indices..., momentum_indices_p...),
            (ik_vals_1..., ik_vals_3...)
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

    return result
end
