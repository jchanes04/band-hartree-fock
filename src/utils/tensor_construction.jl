using ITensors, Parameters
using ..BandHartreeFock

function construct_density_matrix_tensor(problem::HFProblem, wavefunctions::ITensor, mixings::ITensor)
    @unpack ikx, iky, ikz, iorbs = problem.settings
    iband = uniqueind(mixings, (ikx, iky, ikz))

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

    ρ_unfolded = ITensor(ikx, iky, ikz, iorbs..., iorbs_p...)

    for ikx_val in eachval(ikx), iky_val in eachval(iky), ikz_val in eachval(ikz)
        U = wavefunctions *
            onehot(ikx => ikx_val) *
            onehot(iky => iky_val) *
            onehot(ikz => ikz_val)

        mixing_mat = sum(
            mixings[
                ikx => ikx_val,
                iky => iky_val,
                ikz => ikz_val,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ_unfolded +=
            U * mixing_mat * U_dag *
            onehot(ikx => ikx_val) *
            onehot(iky => iky_val) *
            onehot(ikz => ikz_val)
    end

    ρ = ρ_unfolded * folding_tens_diagonal

    println("Density matrix constructed!")
    return ρ
end

function construct_unfolded_density_matrix_tensor(problem::HFProblem, wavefunctions::ITensor, mixings::ITensor)
    @unpack ikx, iky, ikz, iorbs = problem.settings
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

# TODO: evaluate whether this is necessary?
function construct_central_potential(ft_potential::Function, settings::ProblemSettings)
    @unpack ikx, iky, ikz, momentum_grid = settings

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)

    A_array = [
        let
            wrapped = wrap_to_BZ(settings, (kx - kxp, ky - kyp, kz - kzp))
            ft_potential(norm(wrapped))
        end
        for kx in kx_grid, ky in ky_grid, kz in kz_grid,
            kxp in kx_grid, kyp in ky_grid, kzp in kz_grid
    ]

    momentum_transfer_tensor = ITensor(
        reshape(A_array,
            length(kx_grid), length(ky_grid), length(kz_grid),
            length(kx_grid), length(ky_grid), length(kz_grid)),
        ikx, iky, ikz,
        ikx', iky', ikz'
    )

    return CentralPotential(
        ft_potential,
        momentum_transfer_tensor
    )
end

function compute_fock_tensor(problem::HFProblem{P, HT, MS}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack ikx, iky, ikz, momentum_grid, iorbs, = problem.settings
    
    println("Constructing Fock tensor...")

    momentum_conservation_tens = get_momentum_conservation_tens(problem)
    ikr, ifold = get_folding_indices(problem)
    folding_map, unfolding_map = get_folding_maps(problem)

    V_tens = problem.interaction.tensor

    result = ITensor(inds(ρ_tens)...)

    # O(# gridpoints^2) computation, could be turned into O(# reduced points * (# pseudobands)^2)
    for ikx_val_1 in eachval(ikx), iky_val_1 in eachval(iky), ikz_val_1 in eachval(ikz),
        ikx_val_3 in eachval(ikx), iky_val_3 in eachval(iky), ikz_val_3 in eachval(ikz)
        
        folded_vals_1 = get(folding_map, (ikx_val_1, iky_val_1, ikz_val_1), nothing)
        folded_vals_3 = get(folding_map, (ikx_val_3, iky_val_3, ikz_val_3), nothing)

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

            ikx_val_4, iky_val_4, ikz_val_4 = ik_vals_4
            V_entry = V_tens * onehots(
                (ikx, iky, ikz, ikx', iky', ikz'),
                (ikx_val_1, iky_val_1, ikz_val_1, ikx_val_4, iky_val_4, ikz_val_4)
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

function compute_hartree_tensor(problem::HFProblem{P, HT}, ρ_tens::ITensor) where {P, HT <: NoHartree}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(problem::HFProblem{P, HT}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: NeutralizingBackground}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

function compute_n_tens(problem::HFProblem{P, HT, MS}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack iorbs, = problem.settings

    ρ_orb_traced = ρ_tens * mapreduce(i -> delta(i, prime(i)), *, values(iorbs))
    return ρ_orb_traced
end

function compute_hartree_tensor(problem::HFProblem{P, HT, MS}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: FullHartree, MS <: FoldedMomentum}
    @unpack ikx, iky, ikz, momentum_grid, iorbs, = problem.settings
    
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
    for ikx_val_1 in eachval(ikx), iky_val_1 in eachval(iky), ikz_val_1 in eachval(ikz),
        ikx_val_3 in eachval(ikx), iky_val_3 in eachval(iky), ikz_val_3 in eachval(ikz)
        
        folded_vals_1 = folding_map[(ikx_val_1, iky_val_1, ikz_val_1)]
        folded_vals_3 = folding_map[(ikx_val_3, iky_val_3, ikz_val_3)]

        if folded_vals_1 === nothing || folded_vals_3 === nothing
            throw(ErrorException("Failed to find folded gridpoint in map"))
        end

        if folded_vals_1[1] !== folded_vals_3[1]
            continue
        end

        V_entry = V_tens * onehots(
            (ikx, iky, ikz, ikx', iky', ikz'),
            (ikx_val_1, iky_val_1, ikz_val_1, ikx_val_3, iky_val_3, ikz_val_3)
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
