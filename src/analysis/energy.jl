# Resolve user inputs through the same result cache used by the solver API.
_energy_state(problem, density::AbstractFullTensor) = density
_energy_state(problem, result::HFResult) = result.ρ_final
_energy_state(problem, settings::SolverSettings) = get_interacting_result(problem, settings).ρ_final

function _check_energy_blocks(density::AbstractFullTensor, hamiltonian::AbstractFullTensor)
    typeof(density) === typeof(hamiltonian) ||
        throw(ArgumentError("Density has the wrong momentum structure."))
    length(density.tensors) == length(hamiltonian.tensors) ||
        throw(DimensionMismatch("Density and Hamiltonian block counts differ."))
    for (block, (rho, h0)) in enumerate(zip(density.tensors, hamiltonian.tensors))
        issetequal(inds(rho), inds(h0)) ||
            throw(ArgumentError("Density block $block indices differ from the Hamiltonian."))
        rows = Utils._operator_row_inds(h0)
        matrix = Utils._operator_matrix(rho, rows)
        all(isfinite, matrix) || throw(ArgumentError("Density block $block contains nonfinite entries."))
        isapprox(matrix, matrix'; atol=1e-12, rtol=1e-10) ||
            throw(ArgumentError("Density block $block is not Hermitian."))
    end
    return nothing
end

function _energy_inputs(problem::HFProblem, density::AbstractFullTensor)
    h0 = problem.hamiltonian
    if problem.momentum_structure isa FoldedMomentum
        if density isa FullTensor
            _check_energy_blocks(density, h0)
            density = fold_full_tensor(problem, density)
        end
        h0 = fold_full_tensor(problem, h0)
    end
    _check_energy_blocks(density, h0)
    return density, h0
end

function _energy_value(problem::HFProblem, density::AbstractFullTensor, h0::AbstractFullTensor)
    delta = problem.reference_density === nothing ? density : density - problem.cache.prepared_reference
    workspace = Utils.interaction_workspace(problem)
    hartree = compute_hartree_tensor(problem, delta; workspace)
    fock = compute_fock_tensor(problem, delta; workspace)
    grid_energy = real_inner(delta, h0) +
        (real_inner(delta, hartree) - real_inner(delta, fock)) / 2
    return get_momentum_weight(problem.settings.momentum_grid) * grid_energy
end

function compute_energy(
    problem::HFProblem, state::Union{AbstractFullTensor, HFResult, SolverSettings}
)
    density, h0 = _energy_inputs(problem, _energy_state(problem, state))
    return _energy_value(problem, density, h0)
end

function compute_free_energy(
    problem::HFProblem, state::Union{AbstractFullTensor, HFResult, SolverSettings};
    temperature::Real
)
    isfinite(temperature) && temperature >= 0 ||
        throw(ArgumentError("Temperature must be finite and nonnegative."))
    density, h0 = _energy_inputs(problem, _energy_state(problem, state))
    negative_entropy = HartreeFock._density_entropy(density; context="Free-energy density")
    return _energy_value(problem, density, h0) +
        temperature * get_momentum_weight(problem.settings.momentum_grid) * negative_entropy
end
