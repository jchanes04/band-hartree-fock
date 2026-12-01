# Expand selected-state callbacks over spectators for the independent direct sum.
function expanded_potential(problem, potential, names, radial)
    orbs = problem.settings.iorbs
    states = vec([NamedTuple{keys(orbs)}(Tuple(c)) for c in CartesianIndices(map(dim, values(orbs)))])
    select(s) = NamedTuple{names}(map(n -> s[n], names))
    grid = problem.settings.momentum_grid
    points = [k for (_, k) in get_momentum_gridpoints(grid)]
    return [let q = wrap_to_BZ(k-kp, grid.domain)
        potential(radial ? norm(q) : q, select(a), select(b))
    end for k in points, kp in points, a in states, b in states]
end

@testset "Interactions and reference densities" begin
    @testset "Direct Hartree and exchange sums" begin
        # Each case adds a distinct behavior, rather than multiplying every option.
        cases = ((:uniform, FullHartree(), true, ()),
                 (:uniform, FullHartree(), true, (:spin,)),
                 (:fourfold, NeutralizingBackground(), false, (:valley,)),
                 (:ragged, FullHartree(), false, ()),
                 (:uniform, NoHartree(), true, ()))
        for (kind, hartree, radial, names) in cases
            base = test_problem(kind; hartree, multi=!isempty(names))
            constructor = radial ? construct_central_interaction : construct_momentum_conserving_interaction
            scalar(q) = 0.3/sqrt(0.5+(radial ? q^2 : dot(q, q)+0.1q[1]^2))
            potential(q, a, b) = scalar(q)*(1+0.1sum(values(a))+0.1sum(values(b)))
            interaction = isempty(names) ? constructor(scalar, base.settings) :
                constructor(potential, base.settings; orbital_indices=names)
            problem = copy_problem(base; interaction)
            rho = random_density(problem)
            table = isempty(names) ? nothing : expanded_potential(problem, potential, names, radial)
            href, fref = reference_interactions(problem, rho; orbital_values=table)
            @test norm(compute_hartree_tensor(problem, rho)-href) < 1e-10
            @test norm(compute_fock_tensor(problem, rho)-fref) < 1e-10
            @test all((compute_hartree_tensor(problem, rho)-compute_fock_tensor(problem, rho)).tensors) do block
                isapprox(operator_matrix(block), operator_matrix(block)'; atol=1e-12)
            end
        end
    end

    @testset "Physical continuum coupling and cutoff independence" begin
        responses = []
        for count in (3, 5)
            grid = construct_parallelogram_grid(ContinuumDomain{1}(), (count,); grid_basis=(SVector(0.2),))
            orb = Index(2, "orb")
            settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
            hamiltonian = build_full_tensor(settings) do k, _
                ITensor(zeros(2, 2), orb, orb')
            end
            problem = HFProblem(; hamiltonian, settings, interaction=construct_central_interaction(q -> 1.5, settings),
                hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
            # Occupy only k=0: extending an empty cutoff must not dilute the interaction.
            rho = build_full_tensor(settings) do k, _
                ITensor(Matrix(Diagonal(iszero(k[1]) ? [0.6, 0.4] : [0.0, 0.0])), orb, orb')
            end
            h = Array(first(compute_hartree_tensor(problem, rho).tensors), orb, orb')
            f = Array(first(compute_fock_tensor(problem, rho).tensors), orb, orb')
            @test h ≈ (1.5*0.2/(2pi))*I
            @test f ≈ (1.5*0.2/(2pi))*Diagonal([0.6, 0.4])
            push!(responses, (h, f))
        end
        @test responses[1] == responses[2]
    end

    @testset "Reference subtraction and projector construction" begin
        base = test_problem(:uniform; multi=false)
        reference = filled_band_reference(base.hamiltonian, base.settings; noccupied=1)
        @test all(reference.tensors) do block
            matrix = operator_matrix(block)
            isapprox(matrix*matrix, matrix; atol=1e-12) && isapprox(real(tr(matrix)), 1.0; atol=1e-12)
        end
        snapshot = deepcopy(reference)
        problem = copy_problem(base; reference_density=reference)
        reference.tensors .= (0.0reference).tensors
        @test norm(problem.reference_density-snapshot) == 0
        @test compute_energy(problem, snapshot) == 0
        preload_result(problem, :reference; ρ_final=snapshot)
        solver = SolverSettings(key=:reference, method=FetchPreload())
        bare, _ = get_noninteracting_bands(problem)
        interacting, _ = get_interacting_bands(problem, solver)
        @test all(isapprox.(bare, interacting))
        @test_throws ArgumentError copy_problem(base; reference_density=3snapshot)
        @test_throws ArgumentError construct_central_interaction((q, a, b) -> a.orb,
            base.settings; orbital_indices=(:orb,)) # Asymmetric potentials are invalid.
    end
end
