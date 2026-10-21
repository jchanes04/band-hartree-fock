# Expand the callback over ALL orbital states, independently of the compact
# table and packing plan, for the direct momentum-conservation reference.
function expanded_orbital_potential(problem, potential, names, radial)
    orbs = problem.settings.iorbs
    states = vec([NamedTuple{keys(orbs)}(Tuple(c)) for c in CartesianIndices(map(dim,values(orbs)))])
    select(s) = NamedTuple{names}(map(n -> s[n], names))
    points = [k for (_,k) in get_momentum_gridpoints(problem.settings.momentum_grid)]
    grid = problem.settings.momentum_grid
    return [let q = wrap_to_BZ(k-kp,grid.domain)
        potential(radial ? norm(q) : q, select(a), select(b))
    end for k in points, kp in points, a in states, b in states]
end

@testset "Selected orbital interactions" begin
    # Order differs from settings, to exercise named-state mapping as well as
    # spectators before/after the selected index and multiple selected indices.
    for kind in (:uniform,:threefold,:fourfold,:ragged), radial in (true,false),
        treatment in (FullHartree(),NeutralizingBackground(),NoHartree()),
        names in ((:valley,),(:spin,),(:valley,:spin))
        base = test_problem(kind; hartree=treatment)
        potential(q,a,b) = (0.4 + 0.08sum(values(a)) + 0.08sum(values(b)) +
            0.03sum(x*y for (x,y) in zip(values(a),values(b)))) /
            sqrt(0.5 + (radial ? q^2 : dot(q,q) + 0.1q[1]^2))
        constructor = radial ? construct_central_interaction : construct_momentum_conserving_interaction
        interaction = constructor(potential,base.settings; orbital_indices=names)
        problem = HFProblem(hamiltonian=base.hamiltonian,interaction=interaction,
            hartree_treatment=treatment,momentum_structure=base.momentum_structure,settings=base.settings)
        rho = random_density(problem; physical=false)
        table = expanded_orbital_potential(problem,potential,names,radial)
        href,fref = reference_interactions(problem,rho; orbital_values=table)
        w = U.interaction_workspace(problem)
        h = compute_hartree_tensor(problem,rho; workspace=w)
        f = compute_fock_tensor(problem,rho; workspace=w)
        @test norm(h-href) < 1e-10
        @test norm(f-fref) < 1e-10
        @test norm(compute_fock_tensor(problem,rho)-fref) < 1e-10
        @test norm(compute_hartree_tensor(problem,rho)-href) < 1e-10
        @test size(interaction.values,3) == prod(dim(base.settings.iorbs[n]) for n in names)
        @test sort(vec(w.plan.packed_columns)) == collect(1:length(w.plan.packed_columns))
        snapshot = deepcopy(f)
        other = random_density(problem; physical=false)
        other_response = compute_hartree_tensor(problem,other; workspace=w)-compute_fock_tensor(problem,other; workspace=w)
        @test norm(f-snapshot) == 0
        @test isapprox(trace_product(rho,other_response),trace_product(other,h-f); atol=1e-9)
        @test norm(compute_fock_tensor(problem,0.3rho+0.7other; workspace=w)-
            (0.3*f+0.7compute_fock_tensor(problem,other; workspace=w))) < 1e-10
        for block in (h-f).tensors
            matrix = U._operator_matrix(block,U._operator_row_inds(block))
            @test norm(matrix-matrix') < 1e-10
        end
    end
end

@testset "Orbital interaction validation and scalar limit" begin
    base = test_problem()
    settings = base.settings
    for names in ((:absent,),(:spin,:spin))
        @test_throws ArgumentError construct_central_interaction((q,a,b)->1.0,settings; orbital_indices=names)
    end
    for potential in ((q,a,b)->Inf, (q,a,b)->1im, (q,a,b)->a.spin)
        @test_throws ArgumentError construct_central_interaction(potential,settings; orbital_indices=(:spin,))
    end
    @test_throws ArgumentError construct_momentum_conserving_interaction((q,a,b)->q[1],settings; orbital_indices=(:spin,))
    for kind in (:uniform,:threefold,:ragged)
        base = test_problem(kind)
        interaction = construct_central_interaction((q,a,b)->0.2/sqrt(0.3+q^2),base.settings; orbital_indices=(:spin,))
        problem = HFProblem(hamiltonian=base.hamiltonian,interaction=interaction,
            hartree_treatment=base.hartree_treatment,momentum_structure=base.momentum_structure,settings=base.settings)
        if kind != :uniform
            get_folding_indices(base)
            # Identical geometry must also share ITensor fold IDs for direct subtraction.
            problem.cache.momentum_folding = base.cache.momentum_folding
        end
        rho = random_density(problem)
        @test norm(compute_hartree_tensor(problem,rho)-compute_hartree_tensor(base,rho)) < 1e-10
        @test norm(compute_fock_tensor(problem,rho)-compute_fock_tensor(base,rho)) < 1e-10
        @test_throws ArgumentError compute_fock_tensor(problem,rho; workspace=U.interaction_workspace(base))
        @test_throws ArgumentError compute_fock_tensor(base,rho; workspace=U.interaction_workspace(problem))
        # Solver and reference subtraction both use the same workspace path.
        ref_problem = HFProblem(hamiltonian=base.hamiltonian,interaction=interaction,
            hartree_treatment=FullHartree(),momentum_structure=base.momentum_structure,
            settings=base.settings,reference_density=rho)
        for solver in (:SCF,:ODA,:DIIS)
            method = test_method(solver,[ref_problem.cache.prepared_reference]; filling_frac=0.5,temperature=0.1,max_iter=2)
            result = run_solver(ref_problem,method)
            @test result.n_iter > 0
            @test all(isfinite,result.errors)
        end
        # Public bands accessors must dispatch for orbital interactions too.
        bands,_ = get_interacting_bands(problem,SolverSettings(key=:orbital_test,
            method=NaiveSCF(ρ0=rho,filling_frac=0.5,temperature=0.1,max_iter=1)))
        @test all(e -> all(isfinite,e),bands)
    end
end
