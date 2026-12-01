# Independent physical references: no interaction tables, contraction helpers,
# library eigensolvers, or library occupation/density routines in the targets.
formula_pauli(x, y, z) = ComplexF64[z x-im*y; x+im*y -z]

function formula_thermal_pair(a, K, E, μ, T)
    fminus = 1/(1+exp((a-E-μ)/T))
    fplus = 1/(1+exp((a+E-μ)/T))
    return Matrix((fminus+fplus)/2*I + (fplus-fminus)/(2E)*K)
end

function formula_update(problem, rho; T, μ=nothing, filling_frac=nothing, tol=-1.0)
    method = NaiveSCF(; ρ0=rho, temperature=T, μ, filling_frac,
        mix_frac=1.0, max_iter=1, termwise_tol=tol)
    result = get_interacting_result(problem, SolverSettings(key=:formula, method=method); logging=false)
    @test result.n_iter == 1
    return result
end

function formula_check_fields(problem, rho, href, fref)
    @test norm(compute_hartree_tensor(problem, rho)-href) < 1e-11
    @test norm(compute_fock_tensor(problem, rho)-fref) < 1e-11
end

# Folding maps are used only to pack physical-momentum formulas into ITensors.
# Reference sums below are over the explicitly specified original momentum grid.
function formula_folded_tensor(problem, kernel)
    orb = only(values(problem.settings.iorbs))
    points = Dict(get_momentum_gridpoints(problem.settings.momentum_grid))
    _, unfold = get_folding_maps(problem)
    blocks = [begin
        momenta = [points[unfold[(r, i)]] for i in 1:dim(fold)]
        array = zeros(ComplexF64, dim(fold), dim(orb), dim(fold), dim(orb))
        for j in eachindex(momenta), i in eachindex(momenta)
            array[i, :, j, :] = kernel(momenta[i], momenta[j])
        end
        ITensor(array, fold, orb, fold', orb')
    end for (r, fold) in enumerate(get_folding_indices(problem))]
    return FullFoldedTensor(tensors=blocks)
end

@testset "Analytic HF update formulas" begin
    @testset "Spin-coherent continuum contact gas" begin
        spacing, g, T, μ = 0.4, 1.7, 0.35, 0.2
        grid = construct_parallelogram_grid(ContinuumDomain{1}(), (5,);
            grid_basis=(SVector(spacing),))
        spin = Index(2, "spin")
        settings = ProblemSettings(iorbs=(spin=spin,), momentum_grid=grid, params=nothing)
        b = [0.17, -0.11, 0.09]
        hamiltonian = build_full_tensor(settings) do k, _
            ITensor(Matrix(k[1]^2/2*I + formula_pauli(b...)), spin, spin')
        end
        rho = build_full_tensor(settings) do k, _
            d = [0.07+0.02k[1], 0.04-0.01k[1], -0.05+0.01k[1]^2]
            ITensor(Matrix((0.37+0.03k[1])*I + formula_pauli(d...)), spin, spin')
        end
        problem = HFProblem(; settings, hamiltonian,
            interaction=construct_central_interaction(q -> g, settings),
            hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
        w = spacing/(2π)
        # R=(nI+m⋅σ)/2 gives the contact self-energy g(nI-R).
        R = w*sum(block -> Array(block, spin, spin'), rho.tensors)
        n = real(tr(R))
        m = [2real(R[1, 2]), -2imag(R[1, 2]), real(R[1, 1]-R[2, 2])]
        href = build_full_tensor((k, _) -> ITensor(Matrix(g*n*I, 2, 2), spin, spin'), settings)
        fref = build_full_tensor((k, _) -> ITensor(g*R, spin, spin'), settings)
        formula_check_fields(problem, rho, href, fref)
        c = b-g*m/2
        target = build_full_tensor(settings) do k, _
            ITensor(formula_thermal_pair(k[1]^2/2+g*n/2, formula_pauli(c...), norm(c), μ, T), spin, spin')
        end
        result = formula_update(problem, rho; T, μ)
        @test norm(result.ρ_final-target) < 1e-10
        kinetic = w*sum(real(tr(Array(r, spin, spin')*Array(h, spin, spin')))
            for (r, h) in zip(rho.tensors, hamiltonian.tensors))
        @test compute_energy(problem, rho) ≈ kinetic+g/2*(n^2-real(tr(R*R))) atol=1e-11
    end

    @testset "Extended Hubbard dimer with rotated spins" begin
        t, onsite, intersite, T = 0.7, 4.0, 0.6, 0.4
        # The AF branch has chi=t/(U-V) and E=(U/2)tanh(E/(2T)).
        # Solve only this scalar analytic gap equation, not an HF iteration.
        lo, hi = onsite/4, onsite/2
        for _ in 1:60
            mid = (lo+hi)/2
            if onsite/(2mid)*tanh(mid/(2T)) > 1
                lo = mid
            else
                hi = mid
            end
        end
        E = (lo+hi)/2
        chi = t/(onsite-intersite)
        teff = t+intersite*chi
        m = 2sqrt(E^2-teff^2)/onsite
        sigma_z = formula_pauli(0, 0, 1)
        eye = Matrix{ComplexF64}(I, 2, 2)
        K = [-onsite*m/2*sigma_z -teff*eye; -teff*eye onsite*m/2*sigma_z]
        rho0 = Matrix(0.5I-K/onsite)
        h0 = [zeros(2, 2) -t*eye; -t*eye zeros(2, 2)]
        # Independent local spin bases make the density and exchange dense and complex.
        W1 = exp(-im*formula_pauli(0.23, -0.31, 0.17))
        W2 = exp(-im*formula_pauli(-0.19, 0.13, 0.37))
        W = [W1 zeros(2, 2); zeros(2, 2) W2]
        f0 = [onsite*rho0[1:2, 1:2] intersite*rho0[1:2, 3:4];
            intersite*rho0[3:4, 1:2] onsite*rho0[3:4, 3:4]]
        grid = construct_parallelogram_grid(LatticeBZ((SVector(2π),)), (1,))
        spin, site = Index(2, "spin"), Index(2, "site")
        settings = ProblemSettings(iorbs=(spin=spin, site=site), momentum_grid=grid, params=nothing)
        tensor(A) = FullTensor{1}([ITensor(reshape(A, 2, 2, 2, 2), spin, site, spin', site')])
        rho = tensor(W*rho0*W')
        problem = HFProblem(; settings, hamiltonian=tensor(W*h0*W'),
            interaction=construct_central_interaction(
                (q, a, b) -> a.site == b.site ? onsite : intersite,
                settings; orbital_indices=(:site,)),
            hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
        @test minimum(abs, W*rho0*W') > 1e-3
        @test norm(imag.(W*rho0*W')) > 0.1
        @test norm(K*K-E^2*I) < 1e-12
        formula_check_fields(problem, rho, tensor(Matrix((onsite+intersite)*I, 4, 4)), tensor(W*f0*W'))
        a = onsite/2+intersite
        target = tensor(W*formula_thermal_pair(a, K, E, a, T)*W')
        @test norm(target-rho) < 1e-12
        # This exact finite-temperature fixed point needs only one convergence check.
        result = formula_update(problem, rho; T, filling_frac=0.5, tol=1e-10)
        @test result.converged
        @test norm(result.ρ_final-target) < 1e-10
        energy = -4t*chi+onsite/2*(1-m^2)+intersite*(1-2chi^2)
        @test compute_energy(problem, rho) ≈ energy atol=1e-11
    end

    @testset "Square-lattice checkerboard charge and bond order" begin
        t, V, m, chi, T = 1.0, 0.8, 0.08, 0.04, 0.3
        grid = construct_parallelogram_grid(
            LatticeBZ((SVector(2π, 0.0), SVector(0.0, 2π))), (4, 4))
        orb = Index(1, "orb")
        settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
        gamma(k) = cos(k[1])+cos(k[2])
        hamiltonian = build_full_tensor((k, _) -> ITensor(-2t*gamma(k)*ones(1, 1), orb, orb'), settings)
        problem = HFProblem(; settings, hamiltonian,
            interaction=construct_momentum_conserving_interaction(q -> 2V*(cos(q[1])+cos(q[2])), settings),
            hartree_treatment=FullHartree(),
            momentum_structure=FoldedMomentum(Qs=(SVector{2, Float64}(π, π),), truncation_limit=1))
        @test all(f -> dim(f) == 2, get_folding_indices(problem))
        # A physical, nonstationary trial density with exactly specified n_A/B and bond chi.
        rho = formula_folded_tensor(problem, (k, p) -> fill(k == p ? 0.5+2chi*gamma(k) : m, 1, 1))
        href = formula_folded_tensor(problem, (k, p) -> fill(k == p ? 2V : -4V*m, 1, 1))
        fref = formula_folded_tensor(problem, (k, p) -> fill(k == p ? 2V*chi*gamma(k) : 0.0, 1, 1))
        formula_check_fields(problem, rho, href, fref)
        result = formula_update(problem, rho; T, filling_frac=0.5)
        _, unfold = get_folding_maps(problem)
        points = Dict(get_momentum_gridpoints(grid))
        for (r, (block, fold)) in enumerate(zip(result.ρ_final.tensors, get_folding_indices(problem)))
            k = points[unfold[(r, 1)]]
            z = -2(t+V*chi)*gamma(k)
            K = [z -4V*m; -4V*m -z]
            E = hypot(z, 4V*m)
            @test operator_matrix(block, (fold, orb)) ≈ formula_thermal_pair(2V, K, E, 2V, T) atol=1e-10
        end
        energy = -4t*chi+2V*(0.25-m^2-chi^2)
        @test compute_energy(problem, rho) ≈ energy atol=1e-11
    end

    @testset "Coherent continuum packet with open ragged folds" begin
        spacing, g, T, μ = 0.5, 1.3, 0.4, 0.3
        A, alpha, beta, eta = 0.4, 0.6, 0.7, 0.12
        physical_points = collect(-1.0:spacing:1.0)
        w = spacing/(2π)
        M = ComplexF64[0.45 0.12+0.08im; 0.12-0.08im 0.3]
        eye = Matrix{ComplexF64}(I, 2, 2)
        packet(k) = A*exp(-alpha*k^2+im*beta*k)
        grid = construct_parallelogram_grid(ContinuumDomain{1}(), (5,); grid_basis=(SVector(spacing),))
        spin = Index(2, "spin")
        settings = ProblemSettings(iorbs=(spin=spin,), momentum_grid=grid, params=nothing)
        @test sort([k[1] for (_, k) in get_momentum_gridpoints(grid)]) == physical_points
        hamiltonian = build_full_tensor(settings) do k, _
            ITensor(Matrix(k[1]^2/2*I+formula_pauli(0.13, -0.09, 0.07)), spin, spin')
        end
        problem = HFProblem(; settings, hamiltonian,
            interaction=construct_central_interaction(q -> g, settings),
            hartree_treatment=FullHartree(),
            momentum_structure=FoldedMomentum(Qs=(SVector(1.0),), truncation_limit=2))
        folds = get_folding_indices(problem)
        _, unfold = get_folding_maps(problem)
        points = Dict(get_momentum_gridpoints(grid))
        groups = [sort([points[unfold[(r, i)]][1] for i in 1:dim(f)]) for (r, f) in enumerate(folds)]
        @test Set(Tuple.(groups)) == Set([(-1.0, 0.0, 1.0), (-0.5, 0.5)])
        rho = formula_folded_tensor(problem, (k, p) ->
            packet(k[1])*conj(packet(p[1]))*M+(k == p ? eta*eye : zeros(2, 2)))
        # Finite Gaussian autocorrelation: omit pairs outside the original cutoff.
        function C(q)
            overlap = w*A^2*exp(-alpha*q^2/2+im*beta*q)*sum(
                exp(-2alpha*(p+q/2)^2) for p in physical_points if p+q in physical_points)
            return overlap*M+(iszero(q) ? w*eta*length(physical_points)*eye : zeros(2, 2))
        end
        href = formula_folded_tensor(problem, (k, p) -> g*tr(C(k[1]-p[1]))*eye)
        fref = formula_folded_tensor(problem, (k, p) -> g*C(k[1]-p[1]))
        formula_check_fields(problem, rho, href, fref)
        bare = formula_folded_tensor(problem, (k, p) -> k == p ?
            Matrix(k[1]^2/2*I+formula_pauli(0.13, -0.09, 0.07)) : zeros(2, 2))
        mean_field = bare+href-fref
        # A matrix exponential is independent of the solver's eigenvector reconstruction.
        target = FullFoldedTensor(tensors=[begin
            h = operator_matrix(block, (fold, spin))
            matrix = inv(Matrix{ComplexF64}(I, size(h)...)+exp((h-μ*I)/T))
            ITensor(reshape(matrix, dim(fold), 2, dim(fold), 2), fold, spin, fold', spin')
        end for (block, fold) in zip(mean_field.tensors, folds)])
        result = formula_update(problem, rho; T, μ)
        @test norm(result.ρ_final-target) < 1e-10
    end
end
