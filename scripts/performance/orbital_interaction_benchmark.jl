# julia --project=. scripts/performance/orbital_interaction_benchmark.jl
if !isdefined(@__MODULE__, :HFBenchmarkHelpers)
    include("benchmark_helpers.jl")
end

module OrbitalInteractionBenchmark
using ..HFBenchmarkHelpers: measure
using BandHartreeFock, BandHartreeFock.Utils
using ITensors, StaticArrays, LinearAlgebra, Printf, Random

function model(layers)
    grid = construct_triangular_grid(ContinuumDomain{2}(),layers,0.05)
    orbs = (spin=Index(2,"spin"),iSL=Index(2,"layer"),valley=Index(4,"valley"))
    settings = ProblemSettings(iorbs=orbs,momentum_grid=grid,params=nothing)
    inds = Tuple(values(orbs))
    dims = map(dim,inds)
    nk,b = get_num_gridpoints(grid),prod(dims)
    rng = MersenneTwister(712)
    blocks = [begin
        a = randn(rng,ComplexF64,b,b)
        matrix = (a+a')/20
        ITensor(reshape(matrix,dims...,dims...),inds...,prime.(inds)...)
    end for _ in 1:nk]
    return settings,FullTensor{1}(blocks)
end

scalar(q) = 0.1/sqrt(q^2+0.1)
indexed(q,a,b) = scalar(q)*exp(-0.1q*sum(abs(x-y) for (x,y) in zip(values(a),values(b))))

function run(; layers=10,repeats=5,blas_threads=1)
    previous_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(blas_threads)
    try
        settings,rho = model(layers)
        small,_ = model(1)
        nk = length(rho.tensors)
        println("Julia ",VERSION,"; CPU ",Sys.CPU_NAME,"; BLAS ",BLAS.get_config())
        println("BLAS threads ",BLAS.get_num_threads(),"; Julia threads ",Threads.nthreads())
        println("Uniform momentum; K=",nk,"; B=16; warmed median of ",repeats," samples")
        results = []
        for names in ((),(:iSL,),(:iSL,:spin),(:iSL,:valley),(:valley,:iSL,:spin))
            potential = isempty(names) ? scalar : indexed
            construct_central_interaction(potential,small; orbital_indices=names)
            setup = @timed construct_central_interaction(potential,settings; orbital_indices=names)
            interaction = setup.value
            problem = HFProblem(hamiltonian=rho,interaction=interaction,hartree_treatment=FullHartree(),
                momentum_structure=UniformMomentum(),settings=settings)
            w = Utils.interaction_workspace(problem)
            nactive = isempty(names) ? 1 : prod(dim(settings.iorbs[n]) for n in names)
            println("\nSelected ",names,"; A=",nactive,"; table ",round(sizeof(interaction.values)/2.0^20;digits=3)," MiB")
            @printf("Construction (warmed code): %.3f ms; allocated %.3f MiB\n",1000setup.time,setup.bytes/2.0^20)
            fock = compute_fock_tensor(problem,rho; workspace=w)
            # Direct scalar coefficient sums check the timed packed multiplication.
            orbs = Tuple(values(settings.iorbs))
            matrices = [reshape(Array(t,orbs...,prime.(orbs)...),16,16) for t in rho.tensors]
            active = isempty(names) ? ones(Int,16) : w.plan.active_states
            for k in unique((1,nk)), row in (1,7,16), col in (1,5,16)
                expected = sum(1:nk) do kp
                    v = isempty(names) ? interaction.values[k,kp] : interaction.values[k,kp,active[row],active[col]]
                    v * matrices[kp][row,col]
                end
                actual = reshape(Array(fock.tensors[k],orbs...,prime.(orbs)...),16,16)[row,col]
                @assert isapprox(actual,get_momentum_weight(settings.momentum_grid)*expected; atol=1e-11)
            end
            f = measure("Fock, reused workspace",()->compute_fock_tensor(problem,rho; workspace=w); repeats)
            h = measure("Hartree, reused workspace",()->compute_hartree_tensor(problem,rho; workspace=w); repeats)
            multiply = measure("Exchange multiplication only",()->Utils._multiply_interaction!(w,interaction.values,get_momentum_weight(settings.momentum_grid)); repeats)
            push!(results,(; names,nactive,fock=f.elapsed,hartree=h.elapsed,multiply=multiply.elapsed,table_bytes=sizeof(interaction.values)))
        end
        println("\nRelative to scalar Fock / multiplication:")
        for r in results
            @printf("A=%2d: %.3fx / %.3fx\n",r.nactive,r.fock/results[1].fock,r.multiply/results[1].multiply)
        end
        return results
    finally
        BLAS.set_num_threads(previous_threads)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    OrbitalInteractionBenchmark.run()
end
