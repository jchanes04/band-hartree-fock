# Run from the repository root with: julia --project=. examples/run_examples.jl
ENV["GKSwstype"] = "100"

include(joinpath(@__DIR__, "chain_cdw", "interacting.jl"))
include(joinpath(@__DIR__, "square_cdw", "interacting.jl"))
include(joinpath(@__DIR__, "qwz", "noninteracting.jl"))
include(joinpath(@__DIR__, "qwz", "interacting.jl"))
include(joinpath(@__DIR__, "continuum_stoner", "interacting.jl"))

# The standalone examples demonstrate the library workflow and return solutions.
chain_example = ChainCDWExample.main()
square_example = SquareCDWExample.main()
qwz_example = QWZChernExample.main()
interacting_qwz_example = InteractingChernExample.main()
stoner_example = ContinuumStonerExample.main()

# Optional presentation and validation: compare with uniform states and save figures.
include(joinpath(@__DIR__, "support", "illustrations.jl"))
chain_result = CDWIllustrations.write_illustrations(chain_example;
    output_dir=joinpath(@__DIR__, "chain_cdw", "results"), title="1D chain: period-two CDW")
square_result = CDWIllustrations.write_illustrations(square_example;
    output_dir=joinpath(@__DIR__, "square_cdw", "results"), title="Square lattice: checkerboard CDW")
include(joinpath(@__DIR__, "support", "topology_illustrations.jl"))
qwz_result = TopologyIllustrations.write_illustrations(qwz_example; solve=QWZChernExample.main,
    output_dir=joinpath(@__DIR__, "qwz", "results", "noninteracting"))
include(joinpath(@__DIR__, "support", "interacting_topology_illustrations.jl"))
interacting_qwz_result = InteractingTopologyIllustrations.write_illustrations(interacting_qwz_example;
    solve=InteractingChernExample.main,
    output_dir=joinpath(@__DIR__, "qwz", "results", "interacting"))
include(joinpath(@__DIR__, "support", "continuum_illustrations.jl"))
stoner_result = ContinuumIllustrations.write_illustrations(stoner_example; solve=ContinuumStonerExample.main,
    output_dir=joinpath(@__DIR__, "continuum_stoner", "results"))
nothing
