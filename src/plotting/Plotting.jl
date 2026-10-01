module Plotting

using ..BandHartreeFock:
    ProblemSettings,
    HFProblem,
    TriangularGrid,
    AbstractInteraction,
    HartreeTreatment,
    UniformMomentum,
    FoldedMomentum,
    MomentumGrid
import ..Utils
import ..HartreeFock
import ..Analysis
import ..OrderParameters

include("interface.jl")

include("helper_defs.jl")
include("plot_utils.jl")
include("noninteracting_bands.jl")
include("interacting_bands.jl")
include("folded_noninteracting_bands.jl")
include("folded_interacting_bands.jl")
include("noninteracting_occupancy.jl")
include("interacting_occupancy.jl")
include("order_params.jl")
include("convergence.jl")

export
    plot_bands_along_kaxis,
    plot_bands_along_direction,
    plot_filled_states_plane,
    plot_filled_fermi_surface,
    plot_μ_occupied_states_plane,
    plot_3d_band_structure,
    plot_berry_curvature,
    plot_simple_berry_curvature,
    plot_bands_along_grid_slice,
    plot_order_param_trace,
    TriangularAxisFamily,
    TriangularAxis,
    VertexAxis,
    EdgeAxis

end # module