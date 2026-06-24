module Plotting

using ..BandHartreeFock: ProblemSettings, HFProblem, TriangularGrid
import ..Utils
import ..HartreeFock
import ..Analysis
import ..OrderParameters

include("interface.jl")

include("plot_utils.jl")
include("noninteracting_bands.jl")
include("interacting_bands.jl")
include("noninteracting_occupancy.jl")
include("interacting_occupancy.jl")
include("order_params.jl")
include("convergence.jl")

export
    plot_bands_along_slice,
    plot_bands_along_kaxis,
    plot_filled_states_plane,
    plot_filled_fermi_surface,
    plot_μ_occupied_states_plane,
    get_plane_scatterpoints,
    plot_3d_band_structure,
    plot_berry_curvature,
    plot_simple_berry_curvature,
    plot_bands_along_grid_slice,
    plot_order_param_trace

end # module