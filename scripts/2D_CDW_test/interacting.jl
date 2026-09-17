using LinearAlgebra, ITensors, Parameters, Plots, PlotlyJS
include("problem_defs.jl")

using BandHartreeFock
using BandHartreeFock.Plotting
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters

println("Done compiling!")

plotlyjs()

num_k_points = (16, 16)

function main()
    params = HamiltonianParams(
        t = 1.0,
        V0 = 1.0
    )

    setup_data = CDWProblemSetupData(
        num_k_points = num_k_points,
        params = params
    )

    @unpack momentum_domain, momentum_grid, iorb, settings, hamiltonian = initialize_problem(setup_data)
    println("Constructed H!")

    V = create_potential_function(settings)

    filling_frac = 0.5
    V_strengths = [0.8]
    for (i, V_str) in enumerate(V_strengths)
        scaled_V = (q) -> V_str * V(q)

        interaction = construct_momentum_conserving_interaction(scaled_V, settings)
        problem = HFProblem(
            hamiltonian = hamiltonian,
            interaction = interaction,
            hartree_treatment = FullHartree(),
            momentum_structure = FoldedMomentum(
                ((@SVector [π/1, π/1]),),
                2
            ),
            settings = settings
        )

        ρ0 = construct_folded_ρ0(
            problem;
            occupation = 0.5, coherence = 0.01, orbital = 1
        )

        ss1 = SolverSettings(
            method = ODAMethod(
                filling_frac = filling_frac,
                max_iter=200,
                termwise_tol=1e-6,
                ρ0 = ρ0
            ),
            key = :method1
        )

        # ρ = get_interacting_state(problem, ss1)

        # # @show ρ.tensors

        # cdw_op = FoldedOperatorOrderParameter(
        #     m_row = (0,),
        #     m_col = (1,),
        #     orbital_operator =
        #         onehot(iorb => 1) * onehot(iorb' => 1),
        #     key = :cdw
        # )

        # @show cdw_op(problem, ρ)

        # bandplot_3d = plot_3d_band_structure(
        #     problem;
        #     band_num = 1,
        # )
        # display(bandplot_3d)

        # bandplot_3d = plot_3d_band_structure(
        #     problem;
        #     band_num = 2
        # )
        # display(bandplot_3d)

        # bandplot_3d = plot_3d_band_structure(
        #     problem;
        #     band_num = 1,
        #     unfolded = true
        # )
        # display(bandplot_3d)



        # bandplot_kx = plot_bands_along_grid_slice(
        #     problem, 1;
        # )
        # display(bandplot_kx)

        # bandplot_kx = plot_bands_along_grid_slice(
        #     problem, 1;
        #     unfolded = true
        # )
        # display(bandplot_kx)


        # bandplot_slice = plot_bands_along_direction(
        #     problem, ss1, (1, 1);
        # )
        # display(bandplot_slice)

        # bandplot_slice = plot_bands_along_direction(
        #     problem, ss1, (1, 1);
        #     unfolded = true
        # )
        # display(bandplot_slice)



        bandplot_3d = plot_3d_band_structure(
            problem, ss1;
            band_num = 1,
        )
        display(bandplot_3d)

        bandplot_3d = plot_3d_band_structure(
            problem, ss1;
            band_num = 2
        )
        display(bandplot_3d)

        bandplot_3d = plot_3d_band_structure(
            problem, ss1;
            band_num = 1,
            unfolded = true
        )
        display(bandplot_3d)
    end
end

main()