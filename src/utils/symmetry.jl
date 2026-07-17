function rotate_C6_triangular_index(ik_val::Int)
    if ik_val == 1
        return 1
    end

    # The rightmost (first) index in this hexagon
    hex_start_index = 6 * fld(ik_val - 2, 6) + 1
    hex_position = rem(ik_val - 2, 6) + 1
    return hex_start_index + mod1(hex_position + 1, 6)
end

function create_C6_grid_rotation(problem::HFProblem{D, N, MG}) where {D, N, MG <: TriangularGrid}
    function result(ρ::ITensor)
        @unpack iorbs, momentum_grid = problem.settings
        
        ρ_transformed = ITensor(inds(ρ)...)
        ik, = get_momentum_indices(momentum_grid)
        iorbs_p = map(prime, iorbs)

        for ik_val in eachval(ik)
            for iorbs_vals in Iterators.product(map(eachval, values(iorbs))...),
                iorbs_valsp in Iterators.product(map(eachval, values(iorbs_p))...)

                new_ik_val = rotate_C6_triangular_index(ik_val)
                ρ_transformed[
                    [
                        iorb => iorb_val for (iorb, iorb_val) in zip(values(iorbs), iorbs_vals)
                    ]...,
                    [
                        iorbp => iorb_valp for (iorbp, iorb_valp) in zip(values(iorbs_p), iorbs_valsp)
                    ]...,
                    ik => new_ik_val
                ] = ρ[
                    [
                        iorb => iorb_val for (iorb, iorb_val) in zip(values(iorbs), iorbs_vals)
                    ]...,
                    [
                        iorbp => iorb_valp for (iorbp, iorb_valp) in zip(values(iorbs_p), iorbs_valsp)
                    ]...,
                    ik => ik_val
                ]
            end
        end

        return ρ_transformed
    end

    return result
end

function create_C6_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor) where {D, N, MG <: TriangularGrid}
    @unpack iorbs, momentum_grid = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

    iorbs_p = map(prime, iorbs)
    iorbs_pp = map(prime, iorbs_p)
    iorbs_ppp = map(prime, iorbs_pp)

    rotate_C6_grid = create_C6_grid_rotation(problem)

    function result(ρ::ITensor)
        ρ_rotated = rotate_C6_grid(ρ)
        ρ_swapped = replaceinds(swapprime(ρ_rotated, 0 => 1), momentum_indices_p, momentum_indices)
        U1 = replaceinds(orbital_operator, (iorbs...,), (iorbs_pp...,))
        U2_dag = conj(replaceinds(orbital_operator, (iorbs..., iorbs_p...), (iorbs_ppp..., iorbs...)))
        ρ_transformed = replaceinds(U1 * ρ_swapped * U2_dag, (iorbs_pp..., iorbs_ppp...), (iorbs..., iorbs_p...))

        ρ_rotated2 = rotate_C6_grid(ρ_rotated)
        ρ_swapped = replaceinds(swapprime(ρ_rotated2, 0 => 1), momentum_indices_p, momentum_indices)
        U1 = replaceinds(orbital_operator, (iorbs...,), (iorbs_pp...,))
        U2_dag = conj(replaceinds(orbital_operator, (iorbs..., iorbs_p...), (iorbs_ppp..., iorbs...)))
        ρ_transformed2 = replaceinds(U1 * ρ_swapped * U2_dag, (iorbs_pp..., iorbs_ppp...), (iorbs..., iorbs_p...))

        return (ρ + ρ_transformed + ρ_transformed2) / 3
    end

    return result
end

function rotate_C3_triangular_index(ik_val::Int)
    if ik_val == 1
        return 1
    end

    # The rightmost (first) index in this hexagon
    hex_start_index = 6 * fld(ik_val - 2, 6) + 1
    hex_position = rem(ik_val - 2, 6) + 1
    return hex_start_index + mod1(hex_position + 2, 6)
end

function create_C3_grid_rotation(problem::HFProblem{D, N, MG}) where {D, N, MG <: TriangularGrid}
    function result(ρ::ITensor)
        @unpack iorbs, momentum_grid = problem.settings
        
        ρ_transformed = ITensor(inds(ρ)...)
        ik, = get_momentum_indices(momentum_grid)
        iorbs_p = map(prime, iorbs)

        for ik_val in eachval(ik)
            for iorbs_vals in Iterators.product(map(eachval, values(iorbs))...),
                iorbs_valsp in Iterators.product(map(eachval, values(iorbs_p))...)

                new_ik_val = rotate_C3_triangular_index(ik_val)
                ρ_transformed[
                    [
                        iorb => iorb_val for (iorb, iorb_val) in zip(values(iorbs), iorbs_vals)
                    ]...,
                    [
                        iorbp => iorb_valp for (iorbp, iorb_valp) in zip(values(iorbs_p), iorbs_valsp)
                    ]...,
                    ik => new_ik_val
                ] = ρ[
                    [
                        iorb => iorb_val for (iorb, iorb_val) in zip(values(iorbs), iorbs_vals)
                    ]...,
                    [
                        iorbp => iorb_valp for (iorbp, iorb_valp) in zip(values(iorbs_p), iorbs_valsp)
                    ]...,
                    ik => ik_val
                ]
            end
        end

        return ρ_transformed
    end

    return result
end

function create_C3_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor) where {D, N, MG <: TriangularGrid}
    @unpack iorbs, momentum_grid = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

    iorbs_p = map(prime, iorbs)
    iorbs_pp = map(prime, iorbs_p)
    iorbs_ppp = map(prime, iorbs_pp)

    rotate_C3_grid = create_C3_grid_rotation(problem)

    function result(ρ::ITensor)
        ρ_rotated = rotate_C3_grid(ρ)
        ρ_swapped = replaceinds(swapprime(ρ_rotated, 0 => 1), momentum_indices_p, momentum_indices)
        U1 = replaceinds(orbital_operator, (iorbs...,), (iorbs_pp...,))
        U2_dag = conj(replaceinds(orbital_operator, (iorbs..., iorbs_p...), (iorbs_ppp..., iorbs...)))
        ρ_transformed = replaceinds(U1 * ρ_swapped * U2_dag, (iorbs_pp..., iorbs_ppp...), (iorbs..., iorbs_p...))

        ρ_rotated2 = rotate_C3_grid(ρ_rotated)
        ρ_swapped = replaceinds(swapprime(ρ_rotated2, 0 => 1), momentum_indices_p, momentum_indices)
        U1 = replaceinds(orbital_operator, (iorbs...,), (iorbs_pp...,))
        U2_dag = conj(replaceinds(orbital_operator, (iorbs..., iorbs_p...), (iorbs_ppp..., iorbs...)))
        ρ_transformed2 = replaceinds(U1 * ρ_swapped * U2_dag, (iorbs_pp..., iorbs_ppp...), (iorbs..., iorbs_p...))

        return (ρ + ρ_transformed + ρ_transformed2) / 3
    end

    return result
end