using ITensors, Parameters

# FIX LATER

function get_plane_scatterpoints(fixed_index::Pair{Index{Int64}, Int64}, settings::ProblemSettings)
    @unpack ikx, iky, ikz, momentum_grid = settings
    fixed_axis, fixed_index_val = fixed_index
    
    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)

    if fixed_axis == ikx
        k_grid_points = [(ky_grid[i], kz_grid[j]) for i in eachval(iky), j in eachval(ikz)]
        k_values = [(fixed_index_val, i, j) for i in eachval(iky), j in eachval(ikz)]
        fixed_kval = ("kx", kx_grid[fixed_index_val])
        axis_titles = ("ky", "kz")
    elseif fixed_axis == iky
        k_grid_points = [(kx_grid[i], kz_grid[j]) for i in eachval(ikx), j in eachval(ikz)]
        k_values = [(i, fixed_index_val, j) for i in eachval(ikx), j in eachval(ikz)]
        fixed_kval = ("ky", ky_grid[fixed_index_val])
        axis_titles = ("kx", "kz")
    else
        k_grid_points = [(kx_grid[i], ky_grid[j]) for i in eachval(ikx), j in eachval(iky)]
        k_values = [(i, j, fixed_index_val) for i in eachval(ikx), j in eachval(iky)]
        fixed_kval = ("kz", kz_grid[fixed_index_val])
        axis_titles = ("kx", "ky")
    end

    return (
        k_grid_points=k_grid_points,
        k_values=k_values,
        fixed_kval=fixed_kval,
        axis_titles=axis_titles
    )
end
