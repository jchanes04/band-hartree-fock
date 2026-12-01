using HDF5, ITensors

function write_density_matrix(
    parent,
    name::AbstractString,
    ρ::Union{FullTensor, FullFoldedTensor}
)
    group = create_group(parent, name)

    write(group, "type", string(nameof(typeof(ρ))))
    write(group, "num_blocks", length(ρ.tensors))

    blocks_group = create_group(group, "blocks")

    for (i, T) in enumerate(ρ.tensors)
        write(blocks_group, string(i), T)
    end

    return nothing
end

function write_energies(
    parent,
    name::AbstractString,
    energies::Vector{Vector{Float64}}
)
    group = create_group(parent, name)

    write(group, "num_blocks", length(energies))

    blocks_group = create_group(group, "blocks")

    for (i, E) in enumerate(energies)
        write(blocks_group, string(i), E)
    end

    return nothing
end

function read_density_matrix(
    parent,
    name::AbstractString
)
    group = parent[name]

    tensor_type = read(group, "type")
    num_blocks = read(group, "num_blocks")

    blocks_group = group["blocks"]

    blocks = [
        read(blocks_group, string(i), ITensor)
        for i in 1:num_blocks
    ]

    if tensor_type == "FullTensor"
        # N is problem-dependent, so this raw function cannot recover
        # the type parameter by itself.
        return blocks
    elseif tensor_type == "FullFoldedTensor"
        return FullFoldedTensor(
            tensors = blocks
        )
    else
        throw(ArgumentError(
            "Unknown saved density-matrix type `$tensor_type`."
        ))
    end
end

function read_density_matrix(
    parent,
    name::AbstractString,
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    group = parent[name]

    tensor_type = read(group, "type")

    tensor_type == "FullTensor" || throw(ArgumentError(
        "Expected a FullTensor, but file contains `$tensor_type`."
    ))

    num_blocks = read(group, "num_blocks")
    blocks_group = group["blocks"]

    ρ = FullTensor{N}(
        tensors = [
            read(blocks_group, string(i), ITensor)
            for i in 1:num_blocks
        ]
    )

    return BandHartreeFock.HartreeFock.replace_ρ_indices_by_tag(problem, ρ)
end

function read_density_matrix(
    parent,
    name::AbstractString,
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    group = parent[name]

    tensor_type = read(group, "type")

    tensor_type == "FullFoldedTensor" || throw(ArgumentError(
        "Expected a FullFoldedTensor, but file contains `$tensor_type`."
    ))

    num_blocks = read(group, "num_blocks")
    blocks_group = group["blocks"]

    ρ = FullFoldedTensor(
        tensors = [
            read(blocks_group, string(i), ITensor)
            for i in 1:num_blocks
        ]
    )

    return BandHartreeFock.HartreeFock.replace_ρ_indices_by_tag(problem, ρ)
end

function save_solution(
    filename::AbstractString,
    ρ::Union{FullTensor, FullFoldedTensor};
    energies::Union{Vector{Vector{Float64}}, Nothing} = nothing
)
    h5open(filename, "w") do file
        write_density_matrix(file, "rho", ρ)

        if energies !== nothing
            write_energies(file, "energies", energies)
        end
    end

    return filename
end
