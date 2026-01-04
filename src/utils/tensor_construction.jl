using ITensors, Parameters
using ..BandHartreeFock: CentralPotential

# might implicitly assume momentum conservation since only one momentum index?
function construct_density_matrix_tensor(wavefunctions::ITensor, mixings::ITensor, settings::ProblemSettings)
    @unpack ikx, iky, ikz, iorbs = settings
    iband = uniqueind(mixings, (ikx, iky, ikz))

    iorbs_p = map(prime, iorbs)
    iband_p = prime(iband)

    ρ = ITensor(ikx, iky, ikz, iorbs..., iorbs_p...)

    for ikx_val in eachval(ikx), iky_val in eachval(iky), ikz_val in eachval(ikz)
        U = wavefunctions *
            onehot(ikx => ikx_val) *
            onehot(iky => iky_val) *
            onehot(ikz => ikz_val)

        mixing_mat = sum(
            mixings[
                ikx => ikx_val,
                iky => iky_val,
                ikz => ikz_val,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ +=
            U * mixing_mat * U_dag *
            onehot(ikx => ikx_val) *
            onehot(iky => iky_val) *
            onehot(ikz => ikz_val)
    end

    return ρ
end

# TODO: implement potentials that depend on orbital indices
function construct_central_potential(ft_potential::Function, settings::ProblemSettings)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = settings

    A_array = [
        ft_potential(sqrt((kx - kxp)^2 + (ky - kyp)^2 + (kz - kzp)^2))
        for kx in kx_grid, ky in ky_grid, kz in kz_grid,
            kxp in kx_grid, kyp in ky_grid, kzp in kz_grid
    ]

    momentum_transfer_tensor = ITensor(
        reshape(A_array,
            length(kx_grid), length(ky_grid), length(kz_grid),
            length(kx_grid), length(ky_grid), length(kz_grid)),
        ikx, iky, ikz,
        ikx', iky', ikz'
    )

    return CentralPotential(momentum_transfer_tensor)
end

# For the central potential case, we eliminate one free momentum index on the Fock tensor
# by momentum conservation, so we have one momentum index left and two band indices
function central_potential_fock_tensor(V::CentralPotential, ρ_tens::ITensor, settings::ProblemSettings)
    @unpack ikx, iky, ikz, iorbs, kx_grid, ky_grid, kz_grid = settings

    # We divide by N_k since we get one point
    # with nonzero contribution from each momentum pair
    N_k = dim(ikx) * dim(ikx) * dim(ikz)
    F_tens = 1/N_k * V.tensor * ρ_tens

    return replaceinds(F_tens, (ikx'=>ikx, iky'=>iky, ikz'=>ikz))
end