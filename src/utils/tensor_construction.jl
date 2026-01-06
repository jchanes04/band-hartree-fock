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

    return CentralPotential(
        ft_potential,
        momentum_transfer_tensor
    )
end

# For the central potential case, we eliminate one free momentum index on the Fock tensor
# by momentum conservation, so we have one momentum index left and two band indices
function compute_fock_tensor(problem::HFProblem{P}, ρ_tens::ITensor) where {P <: CentralPotential}
    @unpack ikx, iky, ikz, iorbs, kx_grid, ky_grid, kz_grid = problem.settings

    # We divide by N_k since we get one point
    # with nonzero contribution from each momentum pair
    N_k = dim(ikx) * dim(iky) * dim(ikz)
    F_tens = 1/N_k * problem.interaction.tensor * ρ_tens

    return replaceinds(F_tens, (ikx'=>ikx, iky'=>iky, ikz'=>ikz))
end

function compute_hartree_tensor(problem::HFProblem{P, HT}, ρ_tens::ITensor) where {P <: AbstractPotential, HT <: NoHartree}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(problem::HFProblem{P, HT}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: NeutralizingBackground}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

function compute_hartree_tensor(problem::HFProblem{P, HT}, ρ_tens::ITensor) where {P <: CentralPotential, HT <: FullHartree}
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid, iorbs, = problem.settings

    ρ_traced = ρ_tens * mapreduce(i -> delta(i, prime(i)), *, values(iorbs))
    n = sum(ρ_traced)
    
    V0 = problem.interaction.ft_potential(0)

    k_tens = ITensor(V0 * n, ikx, iky, ikz)
    orb_tens = mapreduce(i -> delta(i, prime(i)), *, values(iorbs))

    return k_tens * orb_tens
end
