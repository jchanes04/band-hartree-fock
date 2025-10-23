using Parameters
using Base.Iterators
using Distances

include("Utility.jl")

function construct_pure_density_matrix(wavefunction::ITensor)
    return wavefunction * dag(prime(wavefunction))
end

# might implicitly assume momentum conservation since only one momentum index?
function construct_density_matrix_tensor(wavefunctions::ITensor, mixings::ITensor, params::HamiltonianParams)
    @unpack ikx, iky, ikz = params
    iband = uniqueind(mixings, (ikx, iky, ikz))

    density_mat = sum(
        mixings[
            ikx => ikx_val,
            iky => iky_val,
            ikz => ikz_val,
            iband => iband_val
        ] * construct_pure_density_matrix(
            wavefunctions *
                onehot(ikx => ikx_val) *
                onehot(iky => iky_val) *
                onehot(ikz => ikz_val) *
                onehot(iband => iband_val)
        ) *
            onehot(ikx => ikx_val) *
            onehot(iky => iky_val) *
            onehot(ikz => ikz_val)
        for iband_val in eachval(iband),
        ikx_val in eachval(ikx),
        iky_val in eachval(iky),
        ikz_val in eachval(ikz)
    )

    return density_mat
end

function wrap_index(idx::Index, val::Int64)
    return mod1(val, dim(idx))
end

function central_potential_tensor(ft_potential::Function, params::HamiltonianParams)
    @unpack ikx, iky, ikz, iorb, iSL, kx_grid, ky_grid, kz_grid = params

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

    return momentum_transfer_tensor
end

# For the central potential case, we eliminate one free momentum index on the Fock tensor
# by momentum conservation, so we have one momentum index left and two band indices
function central_potential_fock_tensor(ft_potential::Function, ρ_tens::ITensor, params::HamiltonianParams)
    @unpack ikx, iky, ikz, iorb, iSL, kx_grid, ky_grid, kz_grid = params

    result = ITensor(
        ComplexF64,
        ikx, iky, ikz,
        iorb, iSL,
        iorb', iSL'
    )

    V_tens = central_potential_tensor(ft_potential, params)
    # We divide by N_k since we get one point
    # with nonzero contribution from each momentum pair
    N_k = dim(ikx) * dim(ikx) * dim(ikz)
    F_tens = 1/N_k * V_tens * ρ_tens

    return replaceinds(F_tens, (ikx'=>ikx, iky'=>iky, ikz'=>ikz))
end

function iterate_ρ_tens(fock_tens::ITensor, H0::ITensor, filling_frac::Real, params)
    @unpack ikx, iky, ikz = params
    iband1 = uniqueind(fock_tens, (ikx, iky, ikz))

    num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * dim(iband1)

    energies, eigenwavefunctions = get_eigen_tensors(H0 - fock_tens, params)
    
    μ = find_μ(energies, num_filled_states, T=0.1)
    mixings = map(x -> n_F(x, μ, 0.1), energies)
    ρ_tens = construct_density_matrix_tensor(eigenwavefunctions, mixings, params)

    return ρ_tens
end

function spectral_decompose_H(H::ITensor, wv::ITensor, params::HamiltonianParams)
    @unpack ikx, iky, ikz, iorb, iSL = params
    
    iband = uniqueind(wv, (ikx, iky, ikz, iorb, iSL))
    wv_dag = conj(replaceinds(wv, (iorb, iSL, iband), (iorb', iSL', iband')))
    return wv_dag * H * wv
end

function naive_SCF(
    ρ0::ITensor, H0::ITensor, ft_potential::Function, filling_frac::Real, params::HamiltonianParams;
    termwise_tol::Real = 1e-9, max_iter::Int64 = 60, mix_frac::Real = 1.0
)
    ρ = ρ0
    N_entries = dim(ρ)
	counter = 0
    error = Inf
	while error > termwise_tol * N_entries
        println("Constructing F tensor...")
		F_tens = central_potential_fock_tensor(ft_potential, ρ, params)
        ρ_old = ρ
        println("Iterating ρ...")
        ρ_new = iterate_ρ_tens(F_tens, H0, filling_frac, params)
        ρ = mix_frac * ρ_new + (1 - mix_frac) * ρ_old
        error = sum(real(norm.(ρ_new - ρ_old)))
        counter += 1
        println("Iteration $counter: ϵ = $error")
		if counter == max_iter 
            break
        end	
	end
    return ρ
end