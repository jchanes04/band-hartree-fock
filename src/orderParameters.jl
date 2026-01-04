using ITensors
using .BandHartreeFock

# ρ has indices (k, orbital, orbital')
# magnetic moment tensor has indices (orbital, orbital')
function avg_magnetization_OP(ρ::ITensor, magnetic_moment_tensor::ITensor, params::ProblemSettings)
    @unpack ikx, iky, ikz, iorb, iSL = params

    ones_k = ITensor(ComplexF64, ikx, iky, ikz)
    fill!(ones_k, 1.0)

    # @show inds(ρ), inds(magnetic_moment_tensor), inds(ones_k)

    reindexed_M = replaceinds(
        magnetic_moment_tensor,
        iorb => iorb',
        iSL => iSL',
        iorb' => iorb'',
        iSL' => iSL''
    )

    orbital_indexed_magnetism = ρ * reindexed_M * ones_k

    # @show inds(orbital_indexed_magnetism)

    return orbital_indexed_magnetism * delta(iorb, iorb'') * delta(iSL, iSL'')
end

# ρ has indices (k, orbital, orbital')
# magnetic moment tensor has indices (orbital, orbital')
function avg_AFM_mom_OP(ρ::ITensor, AFM_moment_tensor::ITensor, params::ProblemSettings)
    @unpack ikx, iky, ikz, iorb, iSL = params

    ones_k = ITensor(ComplexF64, ikx, iky, ikz)
    fill!(ones_k, 1.0)

    reindexed_M = replaceinds(
        AFM_moment_tensor,
        iorb => iorb',
        iSL => iSL',
        iorb' => iorb'',
        iSL' => iSL''
    )

    orbital_indexed_mom = ρ * reindexed_M * ones_k

    return orbital_indexed_mom * delta(iorb, iorb'') * delta(iSL, iSL'')
end

function construct_FM_split_H(H0::ITensor, mag_mom_tensor::ITensor, H0_energies::ITensor, params::ProblemSettings; split_multiplier=1e-3)
    @unpack ikx, iky, ikz = params

    min_E = minimum(H0_energies)
    max_E = maximum(H0_energies)

    ones_k = ITensor(ComplexF64, ikx, iky, ikz)
    fill!(ones_k, 1.0)

    HM = mag_mom_tensor * ones_k * split_multiplier * (max_E - min_E)

    return H0 + HM
end
