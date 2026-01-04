using LinearAlgebra, ITensors, Parameters
using .BandHartreeFock

# Create grids in momentum space
N_kx, N_ky, N_kz = 15, 15, 1
kx_rad, ky_rad, kz_rad = 0.2, 0.2, π/100
kx_grid = range(-kx_rad, kx_rad, length=N_kx)
ky_grid = range(-ky_rad, ky_rad, length=N_ky)
# kz_grid = range(-kz_rad, kz_rad, length=N_kz)
kz_grid = [0]

# This problem has 4 orbitals in each layer
N_orb = 4
# Number of septuple-layers simualated
N_SL = 3

ikx = Index(N_kx, "kx")
iky = Index(N_ky, "ky")
ikz = Index(N_kz, "kz")

iorb = Index(N_orb, "orb")
iSL = Index(N_SL, "SL")

@with_kw struct HamiltonianParams
    γ0::Float64
    # a0 = 4.32, # in-plane lattice constant in A
    c0::Float64 # out of plane lattice const in nm
    # d = 0.3, # separation between two SLs in nm
    ulist::Vector{Float64}
    γ::Float64
    m0::Float64
    β0::Float64
    β1::Float64
    α::Float64
    t1::Float64
    t2::Float64
    λ::Float64
    α3::Float64
    m1::Float64
    m2::Float64
    γaf::Float64
end

params = HamiltonianParams(
    γ0 = -10.0,
    # a0 = 4.32, # in-plane lattice constant in A
    c0 = 0.7, # out of plane lattice const in nm
    # d = 0.3, # separation between two SLs in nm
    ulist = [0.0 for i in 0:2*N_SL],
    γ = 17000/4.32^2,
    m0 = 40.0,
    β0 = 9400/4.32^2,
    β1 = 8000000/4.32^3,
    α = 3200/4.32,
    t1 = -53.0,
    t2 = 46.3,
    λ = 55.7,
    α3 = 10.0/4.32^2,
    m1 = 50.0,
    m2 = 90.0,
    γaf = 0.5
)

settings = ProblemSettings(
    ikx=ikx,
    iky=iky,
    ikz=ikz,
    iorbs=(iorb=iorb, iSL=iSL),

    kx_grid=kx_grid,
    ky_grid=ky_grid,
    kz_grid=kz_grid,

    params=params
)

function hN_tens(kx, ky, settings::ProblemSettings)
    @unpack iorbs, params = settings
    @unpack γ0, γ, m0, β0, β1, α = params
    iorb, = iorbs

    result = ITensor(ComplexF64, iorb, iorb')
    # Expect iorb to take 4 values in this problem
    
    # Create ITensor and set elements directly without building intermediate matrix
    ϵ0_val = γ0 + γ*(kx^2 + ky^2)
    m_val = m0 + β0*(kx^2 + ky^2)
    P_val = β1*kx*(kx^2 - 3*ky^2)
    
    # Define the components from your Kronecker product structure
    # Assuming the 4x4 structure comes from spin ⊗ orbital
    A12 = α * im * (kx - im * ky)  # Top-right of A matrix
    A21 = -α * im * (kx + im * ky) # Bottom-left of A matrix
    
    # Set matrix elements directly based on the structure
    # Diagonal elements (from terms 1 and 2)
    result[iorb=>1, iorb'=>1] = ϵ0_val + m_val      # (1,1): +1 from diagonal
    result[iorb=>2, iorb'=>2] = ϵ0_val - m_val      # (2,2): -1 from diagonal  
    result[iorb=>3, iorb'=>3] = ϵ0_val - m_val      # (3,3): -1 from diagonal
    result[iorb=>4, iorb'=>4] = ϵ0_val + m_val      # (4,4): +1 from diagonal
    
    # Off-diagonal elements from term 3 (kron of identity with A)
    result[iorb=>1, iorb'=>2] = A12  # Top-right block
    result[iorb=>2, iorb'=>1] = A21  # Bottom-left block
    result[iorb=>3, iorb'=>4] = A12  # Top-right block  
    result[iorb=>4, iorb'=>3] = A21  # Bottom-left block
    
    # Off-diagonal elements from term 4 (kron of sigma_x with diagonal)
    result[iorb=>1, iorb'=>3] = -P_val  # From [-P, 0; 0, P] in the second Kronecker
    result[iorb=>2, iorb'=>4] = P_val   # From [-P, 0; 0, P] in the second Kronecker
    result[iorb=>3, iorb'=>1] = -P_val  # From [-P, 0; 0, P] in the second Kronecker  
    result[iorb=>4, iorb'=>2] = P_val   # From [-P, 0; 0, P] in the second Kronecker
    
    return result
end

function T0_tens(kx, ky, settings::ProblemSettings)
    @unpack iorbs, params = settings
    iorb, = iorbs
    @unpack t1, t2, λ, α3 = params

    result = ITensor(ComplexF64, iorb, iorb')

    # Precompute the complex k± terms
    k_plus_sq = (kx + im * ky)^2
    k_minus_sq = (kx - im * ky)^2
    
    # First term: Diagonal([t1, t2, t2, t1])
    result[iorb=>1, iorb'=>1] = t1
    result[iorb=>2, iorb'=>2] = t2
    result[iorb=>3, iorb'=>3] = t2
    result[iorb=>4, iorb'=>4] = t1
    
    # Second term: kron([1 0; 0 1], [0 (α3*im/2)*k_plus_sq; (α3*im/2)*k_minus_sq 0])
    # This creates off-diagonal blocks in the 2x2 structure
    result[iorb=>1, iorb'=>2] = (α3 * im / 2) * k_plus_sq
    result[iorb=>2, iorb'=>1] = (α3 * im / 2) * k_minus_sq
    result[iorb=>3, iorb'=>4] = (α3 * im / 2) * k_plus_sq
    result[iorb=>4, iorb'=>3] = (α3 * im / 2) * k_minus_sq
    
    # Third term: kron([0 1; -1 0], [-λ 0; 0 λ])
    # This creates off-diagonal elements between the two 2x2 blocks
    result[iorb=>1, iorb'=>3] = -λ  # From [0 1] ⊗ [-λ 0] part
    result[iorb=>1, iorb'=>4] = 0   # Zero from the structure
    result[iorb=>2, iorb'=>3] = 0   # Zero from the structure
    result[iorb=>2, iorb'=>4] = λ   # From [0 1] ⊗ [0 λ] part
    
    result[iorb=>3, iorb'=>1] = λ   # From [-1 0] ⊗ [-λ 0] part
    result[iorb=>3, iorb'=>2] = 0   # Zero from the structure
    result[iorb=>4, iorb'=>1] = 0   # Zero from the structure
    result[iorb=>4, iorb'=>2] = -λ  # From [-1 0] ⊗ [0 λ] part
    
    return result
end

function Hmag_tens(kx, ky, settings::ProblemSettings)
    @unpack iorbs, params = settings
    iorb, = iorbs
    @unpack m1, m2 = params

    result = ITensor(ComplexF64, iorb, iorb')

    result[iorb=>1, iorb'=>1] = m1
    result[iorb=>2, iorb'=>2] = -m2
    result[iorb=>3, iorb'=>3] = m2
    result[iorb=>4, iorb'=>4] = -m1

    return result
end

function ulist_tens(iSL_val, settings::ProblemSettings)
    @unpack iorbs, params = settings
    iorb, = iorbs
    @unpack ulist, = params

    result = ITensor(ComplexF64, iorb, iorb')

    # Assuming iorb takes 4 values
    for i in eachval(iorb)
        result[iorb=>i, iorb'=>i] = ulist[2*iSL_val-1] + ulist[2*iSL_val]
        result[iorb=>i, iorb'=>mod1(i, dim(iorb))] = ulist[2*iSL_val-1] - ulist[2*iSL_val]
    end

    return result
end

function constructHamiltonian(settings::ProblemSettings)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid, iorbs, params = settings
    iorb, iSL = iorbs
    @unpack c0, γaf = params

    result = ITensor(ComplexF64, ikx, iky, ikz, iorb, iorb', iSL, iSL')

    for (ikx_val, kx) in enumerate(kx_grid)

        for (iky_val, ky) in enumerate(ky_grid)
            hN_val = hN_tens(kx, ky, settings)

            T0_val = T0_tens(kx, ky, settings)
            T0_dag = conj(replaceinds(T0_val, (iorb'=>iorb, iorb=>iorb')))
            # Assign to all ikz entries for this (kx, ky)
            for (ikz_val, kz) in enumerate(kz_grid)
                # currently unused since assuming kz = 0
                hop_term1 = cos(c0 * kz) * (T0_dag + T0_val)
                hop_term2 = im * sin(c0 * kz) * (T0_dag - T0_val)

                for iSL_val in eachval(iSL)
                    ulist_val = ulist_tens(iSL_val, settings)

                    block_val = hN_val - (-1)^iSL_val * γaf * Hmag_tens(kx, ky, settings) + 0.5 * ulist_val

                    # diagonal blocks
                    result += block_val *
                        onehot(ikx => ikx_val) *
                        onehot(iky => iky_val) *
                        onehot(ikz => ikz_val) *
                        onehot(iSL => iSL_val) *
                        onehot(iSL' => iSL_val)
                end

                for iSL_val in 1:dim(iSL)-1
                    # one-above-diagonal blocks
                    result += T0_val *
                        onehot(ikx => ikx_val) *
                        onehot(iky => iky_val) *
                        onehot(ikz => ikz_val) *
                        onehot(iSL => iSL_val) *
                        onehot(iSL' => iSL_val+1)

                    # one-below-diagonal blocks
                    result += T0_dag *
                        onehot(ikx => ikx_val) *
                        onehot(iky => iky_val) *
                        onehot(ikz => ikz_val) *
                        onehot(iSL => iSL_val+1) *
                        onehot(iSL' => iSL_val)
                end
            end
        end
    end

    return result
end

function V(q) #energy.area
    ke = 1440 # meV*nm
    epsilon_r = 20.0
    a0 = 0.432 #nm
    d = 40.0/a0 #40nm in a0 units 
    V0 = 1000 * ke/(a0*epsilon_r) #this is now in meV*a0
    x0 = 5.0e-3;
    if q < 1.0e-10
        return d*V0/(1+x0*d*V0)
    else
        return (V0*tanh(d*q)/q)/(1+x0*(V0*tanh(d*q)/q))
    end
end

function layer_mag_mom_tensor(settings::ProblemSettings)
    @unpack iorbs, = settings
    iorb, = iorbs

    orbital_block = ITensor(ComplexF64, iorb, iorb')
    orbital_block[iorb => 1, iorb' => 1] = 1
    orbital_block[iorb => 2, iorb' => 2] = -1
    orbital_block[iorb => 3, iorb' => 3] = 1
    orbital_block[iorb => 4, iorb' => 4] = -1

    return orbital_block
end

function construct_mag_mom_tensor(settings::ProblemSettings)
    @unpack iorbs, = settings
    iSL, = iorbs

    orbital_block = layer_mag_mom_tensor(settings)

    alternating_SL = ITensor(ComplexF64, iSL, iSL')
    vals = [(-1)^(iSL_val-1) for iSL_val in eachval(iSL)]

    # Fill only diagonal entries
    for iSL_val in eachval(iSL)
        alternating_SL[iSL=>iSL_val, iSL'=>iSL_val] = vals[iSL_val]
    end

    return orbital_block * alternating_SL
end

function construct_AFM_mom_tensor(settings::ProblemSettings)
    @unpack iorbs, = settings
    iSL, = iorbs

    orbital_block = layer_mag_mom_tensor(settings)
    return orbital_block * delta(iSL, iSL')
end