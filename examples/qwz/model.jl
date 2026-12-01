module QWZModel

using ITensors
using BandHartreeFock.Utils: build_full_tensor

"""Shared bare QWZ Hamiltonian, with one two-orbital block per momentum."""
function construct_hamiltonian(settings, mass)
    orb = settings.iorbs.orb
    return build_full_tensor(settings) do k, _
        dx, dy = sin(k[1]), sin(k[2])
        dz = mass+cos(k[1])+cos(k[2])
        ITensor(ComplexF64[dz dx-im*dy; dx+im*dy -dz], orb, orb')
    end
end

end # module
