function compute_noninteracting_spectrum_at_k end
function get_noninteracting_spectrum_at_k end
function diagonalize_hamiltonian end
function get_noninteracting_bands end
function n_F end
function expected_filling end
function find_μ end
function onehots end

"""
    construct_central_interaction(ft_potential::Function, settings::ProblemSettings)

Construct an instance of [`CentralInteraction`](@ref) using the specified Fourier-transformed potential.

The potential function passed in to this function should take a single argument (the momentum difference)
and return the value of the potential for any two momentum points with that momentum difference magnitude.
For example, the 3-dimensional Coulomb potential could be defined by passing:
```julia
ft_potential(q) -> C / q^2
```
"""
function construct_central_interaction end
