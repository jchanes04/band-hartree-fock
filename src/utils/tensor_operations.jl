using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock
import Base: +, -, *
import LinearAlgebra: norm

# ============================================================
# FullTensor
# ============================================================

function +(A::FullTensor{N}, B::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensor = A.tensor + B.tensor
    )
end

function -(A::FullTensor{N}, B::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensor = A.tensor - B.tensor
    )
end

function -(A::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensor = -A.tensor
    )
end

function *(a::Number, A::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensor = a * A.tensor
    )
end

function *(A::FullTensor{N}, a::Number) where {N}
    return a * A
end

function norm(A::FullTensor)
    return norm(A.tensor)
end


# ============================================================
# FullFoldedTensor
# ============================================================

function _check_compatible(
    A::FullFoldedTensor,
    B::FullFoldedTensor
)
    length(A.tensors) == length(B.tensors) || throw(
        DimensionMismatch(
            "FullFoldedTensors have different numbers of RBZ blocks: " *
            "$(length(A.tensors)) and $(length(B.tensors))."
        )
    )

    return nothing
end

function +(A::FullFoldedTensor, B::FullFoldedTensor)
    _check_compatible(A, B)

    return FullFoldedTensor(
        tensors = [
            A.tensors[ikr] + B.tensors[ikr]
            for ikr in eachindex(A.tensors)
        ]
    )
end

function -(A::FullFoldedTensor, B::FullFoldedTensor)
    _check_compatible(A, B)

    return FullFoldedTensor(
        tensors = [
            A.tensors[ikr] - B.tensors[ikr]
            for ikr in eachindex(A.tensors)
        ]
    )
end

function -(A::FullFoldedTensor)
    return FullFoldedTensor(
        tensors = [
            -T for T in A.tensors
        ]
    )
end

function *(a::Number, A::FullFoldedTensor)
    return FullFoldedTensor(
        tensors = [
            a * T for T in A.tensors
        ]
    )
end

function *(A::FullFoldedTensor, a::Number)
    return a * A
end

function norm(A::FullFoldedTensor)
    return sqrt(
        sum(
            abs2(norm(T))
            for T in A.tensors
        )
    )
end