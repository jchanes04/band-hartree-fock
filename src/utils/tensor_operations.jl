using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock
import Base: +, -, *
import LinearAlgebra: norm, tr
import ITensors: dag


# ============================================================
# FullFoldedTensor Helpers
# ============================================================

"""
Return the unprimed ("row") indices of an operator ITensor.

Requires T to consist entirely of pairs

    (i, i')

with prime levels 0 and 1.
"""
function _operator_row_inds(T::ITensor)
    T_inds = inds(T)

    row_inds = Tuple(
        i for i in T_inds
        if plev(i) == 0 && prime(i) ∈ T_inds
    )

    # Every index must belong to exactly one (i, i') pair.
    2 * length(row_inds) == length(T_inds) || throw(
        ArgumentError(
            "Expected operator ITensor indices to occur entirely in " *
            "unprimed/primed pairs, but got $(T_inds)."
        )
    )

    return row_inds
end


"""
Matrix product of two operator ITensors whose matrix indices are encoded
as unprimed/primed pairs.
"""
function _multiply_operator_blocks(A::ITensor, B::ITensor)
    row_inds_A = _operator_row_inds(A)
    row_inds_B = _operator_row_inds(B)

    # Require the two operators to act on the same space.
    (
        length(row_inds_A) == length(row_inds_B) &&
        all(i -> i ∈ row_inds_B, row_inds_A)
    ) || throw(
        DimensionMismatch(
            "Cannot multiply operator blocks acting on different index spaces."
        )
    )

    col_inds = map(prime, row_inds_A)
    tmp_inds = map(i -> prime(i, 2), row_inds_A)

    # A: (row, col) -> (row, tmp)
    A_contract = replaceinds(
        A,
        col_inds,
        tmp_inds
    )

    # B: (row, col) -> (tmp, col)
    B_contract = replaceinds(
        B,
        row_inds_A,
        tmp_inds
    )

    # Contracts tmp, leaving (row, col).
    return A_contract * B_contract
end


"""
Trace of an operator ITensor over all unprimed/primed index pairs.
"""
function _tr_operator_block(T::ITensor)
    row_inds = _operator_row_inds(T)

    traced = T
    for i in row_inds
        traced *= delta(i, prime(i))
    end

    return traced[]
end


"""
Hermitian conjugate of an operator ITensor whose row/column indices are
encoded as unprimed/primed pairs.
"""
function _dag_operator_block(T::ITensor)
    row_inds = _operator_row_inds(T)
    col_inds = map(prime, row_inds)

    return conj(
        swapinds(T, row_inds, col_inds)
    )
end

# ============================================================
# FullTensor
# ============================================================

function +(A::FullTensor{N}, B::FullTensor{N}) where {N}
    length(A.tensors) == length(B.tensors) ||
        throw(DimensionMismatch("FullTensors must have the same number of blocks"))

    return FullTensor{N}(
        tensors = map(+, A.tensors, B.tensors)
    )
end

function -(A::FullTensor{N}, B::FullTensor{N}) where {N}
    length(A.tensors) == length(B.tensors) ||
        throw(DimensionMismatch("FullTensors must have the same number of blocks"))

    return FullTensor{N}(
        tensors = map(-, A.tensors, B.tensors)
    )
end

function -(A::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensors = map(-, A.tensors)
    )
end

function *(a::Number, A::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensors = map(T -> a * T, A.tensors)
    )
end

function *(A::FullTensor{N}, a::Number) where {N}
    return a * A
end

function norm(A::FullTensor)
    return sqrt(sum(abs2(norm(T)) for T in A.tensors))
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


function *(A::FullFoldedTensor, B::FullFoldedTensor)
    length(A.tensors) == length(B.tensors) || throw(
        DimensionMismatch(
            "FullFoldedTensor block counts differ: " *
            "$(length(A.tensors)) and $(length(B.tensors))."
        )
    )

    return FullFoldedTensor(
        tensors = map(
            _multiply_operator_blocks,
            A.tensors,
            B.tensors
        )
    )
end

function norm(A::FullFoldedTensor)
    return sqrt(
        sum(
            abs2(norm(T))
            for T in A.tensors
        )
    )
end

function dag(T::FullFoldedTensor)
    return FullFoldedTensor(
        tensors = map(_dag_operator_block, T.tensors)
    )
end


function tr(T::FullFoldedTensor)
    return sum(_tr_operator_block, T.tensors)
end

# Compute the real blockwise inner product without operator matrix multiplication.
function real_inner(A::T, B::T) where {T<:AbstractFullTensor}
    length(A.tensors) == length(B.tensors) || throw(DimensionMismatch("Operator block counts differ."))

    result = 0.0

    for (A_block, B_block) in zip(A.tensors, B.tensors)
        # For Hermitian A and B:
        #
        #   real(tr(A * B)) == real(<A, B>)
        #
        # This contracts corresponding entries directly instead of
        # carrying out matrix multiplication.
        result += real(inner(A_block, B_block))
    end

    return result
end

# Convert an operator block to a complex matrix in the specified row-index order.
function _operator_matrix(T::ITensor, irows::Tuple{Vararg{Index}})
    n = prod(dim, irows)
    return Matrix{ComplexF64}(reshape(
        Array(T, irows..., prime.(irows)...),
        n, n
    ))
end

# Validate Hermiticity and remove roundoff asymmetry from an operator block.
function _hermitian_matrix(T::ITensor, irows::Tuple{Vararg{Index}})
    M = _operator_matrix(T, irows)
    isapprox(M, M'; atol=1e-12, rtol=1e-10) || throw(ArgumentError("Expected a Hermitian operator block."))
    # Remove roundoff asymmetry rather than arbitrarily selecting one triangle.
    return Hermitian((M + M')/2)
end

# MRRR may lose enough eigenvector orthogonality in large clustered spectra
# that U*Diagonal(occupations)*U' has eigenvalues above one. Divide-and-conquer
# avoids that loss without a separate orthogonalization or density eigensolve.
# The matrix is an owned, disposable copy from _hermitian_matrix. LAPACK's
# interface also works on Julia versions predating eigen(...; alg=...).
_hermitian_eigen!(M::Hermitian) = Eigen(LinearAlgebra.LAPACK.syevd!('V', M.uplo, parent(M))...)

# Return sorted energies and indexed eigenvectors for one operator block.
function _diagonalize_operator_block(
    T::ITensor, rows::Tuple{Vararg{Index}}, band::Index;
    ishermitian::Bool = true
)
    M = ishermitian ? _hermitian_matrix(T, rows) : _operator_matrix(T, rows)
    decomposition = ishermitian ? _hermitian_eigen!(M) : eigen(M)
    energies = real.(decomposition.values)
    # Hermitian eigenvalues are already sorted; the fallback preserves the
    # existing public convention without constructing a permutation tensor.
    permutation = ishermitian ? nothing : sortperm(energies)
    vectors = permutation === nothing ? decomposition.vectors : decomposition.vectors[:,permutation]
    permutation === nothing || (energies = energies[permutation])
    dims = map(dim,rows)
    U = ITensor(
        reshape(vectors, dims..., dim(band)),
        rows..., band
    )
    return energies, U
end
