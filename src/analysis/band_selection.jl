abstract type BandSelection end

"""
    FixedBandSelection(indices)

Select a multiplet by its one-based band indices, ordered by energy in each
momentum block.
"""
struct FixedBandSelection <: BandSelection
    indices::AbstractVector{Int}
end

compute_multiplet_indices(problem::HFProblem, selection::FixedBandSelection) = selection.indices
