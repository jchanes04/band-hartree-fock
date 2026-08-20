"""
    remove_interacting_cache_entry!(problem::HFProblem, solver_key::Symbol)

Remove a particular solution from the problem cache to free up memory or allow for re-solving.

This function should be used when performing large parameter sweeps or loading many tensors from disk using preloading functionality to remove solutions from memory once they have been processed and are no longer useful.
"""
function remove_interacting_cache_entry! end