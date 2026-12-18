"""
    ComplementarityResult

Result of [`check_SCS`](@ref).

Fields:
-`holds`: `true` if strict complementarity holds, i.e. no inequality constraint or bound is weakly active
-`threshold`: threshold `τ` used to decide whether a slack or a multiplier is zero
-`μ`: average complementarity `μ̂ = (1/N) ∑ᵢ sᵢ λᵢ` over all the inequality constraints and bounds
-`weakly_active_constraints`: indices of the constraints with a slack and a multiplier both below `τ`
-`weakly_active_bounds`: indices of the variables with a bound whose slack and multiplier are both below `τ`
"""
struct ComplementarityResult{T}
    holds::Bool
    threshold::T
    μ::T
    weakly_active_constraints::Vector{Int}
    weakly_active_bounds::Vector{Int}
end

# Slack and multiplier of each side (lower, upper) of the bounds `low ≤ val ≤ upp`, with multiplier
# `mult` following MadNLP's sign convention (mult < 0 at the lower bound, > 0 at the upper bound).
# Infinite sides are skipped. Rows with low == upp are equalities and are skipped.
function _complementarity_pairs(val, low, upp, mult_low, mult_upp)
    pairs = Tuple{Int, Float64, Float64}[]   # (index, slack, multiplier)
    for i in eachindex(val)
        low[i] == upp[i] && continue
        isfinite(low[i]) && push!(pairs, (i, val[i] - low[i], max(mult_low[i], 0.0)))
        isfinite(upp[i]) && push!(pairs, (i, upp[i] - val[i], max(mult_upp[i], 0.0)))
    end
    return pairs
end

"""
    complementarity_threshold(μ; tol = 1e-6, factor = 10.0)

Threshold `τ = max(tol, factor * √μ)` below which slacks and multipliers are considered zero.

At an interior-point solution, every complementarity pair satisfies `sᵢ λᵢ ≈ μ`, so a weakly active
constraint has `sᵢ ≈ λᵢ ≈ √μ`: scaling the threshold with `√μ` detects it, whereas at an exact point
(`μ = 0`) the threshold falls back to `tol`.
"""
complementarity_threshold(μ; tol = 1e-6, factor = 10.0) = max(tol, factor * sqrt(max(μ, 0.0)))

"""
    check_SCS(nlp, x, y, zl, zu; tol = 1e-6, factor = 10.0)

Check strict complementarity at the primal-dual point `(x, y, zl, zu)` (MadNLP's sign convention, see
[`check_kkt_residuals`](@ref)).

Each finite side of an inequality constraint or of a bound has a slack `s ≥ 0` and a multiplier `λ ≥ 0`.
The side is *weakly active* if both are zero, numerically if `|s| ≤ τ` and `λ ≤ τ`, with the adaptive
threshold `τ = max(tol, factor * √μ̂)` and `μ̂` the average complementarity `(1/N) ∑ᵢ sᵢ λᵢ`
(see [`complementarity_threshold`](@ref)).
Strict complementarity holds iff no side is weakly active.

Return a [`ComplementarityResult`](@ref).
"""
function check_SCS(nlp::NLPModels.AbstractNLPModel, x, y, zl, zu; tol = 1e-6, factor = 10.0)
    c = NLPModels.cons(nlp, x)
    con_pairs = _complementarity_pairs(c, NLPModels.get_lcon(nlp), NLPModels.get_ucon(nlp), -y, y)
    var_pairs = _complementarity_pairs(x, NLPModels.get_lvar(nlp), NLPModels.get_uvar(nlp), zl, zu)

    n_pairs = length(con_pairs) + length(var_pairs)
    μ = if n_pairs == 0
        0.0
    else
        (sum(p -> max(p[2], 0.0) * p[3], con_pairs; init = 0.0) +
         sum(p -> max(p[2], 0.0) * p[3], var_pairs; init = 0.0)) / n_pairs
    end
    τ = complementarity_threshold(μ; tol = tol, factor = factor)

    weakly(pairs) = sort(unique(Int[i for (i, s, λ) in pairs if abs(s) <= τ && λ <= τ]))
    wc = weakly(con_pairs)
    wb = weakly(var_pairs)
    return ComplementarityResult(isempty(wc) && isempty(wb), τ, μ, wc, wb)
end
