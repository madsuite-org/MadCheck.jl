
# Complementarity residual |min(slack, multiplier)| of one side of a bound.
# It is zero iff slack ≥ 0, multiplier ≥ 0 and slack * multiplier = 0, so it also captures
# multipliers with a wrong sign and nonzero multipliers attached to an infinite bound.
_cc_residual(slack, mult) = abs(min(slack, mult))

"""
    check_kkt_residuals(nlp, results)

Check if the KKT conditions are satisfied in the solution stored inside `results`.

`results` must have the fields `solution`, `multipliers`, `multipliers_L` and `multipliers_U`
(e.g. the output of MadNLP). The multipliers follow MadNLP's sign convention:
```
∇f(x) + J(x)ᵀ y - zl + zu = 0,     zl ≥ 0,  zu ≥ 0,
```
with `yᵢ ≤ 0` if the constraint ``cᵢ`` is active at its lower bound and `yᵢ ≥ 0` if it is active at its upper bound.

Return a named-tuple with four attributes, all measured in the infinity norm:
- `inf_du`: dual infeasibility (stationarity of the Lagrangian)
- `inf_pr`: primal infeasibility (violation of the constraints and of the bounds)
- `inf_cc_var`: violation of the bounds' complementarity conditions, including the sign of `zl` and `zu`
- `inf_cc_con`: violation of the generic inequality constraints' complementarity conditions, including the sign of `y`

"""
function check_kkt_residuals(nlp::NLPModels.AbstractNLPModel{T}, results) where {T}
    x = results.solution
    y = results.multipliers
    zl = results.multipliers_L
    zu = results.multipliers_U

    g = NLPModels.grad(nlp, x)
    jtv = NLPModels.jtprod(nlp, x, y)

    # Dual infeasibility.
    inf_du = norm(g .+ jtv .- zl .+ zu, Inf)

    # Primal infeasibility: constraints and bounds.
    c = NLPModels.cons(nlp, x)
    cl = NLPModels.get_lcon(nlp)
    cu = NLPModels.get_ucon(nlp)
    xl = NLPModels.get_lvar(nlp)
    xu = NLPModels.get_uvar(nlp)
    inf_pr = max(
        norm(c .- clamp.(c, cl, cu), Inf),
        norm(x .- clamp.(x, xl, xu), Inf),
    )

    # Complementarity conditions of the bounds.
    inf_cc_var = max(
        norm(_cc_residual.(x .- xl, zl), Inf),
        norm(_cc_residual.(xu .- x, zu), Inf),
    )

    # Complementarity conditions of the inequality constraints.
    # The multiplier of the lower (resp. upper) side is max(0, -y) (resp. max(0, y)).
    ind_ineq = findall(cl .< cu)
    h = c[ind_ineq]
    hl = cl[ind_ineq]
    hu = cu[ind_ineq]
    vl = max.(zero(T), .-y[ind_ineq])
    vu = max.(zero(T), y[ind_ineq])
    inf_cc_con = max(
        norm(_cc_residual.(h .- hl, vl), Inf),
        norm(_cc_residual.(hu .- h, vu), Inf),
    )

    return (
        inf_pr=inf_pr,
        inf_du=inf_du,
        inf_cc_var=inf_cc_var,
        inf_cc_con=inf_cc_con,
    )
end
