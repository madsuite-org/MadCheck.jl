#=
    Second-order sufficient conditions (SOSC)

    Under strict complementarity, the SOSC holds at a KKT point iff the reduced Hessian
        H = Zᵀ W Z
    is positive definite, where W = ∇²L(x, y) is the Hessian of the Lagrangian and Z a basis
    of the null space of the Jacobian J of the equality and active constraints.

    H is never assembled. Its spectrum is probed with Arpack, using two operators applied
    through solves with the MadCore KKT system of a `StationaryKKTSystem` (see `stationary_kkt.jl`):
    in the pipeline, this is the KKT system of the crossover, whose sparsity pattern was analyzed for
    Newton's method. It is assembled and factorized twice with MadCore's routines (`build_kkt!`,
    `factorize_kkt!`, `solve_kkt!`):

    - Stage A (smallest eigenvalue): x ↦ P W P x + γ (I - P) x, with P the orthogonal projector
      onto null(J), applied by solving with [I Jᵀ; J 0] (W block set to 0, pr_diag = 1). Its spectrum
      is spec(H) ∪ {γ}; with γ > ‖W‖ the eigenvalue γ does not interfere and `which = :SR` returns λmin(H).
    - Stage B (eigenvalues closest to zero): the shift-invert operator
      x ↦ [I 0] K⁻¹ [x; 0] = Z H⁻¹ Zᵀ x, with K = [W Jᵀ; J 0] the augmented system (pr_diag = 0).
      `which = :LM` returns 1/μ for the eigenvalues μ of H closest to 0, which stage A
      resolves slowly when λmin(H) is tiny compared to ‖H‖.

    Stage B alone is not a valid test: it misses negative eigenvalues far from 0.
=#

# Below this dimension the operators are formed explicitly (Arpack needs nev < n and a large enough Krylov space)
const _SOSC_MIN_ARPACK_DIM = 5

# Deterministic start vector, projected with op
function _start_vector(op)
    v = [sin(1.0 + i) for i in 1:op.n]
    w = zeros(op.n)
    mul!(w, op, v)
    return w ./ norm(w)
end

# Spectrum of the reduced Hessian of S, whose Jacobian must have full row rank (stages A and B)
function _sosc_spectrum(S::StationaryKKTSystem; tol, nev, arpack_tol, maxiter)
    n, m = S.n, S.m
    dim = n - m
    if dim == 0
        return (holds = true, λmin = Inf, eigenvalues_near_zero = Float64[], direction = Float64[],
                inertia = nothing, dim_nullspace = 0, status = :success)
    end

    status = :success
    J = jacobian(S)
    W_op = hessian_operator(S)

    # Stage A: smallest eigenvalue with the projected operator P W P + γ (I - P)
    factorize_projection!(S)
    P = _kkt_solve_operator(S)
    γ = opnorm(sparse(W_op), 1) + 1
    Px, WPx = zeros(n), zeros(n)
    op_A = _SymOperator(n) do y, x
        mul!(Px, P, x)
        mul!(WPx, W_op, Px)
        mul!(y, P, WPx)
        y .+= γ .* (x .- Px)
        return y
    end

    λ_A, d_A = NaN, Float64[]
    if n < _SOSC_MIN_ARPACK_DIM
        F = eigen(_operator_matrix(op_A))
        λ_A, d_A = F.values[1], F.vectors[:, 1]
    else
        try
            λs, V = Arpack.eigs(op_A; nev = 1, which = :SR, v0 = _start_vector(P), tol = arpack_tol, maxiter = maxiter)
            λ_A, d_A = real(λs[1]), real(V[:, 1])
        catch e
            e isa Arpack.XYAUPD_Exception || rethrow()
            status = :not_converged
        end
    end

    # Stage B: eigenvalues closest to zero with the shift-invert operator Z H⁻¹ Zᵀ
    kkt = factorize_augmented!(S)
    μ_B, V_B = Float64[], zeros(n, 0)
    if kkt.singular
        status = :singular
        μ_B = [0.0]
    else
        op_B = _kkt_solve_operator(S)
        ν, V = if n < _SOSC_MIN_ARPACK_DIM
            F = eigen(_operator_matrix(op_B))
            F.values, F.vectors
        else
            try
                k = min(nev, dim, n - 1)
                λs, V = Arpack.eigs(op_B; nev = k, which = :LM, v0 = _start_vector(op_B), tol = arpack_tol, maxiter = maxiter)
                real(λs), real(V)
            catch e
                e isa Arpack.XYAUPD_Exception || rethrow()
                status = :not_converged
                Float64[], zeros(n, 0)
            end
        end
        # Discard the eigenpairs associated with range(Jᵀ) (eigenvalue 0 of the operator): their
        # eigenvectors are not in null(J), whereas those of the reduced Hessian are
        J_norm = max(norm(J), 1.0)
        keep = [ν[i] != 0 && norm(J * V[:, i]) <= 1e-6 * J_norm for i in eachindex(ν)]
        μ_B, V_B = 1 ./ ν[keep], V[:, keep]
        perm = sortperm(abs.(μ_B))
        μ_B, V_B = μ_B[perm], V_B[:, perm]
    end

    # Smallest eigenvalue over both stages, with its eigenvector
    λmin, direction = λ_A, d_A
    if !isempty(μ_B) && (isnan(λmin) || minimum(μ_B) < λmin)
        i = argmin(μ_B)
        λmin = μ_B[i]
        direction = size(V_B, 2) >= i ? V_B[:, i] : Float64[]
    end
    isempty(direction) || (direction ./= norm(direction))

    return (
        holds = status != :not_converged && λmin > tol,
        λmin = λmin,
        eigenvalues_near_zero = μ_B,
        direction = direction,
        inertia = kkt.inertia,
        dim_nullspace = dim,
        status = status,
    )
end

"""
    check_SOSC(S::StationaryKKTSystem; tol = 1e-8, nev = 3, arpack_tol = 0.0, maxiter = 1000)

Probe the spectrum of the reduced Hessian `Zᵀ W Z` of the KKT system `S`, where `W` and `J` are the Hessian and the
Jacobian stored in `S` and `Z` is a basis of the null space of `J`, without assembling it (see the comments at the top
of `sosc.jl`). No function is evaluated: the matrices and the symbolic analysis of `S` are reused. In [`madcheck`](@ref),
`S` is the KKT system returned by the crossover.

Dependent rows of `J` are removed first (the null space is unchanged): in that case only, a new KKT system is built
from the matrices of `S`.

Keyword arguments:
-`tol`: the SOSC holds iff the smallest eigenvalue is `> tol`
-`nev`: number of eigenvalues closest to zero computed by the shift-invert stage
-`arpack_tol`: relative tolerance of Arpack (`0.0` means machine precision)
-`maxiter`: maximum number of Arpack iterations

Return a named tuple with the fields:
-`holds`: `true` if the reduced Hessian is positive definite, i.e. `λmin > tol`
-`λmin`: smallest eigenvalue of the reduced Hessian (`Inf` if the null space is trivial)
-`eigenvalues_near_zero`: eigenvalues of the reduced Hessian closest to zero, sorted by absolute value
-`direction`: unit vector `d` with `J d = 0` and `dᵀ W d = λmin`, in the space of all the variables of the original
  problem (zero on the eliminated variables); empty if the null space is trivial
-`inertia`: inertia `(npos, nzero, nneg)` of `[W Jᵀ; J 0]` if the linear solver computes it, `nothing` otherwise
-`inertia_holds`: verdict given by the inertia (Sylvester's law of inertia: the SOSC holds iff it is `(n, 0, m)`, with
  `n` the number of free variables and `m` the rank of `J`), `nothing` if the inertia is not available
-`dim_nullspace`: dimension of the null space of `J`
-`status`: `:success`, `:singular` (the augmented system is singular: the reduced Hessian has a zero eigenvalue),
  `:not_converged` (Arpack did not converge) or `:inconclusive` (Arpack and the inertia disagree)
"""
function check_SOSC(S::StationaryKKTSystem; tol = 1e-8, nev = 3, arpack_tol = 0.0, maxiter = 1000)
    if S.n == 0   # no free variable: the null space is trivial
        return (holds = true, λmin = Inf, eigenvalues_near_zero = Float64[], direction = Float64[], inertia = nothing,
                dim_nullspace = 0, status = :success, inertia_holds = nothing)
    end
    J = jacobian(S)
    # Remove dependent rows: the null space of J is unchanged
    dependent = S.m == 0 ? Int[] : only(find_degenerate(J, DegenJacQR(tol = tol)))
    S_r = if isempty(dependent)
        S
    else
        StationaryKKTSystem(hessian_lower(S), J[setdiff(1:S.m, dependent), :]; linear_solver = S.linear_solver)
    end
    res = _sosc_spectrum(S_r; tol = tol, nev = nev, arpack_tol = arpack_tol, maxiter = maxiter)

    inertia_holds = res.inertia === nothing ? nothing : res.inertia == (S_r.n, 0, S_r.m)
    status = res.status
    if inertia_holds !== nothing && status == :success && inertia_holds != res.holds
        status = :inconclusive
    end

    direction = Float64[]
    if !isempty(res.direction)
        direction = zeros(S.nvar)
        direction[S.free] .= res.direction
    end
    return merge(res, (direction = direction, inertia_holds = inertia_holds, status = status))
end

"""
    sosc_reduced_hessian(W, J; tol = 1e-8, linear_solver = MadCore.MumpsSolver, kwargs...)

Probe the spectrum of the reduced Hessian `Zᵀ W Z`, where `Z` is a basis of the null space of `J`, without assembling it.
`W` is the symmetric `n × n` Hessian (either triangle or both can be stored), `J` the `m × n` Jacobian.

The KKT system of `min ½ dᵀ W d s.t. J d = 0` is built with MadCore (see [`StationaryKKTSystem`](@ref)), then
[`check_SOSC`](@ref) is applied to it; see there for the other keyword arguments and the returned named tuple.
"""
function sosc_reduced_hessian(W::AbstractMatrix, J::AbstractMatrix; tol = 1e-8, linear_solver = MadCore.MumpsSolver, kwargs...)
    W_low = tril(sparse(W))
    if istriu(sparse(W)) && !isdiag(sparse(W))  # only the upper triangle is stored
        W_low = sparse(transpose(triu(sparse(W))))
    end
    S = StationaryKKTSystem(W_low, sparse(J); linear_solver = linear_solver)
    return check_SOSC(S; tol = tol, kwargs...)
end

"""
    check_SOSC(nlp, x, y, zl, zu, active::ActiveSet; tol = 1e-8, scs_tol = 1e-6, scs_factor = 100.0, linear_solver = MadCore.MumpsSolver, kwargs...)

Check the second-order sufficient conditions at the KKT point `(x, y, zl, zu)`, for the active set `active`, assuming
strict complementarity (an error is raised if [`check_SCS`](@ref) with `scs_tol` and `scs_factor` fails): the Hessian of
the Lagrangian must be positive definite on the null space of the Jacobian of the equality and active constraints.

The KKT system of [`ActiveSetModel`](@ref)`(nlp, active)` is built at `(x, y)` with MadCore (fixed variables and variables
at an active bound are eliminated), then [`check_SOSC`](@ref)`(S)` is applied to it; see there for the other keyword arguments
and the returned named tuple. After a crossover, call `check_SOSC(result.kkt)` instead to reuse its KKT system.
"""
function check_SOSC(
    nlp, x, y, zl, zu, active::ActiveSet;
    tol = 1e-8, scs_tol = 1e-6, scs_factor = 100.0, linear_solver = MadCore.MumpsSolver, kwargs...,
)
    scs = check_SCS(nlp, x, y, zl, zu; tol = scs_tol, factor = scs_factor)
    if !scs.holds
        error("Strict complementarity is not verified: weakly active constraints $(scs.weakly_active_constraints), " *
              "weakly active bounds $(scs.weakly_active_bounds)")
    end
    S = StationaryKKTSystem(nlp, x, y, active; linear_solver = linear_solver)
    return check_SOSC(S; tol = tol, kwargs...)
end
