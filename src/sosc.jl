#=
    Second-order sufficient conditions (SOSC)

    Under strict complementarity, the SOSC holds at a KKT point iff the reduced Hessian
        H = Zᵀ W Z
    is positive definite, where W = ∇²L(x, y) is the Hessian of the Lagrangian and Z a basis
    of the null space of the Jacobian J of the equality and active constraints.

    H is never assembled. Its spectrum is probed with Arpack, using two operators applied
    through solves with the augmented system of a MadCore `SparseKKTSystem`. The KKT system is the
    one of the quadratic program `min ½ dᵀ W d s.t. J d = 0` (see `StationaryModel`):
        [W + pr_diag   Jᵀ     ]
        [J             du_diag ]
    Its sparsity pattern is analyzed once, and it is assembled and factorized twice with MadCore's
    routines (`build_kkt!`, `factorize_kkt!`, `solve_kkt!`):

    - Stage A (smallest eigenvalue): x ↦ P W P x + γ (I - P) x, with P the orthogonal projector
      onto null(J), applied by solving with [I Jᵀ; J 0] (W block set to 0, pr_diag = 1). Its spectrum
      is spec(H) ∪ {γ}; with γ > ‖W‖ the eigenvalue γ does not interfere and `which = :SR` returns λmin(H).
    - Stage B (eigenvalues closest to zero): the shift-invert operator
      x ↦ [I 0] K⁻¹ [x; 0] = Z H⁻¹ Zᵀ x, with K = [W Jᵀ; J 0] the augmented system (pr_diag = 0).
      `which = :LM` returns 1/μ for the eigenvalues μ of H closest to 0, which stage A
      resolves slowly when λmin(H) is tiny compared to ‖H‖.

    Stage B alone is not a valid test: it misses negative eigenvalues far from 0.
=#

# Symmetric linear operator usable by Arpack.eigs
struct _SymOperator{F}
    f!::F
    n::Int
end
Base.size(A::_SymOperator) = (A.n, A.n)
Base.size(A::_SymOperator, i::Integer) = i <= 2 ? A.n : 1
Base.eltype(::_SymOperator) = Float64
LinearAlgebra.issymmetric(::_SymOperator) = true
LinearAlgebra.mul!(y::AbstractVector, A::_SymOperator, x::AbstractVector) = A.f!(y, x)

# Dense matrix of an operator, used when it is too small for Arpack
_operator_matrix(A::_SymOperator) = Symmetric(hcat([(y = zeros(A.n); mul!(y, A, Float64.(1:A.n .== i)); y) for i in 1:A.n]...))

# Below this dimension the operators are formed explicitly (Arpack needs nev < n and a large enough Krylov space)
const _SOSC_MIN_ARPACK_DIM = 5

#=
    Sparse KKT system of the quadratic program min ½ dᵀ W d s.t. J d = 0, built with MadCore
=#
"""
    StationaryKKTSystem

Wrap the MadCore `SparseKKTSystem` of [`StationaryModel`](@ref), with the values of the Hessian
block and a right-hand side buffer. The same KKT system (and the same symbolic analysis) is used for
the projection system `[I Jᵀ; J 0]` and for the augmented system `[W Jᵀ; J 0]`.
"""
struct StationaryKKTSystem{KKT, CB, VT}
    kkt::KKT
    cb::CB
    hess_values::VT                     # nonzeros of the lower triangle of W, in the order of the KKT system
    rhs::MadCore.UnreducedKKTVector     # right-hand side and solution of the solves
    n::Int
    m::Int
end

function StationaryKKTSystem(W_low::SparseMatrixCSC, J::SparseMatrixCSC; linear_solver = MadCore.MumpsSolver)
    n, m = size(W_low, 1), size(J, 1)
    qp = StationaryModel(W_low, J)
    cb = MadCore.create_callback(MadCore.SparseCallback, qp)
    kkt = MadCore.create_kkt_system(MadCore.SparseKKTSystem, cb, linear_solver)
    MadCore.initialize!(kkt)

    # Evaluate the Jacobian and the Hessian with MadCore's callbacks
    d, y = zeros(n), zeros(m)
    MadCore.eval_jac_callback!(cb, d, kkt.jac_callback)
    MadCore.compress_jacobian!(kkt)
    MadCore.eval_lag_hess_callback!(cb, d, y, kkt.hess)
    # Keep W in the compressed Hessian (CSC, lower triangle) for the products with W
    MadCore.compress_hessian!(kkt)

    rhs = MadCore.UnreducedKKTVector(kkt)
    return StationaryKKTSystem(kkt, cb, copy(kkt.hess), rhs, n, m)
end

# Assemble the matrix [α W + β I, Jᵀ; J, 0] and factorize it with MadCore's linear solver
function _assemble_and_factorize!(S::StationaryKKTSystem, α, β)
    kkt = S.kkt
    kkt.hess .= α .* S.hess_values
    fill!(kkt.pr_diag, β)
    fill!(kkt.du_diag, 0.0)
    MadCore.build_kkt!(kkt)
    MadCore.factorize_kkt!(kkt)
    ls = kkt.linear_solver
    inertia = MadCore.is_inertia(ls) ? MadCore.inertia(ls) : nothing
    singular = !MadCore.is_factorized(ls) || (inertia !== nothing && inertia[2] > 0)
    return (inertia = inertia, singular = singular)
end

# Projection system [I Jᵀ; J 0]
factorize_projection!(S::StationaryKKTSystem) = _assemble_and_factorize!(S, 0.0, 1.0)
# Augmented system [W Jᵀ; J 0]
factorize_augmented!(S::StationaryKKTSystem) = _assemble_and_factorize!(S, 1.0, 0.0)

# Operator x ↦ primal part of K⁻¹ [x; 0], for the matrix K currently factorized in S
function _kkt_solve_operator(S::StationaryKKTSystem)
    f! = function (y, x)
        fill!(MadCore.full(S.rhs), 0.0)
        MadCore.primal(S.rhs) .= x
        MadCore.solve_kkt!(S.kkt, S.rhs)
        y .= MadCore.primal(S.rhs)
        return y
    end
    return _SymOperator(f!, S.n)
end

# Product with W, using the compressed Hessian stored in the KKT system
hessian_operator(S::StationaryKKTSystem) = Symmetric(S.kkt.hess_com, :L)

# Deterministic start vector, projected with op
function _start_vector(op)
    v = [sin(1.0 + i) for i in 1:op.n]
    w = zeros(op.n)
    mul!(w, op, v)
    return w ./ norm(w)
end

"""
    sosc_reduced_hessian(W, J; kwargs...)

Probe the spectrum of the reduced Hessian `Zᵀ W Z`, where `Z` is a basis of the null space of `J`,
without assembling it, using Arpack iterations on operators applied through the augmented system
`[W Jᵀ; J 0]`, stored in a MadCore `SparseKKTSystem` (see [`StationaryKKTSystem`](@ref) and the comments
at the top of `SOSC.jl`).

`W` is the symmetric `n × n` Hessian (either triangle or both can be stored), `J` the `m × n` Jacobian.
Dependent rows of `J` are removed first (the null space is unchanged).

Keyword arguments:
-`tol`: the SOSC holds iff the smallest eigenvalue is `> tol` (default `1e-8`)
-`linear_solver`: MadCore linear solver used to factorize the symmetric indefinite systems (default `MadCore.MumpsSolver`)
-`nev`: number of eigenvalues closest to zero computed by the shift-invert stage (default `3`)
-`arpack_tol`: relative tolerance of Arpack (default `0.0`, i.e. machine precision)
-`maxiter`: maximum number of Arpack iterations (default `1000`)

Return a named tuple with the fields:
-`holds`: `true` if the reduced Hessian is positive definite, i.e. `λmin > tol`
-`λmin`: smallest eigenvalue of the reduced Hessian (`Inf` if the null space is trivial)
-`eigenvalues_near_zero`: eigenvalues of the reduced Hessian closest to zero, sorted by absolute value
-`direction`: unit vector `d` with `J d = 0` and `dᵀ W d = λmin` (empty if the null space is trivial)
-`inertia`: inertia `(npos, nzero, nneg)` of `[W Jᵀ; J 0]` if the linear solver computes it, `nothing` otherwise.
  When `J` has full row rank, the SOSC holds iff it equals `(n, 0, m)`.
-`dim_nullspace`: dimension of the null space of `J`
-`status`: `:success`, `:singular` (the augmented system is singular: the reduced Hessian has a zero eigenvalue)
  or `:not_converged` (Arpack did not converge)
"""
function sosc_reduced_hessian(
    W::AbstractMatrix,
    J::AbstractMatrix;
    tol = 1e-8,
    linear_solver = MadCore.MumpsSolver,
    nev = 3,
    arpack_tol = 0.0,
    maxiter = 1000,
)
    n = size(W, 1)
    J = sparse(J)

    # Remove dependent rows: the null space of J is unchanged
    dependent = isempty(J) ? Int[] : only(find_degenerate(J, DegenJacQR(tol = tol)))
    J = J[setdiff(1:size(J, 1), dependent), :]
    m = size(J, 1)
    dim = n - m

    if dim == 0
        return (holds = true, λmin = Inf, eigenvalues_near_zero = Float64[], direction = Float64[],
                inertia = nothing, dim_nullspace = 0, status = :success)
    end

    # Lower triangle of W
    W_low = tril(sparse(W))
    if istriu(sparse(W)) && !isdiag(sparse(W))  # only the upper triangle is stored
        W_low = sparse(transpose(triu(sparse(W))))
    end

    status = :success
    S = StationaryKKTSystem(W_low, J; linear_solver = linear_solver)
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
    check_SOSC(nlp, x, y, zl, zu, active::ActiveSet; tol = 1e-8, scs_tol = 1e-6, scs_factor = 100.0, kwargs...)

Check the second-order sufficient conditions at the KKT point `(x, y, zl, zu)`, for the active set `active`, assuming
strict complementarity (an error is raised if [`check_SCS`](@ref) with `scs_tol` and `scs_factor` fails): the Hessian of
the Lagrangian must be positive definite on the null space of the Jacobian of the equality and active constraints.

Fixed variables and variables at an active bound are eliminated; the spectrum of the reduced Hessian is then probed with
Arpack without assembling it, see [`sosc_reduced_hessian`](@ref), which also documents the keyword arguments
(`linear_solver`, `nev`, `arpack_tol`, `maxiter`). When the linear solver computes the inertia, the verdict is cross-checked
with the inertia of the augmented system `[W Jᵀ; J 0]`: by Sylvester's law of inertia, the SOSC holds iff it is
`(n_free, 0, m)` (positive, zero, negative eigenvalues), with `m` the rank of `J`.

Return the named tuple of [`sosc_reduced_hessian`](@ref), with `direction` expressed in the space of all the variables, and
the extra field `inertia_holds` (`nothing` if the inertia is not available). If both verdicts disagree, `status` is `:inconclusive`.
"""
function check_SOSC(
    nlp, x, y, zl, zu, active::ActiveSet;
    tol = 1e-8, scs_tol = 1e-6, scs_factor = 100.0, kwargs...,
)
    scs = check_SCS(nlp, x, y, zl, zu; tol = scs_tol, factor = scs_factor)
    if !scs.holds
        error("Strict complementarity is not verified: weakly active constraints $(scs.weakly_active_constraints), " *
              "weakly active bounds $(scs.weakly_active_bounds)")
    end

    n = NLPModels.get_nvar(nlp)
    # Free variables: neither fixed nor at an active bound
    free = setdiff(1:n, nlp.meta.ifix, active_bounds(active))
    rows = vcat(nlp.meta.jfix, active_constraints(active))
    J = NLPModels.get_ncon(nlp) > 0 ? sparse(NLPModels.jac(nlp, x))[rows, free] : spzeros(0, length(free))

    Wi, Wj = NLPModels.hess_structure(nlp)
    Wx = NLPModels.get_ncon(nlp) > 0 ? NLPModels.hess_coord(nlp, x, y) : NLPModels.hess_coord(nlp, x)
    W = tril(sparse(Wi, Wj, Wx, n, n) + sparse(Wj, Wi, Wx, n, n)) # lower triangle, whatever triangle is returned
    W = W - Diagonal(diag(W)) / 2                                # diagonal was counted twice

    res = sosc_reduced_hessian(W[free, free], J; tol = tol, kwargs...)

    nf = length(free)
    inertia_holds = res.inertia === nothing ? nothing : res.inertia == (nf, 0, nf - res.dim_nullspace)
    status = res.status
    if inertia_holds !== nothing && status == :success && inertia_holds != res.holds
        status = :inconclusive
    end

    direction = zeros(n)
    isempty(res.direction) || (direction[free] .= res.direction)
    return merge(res, (
        direction = isempty(res.direction) ? Float64[] : direction,
        inertia_holds = inertia_holds,
        status = status,
    ))
end
