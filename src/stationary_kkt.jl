#=
    Equality-constrained KKT systems handled with MadCore

    A `StationaryKKTSystem` wraps a MadCore `SparseKKTSystem` with no slack and no bound, i.e. whose matrix is

        [W + pr_diag   Jᵀ     ]
        [J             du_diag ]

    with W the Hessian of the Lagrangian and J the Jacobian of the constraints, on the free variables.
    It is built either
    - from the restriction of a problem to an active set (`ActiveSetModel`): this is the KKT system used by the
      Newton crossover, which is then reused for the LICQ and SOSC checks at the crossover point;
    - from given matrices W and J (`StationaryModel`).

    The same KKT system (and the same symbolic analysis) is assembled and factorized for different matrices:
    the Newton matrix [W Jᵀ; J 0] (possibly regularized), the projection matrix [I Jᵀ; J 0] (LICQ, SOSC)
    and the augmented matrix [W Jᵀ; J 0] at the solution (SOSC).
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

"""
    StationaryKKTSystem

MadCore `SparseKKTSystem` of an equality-constrained problem, with the values of its Hessian block
and a right-hand side buffer.

Constructors:
- `StationaryKKTSystem(nlp, x, y, active::ActiveSet; linear_solver)`: KKT system of [`ActiveSetModel`](@ref)`(nlp, active)`
  at `(x, y)`, on the free variables (MadCore eliminates the variables fixed at their bound). This is the system used,
  and returned, by [`crossover`](@ref).
- `StationaryKKTSystem(W_low, J; linear_solver)`: KKT system of [`StationaryModel`](@ref)`(W_low, J)`, i.e. of the
  quadratic program `min ½ dᵀ W d s.t. J d = 0`.

Fields:
-`kkt`, `cb`, `model`: the MadCore KKT system, its callback and the model (`nothing` if there is no free variable)
-`hess_values`: nonzeros of the lower triangle of `W` at the point, in the order of the KKT system
-`n`, `m`: number of free variables and of constraints of the KKT system
-`free`, `rows`: indices, in the original problem, of the free variables and of the constraints of the KKT system
-`nvar`: number of variables of the original problem
-`linear_solver`: the MadCore linear solver
"""
struct StationaryKKTSystem{KKT, CB, M, RHS}
    kkt::KKT
    cb::CB
    model::M
    hess_values::Vector{Float64}
    rhs::RHS
    n::Int
    m::Int
    free::Vector{Int}
    rows::Vector{Int}
    nvar::Int
    linear_solver::Any
end

function StationaryKKTSystem(W_low::SparseMatrixCSC, J::SparseMatrixCSC; linear_solver = MadCore.MumpsSolver)
    n, m = size(W_low, 1), size(J, 1)
    qp = StationaryModel(W_low, J)
    cb = MadCore.create_callback(MadCore.SparseCallback, qp)
    kkt = MadCore.create_kkt_system(MadCore.SparseKKTSystem, cb, linear_solver)
    MadCore.initialize!(kkt)
    S = StationaryKKTSystem(kkt, cb, qp, copy(kkt.hess), MadCore.UnreducedKKTVector(kkt), n, m,
                            collect(1:n), collect(1:m), n, linear_solver)
    evaluate!(S, zeros(n), zeros(m))
    return S
end

function StationaryKKTSystem(nlp::NLPModels.AbstractNLPModel, x, y, active::ActiveSet; linear_solver = MadCore.MumpsSolver)
    model = ActiveSetModel(nlp, active; x0 = x)
    nvar = NLPModels.get_nvar(model)
    free = findall(model.meta.lvar .< model.meta.uvar)
    rows = model.rows
    if isempty(free)
        # No free variable: there is no KKT system to factorize
        return StationaryKKTSystem(nothing, nothing, model, Float64[], nothing, 0, length(rows), free, rows, nvar, linear_solver)
    end
    cb = MadCore.create_callback(MadCore.SparseCallback, model; fixed_variable_treatment = MadCore.MakeParameter)
    @assert _free_variables(cb, nvar) == free
    kkt = MadCore.create_kkt_system(MadCore.SparseKKTSystem, cb, linear_solver)
    MadCore.initialize!(kkt)
    S = StationaryKKTSystem(kkt, cb, model, copy(kkt.hess), MadCore.UnreducedKKTVector(kkt), length(free), length(rows),
                            free, rows, nvar, linear_solver)
    evaluate!(S, x[free], y[rows])
    return S
end

_free_variables(cb, n) = cb.fixed_handler isa MadCore.MakeParameter ? collect(cb.fixed_handler.free) : collect(1:n)

"""
    evaluate!(S::StationaryKKTSystem, xf, y)

Evaluate the Jacobian and the Hessian of the Lagrangian stored in `S` at the free variables `xf` and the
multipliers `y` (of the constraints of `S`), with MadCore's callbacks.
"""
function evaluate!(S::StationaryKKTSystem, xf, y)
    S.kkt === nothing && return S
    MadCore.eval_jac_callback!(S.cb, xf, S.kkt.jac_callback)
    MadCore.compress_jacobian!(S.kkt)
    MadCore.eval_lag_hess_callback!(S.cb, xf, y, S.kkt.hess)
    # Keep W in the compressed Hessian (CSC, lower triangle) for the products with W
    MadCore.compress_hessian!(S.kkt)
    S.hess_values .= S.kkt.hess
    return S
end

"Jacobian `J` (on the free variables) stored in the KKT system `S`."
jacobian(S::StationaryKKTSystem) = S.kkt === nothing ? spzeros(S.m, 0) : SparseMatrixCSC{Float64, Int}(S.kkt.jac_com)

"Lower triangle of the Hessian `W` (on the free variables) stored in the KKT system `S`."
hessian_lower(S::StationaryKKTSystem) = S.kkt === nothing ? spzeros(0, 0) : SparseMatrixCSC{Float64, Int}(S.kkt.hess_com)

# Product with W, using the compressed Hessian stored in the KKT system
hessian_operator(S::StationaryKKTSystem) = Symmetric(S.kkt.hess_com, :L)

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

"Assemble and factorize the projection matrix `[I Jᵀ; J 0]` of `S`."
factorize_projection!(S::StationaryKKTSystem) = _assemble_and_factorize!(S, 0.0, 1.0)
"Assemble and factorize the augmented matrix `[W Jᵀ; J 0]` of `S`."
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
