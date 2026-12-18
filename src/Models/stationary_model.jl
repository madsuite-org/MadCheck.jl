"""
    StationaryModel{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}

Equality-constrained quadratic program
```
min_d   ½ dᵀ W d
s.t.    J d = 0
```
used to build, with MadCore's callbacks, the sparse KKT system [`check_SOSC`](@ref) works with:
its augmented matrix is `[W Jᵀ; J 0]`.

`W` is given by its lower triangle.
"""
struct StationaryModel{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    W::Symmetric{T, SparseMatrixCSC{T, Int}}
    J::SparseMatrixCSC{T, Int}
    Wi::Vector{Int}
    Wj::Vector{Int}
    Wv::Vector{T}
    Ji::Vector{Int}
    Jj::Vector{Int}
    Jv::Vector{T}
end

function StationaryModel(W_low::SparseMatrixCSC{T}, J::SparseMatrixCSC{T}) where {T}
    n, m = size(W_low, 1), size(J, 1)
    @assert size(W_low, 2) == n && size(J, 2) == n
    @assert istril(W_low)
    Wi, Wj, Wv = findnz(W_low)
    Ji, Jj, Jv = findnz(J)
    meta = NLPModels.NLPModelMeta{T, Vector{T}}(
        n;
        ncon = m,
        x0 = zeros(T, n),
        lcon = zeros(T, m),
        ucon = zeros(T, m),
        nnzj = length(Jv),
        nnzh = length(Wv),
        lin = collect(1:m),
        name = "SOSC-QP",
    )
    return StationaryModel{T}(
        meta, NLPModels.Counters(), Symmetric(SparseMatrixCSC{T, Int}(W_low), :L), SparseMatrixCSC{T, Int}(J),
        Wi, Wj, Wv, Ji, Jj, Jv,
    )
end

function NLPModels.obj(nlp::StationaryModel, x::AbstractVector)
    NLPModels.increment!(nlp, :neval_obj)
    return dot(x, nlp.W * x) / 2
end

function NLPModels.grad!(nlp::StationaryModel, x::AbstractVector, g::AbstractVector)
    NLPModels.increment!(nlp, :neval_grad)
    return mul!(g, nlp.W, x)
end

function NLPModels.cons!(nlp::StationaryModel, x::AbstractVector, c::AbstractVector)
    NLPModels.increment!(nlp, :neval_cons)
    return mul!(c, nlp.J, x)
end

function NLPModels.jac_structure!(nlp::StationaryModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    rows .= nlp.Ji
    cols .= nlp.Jj
    return rows, cols
end

function NLPModels.jac_coord!(nlp::StationaryModel, x::AbstractVector, vals::AbstractVector)
    NLPModels.increment!(nlp, :neval_jac)
    vals .= nlp.Jv
    return vals
end

function NLPModels.jprod!(nlp::StationaryModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector)
    NLPModels.increment!(nlp, :neval_jprod)
    return mul!(Jv, nlp.J, v)
end

function NLPModels.jtprod!(nlp::StationaryModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector)
    NLPModels.increment!(nlp, :neval_jtprod)
    return mul!(Jtv, transpose(nlp.J), v)
end

function NLPModels.hess_structure!(nlp::StationaryModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    rows .= nlp.Wi
    cols .= nlp.Wj
    return rows, cols
end

# The constraints are linear: the Hessian of the Lagrangian is obj_weight * W
function NLPModels.hess_coord!(
    nlp::StationaryModel{T}, x::AbstractVector, y::AbstractVector, vals::AbstractVector;
    obj_weight = one(T),
) where {T}
    NLPModels.increment!(nlp, :neval_hess)
    vals .= obj_weight .* nlp.Wv
    return vals
end

function NLPModels.hess_coord!(nlp::StationaryModel{T}, x::AbstractVector, vals::AbstractVector; obj_weight = one(T)) where {T}
    return NLPModels.hess_coord!(nlp, x, T[], vals; obj_weight = obj_weight)
end

function NLPModels.hprod!(
    nlp::StationaryModel{T}, x::AbstractVector, y::AbstractVector, v::AbstractVector, Hv::AbstractVector;
    obj_weight = one(T),
) where {T}
    NLPModels.increment!(nlp, :neval_hprod)
    mul!(Hv, nlp.W, v)
    Hv .*= obj_weight
    return Hv
end
