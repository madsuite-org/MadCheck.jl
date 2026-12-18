"""
    ActiveSetModel{T, M} <: NLPModels.AbstractNLPModel{T, Vector{T}}

Equality-constrained restriction of `nlp` to an [`ActiveSet`](@ref):
- the inactive inequality constraints are dropped;
- the active inequality constraints become equalities at their active bound, and the equality constraints are kept;
- the variables at an active bound are fixed at that bound (`lvar = uvar`), and the other bounds are dropped.

Wrapped in a MadCore `SparseCallback` with the fixed-variable treatment `MakeParameter`, the fixed variables are
removed by MadCore itself: the problem seen by MadCore has equality constraints only, on the free variables.

The constraints of the model are the constraints `rows` of `nlp`, in that order.
"""
struct ActiveSetModel{T, M <: NLPModels.AbstractNLPModel{T}} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    nlp::M
    active_set::ActiveSet
    rows::Vector{Int}        # constraints of nlp kept in the model
    jac_nz::Vector{Int}      # nonzeros of the Jacobian of nlp kept in the model
    jac_rows::Vector{Int}    # rows (in the model) of the nonzeros kept
    jac_cols::Vector{Int}
    c_buffer::Vector{T}      # constraints of nlp
    y_buffer::Vector{T}      # multipliers of nlp
    v_buffer::Vector{T}      # Jacobian-vector products of nlp
    jac_buffer::Vector{T}    # nonzeros of the Jacobian of nlp
end

function ActiveSetModel(nlp::NLPModels.AbstractNLPModel{T}, active::ActiveSet; x0 = NLPModels.get_x0(nlp)) where {T}
    meta = nlp.meta
    n, m = NLPModels.get_nvar(nlp), NLPModels.get_ncon(nlp)
    lcon, ucon = NLPModels.get_lcon(nlp), NLPModels.get_ucon(nlp)
    lvar, uvar = NLPModels.get_lvar(nlp), NLPModels.get_uvar(nlp)

    # Constraints kept, with their target value
    target = Dict{Int, T}()
    for i in meta.jfix
        target[i] = lcon[i]
    end
    for (inds, bound, side) in ((active.lower_constraints, lcon, "lower"), (active.upper_constraints, ucon, "upper"))
        for i in inds
            haskey(target, i) && throw(ArgumentError("constraint $i is an equality constraint or is active at both sides"))
            isfinite(bound[i]) || throw(ArgumentError("constraint $i has no finite $side bound"))
            target[i] = bound[i]
        end
    end
    rows = sort(collect(keys(target)))
    b = T[target[i] for i in rows]

    # Bounds: fixed variables stay fixed, active bounds are fixed, the other bounds are dropped
    lvar_r = fill(T(-Inf), n)
    uvar_r = fill(T(Inf), n)
    for i in meta.ifix
        lvar_r[i] = uvar_r[i] = lvar[i]
    end
    for (inds, bound, side) in ((active.lower_bounds, lvar, "lower"), (active.upper_bounds, uvar, "upper"))
        for i in inds
            isfinite(bound[i]) || throw(ArgumentError("variable $i has no finite $side bound"))
            lvar_r[i] == uvar_r[i] && throw(ArgumentError("variable $i is fixed or active at both bounds"))
            lvar_r[i] = uvar_r[i] = bound[i]
        end
    end

    # Nonzeros of the Jacobian in the rows kept
    Ji, Jj = NLPModels.jac_structure(nlp)
    row_map = zeros(Int, m)
    row_map[rows] .= 1:length(rows)
    jac_nz = findall(i -> row_map[i] > 0, Ji)

    meta_r = NLPModels.NLPModelMeta{T, Vector{T}}(
        n;
        ncon = length(rows),
        x0 = Vector{T}(x0),
        lvar = lvar_r,
        uvar = uvar_r,
        lcon = b,
        ucon = copy(b),
        nnzj = length(jac_nz),
        nnzh = meta.nnzh,
        minimize = meta.minimize,
        name = "ActiveSet-" * meta.name,
    )
    return ActiveSetModel{T, typeof(nlp)}(
        meta_r, NLPModels.Counters(), nlp, active, rows, jac_nz, row_map[Ji[jac_nz]], Jj[jac_nz],
        zeros(T, m), zeros(T, m), zeros(T, m), zeros(T, meta.nnzj),
    )
end

# Expand the multipliers of the model into multipliers of nlp (zero for the dropped constraints)
function _expand_multipliers!(model::ActiveSetModel, y::AbstractVector)
    fill!(model.y_buffer, 0)
    model.y_buffer[model.rows] .= y
    return model.y_buffer
end

function NLPModels.obj(model::ActiveSetModel, x::AbstractVector)
    NLPModels.increment!(model, :neval_obj)
    return NLPModels.obj(model.nlp, x)
end

function NLPModels.grad!(model::ActiveSetModel, x::AbstractVector, g::AbstractVector)
    NLPModels.increment!(model, :neval_grad)
    return NLPModels.grad!(model.nlp, x, g)
end

function NLPModels.cons!(model::ActiveSetModel, x::AbstractVector, c::AbstractVector)
    NLPModels.increment!(model, :neval_cons)
    NLPModels.get_ncon(model.nlp) > 0 && NLPModels.cons!(model.nlp, x, model.c_buffer)
    c .= view(model.c_buffer, model.rows)
    return c
end

function NLPModels.jac_structure!(model::ActiveSetModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    rows .= model.jac_rows
    cols .= model.jac_cols
    return rows, cols
end

function NLPModels.jac_coord!(model::ActiveSetModel, x::AbstractVector, vals::AbstractVector)
    NLPModels.increment!(model, :neval_jac)
    isempty(model.jac_buffer) || NLPModels.jac_coord!(model.nlp, x, model.jac_buffer)
    vals .= view(model.jac_buffer, model.jac_nz)
    return vals
end

function NLPModels.jprod!(model::ActiveSetModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector)
    NLPModels.increment!(model, :neval_jprod)
    NLPModels.get_ncon(model.nlp) > 0 && NLPModels.jprod!(model.nlp, x, v, model.v_buffer)
    Jv .= view(model.v_buffer, model.rows)
    return Jv
end

function NLPModels.jtprod!(model::ActiveSetModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector)
    NLPModels.increment!(model, :neval_jtprod)
    if NLPModels.get_ncon(model.nlp) > 0
        NLPModels.jtprod!(model.nlp, x, _expand_multipliers!(model, v), Jtv)
    else
        fill!(Jtv, 0)
    end
    return Jtv
end

function NLPModels.hess_structure!(model::ActiveSetModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    return NLPModels.hess_structure!(model.nlp, rows, cols)
end

function NLPModels.hess_coord!(
    model::ActiveSetModel{T}, x::AbstractVector, y::AbstractVector, vals::AbstractVector;
    obj_weight = one(T),
) where {T}
    NLPModels.increment!(model, :neval_hess)
    if NLPModels.get_ncon(model.nlp) > 0
        NLPModels.hess_coord!(model.nlp, x, _expand_multipliers!(model, y), vals; obj_weight = obj_weight)
    else
        NLPModels.hess_coord!(model.nlp, x, vals; obj_weight = obj_weight)
    end
    return vals
end

function NLPModels.hess_coord!(model::ActiveSetModel{T}, x::AbstractVector, vals::AbstractVector; obj_weight = one(T)) where {T}
    NLPModels.increment!(model, :neval_hess)
    return NLPModels.hess_coord!(model.nlp, x, vals; obj_weight = obj_weight)
end

function NLPModels.hprod!(
    model::ActiveSetModel{T}, x::AbstractVector, y::AbstractVector, v::AbstractVector, Hv::AbstractVector;
    obj_weight = one(T),
) where {T}
    NLPModels.increment!(model, :neval_hprod)
    if NLPModels.get_ncon(model.nlp) > 0
        NLPModels.hprod!(model.nlp, x, _expand_multipliers!(model, y), v, Hv; obj_weight = obj_weight)
    else
        NLPModels.hprod!(model.nlp, x, v, Hv; obj_weight = obj_weight)
    end
    return Hv
end
