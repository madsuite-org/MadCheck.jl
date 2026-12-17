"""
    MadCheckReport

Result of [`madcheck`](@ref). The stages that were not reached are `nothing`.

Fields:
-`status`: outcome of the diagnosis, one of
  - `:sosc_holds`: the point is a strict local minimizer (SCS, LICQ and SOSC hold)
  - `:sosc_fails`: SCS and LICQ hold, but the SOSC does not (or the check is inconclusive)
  - `:licq_fails_mfcq_holds`, `:mfcq_fails`: the LICQ does not hold
  - `:active_set_inconsistent`: the active set could not be corrected during the crossover
  - `:crossover_failed`: Newton's method did not converge during the crossover
  - `:scs_fails`: strict complementarity does not hold
  - `:not_kkt`: the input point is too far from a KKT point
-`kkt`: KKT residuals of the input point (see [`check_kkt_residuals`](@ref))
-`scs`: [`ComplementarityResult`](@ref), at the input point (or at the crossover point if SCS fails there)
-`active_set`: [`ActiveSet`](@ref) detected at the input point
-`crossover`: [`CrossoverResult`](@ref), with the refined primal-dual solution and the final active set
-`kkt_crossover`: KKT residuals of the point returned by the crossover
-`licq`: result of [`check_LICQ`](@ref)
-`mfcq`: result of [`check_MFCQ`](@ref) (only computed if the LICQ fails)
-`sosc`: result of [`check_SOSC`](@ref) (only computed if the LICQ holds)
"""
struct MadCheckReport
    status::Symbol
    options::MadCheckOptions
    kkt::NamedTuple
    scs::Union{Nothing, ComplementarityResult}
    active_set::Union{Nothing, ActiveSet}
    crossover::Union{Nothing, CrossoverResult}
    kkt_crossover::Union{Nothing, NamedTuple}
    licq::Union{Nothing, NamedTuple}
    mfcq::Union{Nothing, NamedTuple}
    sosc::Union{Nothing, NamedTuple}
end

function MadCheckReport(status, options, kkt; scs = nothing, active_set = nothing, crossover = nothing,
                        kkt_crossover = nothing, licq = nothing, mfcq = nothing, sosc = nothing)
    return MadCheckReport(status, options, kkt, scs, active_set, crossover, kkt_crossover, licq, mfcq, sosc)
end

const _STATUS_MESSAGES = Dict(
    :sosc_holds => "strict local minimizer: SCS, LICQ and SOSC hold",
    :sosc_fails => "SCS and LICQ hold, but the SOSC does not",
    :licq_fails_mfcq_holds => "the LICQ fails, but the MFCQ holds",
    :mfcq_fails => "the LICQ and the MFCQ fail",
    :active_set_inconsistent => "the active set could not be corrected during the crossover",
    :crossover_failed => "the crossover did not converge",
    :scs_fails => "strict complementarity does not hold",
    :not_kkt => "the point is too far from a KKT point",
)

_fmt(x) = @sprintf("%.2e", x)
_kkt_line(r) = "inf_pr = $(_fmt(r.inf_pr)), inf_du = $(_fmt(r.inf_du)), inf_cc = $(_fmt(max(r.inf_cc_var, r.inf_cc_con)))"

function Base.show(io::IO, ::MIME"text/plain", r::MadCheckReport)
    println(io, "MadCheck report: ", r.status, " (", get(_STATUS_MESSAGES, r.status, ""), ")")
    println(io, "  KKT residuals      : ", _kkt_line(r.kkt))
    if r.scs !== nothing
        s = r.scs
        print(io, "  Complementarity    : ", s.holds ? "strict" : "not strict", " (τ = $(_fmt(s.threshold)))")
        s.holds || print(io, ", weakly active constraints $(s.weakly_active_constraints), bounds $(s.weakly_active_bounds)")
        println(io)
    end
    if r.active_set !== nothing
        a = r.active_set
        println(io, "  Active set         : $(length(active_constraints(a))) constraints, $(length(active_bounds(a))) bounds")
    end
    if r.crossover !== nothing
        c = r.crossover
        print(io, "  Crossover          : ", c.status, ", $(c.iterations) Newton iterations, residual $(_fmt(c.residual))")
        c.active_set_updates > 0 && print(io, ", $(c.active_set_updates) active-set updates")
        c.regularized && print(io, ", regularized")
        println(io)
        r.kkt_crossover === nothing || println(io, "  KKT after crossover: ", _kkt_line(r.kkt_crossover))
    end
    if r.licq !== nothing
        print(io, "  LICQ               : ", r.licq.holds ? "holds" : "fails")
        isempty(r.licq.dependent_constraints) || print(io, ", dependent sets $(r.licq.dependent_constraints)")
        println(io)
    end
    r.mfcq === nothing || println(io, "  MFCQ               : ", r.mfcq.holds ? "holds" : "fails")
    if r.sosc !== nothing
        s = r.sosc
        println(io, "  SOSC               : ", s.holds ? "holds" : "fails", " (λmin = $(_fmt(s.λmin)), status $(s.status))")
    end
end

Base.show(io::IO, r::MadCheckReport) = print(io, "MadCheckReport(:", r.status, ")")
