
using Test
using MadNLP
using NLPModels
using MadCheck
using HiGHS
using JSOSolvers
using Random
using SparseArrays
using LinearAlgebra

include("instances.jl")

# Primal-dual point (x, y, zl, zu) of a solver's output, or of a named tuple with the same fields
point(r) = (r.solution, r.multipliers, r.multipliers_L, r.multipliers_U)

include("test_kkt.jl")
include("test_complementarity.jl")
include("test_active_set.jl")
include("test_crossover.jl")

@testset "LICQ" begin
    lpec = MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)
    function licq(model, method)
        nlp = model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        active = MadCheck.find_active(nlp, point(results)..., lpec)
        return MadCheck.check_LICQ(nlp, results.solution, active; degeneracy_method = method)
    end

    for model in [degenerate_bt4_model, degen_30303_model]
        @testset "$model" begin
            r_svd = licq(model, MadCheck.DegenJacSVD())
            r_qr = licq(model, MadCheck.DegenJacQR())
            r_dh = licq(model, MadCheck.DegenHunterJac(HiGHS.Optimizer, 1e4))
            @test !r_svd.holds && !r_qr.holds && !r_dh.holds
            @test r_svd.dependent_constraints == [(constraints = [2, 3], bounds = [])]
            @test r_qr.dependent_constraints == [(constraints = [3], bounds = [])] || r_qr.dependent_constraints == [(constraints = [2], bounds = [])]
            @test r_dh.dependent_constraints == [(constraints = [2, 3], bounds = [])]
        end
    end
    # Dulmage-Mendelsohn: structural analysis only. The bounds x1 ≥ 0 and x2 ≥ 0 of degen_30303 are active:
    # x1 and x2 are eliminated, and the constraints 2 and 3 depend only on x3
    @test isempty(licq(degenerate_bt4_model, MadCheck.DegenJacDulmageMendelsohn()).dependent_constraints)
    dm = only(licq(degen_30303_model, MadCheck.DegenJacDulmageMendelsohn()).dependent_constraints)
    @test Set(dm.constraints) == Set([2, 3]) && isempty(dm.bounds)

    # LICQ holds: inertia of [I Jᵀ; J 0] computed with MadCore
    nlp = kkt_toy_model()
    sol = kkt_toy_solution(nlp)
    res = MadCheck.check_LICQ(nlp, sol.solution, MadCheck.find_active(nlp, point(sol)..., MadCheck.BasicActiveSet()))
    @test res.holds
    @test res.inertia == (2, 0, 2)    # 2 free variables, 2 constraints (range + equality)
    @test isempty(res.dependent_constraints)
end

@testset "Test check_dulmage_mendelsohn" begin
    lpec = MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)
    function dm(model)
        nlp = model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        return MadCheck.check_dulmage_mendelsohn(nlp, results.solution, MadCheck.find_active(nlp, point(results)..., lpec))
    end
    dm_bt4 = dm(degenerate_bt4_model)
    dm_30303 = dm(degen_30303_model)

    @test dm_bt4.variables.oc == [] &&
        dm_bt4.variables.uc == [] &&
        Set(dm_bt4.variables.sq) == Set([1, 2, 3]) &&
        dm_bt4.constraints.oc == [] &&
        dm_bt4.constraints.uc == [] &&
        Set(dm_bt4.constraints.sq) == Set([1, 2, 3]) &&
        dm_bt4.bounds == (oc = [], uc = [], sq = [])

    @test Set(dm_30303.variables.oc) == Set([1, 2, 3]) &&
        dm_30303.variables.uc == [] &&
        dm_30303.variables.sq == [] &&
        Set(dm_30303.constraints.oc) == Set([2, 3]) &&
        dm_30303.constraints.uc == [] &&
        dm_30303.constraints.sq == [] &&
        Set(dm_30303.bounds.oc) == Set([1, 2]) &&
        dm_30303.bounds.uc == [] &&
        dm_30303.bounds.sq == []
end

include("test_mfcq.jl")
include("test_sosc.jl")
include("test_madcheck.jl")

@testset "Test feasibility problem resolution" begin
    nlp = hs15_model()
    nlp_no_start = hs15_model_no_start()
    # TODO Find a cleaner way to treat start dependency ? Or use a different instance for the test


    stats_l2_hs15 = MadCheck.check_feasibility(nlp, MadCheck.L2FeasibilityMethod(JSOSolvers.tron))
    stats_l1_hs15 = MadCheck.check_feasibility(nlp_no_start, MadCheck.L1FeasibilityMethod(MadNLP.madnlp; solver_options = (print_level = MadNLP.ERROR,)))

    nlp_u = unfeasable_hs15_model()
    stats_l2_hs15_unfeasable = MadCheck.check_feasibility(nlp_u, MadCheck.L2FeasibilityMethod(JSOSolvers.tron))
    stats_l1_hs15_unfeasable = MadCheck.check_feasibility(nlp_u, MadCheck.L1FeasibilityMethod(MadNLP.madnlp; solver_options = (print_level = MadNLP.ERROR,)))


    @test stats_l2_hs15.objective <= 1e-8
    @test stats_l1_hs15.objective <= 1e-8

    @test stats_l2_hs15_unfeasable.objective > 1e-8
    @test stats_l1_hs15_unfeasable.objective > 1e-8
end
