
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

include("test_kkt.jl")
include("test_active_set.jl")

@testset "Test LICQ verification" begin
    nlp = degenerate_bt4_model()
    results = madnlp(nlp; print_level=MadNLP.ERROR)

    SVD_degen_cons_bt4 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacSVD())
    QR_degen_cons_bt4 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacQR())
    DH_degen_cons_bt4 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenHunterJac(HiGHS.Optimizer, 1e4))
    DM_degen_cons_bt4 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacDulmageMendelsohn())

    nlp = degen_30303_model()
    results = madnlp(nlp; print_level=MadNLP.ERROR)

    SVD_degen_cons_30303 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacSVD())
    QR_degen_cons_30303 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacQR())
    DH_degen_cons_30303 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenHunterJac(HiGHS.Optimizer, 1e4))
    DM_degen_cons_30303 = MadCheck.check_LICQ(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), MadCheck.DegenJacDulmageMendelsohn())


    @test SVD_degen_cons_bt4 == [(constraints = [2, 3], bounds = [])]
    @test QR_degen_cons_bt4 == [(constraints = [3], bounds = [])] ||  QR_degen_cons_bt4 == [(constraints = [2], bounds = [])]
    @test DH_degen_cons_bt4 == [(constraints = [2, 3], bounds = [])]
    @test Set(DM_degen_cons_bt4[1].constraints) == Set([]) && Set(DM_degen_cons_bt4[1].bounds) == Set([])

    @test SVD_degen_cons_30303 == [(constraints = [2, 3], bounds = [])]
    @test QR_degen_cons_30303 == [(constraints = [3], bounds = [])] ||  QR_degen_cons_30303 == [(constraints = [2], bounds = [])]
    @test DH_degen_cons_30303 == [(constraints = [2, 3], bounds = [])]
    @test Set(DM_degen_cons_30303[1].constraints) == Set([2,3]) && Set(DM_degen_cons_30303[1].bounds) == Set([1,2])
end

@testset "Test check_dulmage_mendelsohn" begin
    nlp = degenerate_bt4_model()
    results = madnlp(nlp; print_level=MadNLP.ERROR)

    dm_bt4 = MadCheck.check_dulmage_mendelsohn(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), 1e-8)
    
    nlp = degen_30303_model()
    results = madnlp(nlp; print_level=MadNLP.ERROR)

    dm_30303 = MadCheck.check_dulmage_mendelsohn(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), 1e-8)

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

@testset "Test SCS verification" begin
    tol = 1e-7
    # Degenerate case
    for nlp in [degen_scs_1_model(), degen_scs_2_model()]
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        chk = MadCheck.check_SCS(nlp, results, tol)
        @test length(chk.bounds) + length(chk.constraints) > 0
    end
    # Regular case
    nlp = hs15_model()
    results = madnlp(nlp; print_level=MadNLP.ERROR)
    chk = MadCheck.check_SCS(nlp, results, tol)
    @test length(chk.bounds) + length(chk.constraints) == 0
end

@testset "Test SOSC verification" begin
    tol = 1e-7
    nlp = hs15_model()
    results = madnlp(nlp; print_level = MadNLP.ERROR)
    sosc_hs15 = MadCheck.check_SOSC(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), tol)

    nlp = degen_sosc_1_model()
    results = madnlp(nlp; print_level = MadNLP.ERROR)
    sosc_1 = MadCheck.check_SOSC(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), tol)

    nlp = degen_sosc_2_model()
    results = madnlp(nlp; print_level = MadNLP.ERROR)
    sosc_2 = MadCheck.check_SOSC(nlp, results, MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer), tol)

    @test sosc_hs15 >= tol
    @test sosc_1 < tol
    @test sosc_2 < tol
end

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


