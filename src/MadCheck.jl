module MadCheck

using LinearAlgebra
using SparseArrays
using Printf
using Graphs
using BipartiteMatching
import NLPModels
using JuMP
import HiGHS
using NLPModelsModifiers
using Arpack
import MadCore
# Loading MUMPS_seq_jll and OpenBLAS32_jll activates MadCore's MUMPS extension (MadCore.MumpsSolver)
import MUMPS_seq_jll
import OpenBLAS32_jll

# Problem data and first-order conditions
include("standard_form.jl")
include("kkt_residuals.jl")
include("complementarity.jl")
include("active_set.jl")

# Linear algebra on the KKT systems, with MadCore
include("Models/active_set_model.jl")
include("Models/stationary_model.jl")
include("stationary_kkt.jl")
include("crossover.jl")

# Constraint qualifications and second-order conditions
include("dulmage_mendelsohn_algorithm.jl")
include("jacobian_degeneracy.jl")
include("MFCQ_direction_condition.jl")
include("constraint_qualification.jl")
include("sosc.jl")

# Feasibility problems
include("Models/feas_l1_model.jl")
include("feasibility.jl")

# Diagnostic pipeline
include("options.jl")
include("report.jl")
include("madcheck.jl")

export madcheck, MadCheckOptions, MadCheckReport
export check_kkt_residuals, check_SCS, ComplementarityResult
export ActiveSet, active_constraints, active_bounds, find_active
export BasicActiveSet, PrimalActiveSetLP, PrimalDualActiveSetLPEC, ApproximatePrimalDualActiveSetLPEC
export ActiveSetModel, crossover, verify_active_set, CrossoverResult
export check_LICQ, check_MFCQ, check_dulmage_mendelsohn, find_degenerate, check_MFCQ_direction
export DegenJacSVD, DegenJacQR, DegenHunterJac, DegenJacDulmageMendelsohn, MFCQDirectionPrimal, MFCQDirectionDual
export StationaryModel, StationaryKKTSystem, check_SOSC, sosc_reduced_hessian
export check_feasibility, L1FeasibilityMethod, L2FeasibilityMethod, FeasL1Model

end # module MadCheck
