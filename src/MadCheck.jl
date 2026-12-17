module MadCheck

using LinearAlgebra
using SparseArrays
using Graphs
using BipartiteMatching
import NLPModels
using JuMP
using NLPModelsModifiers
using Arpack
import MadCore
# Loading MUMPS_seq_jll and OpenBLAS32_jll activates MadCore's MUMPS extension (MadCore.MumpsSolver)
import MUMPS_seq_jll
import OpenBLAS32_jll

include("solution.jl")
include("standard_form.jl")
include("active_set.jl")
include("dulmage_mendelsohn_algorithm.jl")
include("jacobian_degeneracy.jl")
include("MFCQ_direction_condition.jl")
include("constraint_qualification.jl")
include("Models/sosc_qp_model.jl")
include("SOSC.jl")
include("Models/feas_l1_model.jl")
include("feasibility.jl")

end # module MadCheck
