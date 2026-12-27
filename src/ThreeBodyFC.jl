"""
    ThreeBodyFC

High-precision variational calculations of three-body Coulomb systems by the free complement (FC) method.
"""
module ThreeBodyFC

using LinearAlgebra
using MultiFloats
using WideFloats: Wide256, Wide512, Wide1024, WideFloat, WideVec, join_lanes, loadgroup, storegroup!
using Printf
using HighPrecisionLinearAlgebra
using HighPrecisionLinearAlgebra: _el, _put!     # element pointers of packed storage and storing a WideFloat there

const Packed = Union{SymPacked,WidePacked}       # symmetric matrices that store the lower triangle

include("integrals.jl")          # lowest layer: element integrals (submodule independent of the FC method)
using .Integrals
using .Integrals: _big, _tobig, _abgrid, _split_nodes, _store_get, _first_alone, _gauss_wide, _store_put!, _workbits, _kq_vector, _towide, _fromwide, elements_by_sets   # internal parts used by assembly and the driver
import .Integrals: describe      # each layer adds methods to this generic describe

include("angular.jl")          # angular weights for L ≥ 1 (submodule)
using .Angular
include("system.jl")
include("space.jl")
include("hamiltonian.jl")
include("generate.jl")
include("partialwave.jl")      # exchange-mirror pairs for L ≥ 1 by partial waves (used by assemble.jl)
include("runtime.jl")
include("assemble.jl")
include("symmetry.jl")
include("dependence.jl")
include("solvers.jl")
include("subsystems.jl")
include("order.jl")
include("observables.jl")      # expectation values (submodule independent of the FC method; nothing below this line is known to it)
using .Observables: Observable, DistancePower, TotalEnergy, KineticEnergy, PotentialEnergy, Delta, Cusp, matrix_elements, expectation, variance, temple,
    distribution, expectation_quad, InverseSquare, DrachmanDelta12, DrachmanDelta, KineticQuad, PairAxis, quad_type, P4, LaplacianProduct,
    EnergyMinusVSquared, Retardation, ArakiSucherPart, QTerm, LDot, LTensor, Uehling, relativistic_correction, araki_sucher, breit_pauli,
    fine_structure, spin_hamiltonian, isinf_mass
include("rules.jl")           # exponent sets from the system alone
include("output.jl")
include("driver.jl")
include("autoexp.jl")
include("bethe.jl")
include("qed.jl")             # leading mα⁵ QED for general three-body systems (uses the current weights of bethe.jl)
include("complexscale.jl")    # complex rotation (resonances), through the on_matrices hook of run_fc

export ThreeBody, PowerTerm, ExpTerm, coulomb, exact
export ExponentSets, gaussian_r12, LogVariable, NewLog, binary_exponents, binary_warning
export FCRule, KernelQuadrature
export NoSymmetry, Exchange
export CholeskyInverseIteration, CanonicalCut, PivotedSubset
export run_fc, count_basis, optimize_alpha, optimize_exponents, auto_exponents, auto_w2, w2_rule, set_rule, theory_sets, default_sets, auto_form, auto_basis, auto_gaussr, late_greedy, thresholds, pair_scales, energy_error, hermiticity, default_exponents, default_symmetry, fmt, compare, load_results, load_wavefunction
export expectation, matrix_elements, DistancePower, TotalEnergy, KineticEnergy, PotentialEnergy, Delta, Cusp, variance, temple, distribution
export expectation_quad, InverseSquare, DrachmanDelta12, DrachmanDelta, KineticQuad, PairAxis, quad_type
export WideFloat, Wide256, Wide512, Wide1024, Float64x2, Float64x3, Float64x4

"""
    ThreeBodyFC.Experimental

Relativistic, fine-structure and QED corrections, the Bethe logarithm, and resonances by complex rotation. These are not yet optimized, and their names and
signatures may change in any release. Load with `using ThreeBodyFC.Experimental`.
"""
module Experimental
import ..ThreeBodyFC: P4, LaplacianProduct, EnergyMinusVSquared, Retardation, ArakiSucherPart, QTerm, LDot, LTensor, Uehling,
    relativistic_correction, araki_sucher, qed_correction, breit_pauli, fine_structure, spin_hamiltonian,
    short_range_sets, bethe_intermediate, bethe_spectrum, bethe_log, bethe_logarithm, qed_leading, complex_rotation
export P4, LaplacianProduct, EnergyMinusVSquared, Retardation, ArakiSucherPart, QTerm, LDot, LTensor, Uehling,
    relativistic_correction, araki_sucher, qed_correction, breit_pauli, fine_structure, spin_hamiltonian,
    short_range_sets, bethe_intermediate, bethe_spectrum, bethe_log, bethe_logarithm, qed_leading, complex_rotation
end

# Compile a calculation with the default number type while the package is precompiled (more than a minute at the first call otherwise)
if ccall(:jl_generating_output, Cint, ()) == 1
    # Julia writes the native code with many threads, each of which holds a copy of all of it: 45 GB with 32 CPUs, 5 GB with 4 threads
    haskey(ENV, "JULIA_IMAGE_THREADS") || (ENV["JULIA_IMAGE_THREADS"] = string(clamp(Sys.CPU_THREADS ÷ 2, 1, 4)))
    run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); stages=1:2, io=devnull)
end

end
