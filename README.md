# ThreeBodyFC.jl

[![Julia 1.12+](https://badgen.net/static/Julia/1.12%2B/007ec6?icon=https%3A%2F%2Fraw.githubusercontent.com%2FJuliaLang%2Fjulia-logo-graphics%2Fmaster%2Fimages%2Fjulia-dots.svg)](https://julialang.org/downloads/)
[![CI](https://github.com/JuliaFewBody/ThreeBodyFC.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaFewBody/ThreeBodyFC.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24542861.svg)](https://doi.org/10.5281/zenodo.24542861)

High-precision variational energies of three-body Coulomb systems (He, H⁻, Ps⁻, muonic molecules, …) by the free complement (FC)
method. Given masses and charges, the basis is generated stage by stage and solved in extended precision (`Wide256`, 78 digits, by
default); the precision is raised automatically (364, 512, 676, 1024 bits) when the basis becomes nearly dependent. The dense linear algebra uses
[HighPrecisionLinearAlgebra.jl](https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl).

## Quick Start

Requires [Julia](https://julialang.org/install/) 1.12 or later.

```julia
import Pkg
Pkg.add(url="https://github.com/JuliaFewBody/WideFloats.jl")
Pkg.add(url="https://github.com/JuliaFewBody/HighPrecisionLinearAlgebra.jl")
Pkg.add(url="https://github.com/JuliaFewBody/ThreeBodyFC.jl")
using ThreeBodyFC
he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))   # masses (m₁, m₂, m₃) and charges (q₁, q₂, q₃)
r = run_fc(he; stages=1:5, reference="-2.90372437703411959831115924519440444669690537")
display(r)
```

`run_fc(sys)` chooses the exponent sets from the system and prints the choice: `theory_sets` for two-electron atoms with Z ≥ 2 (ground and
excited states), `set_rule` for the ground states of H⁻, Ps⁻, muonic molecules and similar systems, and otherwise two simple sets
(`sets=:simple`). Pass your own `ExponentSets` as the second argument, or search for better ones with `auto_basis` (hours for a
converged search). Start Julia with threads (`julia -t 16`).

### Rotating molecular ions

For two heavy particles and `L ≥ 1`, `component_stages` gives each angular component its own stage. The components are ordered by how weakly they
couple to the rotation without electronic excitation, so the higher ones need few functions. For H₂⁺ at `L = 4` (all 18 vibrational
levels, 11 exponent sets, stage 6) 12,438 functions agree with calculations with all components within 5e-16 hartree (v = 0–10). With
`min(1, n - 1)` an error of up to 1.4e-14 hartree remains that does not decrease with the stage. States of parity (−1)^(L+1)
(`unnatural=true`, for example the levels of the 2pπᵤ curve below the n = 2 threshold) have the components k = 0..L−1 and take the same option.

```julia
run_fc(ThreeBody(("1836.152673426", "1836.152673426", "1"), coulomb(1, 1, -1)), es; stages=1:5, L=4, symmetry=Exchange(1),
       component_stages = n -> (n, n - 1, min(2, n - 1)))
```

`stage_offsets` gives single exponent sets more stages, also together with `component_stages`. With several Gaussian sets along the
internuclear distance, the sets where the nuclear wave function oscillates most need the most functions. For H₂⁺ at `L = 4`, one more stage for
the innermost Gaussian set alone (`stage_offsets = [1, 0, 0, …]`) takes 7 % more functions at stage 5 and gives 91–96 % of the decrease
in energy that stage 6 brings with 41 % more (v = 0–17).

## Main functions

| | |
|---|---|
| Systems | `ThreeBody`, `coulomb`, `PowerTerm`, `ExpTerm` |
| Bases | `ExponentSets`, `LogVariable`, `NewLog`, `gaussian_r12`, `FCRule`, `Exchange`, `NoSymmetry` |
| Solving | `run_fc` (also `L ≥ 1`, `nstates` for excited states), `count_basis` |
| Choosing exponents | `default_sets`, `theory_sets`, `set_rule`, `auto_basis`, `auto_exponents`, `auto_form`, `late_greedy`, `optimize_exponents` |
| Results | `load_results`, `load_wavefunction`, `compare` |
| Expectation values | `expectation`, `matrix_elements` (all states of a run at once), `expectation_quad`, `variance`, `temple`, `distribution` |

Relativistic, fine-structure and QED corrections, the Bethe logarithm, and resonances by complex rotation (`complex_rotation`) are in `ThreeBodyFC.Experimental` (not yet optimized; the interface may change).

## Development

```shell
git clone https://github.com/JuliaFewBody/ThreeBodyFC.jl.git
cd ThreeBodyFC.jl
julia --project=. --startup-file=no -e "using Pkg; Pkg.test()"
```

## Acknowledgments

This package is built on an initial project template generated using [Julia Package Factory](https://github.com/JuliaPackageFactory).
