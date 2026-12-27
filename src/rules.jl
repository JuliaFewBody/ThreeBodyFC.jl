# Exponent sets chosen from the system alone (no calculation): grids of the pairs, tested rules, and the default of `run_fc(sys)`.

"""
    exponent_grid(sys, d; nstates=1) -> (center, values, kind)

Candidate grid of exponents for distance d (1 = r₁, 2 = r₂, 3 = r₁₂), centered from the two-body subsystem (`subsystems.jl`):
- pairs bound by a single e^{−ζr} (Coulomb-like): the optimal ζ (μ|q_iq_j| for pure Coulomb attraction);
- weakly bound pairs not captured by one exponent: geometric mean of the asymptotic decay κ = √(2μ(V∞ − E₀)) and the potential scale;
- unbound pairs: the potential scale (`_pair_scale`), extended far downward;
- purely repulsive pairs: negative values −c·2^{−k/2} (k = 0..8, `kind = :repulsive`), pulling the pair apart; c is the smaller
  center of the other two (bound) pairs, or the pair's own scale.
The grid is center × 2^{−k/2} (k = −2..6; −2..12 for unbound pairs). `nothing` for pairs without terms.
"""
function exponent_grid(sys::ThreeBody, d::Int; nstates::Int=1)
    pp = pair_potentials(sys)[1][d]
    (isempty(pp.terms) || isinf(pp.μ)) && return nothing
    scale = _pair_scale(pp)
    h = _hydrogenic_pair(pp)
    z = h === nothing ? single_exponential(pp) : (ζ=h, E=-Inf)
    single_ok = h !== nothing || (z.E < Float64(pp.asym) && z.ζ > 1e-4 * scale)
    if single_ok
        c, kind, ks = z.ζ, :single, -2:6
    else
        E0 = isfinite(pp.asym) ? pair_levels(pp; k=1).E[1] : -Inf
        if isfinite(pp.asym) && E0 < Float64(pp.asym) - 1e-12
            κ = sqrt(2 * Float64(pp.μ) * (Float64(pp.asym) - E0))
            c, kind, ks = sqrt(κ * scale), :shallow, -2:8
        elseif all(t -> t[1] > 0, pp.terms)
            # purely repulsive (μ⁻ and e⁻, p and p in H₂⁺): negative exponents (e^{+|γ|r}). Normalizability needs the other two
            # decays to compensate (α + γ > 0, β + γ > 0), so the scale is the smaller center of the other (bound) pairs
            others = [exponent_grid(sys, e; nstates=nstates) for e in 1:3 if e != d]
            cs = [g.center for g in others if g !== nothing && g.kind in (:single, :shallow)]
            c = isempty(cs) ? scale : minimum(cs)
            return (center=c, values=[_dyadic(-c * 2.0^(-k / 2)) for k in 0:8], kind=:repulsive)
        else
            c, kind, ks = scale, :unbound, -2:12
        end
    end
    (center=c, values=[_dyadic(c * 2.0^(-k / 2)) for k in ks], kind=kind)
end

"Hydrogen-like decay κ = μ|c| from the attractive Coulomb term between particle i (1 or 2) and particle 3; nothing if absent."
function _hydrogenic_decay(sys::ThreeBody, i::Int)
    pow = i == 1 ? (-1, 0, 0) : (0, -1, 0)
    c = sum((_rat(t.c) for t in sys.terms if t.pow == pow); init=0 // 1)
    c < 0 || return nothing
    m(s) = s == "Inf" ? Inf : Float64(_big(() -> exact(BigFloat, s)))
    mi, m3 = m(sys.masses[i]), m(sys.masses[3])
    μ = isinf(m3) ? mi : isinf(mi) ? m3 : mi * m3 / (mi + m3)
    isfinite(μ) || return nothing
    μ * Float64(-c)
end

_dyadic(x; bits=20) = round(x * 2.0^bits) / 2.0^bits     # non-binary exponents break S through rounded sums

"""
    default_exponents(sys) -> ExponentSets

Default exponent sets: hydrogen-like decays κᵢ = μᵢ₃ |qᵢq₃| from the attractive Coulomb terms with particle 3, and two sets
with 1 and 1/4 times κ₂ on the side of particle 2 (for a diffuse outer particle); κ = 1 without such a term.
"""
function default_exponents(sys::ThreeBody)
    κ = [something(_hydrogenic_decay(sys, i), 1.0) for i in 1:2]
    ExponentSets(fill(_dyadic(κ[1]), 2), [_dyadic(κ[2] * s) for s in (1.0, 0.25)], zeros(2))
end

"Exchange(+1) if there is an exchange-symmetric identical pair (reordered internally if needed), otherwise NoSymmetry()."
default_symmetry(sys::ThreeBody) = exchange_order(sys) === nothing ? NoSymmetry() : Exchange(+1)

"""
    w2_rule(sys; coef=0.85) -> (w2, m, inrange)

Rule of thumb for w₂ in σ = r₁ + w₂ r₂: w₂ ≈ coef · (m₂/m₁)^{1/4} (m₁, m₂ masses of particles 1, 2). Fitted on families of good
bases (α = Z·m_red, β ∈ {1,2,4}·Z/2) for 4 ≤ m₁/m₂ ≤ 207; nearly independent of the nucleus (Z = 2–4) and the stage (4–8).
`inrange` tells whether 4 ≤ m₁/m₂ ≤ 207 (values outside are unreliable). Useful as a start or center for `auto_w2`.
"""
function w2_rule(sys::ThreeBody; coef::Real=0.85)
    m1, m2 = (parse(Float64, x) for x in sys.masses[1:2])
    (isfinite(m1) && isfinite(m2) && m2 > 0) || throw(ArgumentError("w2_rule: masses of particles 1, 2 must be finite and positive"))
    m = m1 / m2
    (w2=coef * m^(-1 / 4), m=m, inrange=4 <= m <= 207)
end

"""
    set_rule(sys; nsets=4) -> (es, c, Z, inrange, family)

Exponent sets without search, from empirical rules in units of the cusp exponent c (= Z·μ_in, the grid center), fitted to the
sets chosen by `auto_exponents`; the criterion is an error ratio ≤ 10 at the same Meff. Exchange-symmetric pure Coulomb systems
(masses (m₁, m₁, m₃), charges (−,−,+Z)); for Z = 1 the rule switches with m = m₃/m₁ (each band has `inrange`):
- 1/207 ≤ m ≤ 0.2 except 1/32 < m < 1/22 **v8**: (α,β,γ) = (a c, b c, g q − min(a,b) c) for (a,b) = (0.65,0.65), (1,0.2) and g = 0.5, 1.2, with q = √(m₁c/2)
  (all masses in the units of the input): γ grows with the momentum of the heavy pair. Below 600 functions v7 is better near m = 1/207.
- m < 1/207, and 1/32 < m < 1/22 (better there than v8 up to 2000 functions, ttμ) **v7**: x = max(0.58, min(1, 0.59 (1/(18m))^0.6)), (α,β,γ) = (c,c,0), (xc,c,xc), (c/√2,c/√2,c), (c/√2,c/√2,2c) (heavy pair + light particle).
  Slow for molecular ions (H₂⁺: error 2e-6 Eh with 4096 functions). There, replace the sets with g = 1.2 of v8 by Gaussians in r₁₂,
  (a c, b c, −4η/c − min(a,b) c) with η = 0.16 q c, and use `FCRule(seeds=[(0,0,0,0,0)], jmax=0, dmin=-5)` (3e-17 with 3767 functions).
- 0.2 < m ≤ 0.5 **v5**: (c,c,0), (√2c,√2c,−c/(2√2)), (c,c/√2,−c/(4√2)), (√2c,√2c,−c/√2).
- 0.7 ≤ m ≤ 1.0 **v6** (near Ps⁻): (c,c,0), (c/2,c/2,−c/16), (c/2,c/(2√2),0), (c/2,c/2,−c/(16√2)).
- m ≥ 1.5 **v2**: (c,c,0), (c/2,c/2,−c/8), (c/√2,c/4,0), (√2c,c/√2,−c/4).
- 0.5 < m < 0.7 and 1.0 < m < 1.5 are outside every rule (the nearest band is returned with `inrange` false).
Z ≥ 2 with m ≥ 3 (or m = ∞ with Z ≤ 3): **v3** (4 sets), and with `nsets=8` **v3'** (plus (2c,√2c,−c/2), (2√2c,√2c,−c/√2),
(2√2c,c,−c/4), (c,c,−c/(16√2))). `family` is the chosen rule (:v2 :v3 :v3p :v5 :v6 :v7 :v8 :A_atomic).
NoSymmetry heavy pairs (+,+,−) (masses (ma, mb, m₃), ma ≤ mb, q = ma/m₃, r = mb/ma, μ_h = ma mb/(ma+mb)/m₃; pdμ, ptμ, dtμ type;
pass `symmetry=NoSymmetry()` for equal masses) use `family=:v7`: with c₁, c₂ the grid centers of pairs 1, 2 and
x = max(0.58, min(1, 0.59 (q/18)^0.6)), (α,β,γ) = (c₁,c₂,0), (x c₁, c₂, x c₁), (c₁/√2, c₂/√2, c₁), (c₁/√2, c₂/√2, 2c₁).
Range q ≥ 8.5, μ_h ≤ 30, 1 ≤ r ≤ 10 (r ≤ 5 for q < 13).
"""
function set_rule(sys::ThreeBody; nsets::Int=4, symmetry=nothing)
    m1, m2, m3 = (parse(Float64, x) for x in sys.masses)
    sy = symmetry === nothing ? default_symmetry(sys) : symmetry
    _heavy_pair_shape(sys, m1, m2, m3) && (m1 != m2 || sy isa NoSymmetry) && return _set_rule_heavy(sys, m1, m2, m3, sy)
    m1 == m2 || return _set_rule_atomic(sys, m1, m2, m3)
    g = exponent_grid(sys, 1)
    g === nothing && throw(ArgumentError("set_rule: no grid for the pair of particle 1"))
    c = _dyadic(g.center)
    μin = isfinite(m3) ? m1 * m3 / (m1 + m3) : m1
    Zr = c / μin; Z = round(Int, Zr)
    sym = default_symmetry(sys) isa Exchange
    pp = pair_potentials(sys)[1][1]
    m = m3 / m1                                   # mass ratio of the third particle (the Z = 1 rules switch on m)
    nsets in (4, 8) || throw(ArgumentError("set_rule: nsets must be 4 or 8"))
    nsets == 8 && Z == 1 && throw(ArgumentError("set_rule: no 8-set rule for Z = 1 (nsets=4)"))
    D = _dyadic
    base = sym && 1 <= Z <= 4 && abs(Zr - Z) < 0.05 && _hydrogenic_pair(pp) !== nothing
    if Z == 1 && 1 / 207 <= m <= 0.2 && !(1 / 32 < m < 1 / 22)
        inr = true; fam = :v8                   # exponents of r₁₂ from the momentum of the heavy pair
        q = sqrt(m1 * c / 2)
        a = c .* [0.65, 0.65, 1.0, 1.0]; b = c .* [0.65, 0.65, 0.2, 0.2]; γ = q .* [0.5, 1.2, 0.5, 1.2] .- min.(a, b)
    elseif Z == 1 && m <= 0.1
        inr = 1 / 2000 <= m; fam = :v7          # v7 form
        x = max(0.58, min(1.0, 0.59 * (1 / m / 18)^0.6))
        a = [c, x * c, c / √2, c / √2]; b = [c, c, c / √2, c / √2]; γ = [0.0, x * c, c, 2c]
    elseif Z == 1 && m <= 0.6
        inr = m <= 0.5; fam = :v5
        a = [c, √2 * c, c, √2 * c]; b = [c, √2 * c, c / √2, √2 * c]; γ = [0.0, -c / (2√2), -c / (4√2), -c / √2]
    elseif Z == 1 && m <= 1.25
        inr = 0.7 <= m <= 1.0; fam = :v6
        a = [c, c / 2, c / 2, c / 2]; b = [c, c / 2, c / (2√2), c / 2]; γ = [0.0, -c / 16, 0.0, -c / (16√2)]
    elseif Z == 1
        inr = 1.5 <= m <= 7300 || !isfinite(m); fam = :v2
        a = [c, c / 2, c / √2, √2 * c]; b = [c, c / 2, c / 4, c / √2]; γ = [0.0, -c / 8, 0.0, -c / 4]
    else
        inr = (isfinite(m) && 3 <= m <= 7300) || (!isfinite(m) && Z <= 3); fam = nsets == 8 ? :v3p : :v3
        a = [c, √2 * c, 2c, c / √2]; b = [c, c, c, c / √2]; γ = [0.0, -c / 8, -c / (2√2), -c / 16]
        if nsets == 8
            append!(a, [2c, 2√2 * c, 2√2 * c, c]); append!(b, [√2 * c, √2 * c, c, c]); γ = vcat(γ, [-c / 2, -c / √2, -c / 4, -c / (16√2)])
        end
    end
    (es=ExponentSets(D.(a), D.(b), D.(γ)), c=c, Z=Z, inrange=base && inr, family=fam, w2=nothing)
end

"""
    theory_sets(sys; n, L, spin=:singlet, deep=false, prune=!deep) -> (es, nstates, symmetry, K, c, κ, inrange, rule)

Exponent sets without search for the state 1s nL (`spin` = :singlet / :triplet) of a two-electron atom (charges (−,−,+Z), Z ≥ 2),
from the cusp exponent c = Zμ and the decay κ = (Z−1)μ/n of the screened outer electron. The 5–7 sets are
- (c, c, 0) (only for singlet S by default), a ladder (c, κ, 0), (c, 2κ, 0) (for L = 1 all κ·2^j ≤ c/2), and (c−κ, 0, κ)
  ((c−κ/2, κ/2, κ/2) for L ≥ 2);
- two inner sets by the order K of the three-body coalescence (¹S 0, ³S 2, otherwise L): (c/√2, c/√2, c−c/√2), (c/2, c/2, c/2) for K ≤ 1;
  (c/2, c/2, c/2), (c/2, c/2, c/4) for K ≥ 2; (c/2, c/(2√2), c/(2√2)), (c/2, c/4, c/2) for triplets with L ≥ 2.
`prune=false` (rule :thK10) keeps (c, c, 0) for every state and uses (c−κ, 0, κ) for L ≥ 2 too. `deep=true` (rule :thK11) is
:thK10 with inner sets α ≠ β for all triplets, which pays off from stage 4.
Solve with `symmetry` and `nstates` of the result; the state is the `nstates`-th root. `inrange` is true for the tested range (infinite
nuclear mass, Z = 2–4).
"""
function theory_sets(sys::ThreeBody; n::Int, L::Int, spin::Symbol=:singlet, deep::Bool=false, prune::Bool=!deep)
    spin in (:singlet, :triplet) || throw(ArgumentError("theory_sets: spin must be :singlet or :triplet"))
    deep && prune && throw(ArgumentError("theory_sets: deep and prune cannot be combined (untested)"))
    trip = spin === :triplet
    0 <= L < n || throw(ArgumentError("theory_sets: 0 ≤ L < n required"))
    (trip || L > 0 || n >= 1) || throw(ArgumentError("theory_sets: no such state"))
    trip && L == 0 && n < 2 && throw(ArgumentError("theory_sets: ³S requires n ≥ 2"))
    m1, m2, m3 = (parse(Float64, x) for x in sys.masses)
    m1 == m2 || throw(ArgumentError("theory_sets: particles 1 and 2 must have equal masses (two electrons)"))
    g = exponent_grid(sys, 1)
    g === nothing && throw(ArgumentError("theory_sets: no exponent grid for the pair of particle 1"))
    μ = isfinite(m3) ? m1 * m3 / (m1 + m3) : m1
    Z = round(Int, g.center / μ); Z >= 2 || throw(ArgumentError("theory_sets: requires an atom with Z ≥ 2 (Z = 1 has no bound singly excited states)"))
    c = Z * μ; κ = (Z - 1) * μ / n
    K = L == 0 ? (trip ? 2 : 0) : L
    ps = Tuple{Float64,Float64,Float64}[(c, c, 0.0)]
    if L == 1
        j = 0; while κ * 2.0^j < c / 2 + 1e-9; push!(ps, (c, κ * 2.0^j, 0.0)); j += 1; end
    else
        for j in 0:1; κ * 2.0^j < c - 1e-9 && push!(ps, (c, κ * 2.0^j, 0.0)); end
    end
    push!(ps, prune && L >= 2 ? (c - κ / 2, κ / 2, κ / 2) : (c - κ, 0.0, κ))   # thK13: δ = κ/2 for L ≥ 2
    s2 = 1 / sqrt(2.0)
    if K <= 1
        if deep && trip && L == 1
            gtp = c * sqrt(s2 * (1 - s2)); append!(ps, [(c * s2, c * (1 - s2), c * s2), (c * s2, gtp, gtp)])
        else
            append!(ps, [(c * s2, c * s2, c - c * s2), (c / 2, c / 2, c / 2)])
        end
    elseif trip && (L >= 2 || deep)
        append!(ps, [(c / 2, c / (2sqrt(2.0)), c / (2sqrt(2.0))), (c / 2, c / 4, c / 2)])
    else
        append!(ps, [(c / 2, c / 2, c / 2), (c / 2, c / 2, c / 4)])
    end
    prune && (trip || L >= 1) && filter!(p -> p != (c, c, 0.0), ps)              # thK13: no core (c, c, 0) except for singlet S
    es = binary_exponents(ExponentSets(getindex.(ps, 1), getindex.(ps, 2), getindex.(ps, 3)))
    (es=es, nstates=n - max(L, Int(trip)), symmetry=Exchange(trip ? -1 : 1), K=K, c=c, κ=κ,
     inrange=!isfinite(m3) && 2 <= Z <= 4, rule=deep ? :thK11 : prune ? :thK13 : :thK10)
end

# Z=1 heavy pair (+,+,−) of two heavy like-charged particles and one light opposite one (pdμ, dtμ type): 1–3 and 2–3 attractive, 1–2 repulsive, m₃ lightest
function _heavy_pair_shape(sys::ThreeBody, m1, m2, m3)
    (isfinite(m1) && isfinite(m2) && isfinite(m3) && m3 > 0 && m3 < min(m1, m2)) || return false
    g1 = exponent_grid(sys, 1); g2 = exponent_grid(sys, 2); g3 = exponent_grid(sys, 3)
    (g1 === nothing || g2 === nothing || g3 === nothing || g3.kind !== :repulsive) && return false
    pps = pair_potentials(sys)[1]
    (_hydrogenic_pair(pps[1]) !== nothing && _hydrogenic_pair(pps[2]) !== nothing) || return false
    abs(g1.center / Float64(pps[1].μ) - 1) < 0.05 && abs(g2.center / Float64(pps[2].μ) - 1) < 0.05
end

# NoSymmetry heavy pairs (+,+,−) (pdμ, ptμ, dtμ type): the v7 ladder (γ > 0, lower bound 0.58 on x)
function _set_rule_heavy(sys::ThreeBody, m1::Float64, m2::Float64, m3::Float64, sy)
    c1 = _dyadic(exponent_grid(sys, 1).center); c2 = _dyadic(exponent_grid(sys, 2).center)
    q = min(m1, m2) / m3; r = max(m1, m2) / min(m1, m2); μh = m1 * m2 / (m1 + m2) / m3
    D = _dyadic; ns = sy isa NoSymmetry && m1 <= m2
    x = max(0.58, min(1.0, 0.59 * (q / 18)^0.6))
    a = [c1, x * c1, c1 / √2, c1 / √2]; b = [c2, c2, c2 / √2, c2 / √2]; γ = [0.0, x * c1, c1, 2c1]
    inrange = ns && q >= 8.5 && μh <= 30 && 1 <= r <= 10 && !(q < 13 && r > 5)
    (es=ExponentSets(D.(a), D.(b), D.(γ)), c=c1, Z=1, inrange=inrange, family=:v7, w2=nothing)
end

# NoSymmetry atomic type (m, 1, M) (μHe type, m₁ ≠ m₂): three sets of family A plus the w₂ rule
function _set_rule_atomic(sys::ThreeBody, m1::Float64, m2::Float64, m3::Float64)
    isfinite(m3) && isfinite(m1) && isfinite(m2) && m2 > 0 || throw(ArgumentError("set_rule: masses must be finite and positive"))
    g2 = exponent_grid(sys, 2)
    g2 === nothing && throw(ArgumentError("set_rule: no grid for the pair of particle 2"))
    pp2 = pair_potentials(sys)[1][2]
    Zr = g2.center / Float64(pp2.μ); Z = round(Int, Zr)
    mred = m1 * m3 / (m1 + m3)
    a = round(Z * mred * 2^20) / 2^20                   # α = Z·m_red (on the 2^{-20} grid)
    es = ExponentSets(fill(a, 3), (Z / 2) .* [1.0, 2.0, 4.0], zeros(3))
    wr = w2_rule(sys); w2 = round(wr.w2 * 2^20) / 2^20
    inrange = default_symmetry(sys) isa NoSymmetry && 2 <= Z <= 4 && abs(Zr - Z) < 0.05 && 4 <= m1 / m2 <= 100 && m3 / m1 >= 8 &&
              _hydrogenic_pair(pair_potentials(sys)[1][1]) !== nothing && _hydrogenic_pair(pp2) !== nothing
    (es=es, c=a, Z=Z, inrange=inrange, family=:A_atomic, w2=w2)
end

"""
    default_sets(sys; symmetry, nstates=1, L=0, unnatural=false) -> (es, rule, inrange)

Exponent sets used by `run_fc(sys)`, the first that applies:
1. `theory_sets` for two-electron atoms with Z ≥ 2 (:thK13; for the highest requested root, ground and excited states);
2. `set_rule` for ground states with L = 0 inside its tested range (H⁻, Ps⁻, muonic molecules, …; :v2–:v8);
3. `default_exponents`, two sets from the hydrogen-like decays (:simple), when no rule is known for the system.
`inrange` tells whether the system lies in the range where the rule was tested (false for :simple).
"""
function default_sets(sys::ThreeBody; symmetry::Symmetry=default_symmetry(sys), nstates::Int=1, L::Int=0, unnatural::Bool=false)
    sysi, _, π = orient(sys, nothing, symmetry; io=devnull)       # exponents in internal numbering, returned in input numbering
    back(es) = permute(es, _inverse(π))
    if !unnatural && symmetry isa Exchange && _two_electron_atom(sysi)
        trip = symmetry.sign < 0
        th = theory_sets(sysi; n=nstates + max(L, Int(trip)), L=L, spin=trip ? :triplet : :singlet)
        return (es=back(th.es), rule=th.rule, inrange=th.inrange)
    end
    if !unnatural && L == 0 && nstates == 1 && !(symmetry isa Exchange && symmetry.sign < 0)
        r = try set_rule(sysi; symmetry=symmetry) catch e; e isa ArgumentError ? nothing : rethrow() end
        r === nothing || !r.inrange || r.w2 !== nothing || return (es=back(r.es), rule=r.family, inrange=true)
    end
    (es=back(default_exponents(sysi)), rule=:simple, inrange=false)
end

# Two electrons and a much heavier nucleus with integer Z ≥ 2, attractive hydrogen-like pairs with particle 3
function _two_electron_atom(sys::ThreeBody)
    m1, m2, m3 = (parse(Float64, x) for x in sys.masses)
    m1 == m2 && m3 >= 1000 * m1 || return false
    κ = _hydrogenic_decay(sys, 1)
    (κ === nothing || _hydrogenic_decay(sys, 2) === nothing) && return false
    Z = κ / (isfinite(m3) ? m1 * m3 / (m1 + m3) : m1)
    round(Int, Z) >= 2 && abs(Z - round(Z)) < 1e-6 && _hydrogenic_pair(pair_potentials(sys)[1][1]) !== nothing
end

function _default_sets(sys, sym, sets::Symbol; nstates::Int=1, L::Int=0, unnatural::Bool=false, kwargs...)
    sets === :rule && return default_sets(sys; symmetry=sym, nstates=nstates, L=L, unnatural=unnatural)
    sets === :simple || throw(ArgumentError("sets must be :rule or :simple"))
    sysi, _, π = orient(sys, nothing, sym; io=devnull)
    (es=permute(default_exponents(sysi), _inverse(π)), rule=:simple, inrange=false)
end
