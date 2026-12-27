# Operator: expansion of H applied to a basis key.
#
#   H = −(1/2μ₁)∇₁² − (1/2μ₂)∇₂² − (1/m₃)∇₁·∇₂ + V,   1/μᵢ = 1/mᵢ + 1/m₃
#
# For an L=0 function f(r₁, r₂, r₁₂), ∇₁², ∇₂², ∇₁·∇₂ take the standard Hylleraas-coordinate form.
# The expansion is a dictionary keyed by monomials (A,B,C,d,j); the exponential part stays the set k of the basis.

const Poly{T} = Dict{Mono,T}
# Split (`LogVariable(split=true)`) monomials (A,B,C,d,R,j) = r₁^A r₂^B r₁₂^C s^d σ^{−R} (ln σ)^j.
# The basis has R = 0; H produces negative powers R = 1, 2 of σ.
const Mono6 = NTuple{6,Int}
const Poly6{T} = Dict{Mono6,T}

"""
Components W_k = R^{L−k} ρ^k (k = 0..L) in place of 𝒴_a = u₁^a u₂^{L−a}: R = u₁ − u₂, and ρ = −(w₁u₁ + w₂u₂), wᵢ = mᵢ/(m₁+m₂), the third
particle from the center of mass of the first two. The two sets span the same space; W_k and W_{k±1} are coupled only through 1/mᵢ, so
for two heavy particles the functions with larger k matter less (`component_stages` of `run_fc`).
Unnatural parity: W_k = v R^{L−1−k} ρ^k (k = 0..L−1) with v = z₁u₂ − z₂u₁, which is −(R × ρ) in the same components.
"""
struct BodyFrame{T}
    w::NTuple{2,Rational{BigInt}}       # w₁, w₂
    wT::NTuple{2,T}
    invm::NTuple{2,T}                   # 1/m₁, 1/m₂
    invg::NTuple{2,T}                   # wᵢ/mᵢ + 1/m₃ (= 1/(m₁+m₂) + 1/m₃ for both)
    d12::T                              # w₁/m₁ − w₂/m₂ (= 0)
end
function BodyFrame(sys::ThreeBody, ::Type{T}) where {T}
    any(m -> isinf(exact(Float64, m)), sys.masses[1:2]) && throw(ArgumentError("component_stages requires finite masses of particles 1 and 2"))
    m1, m2 = _rat(sys.masses[1]), _rat(sys.masses[2]); m3 = exact(T, sys.masses[3]); q(x) = T(numerator(x)) / T(denominator(x))
    w = (m1 // (m1 + m2), m2 // (m1 + m2))
    g = q(1 // (m1 + m2)) + (isinf(m3) ? zero(T) : inv(m3))
    BodyFrame{T}(w, q.(w), (q(1 // m1), q(1 // m2)), (g, g), zero(T))
end
"The part of particle i in the kinetic energy: the other two masses infinite, the components (w₁, w₂) unchanged."
function _one_particle(b::BodyFrame{T}, i::Int, invm3::T) where {T}
    i == 3 && return BodyFrame{T}(b.w, b.wT, (zero(T), zero(T)), (invm3, invm3), zero(T))
    x = b.wT[i] * b.invm[i]; at_i(v) = ntuple(j -> j == i ? v : zero(T), 2)
    BodyFrame{T}(b.w, b.wT, at_i(b.invm[i]), at_i(x), i == 1 ? x : -x)
end
"Coefficients on the components W_k → keys and coefficients on 𝒴_a."
function _to_products(basis::Vector{Key}, c::AbstractVector{T}, hd) where {T}
    L = _maxcomp(hd); W = [[T(numerator(x)) / T(denominator(x)) for x in Angular.body_coefficients(L, k, hd.body.w)] for k in 0:L]
    d = Dict{Key,T}()
    for (t, x) in zip(basis, c), a in 0:L; key = Key((t[1:6]..., a)); d[key] = get(d, key, zero(T)) + W[t[7]+1][a+1] * x; end
    ks = sort!(collect(keys(d))); ks, T[d[k] for k in ks]
end
"""
The inverse of `_to_products` for several functions with the same keys: keys on W_k and coefficients c[function, key]. Coefficients that are 0
for every function up to the rounding of `bits` bits are left out. `L` is the largest component index.
"""
function _from_products(basis::Vector{Key}, cs::Matrix{T}, L::Int, w, bits::Int) where {T}
    B = [x for k in 0:L for x in Angular.body_coefficients(L, k, w)]; q(x) = T(numerator(x)) / T(denominator(x))
    V = q.(_rational_inverse(permutedims(reshape(B, L + 1, L + 1))))                                  # c_k = Σ_a c_a V[a, k]
    at = Dict{NTuple{6,Int},Vector{Int}}()                                                             # function → its columns, a = 0..L (0: absent)
    for (i, t) in enumerate(basis); get!(() -> zeros(Int, L + 1), at, t[1:6])[t[7]+1] = i; end
    fs = sort!(collect(keys(at))); nv = size(cs, 1); tol = T(2)^(-(bits - 20)); kept = [Tuple{Key,Vector{T}}[] for _ in fs]
    Threads.@threads for f in eachindex(fs)
        local col = at[fs[f]]
        for k in 0:L
            local y = zeros(T, nv); local big = false
            for v in 1:nv
                local size = zero(T)
                for a in 0:L
                    col[a+1] == 0 && continue
                    local x = cs[v, col[a+1]] * V[a+1, k+1]; y[v] += x; size += abs(x)
                end
                big |= abs(y[v]) > tol * size
            end
            big && push!(kept[f], (Key((fs[f]..., k)), y))
        end
    end
    r = reduce(vcat, kept); first.(r), reduce(hcat, last.(r); init=Matrix{T}(undef, nv, 0))
end
function _rational_inverse(A::Matrix{Rational{BigInt}})
    n = size(A, 1); M = [A [big(i == j) // 1 for i in 1:n, j in 1:n]]
    for j in 1:n
        p = findfirst(i -> !iszero(M[i, j]), j:n) + j - 1; M[[j, p], :] = M[[p, j], :]; M[j, :] .//= M[j, j]
        for i in 1:n; i == j || iszero(M[i, j]) || (M[i, :] .-= M[i, j] .* M[j, :]); end
    end
    M[:, n+1:2n]
end
"The Hamiltonian in the working precision T (independent of the system object; built once per precision)."
struct HamiltonianData{T}
    invμ1::T
    invμ2::T
    invm3::T
    power::Vector{Tuple{NTuple{3,Int},T}}
    expo::Vector{Tuple{NTuple{3,Int},NTuple{3,Float64},T}}
    βσ::T
    split::Bool
    L::Int                    # total angular momentum (components a = 0..L; 0..L−1 for unnatural parity)
    unnatural::Bool           # unnatural parity (l₁ + l₂ = L + 1, 𝒴_a = (z₁u₂ − z₂u₁) u₁^a u₂^{L−1−a})
    w2::T                     # weight of r₂ in σ = r₁ + w₂ r₂ + βσ r₁₂ (∂σ/∂r₂ = w₂)
    body::Union{Nothing,BodyFrame{T}}   # components W_k in place of 𝒴_a
end
HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L, unnatural, w2) where {T} = HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L, unnatural, w2, nothing)
HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split) where {T} = HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, 0, false, one(T))
HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L) where {T} = HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L, false, one(T))
HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L, unnatural) where {T} = HamiltonianData{T}(i1, i2, i3, pw, ex, βσ, split, L, unnatural, one(T))
# Largest component index (L for natural, L − 1 for unnatural parity); the exchange mirror is a → this − a.
_maxcomp(hd) = hd.L - hd.unnatural
# Exchange of the components, as (mirror component, sign): 𝒴_a → 𝒴_{L−a}; W_k → (−1)^{L−k} W_k (u₁ ↔ u₂ for m₁ = m₂).
struct BodyMirror; L::Int; end
_mirror(hd) = hd.body === nothing ? _maxcomp(hd) : BodyMirror(_maxcomp(hd))
_mirror_comp(L::Int, a) = (L - a, 1)
_mirror_comp(b::BodyMirror, k) = (k, iseven(b.L - k) ? 1 : -1)
# Sign of the components under exchange (−1 for unnatural parity, where v = z₁u₂ − z₂u₁ changes sign).
_xfactor(hd) = hd.unnatural ? -1 : 1

function HamiltonianData(sys::ThreeBody, lv::LogVariable, ::Type{T}; L::Int=0, unnatural::Bool=false, body::Bool=false) where {T}
    L >= 0 || throw(ArgumentError("L ≥ 0 required (L=$L)"))
    unnatural && L < 1 && throw(ArgumentError("unnatural parity requires L ≥ 1"))
    i1, i2, i3 = inverse_masses(sys, T)
    pw = Tuple{NTuple{3,Int},T}[]; ex = Tuple{NTuple{3,Int},NTuple{3,Float64},T}[]
    for t in sys.terms
        t isa PowerTerm ? push!(pw, (t.pow, exact(T, t.c))) : push!(ex, (t.pow, t.mu, exact(T, t.c)))
    end
    HamiltonianData{T}(i1, i2, i3, pw, ex, T(lv.βσ), lv.split, L, unnatural, T(lv.w2), body ? BodyFrame(sys, T) : nothing)
end

# Keys whose coefficients cancel to zero are dropped, or kept with coefficient 0 when the task-local flag is set
# (for `FCRule(keep_cancelled=true)`).
const _KEEP_CANCELLED = :tbfc_keep_cancelled
_keep() = get(task_local_storage(), _KEEP_CANCELLED, false)::Bool

@inline function _add!(w::Dict{K,T}, k::K, c::T) where {K,T}
    iszero(c) && return w
    v = get(w, k, zero(T)) + c
    iszero(v) && !_keep() ? delete!(w, k) : (w[k] = v)
    w
end
_addall!(dest::Dict{K,T}, src::Dict{K,T}, f::T=one(T)) where {K,T} = (for (k, c) in src; _add!(dest, k, c * f); end; dest)

function _shift(w::Poly{T}, dA, dB, dC, dd, f::T) where {T}
    r = Poly{T}()
    for ((A, B, C, d, j), c) in w
        _add!(r, (A + dA, B + dB, C + dC, d + dd, j), c * f)
    end
    r
end

# ∂/∂r₁ (including the exponential). ∂σ/∂r₁ = 1, ∂(ln σ)^j = j(ln σ)^{j−1}/σ.
function _d1(w::Poly{T}, α::T) where {T}
    r = Poly{T}()
    for ((A, B, C, d, j), c) in w
        A != 0 && _add!(r, (A - 1, B, C, d, j), c * A)
        d != 0 && _add!(r, (A, B, C, d - 1, j), c * d)
        j != 0 && _add!(r, (A, B, C, d - 1, j - 1), c * j)
        _add!(r, (A, B, C, d, j), -α * c)
    end
    r
end
# ∂/∂r₂. ∂σ/∂r₂ = w₂ (default 1).
function _d2(w::Poly{T}, β::T, w2::T=one(T)) where {T}
    r = Poly{T}()
    u = isone(w2)
    for ((A, B, C, d, j), c) in w
        B != 0 && _add!(r, (A, B - 1, C, d, j), c * B)
        d != 0 && _add!(r, (A, B, C, d - 1, j), u ? c * d : c * d * w2)
        j != 0 && _add!(r, (A, B, C, d - 1, j - 1), u ? c * j : c * j * w2)
        _add!(r, (A, B, C, d, j), -β * c)
    end
    r
end
# ∂/∂r₁₂. ∂σ/∂r₁₂ = βσ; the Gaussian e^{−η r₁₂²} gives −2η r₁₂.
function _d12(w::Poly{T}, γ::T, βσ::T, η::T=zero(T)) where {T}
    r = Poly{T}()
    for ((A, B, C, d, j), c) in w
        C != 0 && _add!(r, (A, B, C - 1, d, j), c * C)
        if !iszero(βσ)
            d != 0 && _add!(r, (A, B, C, d - 1, j), c * d * βσ)
            j != 0 && _add!(r, (A, B, C, d - 1, j - 1), c * j * βσ)
        end
        _add!(r, (A, B, C, d, j), -γ * c)
        iszero(η) || _add!(r, (A, B, C + 1, d, j), -2η * c)
    end
    r
end

# Split derivatives. s^d depends on r₁, r₂ only (∂s/∂r₁₂ = 0), and for σ = s + βσ r₁₂
# ∂(σ^{−R}(ln σ)^j) = (−R σ^{−R−1}(ln σ)^j + j σ^{−R−1}(ln σ)^{j−1}) ∂σ.
function _shift(w::Poly6{T}, dA, dB, dC, dd, f::T) where {T}
    r = Poly6{T}()
    for ((A, B, C, d, R, j), c) in w
        _add!(r, (A + dA, B + dB, C + dC, d + dd, R, j), c * f)
    end
    r
end
@inline function _dsigma!(r::Poly6{T}, A, B, C, d, R, j, c::T) where {T}
    R != 0 && _add!(r, (A, B, C, d, R + 1, j), -c * R)
    j != 0 && _add!(r, (A, B, C, d, R + 1, j - 1), c * j)
    r
end
function _d1(w::Poly6{T}, α::T) where {T}
    r = Poly6{T}()
    for ((A, B, C, d, R, j), c) in w
        A != 0 && _add!(r, (A - 1, B, C, d, R, j), c * A)
        d != 0 && _add!(r, (A, B, C, d - 1, R, j), c * d)
        _dsigma!(r, A, B, C, d, R, j, c)
        _add!(r, (A, B, C, d, R, j), -α * c)
    end
    r
end
_d2(w::Poly6{T}, β::T, w2::T) where {T} = (isone(w2) || throw(ArgumentError("split requires w₂ = 1")); _d2(w, β))
function _d2(w::Poly6{T}, β::T) where {T}
    r = Poly6{T}()
    for ((A, B, C, d, R, j), c) in w
        B != 0 && _add!(r, (A, B - 1, C, d, R, j), c * B)
        d != 0 && _add!(r, (A, B, C, d - 1, R, j), c * d)
        _dsigma!(r, A, B, C, d, R, j, c)
        _add!(r, (A, B, C, d, R, j), -β * c)
    end
    r
end
function _d12(w::Poly6{T}, γ::T, βσ::T, η::T=zero(T)) where {T}
    r = Poly6{T}()
    for ((A, B, C, d, R, j), c) in w
        C != 0 && _add!(r, (A, B, C - 1, d, R, j), c * C)
        iszero(βσ) || _dsigma!(r, A, B, C, d, R, j, c * βσ)
        _add!(r, (A, B, C, d, R, j), -γ * c)
        iszero(η) || _add!(r, (A, B, C + 1, d, R, j), -2η * c)
    end
    r
end

"""
    kinetic_terms(m, α, β, γ, βσ, η=0) -> (∇₁²f, ∇₂²f, ∇₁·∇₂f)

Expansions of the three differential operators acting on the monomial m times exp(−αr₁−βr₂−γr₁₂−ηr₁₂²).
"""
function kinetic_terms(m::Union{Mono,Mono6}, α::T, β::T, γ::T, βσ::T, η::T=zero(T), w2::T=one(T)) where {T}
    o, h, two = one(T), T(1) / 2, T(2)
    f = Dict{typeof(m),T}(m => o)
    D1 = _d1(f, α); D2 = _d2(f, β, w2); D12 = _d12(f, γ, βσ, η)
    t11 = _d1(D1, α); t12 = _shift(D1, -1, 0, 0, 0, two)
    t13 = _d12(D12, γ, βσ, η); t14 = _shift(D12, 0, 0, -1, 0, two)
    x1 = _d12(D1, γ, βσ, η)
    t15 = empty(f)                         # (r₁² + r₁₂² − r₂²)/(r₁r₁₂) ∂₁∂₁₂ f
    _addall!(t15, _shift(x1, 1, 0, -1, 0, o)); _addall!(t15, _shift(x1, -1, 0, 1, 0, o))
    _addall!(t15, _shift(x1, -1, 2, -1, 0, -o))
    lap1 = empty(f); for w in (t11, t12, t13, t14, t15); _addall!(lap1, w); end

    t21 = _d2(D2, β, w2); t22 = _shift(D2, 0, -1, 0, 0, two)
    x2 = _d12(D2, γ, βσ, η)
    t25 = empty(f)                         # (r₂² + r₁₂² − r₁²)/(r₂r₁₂) ∂₂∂₁₂ f
    _addall!(t25, _shift(x2, 0, 1, -1, 0, o)); _addall!(t25, _shift(x2, 0, -1, 1, 0, o))
    _addall!(t25, _shift(x2, 2, -1, -1, 0, -o))
    lap2 = empty(f); for w in (t21, t22, t13, t14, t25); _addall!(lap2, w); end

    D1D2 = _d2(D1, β, w2)
    mp = empty(f)                          # ∇₁·∇₂ f
    _addall!(mp, _shift(D1D2, 1, -1, 0, 0, h)); _addall!(mp, _shift(D1D2, -1, 1, 0, 0, h))
    _addall!(mp, _shift(D1D2, -1, -1, 2, 0, -h))
    _addall!(mp, t15, -h); _addall!(mp, t25, -h); _addall!(mp, t13, -o); _addall!(mp, t14, -o)
    (lap1, lap2, mp)
end

"""
    _angular_terms!(out, f, hd, α, β, γ, a) -> [(a−1, expansion), (a+1, expansion)]

The extra kinetic terms for L ≥ 1 due to the component 𝒴_a = u₁^a u₂^{L−a}:
  same component: −(1/μ₁) d₁ (f₁/r₁ + f₁₂/r₁₂) − (1/μ₂) d₂ (f₂/r₂ + f₁₂/r₁₂) + (1/m₃) (d₁ + d₂) f₁₂/r₁₂
  𝒴_{a−1}:  (1/μ₁) a f₁₂/r₁₂ − (1/m₃) a (f₂/r₂ + f₁₂/r₁₂)
  𝒴_{a+1}:  (1/μ₂) b f₁₂/r₁₂ − (1/m₃) b (f₁/r₁ + f₁₂/r₁₂)
Natural parity: b = L − a, d₁ = a, d₂ = b. Unnatural parity (𝒴_a = v u₁^a u₂^{L−1−a}, v = z₁u₂ − z₂u₁): b = L − 1 − a,
d₁ = a + 1, d₂ = b + 1 (degrees of 𝒴 in r₁, r₂; r₂·∇₁v = r₁·∇₂v = 0, so the neighbor coefficients stay a, b).
The same-component part is added to `out`; the neighbor expansions are returned.

Components W_k (`hd.body`): with p₁ = f₁/r₁, p₂ = f₂/r₂, p₁₂ = f₁₂/r₁₂ and 1/g = 1/(m₁+m₂) + 1/m₃,
  same component: −(L−k) [w₂p₁/m₁ + w₁p₂/m₂ + (1/m₁ + 1/m₂) p₁₂] − k (p₁ + p₂)/g
  W_{k+1}: (L−k) (p₁/m₁ − p₂/m₂),   W_{k−1}: k (w₂p₁ − w₁p₂)/g
Unnatural parity (W_k = v R^{L−1−k} ρ^k): the degrees in R and ρ are L − k and k + 1 (same component), the neighbor coefficients L − 1 − k and k.
For one particle alone (`_one_particle`; w₁, w₂ are not of its masses) 1/g is wᵢ/mᵢ + 1/m₃ in the terms with pᵢ, and W_{k−1} has also k (w₁/m₁ − w₂/m₂) p₁₂.
"""
function _angular_terms!(out::Dict{K,T}, f::Dict{K,T}, hd::HamiltonianData{T}, α::T, β::T, γ::T, a::Int, η::T=zero(T)) where {K,T}
    p = Int(hd.unnatural); b = hd.L - p - a; d1 = a + p; d2 = b + p; o = one(T)
    f1r = _shift(_d1(f, α), -1, 0, 0, 0, o); f2r = _shift(_d2(f, β, hd.w2), 0, -1, 0, 0, o); f12r = _shift(_d12(f, γ, hd.βσ, η), 0, 0, -1, 0, o)
    nb = Tuple{Int,Dict{K,T}}[]
    if hd.body !== nothing
        (; wT, invm, invg, d12) = hd.body
        _addall!(out, f1r, -(d2 * wT[2] * invm[1] + d1 * invg[1])); _addall!(out, f2r, -(d2 * wT[1] * invm[2] + d1 * invg[2])); _addall!(out, f12r, -d2 * (invm[1] + invm[2]))
        a >= 1 && (w = empty(f); _addall!(w, f1r, a * wT[2] * invg[1]); _addall!(w, f2r, -a * wT[1] * invg[2]);
                    iszero(d12) || _addall!(w, f12r, a * d12); push!(nb, (a - 1, w)))
        b >= 1 && (w = empty(f); _addall!(w, f1r, b * invm[1]); _addall!(w, f2r, -b * invm[2]); push!(nb, (a + 1, w)))
        return nb
    end
    _addall!(out, f1r, -hd.invμ1 * d1); _addall!(out, f12r, -hd.invμ1 * d1)
    _addall!(out, f2r, -hd.invμ2 * d2); _addall!(out, f12r, -hd.invμ2 * d2)
    iszero(hd.invm3) || _addall!(out, f12r, hd.invm3 * (d1 + d2))
    if a >= 1
        w = empty(f); _addall!(w, f12r, hd.invμ1 * a)
        iszero(hd.invm3) || (_addall!(w, f2r, -hd.invm3 * a); _addall!(w, f12r, -hd.invm3 * a))
        push!(nb, (a - 1, w))
    end
    if b >= 1
        w = empty(f); _addall!(w, f12r, hd.invμ2 * b)
        iszero(hd.invm3) || (_addall!(w, f1r, -hd.invm3 * b); _addall!(w, f12r, -hd.invm3 * b))
        push!(nb, (a + 1, w))
    end
    nb
end

"""
    apply_H(hd, es, key; grow=false) -> Vector{Tuple{Mono,Int,Int,T}}

Expansion of H·φ_key as (monomial, exponent set index, angular component, coefficient). `ExpTerm` shifts the set.
With `grow=true` a missing target set is added to `es` (generation); with `false` it is an error.
"""
function apply_H(hd::HamiltonianData{T}, es::ExponentSets, key::Key; grow::Bool=false,
                 potential_only::Bool=false) where {T}
    A, B, C, d, j, k, a = key
    # split log variables: monomials are Mono6 (A,B,C,d,R,j)
    hd.split ? _apply_H((A, B, C, d, 0, j), hd, es, k, a, grow, potential_only) : _apply_H((A, B, C, d, j), hd, es, k, a, grow, potential_only)
end
function _apply_H(m::M, hd::HamiltonianData{T}, es::ExponentSets, k::Int, a::Int, grow::Bool, potential_only::Bool) where {M,T}
    times(p) = ntuple(i -> i <= 3 ? m[i] + p[i] : m[i], Val(fieldcount(M)))
    out = Dict{M,T}()
    nb = nothing
    if !potential_only
        lap1, lap2, mp = kinetic_terms(m, T(es.α[k]), T(es.β[k]), T(es.γ[k]), hd.βσ, T(es.η[k]), hd.w2)
        _addall!(out, lap1, -hd.invμ1 / 2)
        _addall!(out, lap2, -hd.invμ2 / 2)
        iszero(hd.invm3) || _addall!(out, mp, -hd.invm3)
        hd.L > 0 && (nb = _angular_terms!(out, Dict{M,T}(m => one(T)), hd, T(es.α[k]), T(es.β[k]), T(es.γ[k]), a, T(es.η[k])))
    end
    for (p, c) in hd.power
        _add!(out, times(p), c)
    end
    res = Tuple{M,Int,Int,T}[(mm, k, a, c) for (mm, c) in out]
    nb === nothing || for (aa, w) in nb, (mm, c) in w; push!(res, (mm, k, aa, c)); end
    for (p, mu, c) in hd.expo
        kk = grow ? shifted_set!(es, k, mu) : find_set(es, es.α[k] + mu[1], es.β[k] + mu[2], es.γ[k] + mu[3], es.η[k])
        kk == 0 && error("target exponent set missing (create it with grow=true during generation)")
        push!(res, (times(p), kk, a, c))
    end
    res
end
