# Element integrals with the r₁₂ Gaussian e^{−η r₁₂²} (included inside Integrals).
#
#   I(A,B,C,D; a,c,η) = ∫ r₁^A r₂^B r₁₂^C s^D e^{−a(r₁ + r₂) − c r₁₂ − η r₁₂²} dr₁ dr₂ dr₁₂,   s = r₁ + r₂
#
# The K_{l,m,n} integrals of Hijikata–Nakashima–Nakatsuji, JCP 130, 024102 (2009), App. A, extended to the negative powers
# of s that the FC generation needs (from g = r₁r₂/s + r₁₂). a is common to r₁ and r₂ (α = β), no logarithm, σ = s.
# With s = r₁ + r₂, t = r₁ − r₂ (dr₁dr₂ = ds dt/2, |t| ≤ R ≤ s, R = r₁₂) the t integral is polynomial:
#   I = 2^{−A−B−1} Σ_{i,k} C(A,i) C(B,k) (−1)^k [m even] 2/(m+1) Q(C+m+1, D+A+B−m),   m = i + k
#   Q(p, q) = ∫₀^∞ R^p e^{−cR−ηR²} G_q(R) dR,   G_q(R) = ∫_R^∞ s^q e^{−as} ds
# G_q goes upward for q ≥ 0, G_q = (R^q e^{−aR} + q G_{q−1})/a, and for q < 0 downward from G_{−1} = E₁(aR) (MPFR eint),
# G_q = (R^{q+1} e^{−aR} − a G_{q+1})/(−q−1), with extra digits against the cancellation at large aR.
# The R integral uses the half-line DE rule (R = exp(τ − e^{−τ})), halving the step until the whole table is stable at
# the working precision. One table per (a, c, η) covers a range of p, q; η = 0 (c > 0) also works and checks `element!`.

"Table of Q(p, q) for one (a, c, η): Q[p − pmin + 1, q − qmin + 1]."
struct GaussTable{T}
    pmin::Int
    pmax::Int
    qmin::Int
    qmax::Int
    Q::Matrix{T}
    h::Float64        # converged step (diagnostic)
end

# --- The R integral, eight nodes at a time (WideVec{D}), for both tables:
#   S[i, m, j] = Σ_nodes w R^{pmin+i−1} T_{m−1}(R) e^{−cR−ηR²} G_{qmin+j−1}(R)
# with T_m = 1 (α = β, a single m) or the t moments below (α ≠ β).

# not inlined: the operations are long, and inlining all of them made the first call take a minute of compilation
@noinline _mul(a::V, b::V) where {V<:WideVec} = a * b
@noinline _muladd(a::V, b::V, c::V) where {V<:WideVec} = a * b + c
@noinline _expv(a::WideVec) = exp(a)
@noinline _div(a::V, b::V) where {V<:WideVec} = a / b

const _E1_SPLIT = 20            # E₁(x): power series up to here, continued fraction above

"Constants of the R integral in WideFloat{D} for `bits` correct bits."
struct _GaussConst{D}
    lna_γ::WideFloat{D}               # ln a + γ
    ein::Vector{WideFloat{D}}         # H_n/n!, n = 1, 2, …: Σ H_n xⁿ/n! = e^x (E₁(x) + ln x + γ)
    tm::Matrix{WideFloat{D}}          # 1/(j! (m + j + 1)), [j + 1, m + 1], for z ≤ xmax
    bits::Int
end
function _GaussConst{D}(a::Float64, xmax::Float64, mmax::Int, bits::Int) where {D}
    W = WideFloat{D}
    setprecision(BigFloat, 52D + 64) do
        ein = W[]; n = 0; f = H = big(1.0); p = big(1.0)         # f = 1/n!, H = H_n, p = xⁿ at x = _E1_SPLIT
        while true
            n += 1; f /= n; n > 1 && (H += inv(big(1.0) * n)); p *= _E1_SPLIT
            push!(ein, W(H * f))
            n > 2 * _E1_SPLIT && p * H * f < big(2.0)^(-bits - 6) && break
        end
        J = mmax < 0 ? 0 : _exp_terms(xmax, bits)
        fact = [inv(BigFloat(factorial(big(j)))) for j in 0:J]
        _GaussConst{D}(W(log(BigFloat(a)) + _euler()), ein, W[fact[j+1] / (m + j + 1) for j in 0:J, m in 0:max(mmax, 0)], bits)
    end
end
"Number J of terms after which x^j/j! stays below 2^−bits."
function _exp_terms(x::Float64, bits::Int)
    j = 0; l = 0.0; lx = log2(max(x, 1e-300))
    while j <= 2x || l > -bits - 4; j += 1; l += lx - log2(j); end
    j
end

# Levels n of the continued fraction for a relative error e^{−L}: the error is e^{x − √(x(x+ν)) − ν asinh √(x/ν)}, ν = 4n + 2
# (e^{−4√(nx)} for n ≫ x)
function _e1_terms(x::Float64, L::Float64)
    n = 4
    while (ν = 4n + 2; √(x * (x + ν)) - x + ν * asinh(√(x / ν)) < L); n += 1 + n ÷ 16; end
    n
end
# E₁(x) for eight x with ln x + γ = lγ and e^{−x} = ex. Up to _E1_SPLIT the difference cancels 1.44 x + 6 bits; above it
# E₁ = e^{−x}/(x + 1 − 1²/(x + 3 − 2²/(x + 5 − …))) with `_e1_terms` levels.
function _e1(k::_GaussConst{D}, x::WideVec{D}, lγ::WideVec{D}, ex::WideVec{D}) where {D}
    xs = ntuple(l -> Float64(x[l]), Val(8)); lo, hi = extrema(xs); W = WideFloat{D}
    local small, large
    if lo <= _E1_SPLIT
        y = hi <= _E1_SPLIT ? x : ifelse(map(<=(_E1_SPLIT), xs), x, WideVec(one(W)))
        s = WideVec(k.ein[end])
        for n in length(k.ein)-1:-1:1; s = _muladd(s, y, WideVec(k.ein[n])); end
        small = _muladd(_mul(ex, y), s, -lγ)
        hi <= _E1_SPLIT && return small
    end
    y = lo > _E1_SPLIT ? x : ifelse(map(<=(_E1_SPLIT), xs), WideVec(W(_E1_SPLIT)), x)
    n = _e1_terms(max(lo, Float64(_E1_SPLIT)), (k.bits + 16) * log(2))
    t = y + WideVec(W(2n + 1))
    for i in n:-1:1; t = y + WideVec(W(2i - 1)) - _div(WideVec(W(i * i)), t); end
    large = _div(ex, t)
    lo > _E1_SPLIT ? large : ifelse(map(<=(_E1_SPLIT), xs), small, large)
end

_tm_split(mmax::Int) = max(2mmax, 40)
# T_m(R) = ∫_{−R}^{R} t^m e^{−δt} dt, m = 0, 1, …, for eight R (d = |δ|, neg: δ < 0; T_m(−δ) = (−1)^m T_m(δ)). With z = dR:
# 2 R^{m+1} Σ_{j ≡ m (2)} z^j/(j! (m + j + 1)) up to z = _tm_split, above it upward from T₀ = 2 sinh(z)/d (the subtracted term is
# below m/z ≤ 1/2 of the other).
function _t_moments!(Tm, k::_GaussConst{D}, R::WideVec{D}, d::Float64, neg::Bool) where {D}
    W = WideFloat{D}; v(x) = WideVec(W(x)); mmax = length(Tm) - 1; zc = _tm_split(mmax)
    z = _mul(v(d), R); zs = ntuple(l -> Float64(z[l]), Val(8)); lo, hi = extrema(zs); low = map(<=(zc), zs)
    if lo <= zc
        y = hi <= zc ? z : ifelse(low, z, v(1)); y2 = _mul(y, y); Rm = R + R
        J = min(_exp_terms(maximum(l -> low[l] ? zs[l] : 0.0, 1:8), k.bits), size(k.tm, 1) - 1)
        for m in 0:mmax
            j = J - isodd(J - m); s = v(k.tm[j+1, m+1])
            while (j -= 2) >= 0; s = _muladd(s, y2, v(k.tm[j+1, m+1])); end
            Tm[m+1] = _mul(isodd(m) ? _mul(s, y) : s, Rm); Rm = _mul(Rm, R)
        end
    end
    if hi > zc
        e = _expv(lo > zc ? z : ifelse(low, v(zc), z)); ei = _div(v(1), e); id = v(inv(W(d))); s = v(0); Rm = v(1)
        for m in 0:mmax
            s = _mul(_mul(Rm, iseven(m) ? e - ei : e + ei) - _mul(v(m), s), id); Rm = _mul(Rm, R)
            Tm[m+1] = lo > zc ? s : ifelse(low, Tm[m+1], s)
        end
    end
    neg || for m in 1:2:mmax; Tm[m+1] = -Tm[m+1]; end
end

# Sum over the nodes τ = lo + i h, i = 0..n (not multiplied by h). The nodes are exactly equally spaced: one node off by a rounding
# error would leave an error ∝ h. δ = (a − b)/2 (0 with mmax < 0: no t moments).
function _gauss_sum(k::_GaussConst{D}, lo::Float64, h::Float64, n::Int, a::Float64, δ::Float64, c::Float64, η::Float64,
                    (pmin, pmax)::NTuple{2,Int}, mmax::Int, (qmin, qmax)::NTuple{2,Int}) where {D}
    W = WideFloat{D}; V = WideVec{D}; v(x) = WideVec(W(x)); one_ = v(1)
    K = n ÷ 8 + 1; np = pmax - pmin + 1; nm = max(mmax, 0) + 1; nq = qmax - qmin + 1
    G = Matrix{V}(undef, K, nq); P = Matrix{V}(undef, K, np); Tm = Matrix{V}(undef, mmax < 0 ? 0 : K, nm); f = Vector{V}(undef, K)
    av, cv, ηv, ia = v(a), v(c), v(η), v(inv(W(a)))
    for g in 1:K
        τ = join_lanes(ntuple(l -> (W(lo) + W(8(g - 1) + l - 1) * W(h)).c, Val(8))) |> V
        used = ntuple(l -> 8(g - 1) + l - 1 <= n, Val(8))
        eτ = _expv(-τ); ρ = τ - eτ; R = _expv(ρ); x = _mul(av, R); ex = _expv(-x)
        w = _mul(one_ + eτ, R); all(used) || (w = ifelse(used, w, zero(w)))
        # G_q upward from q = 0 and downward from E₁
        if qmax >= 0
            u = _mul(ex, ia); Rq = one_
            qmin <= 0 && (G[g, 1-qmin] = u)
            for q in 1:qmax
                Rq = _mul(Rq, R); u = _mul(_muladd(v(q), u, _mul(Rq, ex)), ia)
                q >= qmin && (G[g, q-qmin+1] = u)
            end
        end
        if qmin < 0
            u = _e1(k, x, ρ + WideVec(k.lna_γ), ex); iR = _div(one_, R); Rq = one_
            qmax >= -1 && (G[g, -qmin] = u)
            for q in -2:-1:qmin
                Rq = _mul(Rq, iR); u = _mul(_muladd(-av, u, _mul(Rq, ex)), v(inv(W(-q - 1))))
                q <= qmax && (G[g, q-qmin+1] = u)
            end
        end
        y = _mul(w, _expv(-_mul(_muladd(ηv, R, cv), R))); iR = pmin < 0 ? _div(one_, R) : R
        for _ in 1:abs(pmin); y = _mul(y, iR); end
        for i in 1:np; P[g, i] = y; y = _mul(y, R); end
        mmax < 0 && continue
        _t_moments!(view(Tm, g, :), k, R, abs(δ), signbit(δ))
    end
    S = Array{W,3}(undef, np, nm, nq)
    for m in 1:nm, i in 1:np
        @inbounds for g in 1:K; f[g] = mmax < 0 ? P[g, i] : _mul(P[g, i], Tm[g, m]); end
        for j in 1:nq
            s = _mul(f[1], G[1, j])
            @inbounds for g in 2:K; s = _muladd(f[g], G[g, j], s); end
            S[i, m, j] = sum(s)
        end
    end
    S
end

# Trapezoidal rule in τ, halving the step (only the odd nodes are new) until every convergent entry is stable to 2^−(Pt+8).
function _gauss_quad(::Type{WideFloat{D}}, ::Type{T}, Pt::Int, bits::Int, τlo::Float64, τhi::Float64, a::Float64, δ::Float64, c::Float64,
                     η::Float64, pr, mmax::Int, qr, conv::F) where {D,T,F}
    W = WideFloat{D}; k = _GaussConst{D}(a, min(abs(δ) * exp(τhi), Float64(_tm_split(mmax))), mmax, bits)
    lo = floor(8τlo) / 8; h = 1 / 8                                   # binary nodes
    Q = _gauss_sum(k, lo, h, floor(Int, (τhi - lo) / h), a, δ, c, η, pr, mmax, qr) .* W(h); tol = W(2)^(-(Pt + 8))
    for _ in 1:12
        h /= 2
        Qn = Q ./ W(2) .+ _gauss_sum(k, lo + h, 2h, floor(Int, (τhi - lo - h) / 2h), a, δ, c, η, pr, mmax, qr) .* W(h)
        done = all(!conv(I[1], I[2] - 1, I[3]) || abs(Qn[I] - Q[I]) < tol * abs(Qn[I]) for I in CartesianIndices(Q))
        Q = Qn
        done && return [conv(I[1], I[2] - 1, I[3]) ? _fromwide(T, Q[I]) : T(NaN) for I in CartesianIndices(Q)], h   # NaN: divergent at R → 0
    end
    nothing, h
end
# digits for `bits` bits: a multiple of 5, so that few types are compiled
_gauss_wide(bits::Int) = WideFloat{5cld(cld(bits - 1, 52) + 1, 5)}
# working bits of a table: a margin for the downward recurrence (about log₂(aR) bits per step)
_gauss_prec(::Type{T}, qmin::Int) where {T} = max(_workbits(T), 212) + 64 + 6 * max(0, -qmin)
_gauss_wide(::Type{T}, qmin::Int) where {T} = _gauss_wide(_gauss_prec(T, qmin) + 40)

"""
f(i) for i in 1:n on all threads, but the first i of every `kind(i)` alone before the others. When several threads make the first call
of a function at the same time, Julia 1.12.4 can keep code that puts every wide number on the heap: the tables of eight-lane numbers
then took 300 times the memory, and the garbage collector stopped all threads for most of the time. (Not seen with 1.12.7.)
"""
function _first_alone(f::F, n::Int, kind::K) where {F,K}
    seen = Set{Any}(); rest = Int[]
    for i in 1:n
        k = kind(i); k in seen ? push!(rest, i) : (push!(seen, k); f(i))
    end
    Threads.@threads :dynamic for i in rest; f(i); end
    nothing
end

"""
    gauss_table(T, a, c, η, (pmin, pmax), (qmin, qmax)) -> GaussTable{T}

Table Q(p, q) = ∫₀^∞ R^p e^{−cR−ηR²} ∫_R^∞ s^q e^{−as} ds dR (η > 0, or η = 0 with c > 0), at the precision of T plus margin.
"""
function gauss_table(::Type{T}, a::Float64, c::Float64, η::Float64, pr::NTuple{2,Int}, qr::NTuple{2,Int}) where {T}
    (pmin, pmax), (qmin, qmax) = pr, qr
    a > 0 || throw(ArgumentError("a > 0 required (a=$a)"))
    (η > 0 || c > 0) || throw(ArgumentError("η > 0 or c > 0 required (c=$c, η=$η)"))
    Pt = max(_workbits(T), 212)
    prec = _gauss_prec(T, qmin)
    L = prec * log(2.0) + 60
    # upper end: R where the integrand R^{p+q} e^{−(a+c)R − ηR²} has fallen by e^{−L} from its peak
    Rmax = η > 0 ? max(0.0, -(a + c) / (2η)) + sqrt((L + 4 * (pmax + max(qmax, 0)) + 10) / η) + 1 :
           (L + 4 * (pmax + max(qmax, 0)) * log(L)) / (a + c) + 10
    # integrable at R → 0? G_q(0) is finite for q ≥ 0, −ln R for q = −1, R^{q+1}/(−q−1) for q ≤ −2
    conv(i, _, j) = (p = pmin + i - 1; q = qmin + j - 1; q >= -1 ? p >= 0 : p + q >= -1)
    Q, h = _gauss_quad(_gauss_wide(prec + 40), T, Pt, prec, -log(L) - 0.5, log(Rmax) + 0.5, a, 0.0, c, η, pr, -1, qr, conv)
    Q === nothing && error("gauss_table: no convergence down to step $h (a=$a, c=$c, η=$η, p=$pr, q=$qr)")
    GaussTable{T}(pmin, pmax, qmin, qmax, Q[:, 1, :], h)
end

"""
    gauss_weights(T, Amax, Bmax, even) -> w

r₁^A r₂^B = 2^{−A−B} Σ_m c_m s^{A+B−m} t^m with integers c_m = Σ_{i+k=m} C(A,i) C(B,k) (−1)^k. `w[A+1, B+1][m+1]` is c_m 2^{−A−B−1}, for `even`
(α = β) with the t integral of t^m, 2/(m+1) for even m and 0 for odd m.
"""
gauss_weights(::Type{T}, Amax::Int, Bmax::Int, even::Bool) where {T} = map(CartesianIndices((0:Amax, 0:Bmax))) do I
    A, B = Tuple(I)
    map(0:A+B) do m
        c = sum(binomial(big(A), m - k) * binomial(big(B), k) * (isodd(k) ? -1 : 1) for k in max(0, m - A):min(m, B))
        T(!even ? c : isodd(m) ? big(0) : 2c) / T(even ? m + 1 : 1) / T(2)^(A + B + 1)
    end
end

"I(A,B,C,D) (A, B ≥ 0) from table `tab` and the weights `gauss_weights(T, …, true)`."
function element_gauss(tab::GaussTable{T}, w::AbstractMatrix{Vector{T}}, A::Int, B::Int, C::Int, D::Int) where {T}
    (A >= 0 && B >= 0) || throw(ArgumentError("element_gauss: A, B ≥ 0 required (A=$A, B=$B)"))
    AB = A + B; m = AB - isodd(AB)                      # the largest m
    (tab.pmin <= C + 1 && C + m + 1 <= tab.pmax && tab.qmin <= D + AB - m && D + AB <= tab.qmax) ||
        throw(ArgumentError("element_gauss: outside the table (A=$A, B=$B, C=$C, D=$D; table p=$(tab.pmin):$(tab.pmax), q=$(tab.qmin):$(tab.qmax))"))
    s = zero(T)
    for (m, x) in enumerate(w[A+1, B+1])                # x: weight of t^{m−1}
        iszero(x) || (s += x * tab.Q[C+m-tab.pmin+1, D+AB-m+1-tab.qmin+1])
    end
    s
end

"Range ((pmin, pmax), (qmin, qmax)) of the table needed for I(A,B,C,D)."
gauss_range(A::Int, B::Int, C::Int, D::Int) = ((C + 1, C + A + B + 1), (D, D + A + B))

# α ≠ β: with a = α sum, b = β sum, e^{−a r₁ − b r₂} = e^{−ā s} e^{−δ t}, ā = (a + b)/2, δ = (a − b)/2, and the t integral is
#   T_m(R) = ∫_{−R}^{R} t^m e^{−δt} dt = 2 Σ_{j ≡ m (2)} (−δ)^j R^{m+j+1} / (j! (m+j+1))      (all terms of one sign: no cancellation)
#   I = 2^{−A−B−1} Σ_{i,k} C(A,i) C(B,k) (−1)^k Q₃(C, m, D+A+B−m),   Q₃(p, m, q) = ∫₀^∞ R^p T_m(R) e^{−cR−ηR²} G_q(R) dR
# One table per (a, b, c, η).

"Table of Q₃(p, m, q) for one (a, b, c, η), a ≠ b: Q[p − pmin + 1, m + 1, q − qmin + 1]."
struct GaussTable3{T}
    pmin::Int
    pmax::Int
    mmax::Int
    qmin::Int
    qmax::Int
    Q::Array{T,3}
    h::Float64
end

"""
    gauss_table3(T, a, b, c, η, (pmin, pmax), mmax, (qmin, qmax)) -> GaussTable3{T}

The table for α ≠ β (a + b > 0; min(a, b) + c > 0 or η > 0), at the precision of T plus margin.
"""
function gauss_table3(::Type{T}, a::Float64, b::Float64, c::Float64, η::Float64, pr::NTuple{2,Int}, mmax::Int, qr::NTuple{2,Int}) where {T}
    (pmin, pmax), (qmin, qmax) = pr, qr
    a + b > 0 || throw(ArgumentError("a + b > 0 required (a=$a, b=$b)"))
    (η > 0 || c + min(a, b) > 0) || throw(ArgumentError("η > 0 or c + min(a, b) > 0 required (a=$a, b=$b, c=$c, η=$η)"))
    Pt = max(_workbits(T), 212)
    prec = _gauss_prec(T, qmin); L = prec * log(2.0) + 60
    deg = pmax + mmax + 1 + max(qmax, 0); λ = c + min(a, b)        # e^{−āR + |δ|R − cR} = e^{−λR}
    Rmax = η > 0 ? max(0.0, -λ / (2η)) + sqrt((L + 4deg + 10) / η) + 1 : (L + 4deg * log(L)) / λ + 10
    conv(i, m, j) = (p = pmin + i + m - 1 + isodd(m); q = qmin + j - 1; q >= -1 ? p >= 0 : p + q >= -1)   # R^p T_m ~ R^{p+m+1}
    # (a ± b)/2 are exact: the exponents are sums on a binary grid
    Q, h = _gauss_quad(_gauss_wide(prec + 40), T, Pt, prec, -log(L) - 0.5, log(Rmax) + 0.5, (a + b) / 2, (a - b) / 2, c, η, pr, mmax, qr, conv)
    Q === nothing && error("gauss_table3: no convergence down to step $h (a=$a, b=$b, c=$c, η=$η, p=$pr, m≤$mmax, q=$qr)")
    GaussTable3{T}(pmin, pmax, mmax, qmin, qmax, Q, h)
end

"I(A,B,C,D) (A, B ≥ 0) from table `tab` and the weights `gauss_weights(T, …, false)`."
function element_gauss(tab::GaussTable3{T}, w::AbstractMatrix{Vector{T}}, A::Int, B::Int, C::Int, D::Int) where {T}
    (A >= 0 && B >= 0) || throw(ArgumentError("element_gauss: A, B ≥ 0 required (A=$A, B=$B)"))
    (tab.pmin <= C <= tab.pmax && A + B <= tab.mmax && tab.qmin <= D && D + A + B <= tab.qmax) ||
        throw(ArgumentError("element_gauss: outside the table (A=$A, B=$B, C=$C, D=$D)"))
    s = zero(T)
    for (m, x) in enumerate(w[A+1, B+1])
        iszero(x) || (s += x * tab.Q[C-tab.pmin+1, m, D+A+B-m+1-tab.qmin+1])
    end
    s
end
