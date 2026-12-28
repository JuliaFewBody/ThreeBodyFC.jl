using Test
using ThreeBodyFC
using ThreeBodyFC.Experimental
using ThreeBodyFC: IntegralContext, ElementCache, element!, KernelQuadrature, LogVariable, HamiltonianData, assemble, Key

# On CI (single thread, time limit) only the fast test sets run; set THREEBODYFC_FULL_TESTS=true to run everything.
const QUICK = get(ENV, "CI", "") == "true" && get(ENV, "THREEBODYFC_FULL_TESTS", "") != "true"
const QUICKSET = Set(["default sets (default_sets, theory_sets)", "stage_offsets (a stage per exponent set)", "spill = :HSL (out-of-core Cholesky) agrees with RAM up to rounding", "element integral identity σ = r₁ + r₂", "exact Float64 coefficients", "kernel quadrature (BigFloat step, range, refinement) and kernel prefetch", "assembly and solve with packed BigFloat (SymPacked)", "exchange symmetrization in packed storage (from representative rows only)", "normalization while filling (dscale) agrees with diagonal_normalize", "angular weights for L ≥ 1 (Angular.angular_weight)", "run_fc for L ≥ 1 (He 2³P, 2¹P, infinite nuclear mass)", "mirror pairs for L ≥ 1 by partial waves give the same E as the monomial path", "coalescence expansion with non-binary exponents (exact κ)", "unnatural parity (He 2p² ³Pᵉ, unnatural=true)", "integer monomial coefficients (BigInt beyond Int128)", "excited states do not pick up lower states (pseudo-states above the Ps⁻ threshold)", "integral constants follow the working precision", "Gaussian in r₁₂ (η)", "Gaussian in r₁₂ (η) with α ≠ β", "gauss_table nodes are equally spaced (one rounded node left an error ∝ h)", "excited states without previous energies use the Cholesky path", "MPFR constants are computed before threads use them", "too few iterations: the iteration goes on from its last vector", "seed component hint for molecules with L ≥ 2", "quadrature working type from the coefficient magnitudes", "Bethe logarithm stops on non-binary exponents of ψ₀ or intermediate states", "rational dmin slope (lower bound −⌈q n⌉ at stage n)", "drop_exact keeps the space for βσ ≠ 0 (expansion in σ)", "σ = r₁ + w₂ r₂ (LogVariable(; w2)): symmetry of H and unchanged default", "auto_w2 (choose w₂ by the stage energy)", "w2_rule (rule of thumb for w₂)", "kernel quadrature peak (_kq_range bisection + window) equals a full scan", "local order _local_order", "localization _peak_power", "gauss_legendre01 terminates above 1086 bits"])
# THREEBODYFC_TEST_PART="k/n" runs only every n-th test set starting from the k-th (to run the suite in n processes).
const PART = Tuple(parse.(Int, split(get(ENV, "THREEBODYFC_TEST_PART", "1/1"), "/")))
const NTS = Ref(0)
macro ts(name, body)
    esc(:(if (!QUICK || $name in QUICKSET) && (NTS[] += 1; mod1(NTS[], PART[2]) == PART[1])
              @testset $name $body
          end))
end


const T = Wide256
# equal up to rounding (the out-of-core Cholesky is right-looking, the one in RAM left-looking)
near_E(x, y) = all(abs.(x .- y) .<= 1e-60 .* abs.(x))

# Kernels from a table: the assembly then spends its time in the shared stores, so races between tasks show up within a second.
struct TableEngine{T} <: ThreeBodyFC.Integrals.KernelEngine; d::Dict{NTuple{7,Float64},NTuple{3,T}}; end
ThreeBodyFC.Integrals.kernels(e::TableEngine{T}, ::Type{T}, κ, a, b, c, u, v, w, r...) where {T} = e.d[(κ, a, b, c, Float64(u), Float64(v), Float64(w))]
@ts "assemblies on one context from several tasks give the serial elements" begin
    I = ThreeBodyFC.Integrals; m = Ref{Any}()
    run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)), binary_exponents(ExponentSets([2.0, 1.4, 1.0], [2.0, 1.4, 1.0], [0.0, 0.6, 1.0]));
           stages=1:1, L=1, symmetry=Exchange(1), io=devnull, on_matrices=(x -> (m[] = x; nothing)))
    hd, c0, es, basis = m[].hd, m[].ctx, m[].es, m[].basis
    flat(st) = Dict(k => v for s in st.shards for (k, v) in s)
    clear!(c) = (I._clear!(c.store); I._clear!(c.tables); I._clear!(c.elems))
    clear!(c0); foreach(b -> assemble(hd, c0, es, [b]; ntasks=1), basis)
    ref, t = flat(c0.elems), c0.tables
    kern = Dict((t.powers[n]..., rk...) => map(x -> I._fromwide(T, x[8(n-1)+(p-1)%8+1]), t.val[(p-1)÷8+1]) for (rk, p) in t.place for n in findall(t.has[p]))
    eng = TableEngine(Dict((Float64.(k[1:4])..., reinterpret.(Float64, k[5:7])...) => v for (k, v) in kern))
    ctx = IntegralContext{T,typeof(eng)}(eng, (getfield(c0, i) for i in 2:nfields(c0))...)
    bad = 0
    for _ in 1:200
        clear!(ctx)
        Threads.@threads for b in basis; assemble(hd, ctx, es, [b]; ntasks=1); end
        bad += flat(ctx.elems) != ref
    end
    @test bad == 0
    clear!(ctx); ThreeBodyFC._magnitude_probe(hd, ctx, es, basis, Threads.nthreads())
    @test all(ref[k] === v for (k, v) in flat(ctx.elems))
end

@ts "element integral identity σ = r₁ + r₂" begin
    ctx = IntegralContext(T, KernelQuadrature(), LogVariable())
    ec = ElementCache{T}()
    for (A, B, C) in ((1, 1, 1), (2, 1, 3)), J in 0:2, D in (0, 1, -1), (a, b, c) in ((1.0, 0.5, 0.25), (2.0, 2.0, 0.0))
        A + B + C + D >= 0 || continue
        lhs = element!(ec, ctx, A + 1, B, C, D - 1, J, a, b, c) + element!(ec, ctx, A, B + 1, C, D - 1, J, a, b, c)
        rhs = element!(ec, ctx, A, B, C, D, J, a, b, c)
        @test abs(lhs - rhs) <= 1e-55 * abs(rhs)
    end
end

@ts "ppμ n=1 (21 digits against an independent implementation)" begin
    sys = ThreeBody(("9.8802444013385381166477", "9.8802444013385381166477", "1.1126095132977722858792"), coulomb(1, 1, -1))
    es = ExponentSets([0.5, 0.75, 1.0, 1.5], [0.5, 0.75, 1.0, 1.5], zeros(4))
    r = run_fc(sys, es; stages=1:1, io=devnull)
    @test r[1].M == 68
    @test fmt(r[1].E, 21) == "-0.541008056906455948767"
end

@ts "exchange symmetrization, output, restart, comparison" begin
    sys = ThreeBody(("9.8802444013385381166477", "9.8802444013385381166477", "1.1126095132977722858792"), coulomb(1, 1, -1))
    es = ExponentSets([0.5, 0.75, 1.0, 1.5], [0.5, 0.75, 1.0, 1.5], zeros(4))
    od = mktempdir()
    r = run_fc(sys, es; stages=1:1, symmetry=Exchange(+1), outdir=od, io=devnull)
    @test r[1].M == 68 && r[1].Msolved == 52
    @test fmt(r[1].E, 21) == "-0.541008056906455948767"
    r2 = run_fc(sys, es; stages=1:1, symmetry=Exchange(+1), outdir=od, io=devnull)
    @test fmt(r2[1].E, 30) == fmt(r[1].E, 30)
    c = compare(od, Dict(1 => "-0.541008056906455948767"); io=devnull)
    @test c[1].digits == 21
    wf = load_wavefunction(od, 1)
    @test length(wf.c) == length(wf.basis) == 68
    @test_throws ArgumentError run_fc(ThreeBody(("1", "2", "Inf"), coulomb(-1, -1, 2)), es; stages=1:1,
                                      symmetry=Exchange(+1), io=devnull)
    @test count_basis(sys, es; stages=1:3, io=devnull)[3].M == 844
end

@ts "exact Float64 coefficients" begin
    x = 20.391307867500078
    @test BigFloat(ThreeBodyFC.exact(BigFloat, ExpTerm(x, (0, 0, 0), (1.0, 0, 0)).c)) == BigFloat(x)
end

@ts "collect=:st (rule of JCP 127, 224104) reproduces M_n of Table IV log1" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([1.7], [1.7], [0.0])
    rule = FCRule(collect=:st, gcoef=["1/2", "1"], dedup=false)
    c = count_basis(sys, es; stages=1:5, rule=rule, symmetry=Exchange(+1), io=devnull)
    @test [x.M for x in c] == [13, 52, 125, 246, 427]
    r = run_fc(sys, ExponentSets([1.55], [1.55], [0.0]); stages=1:2, rule=rule, symmetry=Exchange(+1), io=devnull)
    @test [x.Msolved for x in r] == [10, 34]
    r0 = run_fc(sys, ExponentSets([1.55], [1.55], [0.0]); stages=0:1, rule=rule, symmetry=Exchange(+1), io=devnull)
    @test [x.n for x in r0] == [0, 1] && [x.Msolved for x in r0] == [2, 10]
    @test r0[2].basis == r[1].basis && abs(r0[2].E - r[1].E) < 1e-50
    @test energy_error(r[1].E, "-2.9") == Float64(ThreeBodyFC._tobig(r[1].E) - parse(BigFloat, "-2.9"))
    @test_logs (:warn, r"16 digits") match_mode=:any run_fc(sys, ExponentSets([1.55], [1.55], [0.0]); stages=1:1, rule=rule,
                                                         symmetry=Exchange(+1), io=devnull, reference=-2.9)
    rp = run_fc(sys, ExponentSets([1.55], [1.55], [0.0]); stages=2:2, rule=rule, symmetry=Exchange(+1), io=devnull, progress=0.01)
    @test abs(rp[end].E - r[2].E) < 1e-50
    @test_throws ArgumentError run_fc(sys, ExponentSets([1.5], [1.5], [-1.6]); stages=1:1, rule=rule, io=devnull)
    @test hermiticity(sys, ExponentSets([1.4], [0.9], [0.2]); logvar=LogVariable(0.37; split=true)) < 1e-58
    @test default_symmetry(sys) isa Exchange && default_exponents(sys).α == fill(2.0, 2) && default_exponents(sys).β == [2.0, 0.5]
    @test default_symmetry(ThreeBody(("1", "2", "Inf"), coulomb(-1, -1, 2))) isa NoSymmetry
    rd = run_fc(sys; stages=1:1, io=devnull)
    @test count_basis(sys; stages=1:1, io=devnull)[1].M == rd[1].M
    @test rd[1].E < -2.89
    @test startswith(sprint(show, r[1]), "StageResult(n=1, M=") && occursin("solved", sprint(show, MIME"text/plain"(), r)) && occursin("ΔE", sprint(show, MIME"text/plain"(), r))
    @test_throws ArgumentError count_basis(sys, es; stages=1:1, rule=rule, logvar=LogVariable(1), io=devnull)
    a = run_fc(sys; stages=2:2, sets=:simple, io=devnull); b = run_fc(sys; stages=2:2, sets=:simple, io=devnull, drop_exact=false, solver=PivotedSubset())
    @test a[1].nexact == 2 == b[1].solution.ndropped && a[1].solution.method == :cholesky && a[1].Msolved == b[1].Msolved
    @test abs(a[1].E - b[1].E) < 1e-55
    @test_logs (:warn, r"working precision") match_mode=:any run_fc(sys; stages=1:2, sets=:simple, T=Float64, io=devnull)
end

@ts "new logarithmic form ln(s+βu) (LogVariable(split=true))" begin
    using ThreeBodyFC: element_split!
    for β in (1.0, 0.37)
        c0 = IntegralContext(T, KernelQuadrature(), LogVariable(β))
        c1 = IntegralContext(T, KernelQuadrature(), LogVariable(β; split=true))
        e0 = ElementCache{T}(); e1 = ElementCache{T}()
        for (A, B, C) in ((1, 1, 1), (5, 1, 4)), (a, c) in ((4.4, 0.0), (3.0, 0.7)), R in 0:2, J in 0:2
            x = element_split!(e1, c1, A, B, C, 0, R, J, a, a, c)
            y = element!(e0, c0, A, B, C, -R, J, a, a, c)
            @test abs(x - y) <= 1e-55 * abs(y)
        end
    end
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    rule = FCRule(collect=:st, gcoef=["1/2", "1"], dedup=false)
    old = Dict(1 => ("1.475", "-2.9035368129845081753397218458810096020875379078796197226321"),
               2 => ("1.627", "-2.9037240073207848533297054592437102398122774635446758591651"),
               3 => ("1.679", "-2.9037243750941475527692353426463487689574712752928418695738"))
    Esplit(α, n) = run_fc(sys, ExponentSets([α], [α], [0.0]); stages=n:n, rule=rule,
                          logvar=LogVariable(1.0; split=true), symmetry=Exchange(+1), io=devnull)[end]
    big_(x) = BigFloat(ThreeBodyFC._tobig(x))
    for n in 1:3
        s, Eold = old[n]
        α = parse(Float64, s); h = 2.0^-20
        r = Esplit(α, n)
        @test r.Msolved == (10, 34, 77)[n]
        slope = (big_(Esplit(α + h, n).E) - big_(Esplit(α - h, n).E)) / 2h
        E10 = big_(r.E) + slope * (parse(BigFloat, s) - BigFloat(α))
        @test abs(E10 - parse(BigFloat, Eold)) < 1e-30
    end
    let sys = ThreeBody(("1", "1", "1"), coulomb(-1, -1, 1)), β = 0.37, es = ExponentSets([0.6], [0.6], [0.3])
        lvs = (LogVariable(β), LogVariable(β; split=true))
        HS(lv, basis; kw...) = assemble(HamiltonianData(sys, lv, T), IntegralContext(T, KernelQuadrature(), lv),
                                        copy(es), basis; kw...)
        b0 = Key[(A, B, C, 0, j, 1, 0) for A in 0:2 for B in 0:2 for C in 0:2 for j in 0:1 if A + B + C <= 3]
        (H0, S0), (H1, S1) = HS(lvs[1], b0), HS(lvs[2], b0)
        @test maximum(abs.(H0 - H1)) < 1e-58 * maximum(abs.(H0)) && maximum(abs.(S0 - S1)) < 1e-58 * maximum(abs.(S0))
        b1 = Key[(A, B, C, d, j, 1, 0) for A in 0:2 for B in 0:2 for C in 0:2 for d in -1:2 for j in 0:1
                 if A + B + C <= 3 && A + B + C + d >= 0]
        M = length(b1)
        H = vcat(HS(lvs[2], b1; rows=1:M-1)[1], HS(lvs[2], b1; rows=M:M)[1])
        @test maximum(abs.(H - transpose(H))) < 1e-58 * maximum(abs.(H))
    end
    o = optimize_alpha(sys, 1; bracket=(1.4, 1.55), rule=rule, logvar=LogVariable(1.0; split=true),
                       symmetry=Exchange(+1), io=devnull)
    @test round(o.α; digits=3) == 1.475 && o.E < parse(BigFloat, "-2.90353681228153")
    o2 = optimize_exponents(sys, 1, [1.5]; make_es=x -> ExponentSets([x[1]], [x[1]], [0.0]), tol=1e-5, io=devnull,
                            rule=rule, logvar=LogVariable(1.0; split=true), symmetry=Exchange(+1))
    @test abs(o2.x[1] - o.α) < 2e-4 && abs(o2.E - o.E) < 1e-11
    o3 = optimize_exponents(sys, 1, [1.5, 1.0]; make_es=x -> (ExponentSets([x[1]], [x[1]], [0.0]), (; logvar=LogVariable(x[2]; split=true))),
                            feasible=x -> x[2] <= 3, rule=rule, symmetry=Exchange(+1), io=devnull)
    @test o3.E < o.E + 1e-11 && all(e -> e[1][2] <= 3, o3.evals)
    @test NewLog() == LogVariable(1.0; split=true) && NewLog(0.5).βσ == 0.5
    a = run_fc(sys, ExponentSets([1.6], [1.6], [0.0]); stages=2:2, rule=rule, symmetry=Exchange(+1), io=devnull)
    b = run_fc(sys, ExponentSets([1.6], [1.6], [0.0]); stages=2:2, rule=rule, logvar=LogVariable(0.0; split=true),
               symmetry=Exchange(+1), io=devnull)
    @test abs(a[end].E - b[end].E) < 1e-55
    let c0 = IntegralContext(T, KernelQuadrature(), LogVariable(0.37)),
        c1 = IntegralContext(T, KernelQuadrature(), LogVariable(0.37; split=true))
        e0 = ElementCache{T}(); e1 = ElementCache{T}()
        for (A, B, C) in ((1, 1, 1), (5, 1, 4)), (a, b, c) in ((1.4, 0.6, 0.0), (1.2, 0.8, 0.3), (2.0, 0.25, 0.0), (5.0, 0.25, 0.0)), R in 0:2, J in 0:2
            x = element_split!(e1, c1, A, B, C, 0, R, J, a, b, c)
            y = element!(e0, c0, A, B, C, -R, J, a, b, c)
            @test abs(x - y) <= 1e-55 * abs(y)
        end
    end
    let c0 = IntegralContext(T, KernelQuadrature(), LogVariable(1.0)), c1 = IntegralContext(T, KernelQuadrature(), NewLog())
        e0 = ElementCache{T}(); e1 = ElementCache{T}()
        for (a, b, c) in ((1.8652, 2.0, -1.8339), (1.8652, 1.8652, -1.8339), (0.0156, 0.0156, 2.0), (0.0156, 0.03, 2.0)),
            (A, B, C) in ((0, 0, 0), (5, 1, 4)), R in 0:2, J in 0:1
            x = element_split!(e1, c1, A, B, C, 0, R, J, a, b, c)
            y = element!(e0, c0, A, B, C, -R, J, a, b, c)
            @test abs(x - y) <= 1e-55 * abs(y)
        end
        @test ThreeBodyFC._split_nodes(2 * 0.9325962066650391, 2.0, -2 * 0.9325942993164062, 80, 63.0) > 4096
        @test ThreeBodyFC._split_nodes(2 * 0.9325962066650391, 2.0, -2 * 0.4662971496582031, 80, 63.0) <= 128
        @test ThreeBodyFC._split_nodes(804.0, 2.0, -1.6, 80, 63.0) <= 4096
    end
    let I = ThreeBodyFC.Integrals
        vals(stu) = (I._STU_PATH[] = stu; e = ElementCache{T}(); c1 = IntegralContext(T, KernelQuadrature(), NewLog());
                     v = [element_split!(e, c1, A, B, C, D, R, J, 3.8, 3.8, 0.0) for (A, B) in ((3, 2), (20, 20), (40, 0), (30, 12))
                          for C in (0, 9) for D in (-1, 2) for R in 0:2 for J in 0:2]; I._STU_PATH[] = true; v)
        x = vals(true); y = vals(false)
        @test maximum(abs.((x .- y) ./ y)) < 1e-58
    end
    es2 = ExponentSets([1.9, 1.1], [1.1, 1.9], [0.0, 0.0])
    a = run_fc(sys, es2; stages=2:2, rule=rule, symmetry=Exchange(+1), io=devnull)
    b = run_fc(sys, es2; stages=2:2, rule=rule, logvar=LogVariable(0.0; split=true), symmetry=Exchange(+1), io=devnull)
    @test abs(a[end].E - b[end].E) < 1e-55
    let sys = ThreeBody(("1", "1", "1"), coulomb(-1, -1, 1)), lv = LogVariable(0.37; split=true)
        b1 = Key[(A, B, C, d, j, 1, 0) for A in 0:1 for B in 0:1 for C in 0:1 for d in -1:1 for j in 0:1 if A + B + C + d >= 0]
        M = length(b1)
        HS(rows) = assemble(HamiltonianData(sys, lv, T), IntegralContext(T, KernelQuadrature(), lv),
                            ExponentSets([0.9], [0.4], [0.2]), b1; rows=rows)[1]
        H = vcat(HS(1:M-1), HS(M:M))
        @test maximum(abs.(H - transpose(H))) < 1e-58 * maximum(abs.(H))
    end
    let μ = 0.125, lv = LogVariable(0.37; split=true)
        sys = ThreeBody(("1", "1", "Inf"), [ExpTerm("-2", (-1, 0, 0), (μ, 0, 0)), ExpTerm("-2", (0, -1, 0), (0, μ, 0)),
                                            ExpTerm("1", (0, 0, -1), (0, 0, μ))])
        b1 = Key[(A, B, C, d, j, 1, 0) for A in 0:1 for B in 0:1 for C in 0:1 for d in -1:1 for j in 0:1 if A + B + C + d >= 0]
        M = length(b1)
        HS(rows) = assemble(HamiltonianData(sys, lv, T), IntegralContext(T, KernelQuadrature(), lv),
                            ExponentSets([2.0], [1.5], [0.25]), b1; rows=rows)[1]
        H = vcat(HS(1:M-1), HS(M:M))
        @test maximum(abs.(H - transpose(H))) < 1e-58 * maximum(abs.(H))
    end
end

@ts "kernel quadrature (BigFloat step, range, refinement) and kernel prefetch" begin
    setprecision(BigFloat, 256) do
        e = KernelQuadrature(BigFloat)
        e50 = KernelQuadrature(BigFloat; h=2π^2 / (256log(2) + 50))
        ref = KernelQuadrature(BigFloat; h=e.h / 8, slo=e.slo - 60, shi=e.shi + 60, cut=e.cut + 100, maxlevel=0)
        for (κ, Nu, Nv, Nw) in ((0, 1, 1, 1), (0, 0, 2, 0), (5, 2, 3, 4), (1, 15, 15, 10), (20, 8, 9, 10)),
            (ρu, ρv, ρw) in ((1.0, 1.0, 2.0), (0.3, 402.6, 402.1))
            a = (BigFloat(ρu), BigFloat(ρv), BigFloat(ρw), big"2.0")
            r = ThreeBodyFC.kernels(ref, BigFloat, κ, Nu, Nv, Nw, a...)
            for eng in (e, e50)
                k = ThreeBodyFC.kernels(eng, BigFloat, κ, Nu, Nv, Nw, a...)
                @test all(abs(k[j] - r[j]) <= 1000 * eps(BigFloat) * (abs(r[j]) + r[1]) for j in 1:3)
            end
        end
        @test e50.nrefined[] > 0
    end
    setprecision(BigFloat, 320) do                # tables and sums of the types other than BigFloat (WideFloats, eight nodes at a time)
        ref = KernelQuadrature(BigFloat); big_ = ThreeBodyFC._tobig
        for (Q, tol) in ((Float64x4, 1e-61), (Float64x3, 1e-45), (Float64x2, 1e-29))
            eng = KernelQuadrature(Q)
            for (κ, Nu, Nv, Nw) in ((0, 1, 1, 1), (0, 0, 2, 0), (5, 2, 3, 4), (1, 15, 15, 10), (20, 8, 9, 10)), cu in (1.0, 0.75)
                a = (0.3, 402.6, 402.1, 2.0, cu)
                k = ThreeBodyFC.kernels(eng, Q, κ, Nu, Nv, Nw, Q.(a)...)
                r = ThreeBodyFC.kernels(ref, BigFloat, κ, Nu, Nv, Nw, BigFloat.(a)...)
                @test all(abs(big_(k[j]) - r[j]) <= tol * (abs(r[j]) + r[1]) for j in 1:3)
            end
        end
        # the integer sums of a kernel against the same nodes summed in BigFloat, also with few groups and with the peak outside
        I = ThreeBodyFC.Integrals; tb = I._kq_table(KernelQuadrature(), 1.0, 2.0, 3.0, 1.0)
        for (k1, Nu, Nv, Nw) in ((3, 2, 3, 4), (1, 9, 8, 7), (20, 10, 9, 9)), n in (0, 1, 15, 16, 17, 60)
            Emax, _, _, jc = I._kq_range(tb, k1, Nu, Nv, Nw, 170.0); g1 = cld(jc, 8) - n ÷ 3; g2 = g1 + n
            r = 8g1-7:8g2; s = [big_(tb.s[i]) for i in r]; f = [exp(k1 * x) / ((1 + exp(x))^Nu * (2 + exp(x))^Nv * (3 + exp(x))^Nw) for x in s]
            ref = (sum(f), sum(f .* s), sum(f .* s .^ 2), sum(f[2:2:end])); v = I._kq_sum(tb, k1, Nu, Nv, Nw, Emax, 8g1 - 3, 8g2 - 3, jc)
            @test all(abs(BigFloat(v[j]) - ref[j]) <= 1e-70 * ref[1] * (1 + maximum(abs, s))^2 for j in 1:4)
        end
    end
    setprecision(BigFloat, 256) do
        c1 = IntegralContext(BigFloat, KernelQuadrature(BigFloat); βσ=0.3, nmax=40)
        c2 = IntegralContext(BigFloat, KernelQuadrature(BigFloat); βσ=0.3, nmax=40)
        @test all(begin
                      v = ThreeBodyFC.elements_upto!(ElementCache{BigFloat}(), c1, A, B, 0, D, 2, 1.3, 0.7, 0.2)
                      all(v[J+1] == element!(ElementCache{BigFloat}(), c2, A, B, 0, D, J, 1.3, 0.7, 0.2) for J in 0:2)
                  end for A in 0:1, B in 0:1, D in (-2, 1))
    end
    for bits in (256, 500)                        # BigFloat: together per table and one at a time, against a rule with more bits
        B = BigFloat; I = ThreeBodyFC.Integrals; ρ = (0.3, 7.5, 402.1)
        Ns = [(κ, Nu, Nv, Nw) for κ in (0, 3) for Nu in (0, 2, 7) for Nv in (0, 3) for Nw in (0, 5) if Nu + Nv + Nw > κ + 1]
        r = setprecision(() -> [ThreeBodyFC.kernels(KernelQuadrature(B), B, N..., B.(ρ)..., B(2), B(0.75)) for N in Ns], B, bits + 100)
        setprecision(B, bits) do
            e = KernelQuadrature(B); st = IntegralContext(B, e, LogVariable()).store
            items = [((N..., reinterpret.(Int, ρ)...), (N..., B.(ρ)...)) for N in Ns]
            redo = I._kernels_batch!(st, e, items, B(2), 3, 0, B(0.75))
            @test length(redo) < length(items)
            got = Dict(kv for sh in st.shards for kv in sh)
            for (i, N) in enumerate(Ns)
                k = ThreeBodyFC.kernels(e, B, N..., B.(ρ)..., B(2), B(0.75))
                @test all(abs(k[j] - r[i][j]) <= 8 * eps(B) * (abs(r[i][j]) + r[i][1]) for j in 1:3)
                @test get(got, items[i][1], k) == k
            end
        end
    end
    let W = Wide256, I = ThreeBodyFC.Integrals, e = KernelQuadrature(W), ρ = (W(2.5), W(1.75), W(2.25))      # any number of tasks: the same bits
        items = [((N..., 1, 2, 3), (N..., ρ...)) for N in [(κ, Nu, Nv, Nw) for κ in 0:5:20 for Nu in 1:4:21 for Nv in 1:5:21 for Nw in (1, 12)]]
        for q in (0, 4)
            all_ = map((1, 3, 8)) do nt
                st = I.SharedStore{NTuple{7,Int},NTuple{3,W}}(); redo = I._kernels_batch!(st, e, items, W(2), nt, q, W(0.75))
                sort(redo), Dict(kv for sh in st.shards for kv in sh)
            end
            @test all_[1] == all_[2] == all_[3] && length(all_[1][1]) + length(all_[1][2]) == length(items)
            tb = I._kq_table(e, ρ..., W(2), q, W(0.75))
            @test all(all_[1][2]) do ((κ, Nu, Nv, Nw, _...), v)
                v == I._kq_accept(e, W, q, Nu, Nv, Nw, I._kq_sum(tb, κ + 1, Nu, Nv, Nw, I._kq_range(tb, κ + 1, Nu, Nv, Nw, e.cut)...)...)
            end
        end
    end
    let I = ThreeBodyFC.Integrals
        for (T, bits) in ((Wide256, 256), (Float64x4, 256), (BigFloat, 300)); setprecision(BigFloat, bits) do     # the tables of constants: the numbers one by one
            n = 60; fact, invΓ, ψ, ψ1, lnfact, binom = I._integer_tables(T, n)
            @test all(isequal(fact[k+1], I.factT(T, k)) for k in 0:n) && all(isequal(binom[m+1, k+1], k <= m ? T(binomial(BigInt(m), BigInt(k))) : zero(T)) for m in 0:n, k in 0:n)
            @test all(isequal(invΓ[R], I.gamma_inv(T, R)) && isequal(ψ[R], I.digamma_int(T, R)) && isequal(ψ1[R], I.trigamma_int(T, R)) for R in 1:n)
            @test all(abs(lnfact[k+1] - T(I._big(() -> log(BigFloat(factorial(BigInt(k))))))) <= 2 * eps(T) * lnfact[k+1] for k in 0:n)
            T === BigFloat && @test all(x -> all(y -> precision(y) == bits, x), (fact, invΓ, ψ, ψ1, lnfact, binom))
        end; end
        # a variable assigned twice and used in a closure, or a type as an argument, boxes every number in the inner loops
        for f in (I.elements_by_sets, I._prefetch_table!, I._kernels_batch!, I._kq_block!, I._element_sums), m in methods(f)
            @test !any(x -> occursin("Core.Box", string(x)), Base.uncompressed_ast(m).code)
        end
        T = Wide256; W = eltype(I._kq_vector(T)); X = I.WideVec{I.digits_of(I._kq_vector(T))}; M = I._Monomials{T,W}
        @test isconcretetype(only(Base.return_types(I._element_sums, (IntegralContext{T,KernelQuadrature{T}}, typeof(I._eight), M, M, NTuple{3,Vector{X}}, typeof((n, P, Q, R) -> (zero(X), zero(X), zero(X))), Int, Int, Int, Int, Int))))
    end
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); lv = LogVariable()
    hd = HamiltonianData(sys, lv, T); es = ExponentSets([1.8, 1.8], [1.8, 0.45], [0.0, 0.0])
    basis = Key[(A, B, C, 0, j, k, 0) for A in 0:1, B in 0:1, C in 0:1, j in 0:1, k in 1:2][:]
    H1, S1 = assemble(hd, IntegralContext(T, KernelQuadrature(), lv), es, basis; ntasks=3, prefetch=false)
    H2, S2 = assemble(hd, IntegralContext(T, KernelQuadrature(), lv), es, basis; ntasks=3, prefetch=true)
    @test H1 == H2 && S1 == S2
    cs = IntegralContext(T, KernelQuadrature(), lv; kernel_cap=50)
    H5, S5 = assemble(hd, cs, es, basis; ntasks=3, prefetch=true)
    @test H5 == H2 && S5 == S2 && sum(sum, cs.tables.has) > 50
    H6, S6 = assemble(hd, cs, es, basis; ntasks=3, prefetch=true)
    @test H6 == H2 && S6 == S2
    setprecision(BigFloat, 256) do
        hb = HamiltonianData(sys, lv, BigFloat)
        H3, S3 = assemble(hb, IntegralContext(BigFloat, KernelQuadrature(BigFloat), lv), es, basis; ntasks=3, prefetch=false)
        H4, S4 = assemble(hb, IntegralContext(BigFloat, KernelQuadrature(BigFloat), lv), es, basis; ntasks=3, prefetch=true)
        @test H3 == H4 && S3 == S4
    end
end

@ts "assembly and solve with packed BigFloat (SymPacked)" begin
    setprecision(BigFloat, 256) do
        U = BigFloat
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); lv = LogVariable()
        hd = HamiltonianData(sys, lv, U); es = ExponentSets([1.8, 1.8], [1.8, 0.45], [0.0, 0.0])
        basis = Key[(A, B, C, 0, j, k, 0) for A in 0:1, B in 0:1, C in 0:1, j in 0:1, k in 1:2][:]
        H1, S1 = assemble(hd, IntegralContext(U, KernelQuadrature(U), lv), es, basis; ntasks=3)
        H2, S2 = assemble(hd, IntegralContext(U, KernelQuadrature(U), lv), es, basis; ntasks=3, packed=true)
        @test H2 isa ThreeBodyFC.SymPacked && H1 == H2 && S1 == S2
        od = mktempdir()
        r1 = run_fc(sys, es; T=U, stages=1:2, packed=false, io=devnull)
        r2 = run_fc(sys, es; T=U, stages=1:2, packed=true, outdir=od, io=devnull)
        r3 = run_fc(sys, es; T=U, stages=1:2, packed=true, outdir=od, io=devnull)
        @test all(abs(a.E - b.E) < 1e-60 for (a, b) in zip(r1, r2))
        @test all(a.E == b.E for (a, b) in zip(r2, r3))
        @test all(r.solution.residual < 1e-60 for r in r2)
    end
end

@ts "exchange symmetrization in packed storage (from representative rows only)" begin
    setprecision(BigFloat, 256) do
        U = BigFloat
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 1)); lv = LogVariable()
        hd = HamiltonianData(sys, lv, U)
        es = ExponentSets([1.0, 0.25], [0.25, 1.0], [0.0, 0.0])
        basis = Key[(A, B, C, 0, j, k, 0) for A in 0:1, B in 0:1, C in 0:1, j in 0:1, k in 1:2][:]
        for sg in (+1, -1)
            ctx() = IntegralContext(U, KernelQuadrature(U), lv)
            H1, S1, C1 = ThreeBodyFC.assemble_projected(Exchange(sg), hd, ctx(), es, basis; ntasks=3)
            H2, S2, C2 = ThreeBodyFC.assemble_projected(Exchange(sg), hd, ctx(), es, basis; ntasks=3, packed=true)
            @test H2 isa ThreeBodyFC.SymPacked && size(H2, 1) == size(H1, 1)
            @test maximum(abs, Matrix(S2) - S1) < 1e-68 && maximum(abs, Matrix(H2) - H1) < 1e-68
            x = U.(1:size(H1, 1))
            @test C2 * x == Matrix(C2) * x && C1 * x == C2 * x
        end
        od = mktempdir()
        r1 = run_fc(sys, es; T=U, stages=1:2, symmetry=Exchange(+1), packed=false, io=devnull)
        r2 = run_fc(sys, es; T=U, stages=1:2, symmetry=Exchange(+1), packed=true, outdir=od, io=devnull)
        r3 = run_fc(sys, es; T=U, stages=1:2, symmetry=Exchange(+1), packed=true, outdir=od, io=devnull)
        @test all(abs(a.E - b.E) < 1e-60 for (a, b) in zip(r1, r2))
        @test all(a.E == b.E for (a, b) in zip(r2, r3))
        wf = load_wavefunction(od, 2)
        @test length(wf.c) == length(wf.basis)
    end
end

@ts "normalization while filling (dscale) agrees with diagonal_normalize" begin
    setprecision(BigFloat, 256) do
        U = BigFloat
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 1)); lv = LogVariable()
        hd = HamiltonianData(sys, lv, U)
        es = ExponentSets([1.0, 0.25], [0.25, 1.0], [0.0, 0.0])
        basis = Key[(A, B, C, 0, j, k, 0) for A in 0:1, B in 0:1, C in 0:1, j in 0:1, k in 1:2][:]
        ctx() = IntegralContext(U, KernelQuadrature(U), lv)
        for sym in (NoSymmetry(), Exchange(+1), Exchange(-1))
            H1, S1, _ = ThreeBodyFC.assemble_projected(sym, hd, ctx(), es, basis; ntasks=3, packed=true)
            H1, S1, D1 = ThreeBodyFC.diagonal_normalize(H1, S1)
            d = Ref{Any}(nothing)
            H2, S2, _ = ThreeBodyFC.assemble_projected(sym, hd, ctx(), es, basis; ntasks=3, packed=true, dscale=d)
            far(x, y) = maximum(abs, x - y) / maximum(abs, y)
            @test far(d[], D1) < 1e-75 && far(Matrix(H2), Matrix(H1)) < 1e-75 && far(Matrix(S2), Matrix(S1)) < 1e-75
        end
        d = Ref{Any}(nothing)
        _, S3, _ = ThreeBodyFC.assemble_projected(Exchange(+1), hd, ctx(), es, basis; ntasks=3, dscale=d)      # dense
        @test S3 isa Matrix && all(i -> abs(S3[i, i] - 1) < 1e-75, axes(S3, 1))
        r1 = run_fc(sys, es; T=U, stages=1:2, symmetry=Exchange(+1), packed=true, outdir=mktempdir(), io=devnull)
        r2 = run_fc(sys, es; T=U, stages=1:2, symmetry=Exchange(+1), packed=true, io=devnull)
        @test all(abs(a.E - b.E) < 1e-70 for (a, b) in zip(r1, r2))
    end
end

@ts "excited states (nstates)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0, 2.0, 1.0, 0.5], [2.0, 1.0, 0.5, 2.0, 2.0], zeros(5))
    r = run_fc(sys, es; stages=1:4, symmetry=Exchange(+1), nstates=2, io=devnull)
    @test fmt(r[end].states[2].E, 21) == "-2.145974045715965759824" && r[end].states[2].method === :cholesky_lift
    t = run_fc(sys, es; stages=4:4, symmetry=Exchange(-1), io=devnull)
    @test fmt(t[end].E, 21) == "-2.175229378157015767725"
    setprecision(BigFloat, 256) do
        kw = (; stages=1:3, symmetry=Exchange(+1), nstates=3, T=BigFloat, io=devnull,
              reference=["-2.90372437703411959831115924519440444669690537", "-2.14597404605441741580502897546192", nothing])
        a = run_fc(sys, es; packed=true, kw...)
        b = run_fc(sys, es; solver=CanonicalCut(), kw...)
        @test all(abs(x.E - y.E) < 1e-55 for (x, y) in zip(a[end].states, b[end].states))
        @test a[end].states[3].method === :cholesky_lift && length(a[end].errors) == 3 && isnan(a[end].errors[3])
        @test abs(a[end].errors[2] - Float64(a[end].states[2].E - parse(BigFloat, "-2.14597404605441741580502897546192"))) < 1e-30
    end
end

@ts "automatic exponent sets (auto_exponents), thresholds, error estimates" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    @test thresholds(he).E == -2.0 && thresholds(ThreeBody(("1", "1", "1"), coulomb(-1, -1, 1))).E == -0.25
    @test isinf(thresholds(ThreeBody(("5", "5", "1"), [PowerTerm("-1", (-1, 0, 0)), PowerTerm("1/10", (1, 0, 0)),
                                                     PowerTerm("-1", (0, -1, 0)), PowerTerm("1/10", (0, 1, 0))])).E)
    @test pair_scales(he)[1:2] == (2.0, 2.0) && isnan(pair_scales(he)[3])
    @test ThreeBodyFC.tail_estimate(1e-3, 1e-2) ≈ 1e-3 * 0.1 / 0.9
    @test isnan(ThreeBodyFC.tail_estimate(1e-2, 1e-3))
    r = run_fc(he, ExponentSets([2.0], [2.0], [0.0]); stages=1:4, symmetry=Exchange(+1), io=devnull)
    @test isnan(r[2].estimates[1]) && 0.3 < r[4].estimates[1] / Float64(r[4].E - parse(BigFloat, "-2.903724377034119598311")) < 3
    @test all(x -> x.bound[1], r)
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 1))
    a = auto_exponents(sys; n=2, maxsets=3, io=devnull)
    h = a.history
    @test a.es.α[1] == 1.0 && a.es.β[1] == 1.0 && length(a.es.α) >= 2
    @test all(x -> x.chosen === nothing || x.gain > x.stage_gain, h)
    Es = [x.Es[1] for x in h if x.chosen !== nothing]
    @test issorted(Es; rev=true)
    @test all(x -> !isempty(x.ranking) && issorted([r.gain for r in x.ranking]; rev=true), h)
    @test all(x -> !(x.chosen isa Vector) || x.ranking[1].cand == x.chosen, h)
    last_ = h[findlast(x -> x.chosen !== nothing, h)]
    E = run_fc(sys, ExponentSets(getindex.(last_.sets, 1), getindex.(last_.sets, 2), getindex.(last_.sets, 3));
               stages=2:2, symmetry=Exchange(+1), io=devnull)[end].E
    @test Float64(E) == last_.Es[1]
end

@ts "expectation values (expectation)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d = mktempdir()
        run_fc(he, ExponentSets([2.0, 1.0], [1.0, 1.0], [0.0, 0.0]); stages=1:4, symmetry=Exchange(+1), outdir=d, io=devnull)
        wf = load_wavefunction(d, 4)
        v = expectation(he, wf, [TotalEnergy(), KineticEnergy(), PotentialEnergy(), DistancePower(0, 0, -1), DistancePower(1, 0, 0)])
        @test abs(v[1] - wf.E) < 1e-40
        @test abs(v[2] + v[3] - v[1]) < 1e-60
        @test abs(v[3] / v[1] - 2) < 1e-9
        @test abs(v[4] - parse(BigFloat, "0.945818448800")) < 1e-6 && abs(v[5] - parse(BigFloat, "0.929472294874")) < 1e-6
        @test_throws ArgumentError DistancePower(-2, 0, 0)
        w = expectation(he, wf, [Delta(1, 3), Delta(2, 3), Cusp(1, 3), Cusp(1, 2)])
        @test abs(w[1] - parse(BigFloat, "1.8104293185")) < 1e-6 && abs(w[1] - w[2]) < 1e-40
        @test abs(w[3] + 2) < 1e-4 && abs(w[4] - 0.5) < 1e-2
        q = variance(he, wf; N=40)
        @test abs(q.σ2 / parse(BigFloat, "1.2675992952e-6") - 1) < 1e-4 && abs(q.dE) < 1e-9
        @test temple(q.E, q.σ2, parse(BigFloat, "-2.14597404605")) < parse(BigFloat, "-2.903724377034")
        P = distribution(he, wf, (1, 2), [1e-4]; N=40)
        δ12, ν12 = expectation(he, wf, [Delta(1, 2), Cusp(1, 2)])
        @test abs(P[1] / (4 * BigFloat(π) * big"1e-8") / (δ12 * (1 + 2ν12 * big"1e-4")) - 1) < 1e-7
        d2 = mktempdir()
        run_fc(he, ExponentSets([2.0], [2.0], [0.0]); stages=1:4, symmetry=Exchange(+1), outdir=d2, io=devnull, logvar=NewLog(), T=BigFloat)
        ws = load_wavefunction(d2, 4)
        u = expectation(he, ws, [TotalEnergy(), Delta(1, 3), Cusp(1, 3)]; logvar=NewLog())
        Ps = distribution(he, ws, (1, 3), [1e-4]; logvar=NewLog(), N=40)
        @test abs(u[1] - ws.E) < 1e-40 && abs(u[2] - parse(BigFloat, "1.8104293185")) < 1e-4
        @test abs(Ps[1] / (4 * BigFloat(π) * big"1e-8") / (u[2] * (1 + 2u[3] * big"1e-4")) - 1) < 1e-6
    end
end

@ts "angular weights for L ≥ 1 (Angular.angular_weight)" begin
    W = ThreeBodyFC.Angular.angular_weight
    @test W(1, 0, 0) == [((0, 2, 0), 2 // 1)] && W(1, 1, 1) == [((2, 0, 0), 2 // 1)]
    @test Set(W(1, 0, 1)) == Set([((2, 0, 0), 1 // 1), ((0, 2, 0), 1 // 1), ((0, 0, 2), -1 // 1)])
    for L in 1:4, a in 0:L, c in 0:L
        @test Set(((q, p, s), w) for ((p, q, s), w) in W(L, a, c)) == Set(W(L, L - a, L - c)) && W(L, a, c) == W(L, c, a)
    end
end

# Direct reference for the two functions tested: lowers the six-variable polynomials 2L times (slow for large L)
module AngularReference
using ThreeBodyFC.Angular: P, upow, vpoly, mul, lminus, deriv, plus!, scale, conjp, _frame_reduce
multiplet(L, a, p) = (T = [p == 0 ? upow(a, L - a) : mul(vpoly(), upow(a, L - 1 - a))]; for _ in 1:2L; push!(T, lminus(T[end])); end; T)
norm2(L, M) = prod(big(L + Mp) * (L - Mp + 1) for Mp in M+1:L; init=big(1))      # squared normalization of the lowering operator
function weight(L, a, c, p)
    Ta, Tc = multiplet(L, a, p), multiplet(L, c, p); W = P()
    for (k, M) in enumerate(L:-1:-L); plus!(W, scale(mul(conjp(Ta[k]), Tc[k]), 1 // norm2(L, M))); end
    _frame_reduce(W)
end
function component_fields(L, a, p)
    frame(q) = sort!([((m[3], m[4], m[6]), c) for (m, c) in q if m[1] == 0 && m[2] == 0 && m[5] == 0])
    map(zip(multiplet(L, a, p), L:-1:-L)) do (t, M)
        g = [deriv(t, i) for i in 1:6]
        lap(i, j) = plus!(plus!(deriv(g[i], j), deriv(g[i+1], j + 1)), deriv(g[i+2], j + 2))
        (1 // norm2(L, M), [frame(q) for q in (t, g..., lap(1, 1), lap(4, 4), lap(1, 4))])
    end
end
end

@ts "angular weights and fields equal the direct lowering of the six-variable polynomials" begin
    A = ThreeBodyFC.Angular; R = AngularReference
    for L in 1:3, p in 0:1, a in 0:L-p
        @test A.component_fields(L, a; unnatural=p == 1) == R.component_fields(L, a, p)
        for c in 0:L-p; @test A.weight(L, a, c, p) == R.weight(L, a, c, p); end
    end
end

@ts "decimal and fractional charges" begin
    @test [t.c for t in coulomb("1.5", "-1/2", 2)] == ["3", "-1", "-3/4"]
    @test run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, "2.0")); stages=1:1, io=devnull)[1].E == run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); stages=1:1, io=devnull)[1].E
end

@ts "run_fc for L ≥ 1 (He 2³P, 2¹P, infinite nuclear mass)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([2.0, 0.5, 2.0], [0.5, 2.0, 2.0], [0.0, 0.0, 0.0])
        kw = (stages=1:2, L=1, io=devnull, T=BigFloat, auto_precision=false)
        t = run_fc(he, es; symmetry=Exchange(-1), kw...)
        s = run_fc(he, es; symmetry=Exchange(+1), kw...)
        u = run_fc(he, es; symmetry=NoSymmetry(), kw...)
        @test [x.Msolved for x in t] == [30, 122] && abs(t[end].E - big"-2.133163785649") < 1e-11
        @test [x.Msolved for x in s] == [30, 122] && abs(s[end].E - big"-2.123842488173") < 1e-11
        @test t[end].E > big"-2.133164190779" && s[end].E > big"-2.123843086498"
        @test [x.Msolved for x in u] == [60, 244] && abs(u[end].E - t[end].E) < 1e-30
    end
end

@ts "mirror pairs for L ≥ 1 by partial waves give the same E as the monomial path" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    @test ThreeBodyFC.Angular.angular_lmin(4, 0, 4) == 4 && ThreeBodyFC.Angular.angular_lmin(4, 1, 3) == 2
    @test [l for (l, _) in ThreeBodyFC.Angular.legendre_components(6, 1, 5)] == [4, 6]
    for (L, es, sym, lv, rl) in ((3, ExponentSets([2.0, 2.0], [0.25, 0.5], [0.0, 0.0]), Exchange(+1), LogVariable(), FCRule()),
                                 (2, ExponentSets([2.0, 2.0], [0.5, 1.0], [0.0, 0.0]), NoSymmetry(), LogVariable(), FCRule()))
        E = Dict{Bool,Any}()
        for pw in (false, true)
            ThreeBodyFC._PW_ENABLED[] = pw
            E[pw] = [x.E for x in run_fc(he, es; stages=1:2, L=L, symmetry=sym, logvar=lv, rule=rl, io=devnull)]
        end
        ThreeBodyFC._PW_ENABLED[] = true
        @test maximum(abs.(big.(E[true]) .- big.(E[false]))) < 1e-45
    end
end

@ts "coalescence expansion with non-binary exponents (exact κ)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([1.7, 1.7, 0.3], [1.7, 0.3, 1.7], [-0.1, -0.1, -0.1])
        d = mktempdir()
        run_fc(he, es; stages=3:3, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 3)
        e2 = ExponentSets(copy(wf.α), copy(wf.β), copy(wf.γ)); basis = ThreeBodyFC.Observables._key7.(wf.basis)
        terms, X = ThreeBodyFC.Observables._coalescence(basis, e2, permutedims(BigFloat.(wf.c)), 2, 0.0, false)
        r = big(3) // 7
        g = sum(X[1][1, u, 1] * r^p * log(r)^q * exp(-κ * r) for (u, (p, q, κ, _)) in enumerate(terms))
        direct = sum(BigFloat(wf.c[i]) * (t[2] == 0 ? r^t[1] * r^t[3] * r^t[4] * log(r)^t[5] * exp(-(BigFloat(e2.α[t[6]]) + BigFloat(e2.γ[t[6]])) * r) : big(0))
                     for (i, t) in enumerate(basis))
        @test abs(g / direct - 1) < 1e-60
    end
end

@ts "excited states from a few factorizations (solve_above)" begin
    # known eigenvalues, two close pairs among the lowest; S ≠ 1
    setprecision(BigFloat, 256) do
        for (T, oz, tol) in ((WideFloat{4}, 32, 1e-44), (BigFloat, 10^6, 1e-65))
            M = 90; e = T.([-3.0; -2.0; -2.0 + 1e-9; -1.0; -1.0 + 1e-6; -0.5; range(0.1, 40; length=M - 6)])
            A = T[(i == j ? 3 : 0) + cos(T(i * j)) / 2 for i in 1:M, j in 1:M]; C = inv(A)      # columns of C: the eigenvectors, S = AᵀA
            S = A' * A; S = (S + S') / 2; H = A' * ThreeBodyFC.Diagonal(e) * A; H = (H + H') / 2
            s = CholeskyInverseIteration(ozaki_min=oz); g = ThreeBodyFC.solve(s, H, S)
            sols = ThreeBodyFC.solve_above(s, H, S, g, 8)
            @test length(sols) == 8 && all(x -> x.converged, sols) && maximum(abs(sols[k].E - e[k]) for k in 1:8) < tol
            @test all(k -> maximum(abs, (c = C[:, k]; v = sols[k].c; v - c * (c' * (S * v)))) < 1e-25, 1:8)
            # a start vector without the second state: the last factorization shows that it is missing, and it is found from another vector
            sols = ThreeBodyFC.solve_above(s, H, S, g, 3; start=C[:, 3] + C[:, 4])
            @test [x.E for x in sols] ≈ e[1:3] rtol = tol
            sols = ThreeBodyFC.solve_above(s, H, S, g, M + 5)          # more states than functions: all M
            @test length(sols) == M && maximum(abs(sols[k].E - e[k]) for k in 1:M) < 100tol
        end
    end
end

@ts "contact densities and cusps with ln(r₁ + w₂ r₂)" begin
    # r₁ + r₂/4 is proportional to r₂ + 4 r₁: with the light particles exchanged and w₂ → 1/w₂ the functions span the same space
    ops = [Delta(1, 3), Delta(2, 3), Delta(1, 2), Cusp(1, 3), Cusp(2, 3), Cusp(1, 2)]
    function q(m, α, β, w2)
        d = mktempdir(); sys = ThreeBody((m..., "20"), coulomb(-1, -1, 2)); lv = LogVariable(0.0; w2=w2)
        r = run_fc(sys, ExponentSets(α, β, zeros(2)); stages=3:3, logvar=lv, rule=FCRule(dedup=false), outdir=d, io=devnull)
        r[1].E, expectation(sys, load_wavefunction(d, 3), ops; logvar=lv)
    end
    Ea, a = q(("3", "1"), [5.0, 5.0], [2.0, 1.0], 0.25); Eb, b = q(("1", "3"), [2.0, 1.0], [5.0, 5.0], 4.0)
    @test abs(Ea - Eb) < 1e-30 && all(abs.(a .- b[[2, 1, 3, 5, 4, 6]]) .< 1e-20 .* abs.(a))
    # He: the exact cusps are −2, −2, 1/2; ⟨δ(r₁₃)⟩ = 1.8104293, ⟨δ(r₁₂)⟩ = 0.1063454
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); d = mktempdir(); lv = LogVariable(0.0; w2=0.5)
    run_fc(he, ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3)); stages=4:4, logvar=lv, rule=FCRule(dedup=false), outdir=d, io=devnull)
    x = expectation(he, load_wavefunction(d, 4), ops; logvar=lv)
    @test abs(x[1] - 1.8104293) < 1e-5 && abs(x[2] - 1.8104293) < 1e-5 && abs(x[3] - 0.1063454) < 1e-4 &&
          all(abs.(x[4:6] .- [-2, -2, 0.5]) .< [1e-3, 1e-3, 5e-3])          # 1/2 converges slowly, as with w₂ = 1
end

@ts "saving excited-state wave functions (nstates, load_wavefunction(; state))" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([2.0, 2.0, 1.0, 0.5], [2.0, 1.0, 2.0, 2.0], zeros(4))
        d = mktempdir()
        r = run_fc(sys, es; stages=1:2, symmetry=Exchange(+1), nstates=3, io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        for k in 1:3
            wf = load_wavefunction(d, 2; state=k)
            @test wf.E == r[end].states[k].E && abs(expectation(sys, wf, [TotalEnergy()])[1] - wf.E) < 1e-45
        end
        @test_throws SystemError load_wavefunction(d, 2; state=4)
    end
end

@ts "integrals on the coalescence line" begin
    # f = Σ_t x_t r^p (ln r)^q e^{−κr − ηr²}: ∫ r² f² dr against closed forms, for a narrow peak (large r, large η) and for functions of very different size
    setprecision(BigFloat, 256) do
        v(ts, xs) = ThreeBodyFC.Observables._line_values(ts, [reshape(BigFloat.(xs), 1, :, 1)], [(0, 0, 0, big"1.0")])[1, 1]
        for (p, κ) in ((0, big"0.003"), (4, big"1.7"), (30, big"800.0"))
            @test abs(v([(p, 0, κ, big"0.0")], [1]) * (2κ)^(2p + 3) / factorial(big(2p + 2)) - 1) < 1e-60
        end
        a, b = big"0.01", big"900.0"          # (e^{−ar} + e^{−br})²
        @test abs(v([(0, 0, a, big"0.0"), (0, 0, b, big"0.0")], [1, 1]) / (2 / (2a)^3 + 4 / (a + b)^3 + 2 / (2b)^3) - 1) < 1e-60
        γE = BigFloat(Base.MathConstants.eulergamma); ψ3 = big"1.5" - γE          # ∫ r² ln² r e^{−2r} dr = Γ(3)/8 ((ψ(3) − ln 2)² + ψ′(3))
        @test abs(v([(0, 1, big"1.0", big"0.0")], [1]) / (((ψ3 - log(big(2)))^2 + big(π)^2 / 6 - big"1.25") / 4) - 1) < 1e-60
        @test abs(v([(0, 0, big"1.0", big"0.0"), (0, 0, big"1.0" + big"1e-30", big"0.0")], [1, -1])) < 1e-59          # nearly equal terms
        for (κ, η) in ((big"-68.75", big"4.5"), (big"0.0", big"0.8"), (big"27.0", big"0.05"))          # with M_N = ∫ r^N e^{−2κr − 2ηr²}: 4η M₄ = 3 M₂ − 2κ M₃
            m2, m4 = v([(0, 0, κ, η)], [1]), v([(1, 0, κ, η)], [1]); m3 = (v([(0, 0, κ, η), (1, 0, κ, η)], [1, 1]) - m2 - m4) / 2
            @test abs(4η * m4 - 3m2 + 2κ * m3) < 1e-55 * (3m2 + 2abs(κ) * m3)
        end
    end
end

@ts "two electrons that cannot meet (triplet)" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); d = mktempdir()
    run_fc(he, ExponentSets([2.0, 1.0], [1.0, 2.0], [0.0, 0.0]); stages=2:2, symmetry=Exchange(-1), io=devnull, outdir=d)
    δ, ν, δ13 = expectation(he, load_wavefunction(d, 2), [Delta(1, 2), Cusp(1, 2), Delta(1, 3)])
    @test iszero(δ) && isnan(ν) && δ13 > 1
end

@ts "δ with Gaussian bases and L ≥ 1 (H₂⁺, 1810.07929 Table II)" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1836.15267389", "1836.15267389", "1"), coulomb(1, 1, -1))
        es = binary_exponents(gaussian_r12(0.7519, 4.2305, 2.0))
        for (L, ref) in ((0, big"0.20673647629"), (1, big"0.20649132016"))
            d = mktempdir()
            run_fc(sys, es; stages=3:4, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0, dmin=-2), symmetry=Exchange(isodd(L) ? -1 : 1), L=L,
                   io=devnull, T=BigFloat, auto_precision=false, outdir=d)
            v = expectation(sys, load_wavefunction(d, 4), [Delta(1, 3), Delta(2, 3), Delta(1, 2)])
            @test abs(v[1] - ref) < 2e-6 && abs(v[1] - v[2]) < 1e-40 && abs(v[3]) < 1e-10
            ν = expectation(sys, load_wavefunction(d, 4), [Cusp(1, 3)])[1]
            @test abs(ν + big"1836.15267389" / big"1837.15267389") < 2e-2
        end
    end
end

@ts "unnatural parity (He 2p² ³Pᵉ, unnatural=true)" begin
    w = ThreeBodyFC.Angular.angular_weight(1, 0, 0; unnatural=true)
    r1, r2, r12 = big(3) // 2, big(5) // 7, big(9) // 5
    @test sum(c * r1^p * r2^q * r12^t for ((p, q, t), c) in w) == 2r1^2 * r2^2 - (r1^2 + r2^2 - r12^2)^2 / 2
    @test_throws ArgumentError ThreeBodyFC.Angular.angular_weight(2, 2, 0; unnatural=true)
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([1.0, 1.0, 0.5, 1.5], [1.0, 0.5, 1.0, 1.5], zeros(4))
    kw = (stages=1:2, L=1, unnatural=true, io=devnull, T=Float64x4)
    t = run_fc(he, es; symmetry=Exchange(-1), kw...)
    u = run_fc(he, es; symmetry=NoSymmetry(), kw...)
    s = run_fc(he, es; symmetry=Exchange(+1), kw...)
    @test [x.Msolved for x in t] == [26, 98] && abs(t[end].E - big"-0.710500102886172") < 1e-13
    @test abs(u[end].E - t[end].E) < 1e-25 && s[end].E > t[end].E
    @test_throws ArgumentError run_fc(he, es; stages=1:1, unnatural=true, io=devnull)
    d = mktempdir(); run_fc(he, es; stages=2:2, symmetry=Exchange(-1), L=1, unnatural=true, io=devnull, T=Float64x4, outdir=d)
    @test all(iszero, expectation(he, load_wavefunction(d, 2), [Delta(1, 3), Delta(2, 3), Delta(1, 2)]))
end

@ts "inclusion check: hand-chosen sets lie in the general candidate space" begin
    include(joinpath(@__DIR__, "systems.jl"))
    cases = [(k, v[1], v[2]) for (k, v) in SYSTEMS]
    for (name, sys, es) in cases
        gs = [ThreeBodyFC.exponent_grid(sys, d) for d in 1:3]; w = ThreeBodyFC.exponent_window(sys)
        trip = [(es.α[i], es.β[i], es.γ[i]) for i in eachindex(es.α)]
        for t in trip, d in 1:3
            x = t[d]; x == 0 && continue
            @test gs[d] !== nothing
            @test (x < 0) == (gs[d].kind === :repulsive)
            @test w[d][1] * (1 - 1e-12) <= abs(x) <= w[d][2] * (1 + 1e-12)
        end
        for d in 1:3
            groups = Dict{Any,Vector{Float64}}()
            for t in trip
                push!(get!(groups, Tuple(t[i] for i in 1:3 if i != d), Float64[]), t[d])
            end
            for v in values(groups)
                v = sort(unique(abs.(v))); length(v) >= 3 || continue
                @test length(v) <= 8 && all(v[i+1] / v[i] == 2 for i in 1:length(v)-1)
            end
        end
    end
end

@ts "integer monomial coefficients (BigInt beyond Int128)" begin
    I = ThreeBodyFC.Integrals
    for (A, B, C, m) in [(3, 4, 5, 2), (20, 20, 20, 10), (67, 30, 10, 12)]
        a = I._monomials_int(A, B, C, m); b = I._monomials_int(BigInt, A, B, C, m)
        @test keys(a) == keys(b) && all(BigInt.(a[k]) == b[k] for k in keys(a))
    end
    @test_throws OverflowError I._monomials_int(Int128, 60, 60, 60, 10)
    a = I._monomials_int(60, 60, 60, 10)
    @test eltype(valtype(a)) == BigInt
    @test sum(sum, values(a)) == big(2)^180 * big(3)^10
end

@ts "excited states do not pick up lower states (pseudo-states above the Ps⁻ threshold)" begin
    sys = ThreeBody(("1", "1", "1"), coulomb(-1, -1, 1))
    r = run_fc(sys, ExponentSets([0.5], [0.5], [0.0]); stages=1:4, symmetry=Exchange(+1), nstates=3, io=devnull)
    for x in r
        Es = [Float64(s.E) for s in x.states]
        @test issorted(Es) && minimum(diff(Es)) > 1e-8
    end
    for k in 1:3, i in 2:length(r)
        @test r[i].states[k].E <= r[i-1].states[k].E + 1e-25
    end
end

@ts "integral constants follow the working precision" begin
    I = ThreeBodyFC.Integrals
    for bits in (640, 1024)
        setprecision(BigFloat, bits) do
            tol = BigFloat(2)^(-bits + 8)
            γ = BigFloat(Base.MathConstants.eulergamma)
            @test abs(I.euler_gamma(BigFloat) - γ) <= tol
            @test abs(I.digamma_int(BigFloat, 5) - (1 + BigFloat(1) / 2 + BigFloat(1) / 3 + BigFloat(1) / 4 - γ)) <= tol
            @test abs(I.pi2over6(BigFloat) - BigFloat(π)^2 / 6) <= tol
            @test abs(I.gamma_inv(BigFloat, 30) * factorial(BigInt(29)) - 1) <= tol
        end
    end
end

@ts "factor_S = false gives bit-identical E; smin is NaN at stages with a previous E" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    setprecision(BigFloat, 256) do
        kw = (; stages=1:4, symmetry=Exchange(+1), T=BigFloat, engine=KernelQuadrature(BigFloat), auto_precision=false, io=devnull)
        a = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32))
        for sp in (:none,)
            b = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32, factor_S=false))
            @test [s.E for s in a] == [s.E for s in b]
            @test b[1].solution.smin == a[1].solution.smin
            @test all(isnan(s.solution.smin) for s in b[2:end])
            @test all(s.solution.method === :cholesky for s in b)
        end
    end
end

@ts "etol_rel (stop inverse iteration at an energy tolerance)" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    setprecision(BigFloat, 256) do
        kw = (; stages=1:5, symmetry=Exchange(+1), T=BigFloat, engine=KernelQuadrature(BigFloat), auto_precision=false, io=devnull)
        a = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32))
        b = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32, etol_rel=1e-6))
        @test all(s.solution.method === :cholesky for s in b)
        @test a[1].E == b[1].E && a[2].E == b[2].E
        @test all(b[n].solution.iterations <= a[n].solution.iterations for n in 3:5)
        @test any(b[n].solution.iterations < a[n].solution.iterations for n in 3:5)
        @test all(abs(b[n].E - a[n].E) <= 1e-6 * (a[n-2].E - a[n-1].E) for n in 3:5)
        a, b = (run_fc(he, es; kw..., stages=1:4, nstates=3, solver=CholeskyInverseIteration(; ozaki_min=32, etol_rel=r)) for r in (0.0, 1e-6))
        @test all(s -> s.method === :cholesky_lift, b[4].states[2:3]) && all(b[4].states[k].iterations < a[4].states[k].iterations for k in 2:3)
        @test all(abs(b[4].states[k].E - a[4].states[k].E) <= 1e-6 * (a[2].states[k].E - a[3].states[k].E) for k in 2:3)
    end
end

@ts "basis order (previous stage first) and reuse of the previous factor (reuse_factor)" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    setprecision(BigFloat, 256) do
        kw0 = (; stages=1:4, symmetry=Exchange(+1), T=BigFloat, engine=KernelQuadrature(BigFloat), auto_precision=false, io=devnull,
               solver=CholeskyInverseIteration(ozaki_min=32))
        a0 = run_fc(he, es; kw0..., reuse_factor=false); b0 = run_fc(he, es; kw0...)
        @test [s.E for s in a0] == [s.E for s in b0] && !any(occursin("factor_reused", s.solution.note) for s in b0)
        buf = IOBuffer()
        b1 = run_fc(he, es; kw0..., symmetry=NoSymmetry(), io=buf)
        @test count("FCRule(dedup=false) lets the next stage reuse", String(take!(buf))) == 1 &&
              !any(occursin("factor_reused", s.solution.note) for s in b1)
        c = run_fc(he, es; stages=1:4, symmetry=NoSymmetry(), T=BigFloat, engine=KernelQuadrature(BigFloat), auto_precision=false, io=devnull,
                   rule=FCRule(dedup=false), solver=CholeskyInverseIteration(ozaki_min=32))
        @test all(c[n].basis[1:length(c[n-1].basis)] == c[n-1].basis for n in 2:4)
    end
    a0 = 402.1373167037964
    mu = ThreeBody(("206.768262", "1.0", "7294.2996"), coulomb(-1, -1, 2))
    esm = ExponentSets([a0, a0], [1.9997262954711914, 0.9998626708984375], [0.0, 0.0])
    setprecision(BigFloat, 384) do
        kw = (; stages=1:5, T=BigFloat, engine=KernelQuadrature(BigFloat), logvar=LogVariable(0.0; w2=0.25), rule=FCRule(dedup=false),
              auto_precision=false, io=devnull)
        M5 = 0
        for fS in (false, true)
            sv = CholeskyInverseIteration(ozaki_min=64, factor_S=fS)
            a = run_fc(mu, esm; kw..., solver=sv, reuse_factor=false); b = run_fc(mu, esm; kw..., solver=sv)
            @test all(s.solution.method === :cholesky for s in b)
            @test all(b[n].basis[1:length(b[n-1].basis)] == b[n-1].basis for n in 2:5)
            @test [s.basis for s in a] == [s.basis for s in b]
            @test a[1].E == b[1].E && a[2].E == b[2].E
            @test !occursin("factor_reused", b[3].solution.note)          # the shift moved at stage 2: its factor is not handed on
            @test !occursin("factor_reused", b[4].solution.note)
            @test occursin("factor_reused=$(length(b[4].basis))", b[5].solution.note)
            @test all(abs(b[n].E - a[n].E) <= 100 * max(a[n].solution.residual, b[n].solution.residual) * abs(a[n].E) for n in 3:5)
            @test all(b[n].solution.residual < 1e-30 for n in 1:5)
            M5 = length(b[5].basis)
        end
        io = IOBuffer()
        r = run_fc(mu, esm; kw..., io=io, solver=CholeskyInverseIteration(ozaki_min=64),
                   max_mem_gb=max(ThreeBodyFC._matrix_gb(BigFloat, M5), ThreeBodyFC._build_gb(BigFloat, M5)) * 1.0001)
        @test occursin("not reused", String(take!(io))) && !occursin("factor_reused", r[5].solution.note)
    end
end

include("test_order.jl")

@ts "Gaussian in r₁₂ (η)" begin
    setprecision(BigFloat, 256) do
        ctx = ThreeBodyFC.IntegralContext(BigFloat, KernelQuadrature(BigFloat), LogVariable())
        ec = ThreeBodyFC.ElementCache{BigFloat}()
        tab = ThreeBodyFC.gauss_table(BigFloat, 1.5, 0.75, 0.0, (0, 9), (-4, 8))
        for (A, B, C, D) in [(0, 0, 0, 0), (2, 1, 0, 0), (1, 1, 3, -2), (3, 0, 1, -3), (0, 4, 2, 1)]
            v = ThreeBodyFC.element_gauss(tab, ThreeBodyFC.gauss_weights(BigFloat, 4, 4, true), A, B, C, D)
            @test abs(v / ThreeBodyFC.element!(ec, ctx, A, B, C, D, 0, 1.5, 1.5, 0.75) - 1) < 1e-70
        end
        sys = ThreeBody(("1836.152701", "1836.152701", "1"), coulomb(1, 1, -1))
        es = binary_exponents(gaussian_r12(0.6695, 5.9054, 2.0))
        kw = (stages=0:2, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0), io=devnull, T=BigFloat, auto_precision=false)
        s = run_fc(sys, es; symmetry=Exchange(+1), kw...)
        @test abs(s[1].E - big"-0.5732504092") < 1e-9
        @test [x.Msolved for x in s] == [1, 12, 75] && abs(s[end].E - big"-0.597135582326486") < 1e-14
        @test s[end].E > big"-0.59713906312340"
        p = run_fc(sys, es; symmetry=Exchange(-1), L=1, kw...)
        @test [x.Msolved for x in p] == [1, 21, 131] && abs(p[end].E - big"-0.596871538152990") < 1e-14
        @test p[end].E > big"-0.596873738784279"
    end
end

@ts "matrix elements between the states of one run (matrix_elements)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); d = mktempdir()
        run_fc(he, ExponentSets([2.0, 2.0], [2.0, 0.5], [0.0, 0.0]); stages=1:4, nstates=2, symmetry=Exchange(+1), outdir=d, io=devnull)
        w = [load_wavefunction(d, 4; state=k) for k in 1:2]
        ops = [TotalEnergy(), DistancePower(1, 0, 0), DistancePower(0, 1, 0), Delta(1, 3), Cusp(1, 3)]; x = matrix_elements(he, w, ops)
        for k in 1:2; @test all(abs.(expectation(he, w[k], ops) .- [o[k, k] for o in x]) .< 1e-50); @test abs(x[1][k, k] - w[k].E) < 1e-30; end
        @test abs(x[1][1, 2]) < 1e-20 && abs(x[1][2, 1]) < 1e-20                      # orthogonal eigenstates
        @test abs(x[2][1, 2] - x[2][2, 1]) < 1e-50 && abs(x[2][1, 2] - x[3][1, 2]) < 1e-20 && abs(x[2][1, 2]) > 1e-3
        @test isnan(x[4][1, 2])
        setprecision(() -> (@test abs(expectation(he, w[1], Delta(1, 3)) - x[4][1, 1]) < 1e-30), BigFloat, 53)        # the digits are those of the state
        @test_throws ArgumentError matrix_elements(he, [w[1], load_wavefunction(d, 3)], ops)
    end
end
@ts "kinetic energy of one particle, and the change of E with the masses" begin
    es = ExponentSets([1.0], [0.5], [0.25]); kw = (; stages=2:2, T=Wide256, io=devnull, threshold=nothing)
    for L in 0:1, sym in (NoSymmetry(), Exchange(iseven(L) ? 1 : -1))
        m = sym isa Exchange ? ("3", "2", "3") : ("3", "2", "1.5"); z = sym isa Exchange ? (1, -1, 1) : (1, 1, -1)     # the equal pair 1, 3 is reordered
        e = sym isa Exchange ? ExponentSets([0.75], [0.75], [0.25]) : es; d = mktempdir(); r = run_fc(ThreeBody(m, coulomb(z...)), e; L=L, symmetry=sym, outdir=d, kw...)
        x = expectation(ThreeBody(m, coulomb(z...)), load_wavefunction(d, 2), [KineticEnergy(), KineticEnergy(1), KineticEnergy(2), KineticEnergy(3)])
        @test abs(x[1] - x[2] - x[3] - x[4]) < 1e-60 && all(>(0), x)
        E(m2) = run_fc(ThreeBody((m[1], m2, m[3]), coulomb(z...)), e; L=L, symmetry=sym, kw...)[end].states[1].E       # the functions do not depend on the masses at jmax = 0
        h = big"1e-10"; @test abs((E(string(2 * (1 + h))) - E(string(2 * (1 - h)))) / 2h + x[3]) < 1e-15
    end
    @test_throws ArgumentError KineticEnergy(4)
end
@ts "expectation values for L ≥ 1 and the r₁₂ Gaussian (H₂⁺ ³P)" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1836.15267247", "1836.15267247", "1"), coulomb(1, 1, -1))
        es = binary_exponents(gaussian_r12(0.9221, 4.5, 2.0))
        d = mktempdir()
        run_fc(sys, es; stages=2:2, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0, dmin=-2), symmetry=Exchange(-1), L=1,
               io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 2)
        v = expectation(sys, wf, [TotalEnergy(), DistancePower(1, 0, 0), DistancePower(0, 1, 0), DistancePower(0, 0, 1)])
        @test abs(v[1] - wf.E) < 1e-60
        @test abs(v[2] - v[3]) < 1e-60
        @test abs(v[4] - 2.0666) < 2e-3
        @test abs(expectation(sys, wf, [Cusp(1, 3)])[1] + 1) < 5e-2
        δ = expectation(sys, wf, [Delta(1, 3), Delta(2, 3), Delta(1, 2)])
        @test abs(δ[1] - δ[2]) < 1e-60 && abs(δ[1] - 0.2065) < 5e-3 && iszero(δ[3])
    end
end

@ts "quadrature operators and Breit–Pauli (He 1¹S)" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3))
        d = mktempdir()
        run_fc(sys, es; stages=3:3, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 3)
        v = expectation_quad(sys, wf, [InverseSquare(1, 3), InverseSquare(2, 3), InverseSquare(1, 2), P4(1), P4(2)]; N=30)
        @test abs(v[1] - v[2]) < 1e-20 && abs(v[4] - v[5]) < 1e-20
        @test abs(v[1] / big"6.017408867" - 1) < 1e-4 && abs(v[3] / big"1.464770923" - 1) < 1e-3 && abs(v[4] / big"54.08806723" - 1) < 1e-3
        r = relativistic_correction(sys, wf; N=30)
        @test abs(r.Erel - big"-1.951754767") < 2e-3 && r.Z == 2
        p3 = expectation_quad(sys, wf, [P4(3)]; N=30)[1]; p3x2 = expectation_quad(sys, wf, [P4(3)]; N=30, T=Float64x2)[1]
        @test p3 > 0 && isfinite(p3) && abs(p3x2 / p3 - 1) < 1e-15
        qd = qed_correction(sys, wf; lnk0=big"4.370160223070", N=30)
        @test abs(qd.EQED - big"57.288165") < 0.05 && abs(qd.araki_sucher - big"0.989273545") < 2e-2 && abs(qd.delta12 - big"0.1063453706") < 1e-4
    end
end

@ts "quadrature operators and σ² for L ≥ 1 (angular derivatives)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        for (es, kw) in ((ExponentSets([2.0, 0.5, 2.0], [0.5, 2.0, 2.0], zeros(3)), (L=1, symmetry=Exchange(-1))),
                         (ExponentSets([1.0, 1.0, 0.5, 1.5], [1.0, 0.5, 1.0, 1.5], zeros(4)), (L=1, unnatural=true, symmetry=Exchange(-1))))
            d = mktempdir()
            run_fc(he, es; stages=2:2, io=devnull, T=BigFloat, auto_precision=false, outdir=d, kw...)
            wf = load_wavefunction(d, 2)
            cl = expectation(he, wf, [DistancePower(1, 0, 0), DistancePower(0, 0, -1), KineticEnergy()])
            q = expectation_quad(he, wf, [DistancePower(1, 0, 0), DistancePower(0, 0, -1), KineticQuad(:laplacian), KineticQuad(:gradient)]; N=60)
            @test all(abs.(q .- [cl[1], cl[2], cl[3], cl[3]]) .< 1e-9)
            v = variance(he, wf; N=60)
            @test 0 < v.σ2 < 1e-3 && abs(v.dE) < 1e-8
        end
        d = mktempdir()
        run_fc(he, ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3)); stages=2:2, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 2)
        a = variance(he, wf; N=30); b = expectation_quad(he, wf, [ThreeBodyFC.Observables._Residual(2)]; N=30, T=Float64x4)[1]
        @test abs(b / a.σ2 - 1) < 1e-25
    end
end

@ts "quadrature: cyclic reordering (input (nucleus, e, e)) keeps the pairs; pair-axis grid (PairAxis)" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("Inf", "1", "1"), coulomb(2, -1, -1))
        d = mktempdir()
        run_fc(sys, ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3)); stages=2:2, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 2)
        @test wf.order == (2, 3, 1)
        ops = [DistancePower(1, 0, 0), DistancePower(0, 1, 0), DistancePower(0, -1, 0)]
        cl = expectation(sys, wf, ops)
        @test all(abs.(expectation_quad(sys, wf, ops; N=40) .- cl) .< 1e-9)
        @test all(abs.(expectation_quad(sys, wf, ops; N=80, coords=PairAxis(1, 2)) .- cl) .< 1e-8)
        @test all(abs.(expectation_quad(sys, wf, ops; N=80, coords=PairAxis(2, 3)) .- cl) .< 1e-8)
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d = mktempdir()
        run_fc(he, ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3)); stages=2:2, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        w2 = load_wavefunction(d, 2)
        r = expectation_quad(he, w2, [Retardation(), Retardation(1, 2), QTerm(1, 2)]; N=30)
        @test r[1] == r[2]
        @test abs(4 * BigFloat(π) * r[3] - araki_sucher(he, w2; N=30)) < 1e-20
    end
end

@ts "no silent spurious eigenvalues (He 3¹D, non-binary exponent 0.33)" begin
    setprecision(BigFloat, 256) do
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([2.0, 0.33, 2.0], [0.33, 2.0, 2.0], zeros(3))
        r = run_fc(he, es; stages=1:4, L=2, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false)
        @test length(r) == 3 && all(x -> x.E > -2.06, r)
    end
end

@ts "leading fine structure (He 2³P, Pachucki–Yerokhin arXiv:1011.2467 Table 2)" begin
    setprecision(BigFloat, 256) do
        M = string(1 / big"1.37093355570e-4")
        he = ThreeBody(("1", "1", M), coulomb(-1, -1, 2))
        d = mktempdir()
        run_fc(he, ExponentSets([2.0, 0.5, 2.0], [0.5, 2.0, 2.0], zeros(3)); stages=2:3, L=1, symmetry=Exchange(-1), io=devnull, T=BigFloat, outdir=d)
        f = fine_structure(he, load_wavefunction(d, 3); N=50)
        khz(E) = E * (1 / big"137.035999679")^2 * 2 * big"3289841960361"
        @test abs(f.L2 - 2) < 1e-30
        @test abs(khz(f.E[0] - f.E[1]) / big"29563765.45" - 1) < 1e-6
        @test abs(khz(f.E[1] - f.E[2]) / big"2320241.43" - 1) < 3e-6
    end
end

@ts "quadrature working type from the coefficient magnitudes" begin
    setprecision(BigFloat, 320) do
        @test quad_type((c=[big"1e10", big"-3e9"],)) == Float64x3
        @test quad_type((c=[big"1e40"],)) == Wide256
        @test quad_type((c=[big"1e80"],)) == Wide512
        @test quad_type((c=[big"1e10"],); floor=Float64x4) == Wide256
        @test_logs (:warn, r"not enough") ThreeBodyFC.Observables._resolve_quad_type(Float64x3, (c=[big"1e40"],))
        @test_logs ThreeBodyFC.Observables._resolve_quad_type(Float64x4, (c=[big"1e40"],))
        @test_logs (:warn, r"setprecision") quad_type((c=[big"1e300"],)) == BigFloat   # 997 + 64 > 1041, 320
    end
end

@ts "vacuum polarization Uehling (reference integrals; leading Zα term −(4/15)α³Z⟨δ⟩ for He)" begin
    setprecision(BigFloat, 256) do
        ref = [(big"1e-3", big"1.2383062367366131660908545625555402465425e+01"), (big"0.5", big"9.6865945577363702097598371490577985618925e-01"),
               (big"3", big"1.7736300177270858116300665880941518456695e-02"), (big"50", big"1.9152291156648741388384930662470855080380e-24")]
        pt = (V = [((-1, 0, 0), big"-2")],)
        Iof(T) = (o = ThreeBodyFC.Observables._prepare_quad(Uehling(1, 3), pt, (1, 2, 3), T); [BigFloat(ThreeBodyFC.Observables._uehling_integral(o, T(x / o.x0))) for (x, _) in ref])
        I4, Ib = Iof(Float64x4), Iof(BigFloat)
        @test all(abs(Ib[k] / ref[k][2] - 1) < 1e-39 for k in eachindex(ref))
        @test all(abs(I4[k] - Ib[k]) < 1e-60 for k in eachindex(ref))
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        es = ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3))
        d = mktempdir()
        run_fc(sys, es; stages=3:3, symmetry=Exchange(+1), io=devnull, T=BigFloat, auto_precision=false, outdir=d)
        wf = load_wavefunction(d, 3)
        v = expectation_quad(sys, wf, [Uehling(1, 3), Uehling(2, 3)]; N=30)
        @test abs(v[1] / v[2] - 1) < 1e-20
        α = 1 / big"137.035999177"
        lead = -(big(4) / 15) * α^3 * 2 * expectation(sys, wf, [Delta(1, 3)])[1]
        @test 0.975 < v[1] / lead < 0.99
    end
end

@ts "Bethe logarithm (velocity-form transitions, closed-form D, asymptotics, He 1¹S)" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d0 = mktempdir()
        run_fc(sys, ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3)); stages=1:2, symmetry=Exchange(+1), T=BigFloat, auto_precision=false, outdir=d0, io=devnull)
        wf0 = load_wavefunction(d0, 2)
        sr = [p for n in 0:7 for p in ((4.0 * 3.0^n, 2.0, 0.0), (2.0, 4.0 * 3.0^n, 0.0))]
        @test short_range_sets((2.0, 2.0, 0.0), 1; ζ0=4.0, τ=3.0, n=8) == [sr[i] for i in 1:2:16]
        inter = bethe_intermediate(sys, ExponentSets([2.0, 0.5, 2.0], [0.5, 2.0, 2.0], zeros(3)); n=2, symmetry=Exchange(+1), short_range=sr, pow=1)
        spec = bethe_spectrum(sys, wf0, inter; weights=(1, 1))
        @test spec.M == 368 && abs(spec.trk - 3) < 1e-4
        @test abs(spec.trk - big"2.99991661215753441") < 1e-15
        r = bethe_log(spec, sys, wf0; window=(10, 200))
        @test abs(r.D / spec.D_basis - 1) < 2e-3
        @test abs(r.coef.a / big"-257.39788565" - 1) < 1e-8
        @test abs(r.β - big"4.37016022306") < 5e-4
    end
end

@ts "general three-body mα⁵ QED (qed_leading, assembly of 2512.04623)" begin
    setprecision(BigFloat, 256) do
        α = 1 / big"137.035999177"; kHz = big"6.5796839204999e12"
        es = ExponentSets([2.0, 2.0, 1.0], [2.0, 1.0, 2.0], zeros(3))
        he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d0 = mktempdir(); run_fc(he, es; stages=1:3, symmetry=Exchange(+1), T=BigFloat, auto_precision=false, outdir=d0, io=devnull)
        w = load_wavefunction(d0, 3)
        @test abs(qed_leading(he, w; bethe=big"4.370160223070", N=30).E_over_α3 - qed_correction(he, w; lnk0=big"4.370160223070", N=30).EQED) < 1e-30
        M = big"7294.29954171"
        he4 = ThreeBody(("1", "1", "7294.29954171"), coulomb(-1, -1, 2))
        d1 = mktempdir(); run_fc(he4, es; stages=1:3, symmetry=Exchange(+1), T=BigFloat, auto_precision=false, outdir=d1, io=devnull)
        w4 = load_wavefunction(d1, 3)
        βM = big"4.37016022306" + log(M / (M + 1)) + big"0.09438944" / M - big"0.16501" / M^2
        r4 = qed_leading(he4, w4; bethe=βM, α=α, N=30); r0 = qed_leading(he, w; bethe=big"4.37016022306", α=α, N=30)
        μ = M / (M + 1); κ = 2μ; δ = κ^3 / big(π); β1 = big"2.98412855576549761" + log(4μ)
        hp(M) = (isinf(M) ? (-2 / (3big(π)) * 2big(π) * 2 * 8 / big(π) * (big"2.98412855576549761" + log(big(4))) + 2 * big"4" / 3 * (log(1 / α^2) + big"5" / 6) * 8 / big(π) - 2 * big"4" / 15 * 8 / big(π)) :
                 (-2 / (3big(π)) * 2big(π) * 2 * (1 + 2 / M)^2 * δ * β1 + 4 / M * (2 * (-log(α) + big"31" / 3) / 3) * δ + big"14" / 3 * 4 / M * δ * log(2κ) +
                  2 * big"4" / 3 * (log(1 / α^2) + big"5" / 6) * δ + 8 / M^2 * big"4" / 3 * log(M / α^2) * δ - 2 * big"4" / 15 * δ))
        rec = ((r4.E_over_α3 - hp(M)) - (r0.E_over_α3 - hp(big(Inf)))) * α^3 * kHz
        @test abs(rec - big"-10411.907046949") < 1e-6 && abs(rec - big"-10335.035") < 100
        @test r4.kinds == [:lepton, :lepton, :nucleus] && haskey(r4.parts, "Q term (1,3)")
    end
end

@ts "Bethe logarithm for L ≥ 1 (CG-coupled invariants, three channels, defaults, He 2¹P)" begin
    setprecision(BigFloat, 256) do
        w = ThreeBodyFC.Angular.coupled_weight(0, 0, 1, 1, 1)
        @test length(w) == 1 && w[1][1] == (2, 0, 0) && abs(w[1][2] - sqrt(big(2))) < 1e-70
        for L0 in 1:2, (Lp, un) in ((L0 - 1, false), (L0, true), (L0 + 1, false)), a in 0:L0, c in 0:Lp-un, k in 1:4
            ThreeBodyFC.Angular.coupled_weight(L0, a, Lp, c, k; unnaturalp=un)
        end
        @test true
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d0 = mktempdir()
        run_fc(sys, ExponentSets([2.0, 0.5, 2.0], [0.5, 2.0, 2.0], zeros(3)); stages=1:1, L=1, symmetry=Exchange(1), T=BigFloat, auto_precision=false, outdir=d0, io=devnull)
        wf0 = load_wavefunction(d0, 1)
        r = bethe_logarithm(sys, wf0; n1=1, nsr=3, τ=6.0, pow=1, cpow=0)
        @test [(c.L, c.unnatural, c.M) for c in r.channels] == [(0, false, 52), (1, true, 54), (2, false, 132)]
        @test r.below == 3
        @test abs(r.channels[1].trk - big"-0.083400651527752521") < 1e-13 && abs(r.channels[3].trk - big"2.423611782275077797") < 1e-13
        @test abs(r.β - big"4.5587602331755945080563") < 1e-12
    end
end
@ts "Bethe logarithm stops on non-binary exponents of ψ₀ or intermediate states" begin
    setprecision(BigFloat, 256) do
        sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
        d0 = mktempdir()
        run_fc(sys, ExponentSets([2.1], [2.1], [0.0]); stages=1:1, symmetry=Exchange(+1), T=BigFloat, auto_precision=false, outdir=d0, io=devnull)
        wf0 = load_wavefunction(d0, 1)
        inter = bethe_intermediate(sys, ExponentSets([2.0], [2.0], [0.0]); n=1, symmetry=Exchange(+1))
        @test_throws ArgumentError bethe_spectrum(sys, wf0, inter)
        @test ThreeBodyFC._check_binary_sums(merge(wf0, (α=[2.0], β=[2.0], γ=[0.0])), inter) === nothing
        d1 = mktempdir()
        run_fc(sys, ExponentSets([2.0], [2.0], [0.0]); stages=1:1, symmetry=Exchange(+1), T=BigFloat, auto_precision=false, outdir=d1, io=devnull)
        w1 = load_wavefunction(d1, 1)
        @test_logs (:warn, r"cut=60") bethe_spectrum(sys, w1, inter; cut=60)
        @test_logs bethe_spectrum(sys, w1, inter; cut=40)
    end
end

@ts "auto_exponents excludes sets nearly equal to the start (ratio within 2^{1/8}, H⁻)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 1))
    a = 0.5002803802490234
    r = auto_exponents(sys; n=1, start=ExponentSets([a], [a], [0.0]), maxsets=3, logvar=NewLog(), io=devnull)
    ps = collect(zip(r.es.α, r.es.β, r.es.γ))
    near1(x, y) = x == y || (x != 0 && y != 0 && sign(x) == sign(y) && abs(log(abs(x / y))) < log(2) / 8)
    @test !any(near1(p[1], q[1]) && near1(p[2], q[2]) && near1(p[3], q[3]) ||
               near1(p[2], q[1]) && near1(p[1], q[2]) && near1(p[3], q[3]) for (i, p) in enumerate(ps) for q in ps[i+1:end])
end

@ts "late_greedy adds the best candidate below the threshold ratio at the same Meff (He)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0], [2.0], [0.0])
    cs = [(2.0, 1.0, 0.0), (1.0, 1.0, -0.5), (2.0, 2.0, 0.125), (1.0, 1.0, 0.0)]
    r0 = late_greedy(sys, es; n=1, rounds=1, thr=0.0, cands=cs, io=devnull)
    @test length(r0.es) == 1 && r0.history[1].chosen === nothing
    @test length(r0.history[1].rows) == 4 && all(x -> isfinite(x.ratio) && x.ratio >= 0, r0.history[1].rows)
    r1 = late_greedy(sys, es; n=1, rounds=1, thr=Inf, cands=cs, io=devnull)
    b = argmin(x -> x.ratio, r1.history[1].rows)
    @test length(r1.es) == 2 && (r1.es.α[2], r1.es.β[2], r1.es.γ[2]) == b.cand == r1.history[1].chosen
    r2 = late_greedy(sys, es; n=1, rounds=1, thr=0.0, cands=[(2.0, 2.0, 0.0), (2.0 * 2^(1 / 16), 2.0, 0.0), (1.0, 1.0, 0.0)], io=devnull)
    @test [x.cand for x in r2.history[1].rows] == [(1.0, 1.0, 0.0)]
    r3 = late_greedy(sys, es; n=2, rounds=1, thr=0.0, cands=cs, screen=1, topk=2, io=devnull)
    h = r3.history[1]
    @test length(h.screened) == 4 && [x.cand for x in h.rows] == [x.cand for x in sort(h.screened; by=x -> x.ratio)[1:2]]
end

@ts "auto_exponents adds widened sets when the default start cannot resolve high roots (He 3³S)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    a = auto_exponents(sys; n=3, nstates=2, symmetry=Exchange(-1), maxsets=1, io=devnull)
    @test collect(zip(a.es.α, a.es.β, a.es.γ)) == [(2.0, 2.0, 0.0), (2.0, 0.5, 0.0)]
    @test_throws ErrorException auto_exponents(sys; n=3, nstates=2, symmetry=Exchange(-1), maxsets=1, io=devnull,
                                               start=ExponentSets([2.0], [2.0], [0.0]))
end

@ts "rational dmin slope (lower bound −⌈q n⌉ at stage n)" begin
    @test [ThreeBodyFC._dmin(FCRule(dmin=2//1), n) for n in 1:4] == [-2, -4, -6, -8]
    @test [ThreeBodyFC._dmin(FCRule(dmin=1//2), n) for n in 1:4] == [-1, -1, -2, -2]
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0], [2.0], [0.0])
    a = run_fc(sys, es; stages=1:3, symmetry=Exchange(+1), io=devnull)
    b = run_fc(sys, es; stages=1:3, rule=FCRule(dmin=2//1), symmetry=Exchange(+1), io=devnull)
    @test [s.M for s in a] == [s.M for s in b] && [s.E for s in a] == [s.E for s in b]
end

@ts "drop_exact keeps the space for βσ ≠ 0 (expansion in σ)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 1.0], [1.0, 2.0], [0.0, 0.0])
    for b in (1.0, -0.5)
        a = run_fc(sys, es; stages=1:2, logvar=LogVariable(b), rule=FCRule(dedup=false), drop_exact=true, io=devnull)
        c = run_fc(sys, es; stages=1:2, logvar=LogVariable(b), rule=FCRule(dedup=false), drop_exact=false, io=devnull)
        @test all(abs(x.E - y.E) < 1e-40 for (x, y) in zip(a, c))
        @test a[end].nexact > 0
    end
end

@ts "σ = r₁ + w₂ r₂ (LogVariable(; w2)): symmetry of H and unchanged default" begin
    mu = ThreeBody(("206.768262", "1.0", "7294.2996"), coulomb(-1, -1, 2))
    es = ExponentSets([402.125, 402.125], [1.0, 4.0], [0.0, -0.5])
    for (b, w) in ((0.0, 0.25), (0.5, 0.25), (-0.5, 0.75))
        @test hermiticity(mu, es; logvar=LogVariable(b; w2=w)) < 1e-55
    end
    @test_throws ArgumentError run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)), ExponentSets([2.0], [2.0], [0.0]);
                                      stages=1:1, symmetry=Exchange(+1), logvar=LogVariable(0.0; w2=0.5), rule=FCRule(dedup=false), io=devnull)
    @test LogVariable().w2 == 1.0
end

@ts "auto_w2 (choose w₂ by the stage energy)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    r = auto_w2(sys, ExponentSets([2.0, 1.0], [1.0, 2.0], [0.0, 0.0]); n=1, kmax=2, refine=false, io=devnull)
    @test length(r.table) == 3 && Set(t.w2 for t in r.table) == Set([1.0, 0.5, 0.25])
    @test r.table[findfirst(t -> t.w2 == r.w2, r.table)].E == minimum(t.E for t in r.table)
    @test_throws ArgumentError auto_w2(sys, ExponentSets([2.0], [2.0], [0.0]); n=1, symmetry=Exchange(+1), io=devnull)
end

@ts "w2_rule (rule of thumb for w₂)" begin
    r = w2_rule(ThreeBody(("206.768262", "1.0", "7294.2996"), coulomb(-1, -1, 2)))
    @test isapprox(r.w2, 0.85 * 206.768262^(-0.25); rtol=1e-12) && r.inrange
    @test !w2_rule(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))).inrange
    @test_throws ArgumentError w2_rule(ThreeBody(("Inf", "1", "1"), coulomb(-1, -1, 2)))
end

@ts "spill = :H / :HS (H, S in memory-mapped files) is bit-identical to RAM" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    setprecision(BigFloat, 256) do
        kw = (; stages=1:3, T=BigFloat, engine=KernelQuadrature(BigFloat), symmetry=Exchange(+1), io=devnull, nstates=2, auto_precision=false,
              solver=CholeskyInverseIteration(ozaki_min=32))
        a = run_fc(he, es; kw..., spill=:none)
        for m in (:H, :HS), ev in (false, true)
            b = run_fc(he, es; kw..., spill=m, spill_dir=tempdir(), spill_evict=ev)
            @test [[x.E for x in s.states] for s in a] == [[x.E for x in s.states] for s in b]
        end
        @test_throws ArgumentError run_fc(he, es; kw..., spill=:L)
    end
end

@ts "WideFloat matrices: packed, on disk and with a reused factor as dense ones" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    for X in (Wide256, Wide512)
        kw = (; stages=1:3, T=X, symmetry=Exchange(+1), io=devnull, nstates=2, auto_precision=false, solver=CholeskyInverseIteration(ozaki_min=32))
        types = Set{Any}(); see(m) = push!(types, typeof(m.H))
        E(; k...) = [[x.E for x in s.states] for s in run_fc(he, es; kw..., on_matrices=see, k...)]
        d = E(packed=false); @test types == Set([Matrix{X}]); empty!(types)
        p = E(); @test types == Set([ThreeBodyFC.WidePacked{length(one(X).c.d)}])
        near(a, b) = all(maximum(abs, x - y) < 1e16 * eps(X) for (x, y) in zip(a, b))        # smin of S is 3e-21 at the last stage
        @test near(p, d)
        for m in (:H, :HS); @test E(spill=m, spill_dir=tempdir()) == p; end
        @test near(E(spill=:HSL, spill_dir=tempdir()), p)
    end
    a0 = 402.1373167037964; mu = ThreeBody(("206.768262", "1.0", "7294.2996"), coulomb(-1, -1, 2))
    esm = ExponentSets([a0, a0], [1.9997262954711914, 0.9998626708984375], [0.0, 0.0])
    a, b = (run_fc(mu, esm; stages=1:5, T=WideFloat{8}, logvar=LogVariable(0.0; w2=0.25), rule=FCRule(dedup=false), auto_precision=false, io=devnull,
                   solver=CholeskyInverseIteration(ozaki_min=64), reuse_factor=ru) for ru in (false, true))
    @test occursin("factor_reused=$(length(b[4].basis))", b[5].solution.note) && !any(occursin("factor_reused", x.solution.note) for x in a)
    @test all(abs(x.E - y.E) <= 100 * max(x.solution.residual, y.solution.residual) * abs(x.E) for (x, y) in zip(a, b))
end

@ts "spill = :auto chooses the storage per stage from max_mem_gb" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    build_c = ThreeBodyFC._BUILD_C[]; ThreeBodyFC._BUILD_C[] = 0.0          # let the solve estimate alone decide
    try
        setprecision(BigFloat, 256) do
            kw = (; stages=1:4, T=BigFloat, engine=KernelQuadrature(BigFloat), symmetry=Exchange(+1), auto_precision=false,
                  solver=CholeskyInverseIteration(ozaki_min=32), spill_dir=tempdir())
            a = run_fc(he, es; kw..., spill=:none, io=devnull)
            buf = IOBuffer()
            M = a[end].Msolved - a[end].nexact
            need(sp) = ThreeBodyFC._need_gb(sp, BigFloat, M, 0.0)           # the residues of L depend on IFMA, so limits lie between the estimates
            b = run_fc(he, es; kw..., spill=:auto, max_mem_gb=(need(:none) + need(:H)) / 2, io=buf)
            log = String(take!(buf))
            @test [s.E for s in a] == [s.E for s in b]
            @test occursin("spill=auto: stage n=4 (M=$M)", log) && occursin("→ :H (", log)
            b = run_fc(he, es; kw..., spill=:auto, max_mem_gb=min(0.012, need(:HS) / 2), io=buf)
            log = String(take!(buf))
            @test near_E([s.E for s in a], [s.E for s in b])
            @test occursin(r"stage n=4 \(M=\d+\)[^\n]*→ :HSL \(", log)
            c = run_fc(he, es; kw..., spill=:auto, max_mem_gb=0.004, io=buf)      # stops at the first stage that does not fit
            log = String(take!(buf))
            @test 1 <= length(c) < 4 && near_E([s.E for s in a][1:length(c)], [s.E for s in c]) && occursin("stop: stage n=", log)
        end
    finally
        ThreeBodyFC._BUILD_C[] = build_c
    end
    setprecision(BigFloat, 576) do
        M = 9724; need(sp) = ThreeBodyFC._need_gb(sp, BigFloat, M, 0.0)
        @test need(:none) > need(:H) > need(:HS)
        pick(gb) = ThreeBodyFC._auto_spill(BigFloat, M, gb, 0.0)
        @test pick(1.01need(:none)) === :none && pick((need(:none) + need(:H)) / 2) === :H
        @test pick((need(:H) + need(:HS)) / 2) === :HS && pick(0.9need(:HS)) === :HSL
    end
end

@ts "spill = :HSL (out-of-core Cholesky) agrees with RAM up to rounding" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 2.0], [2.0, 1.0], [0.0, 0.5])
    setprecision(BigFloat, 256) do
        kw = (; stages=1:4, T=BigFloat, engine=KernelQuadrature(BigFloat), symmetry=Exchange(+1), io=devnull, auto_precision=false)
        a = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32))
        for ev in (false, true), bud in (0.0, 1e-4)
            b = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32), spill=:HSL, spill_dir=tempdir(), spill_evict=ev, ooc_budget_gb=bud)
            @test near_E([s.E for s in a], [s.E for s in b])
        end
        c = run_fc(he, es; kw..., solver=CholeskyInverseIteration(ozaki_min=32, factor_S=false, etol_rel=1e-6), spill=:HSL, spill_dir=tempdir())
        @test all(isnan(s.solution.smin) for s in c[2:end]) && all(s.solution.method === :cholesky for s in c)
        @test all(abs(c[n].E - a[n].E) <= 1e-6 * (a[n-2].E - a[n-1].E) for n in 3:4)
    end
end

@ts "stage_offsets (a stage per exponent set)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    es = ExponentSets([2.0, 1.0], [2.0, 1.0], [0.0, 1.0])
    kw = (; symmetry=Exchange(+1), io=devnull)
    plain = run_fc(sys, es; stages=1:3, kw...)
    up = run_fc(sys, es; stages=1:2, stage_offsets=[1, 1], kw...)        # all sets one stage up: the space of the next stage
    m(x) = x.Msolved - x.nexact
    @test m.(up) == m.(plain[2:3]) && all(abs(up[i].E - plain[i+1].E) < 1e-40 for i in 1:2)
    one = run_fc(sys, es; stages=2:2, stage_offsets=[1, 0], kw...)[end]
    @test m(plain[2]) < m(one) < m(plain[3]) && plain[3].E < one.E < plain[2].E
    @test_throws ArgumentError run_fc(sys, es; stages=1:1, stage_offsets=[1], kw...)
    ck = (; symmetry=kw.symmetry, rule=get(kw, :rule, FCRule()), io=devnull)
    @test count_basis(sys, es; stages=2:2, stage_offsets=[1, 0], ck...)[1].M == one.M
    # sets that differ only in η keep their own offsets
    eg = binary_exponents(ExponentSets([0.7, 0.7], [0.7, 0.7], [-1.0, -1.0]; η=[0.5, 1.5]))
    @test ThreeBodyFC._set_parents(eg, 2) == [1, 2]
end

@ts "component_stages for unnatural parity (W_k = (z₁u₂ − z₂u₁) R^{L−1−k} ρ^k)" begin
    es = binary_exponents(ExponentSets([0.7, 0.9], [0.7, 0.5], [-1.0, 0.25]; η=[0.5, 0.0]))
    m(x) = x.Msolved - x.nexact
    for (ms, L) in ((("5", "9", "1"), 2), (("5", "9", "1"), 3), (("7", "7", "1"), 2), (("7", "7", "1"), 3))
        sys = ThreeBody(ms, coulomb(1, 1, -1)); sym = ms[1] == ms[2] ? Exchange(iseven(L) ? 1 : -1) : NoSymmetry(); dir = mktempdir()
        kw = (; L=L, unnatural=true, symmetry=sym, T=Wide512, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0), io=devnull, threshold=nothing)
        prod = run_fc(sys, es; stages=1:2, seed_components=0:L-1, nstates=2, kw...)
        full = run_fc(sys, es; stages=1:2, component_stages=n -> ntuple(_ -> n, L), nstates=2, kw...)
        @test m.(full) == m.(prod) && all(abs(full[i].states[k].E - prod[i].states[k].E) < 1e-130 for i in 1:2, k in 1:2)
        few = run_fc(sys, es; stages=2:2, component_stages=n -> (n, n - 1), outdir=dir, checkpoint=false, kw...)[end]
        @test m(few) < m(prod[2]) && few.E > prod[2].E
        ops = [TotalEnergy(), KineticEnergy(1), KineticEnergy(2), KineticEnergy(3), PotentialEnergy(), DistancePower(0, 0, -1)]
        wfs = [load_wavefunction(dir, 2)]; q(; kw...) = first.(ThreeBodyFC.Observables._matrix_elements(sys, wfs, ops; T=Wide512, kw...)[1]); x = q(); y = q(; components=false)
        @test all(abs.(x .- y) .< 1e-120 .* abs.(y)) && abs(sum(x[2:5]) - x[1]) < 1e-120 && abs(x[1] - few.E) < 1e-120
        @test count_basis(sys, es; stages=2:2, component_stages=n -> (n, n - 1), L=L, unnatural=true, symmetry=sym, rule=kw.rule, io=devnull)[1].M == few.M
    end
end

@ts "component_stages (a stage per component W_k)" begin
    es = binary_exponents(ExponentSets([0.7, 0.9], [0.7, 0.5], [-1.0, 0.25]; η=[0.5, 0.0]))
    m(x) = x.Msolved - x.nexact
    for (ms, L) in ((("5", "9", "1"), 1), (("5", "9", "1"), 2), (("7", "7", "1"), 1), (("7", "7", "1"), 2))
        sys = ThreeBody(ms, coulomb(1, 1, -1)); sym = ms[1] == ms[2] ? Exchange(iseven(L) ? 1 : -1) : NoSymmetry(); dir = mktempdir()
        kw = (; L=L, symmetry=sym, T=Wide512, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0), io=devnull, threshold=nothing)
        prod = run_fc(sys, es; stages=1:2, seed_components=0:L, nstates=2, kw...)
        f = n -> (n, n - 1, min(1, n - 1))
        # the same stage for every component spans the space of the products u₁^a u₂^{L−a}
        full = run_fc(sys, es; stages=1:2, component_stages=n -> ntuple(_ -> n, L + 1), nstates=2, kw...)
        @test m.(full) == m.(prod) && all(abs(full[i].states[k].E - prod[i].states[k].E) < 1e-130 for i in 1:2, k in 1:2)
        few = run_fc(sys, es; stages=2:2, component_stages=f, outdir=dir, checkpoint=false, kw...)[end]
        @test m(few) < m(prod[2]) && few.E > prod[2].E
        # saved wave functions are in the products: the energy is their expectation value
        @test abs(expectation(sys, load_wavefunction(dir, 2), TotalEnergy(); T=Wide512) - few.E) < 1e-120
        # the quantities are computed on the components W_k, and equal those on the products
        if L == 2
            ops = [TotalEnergy(), KineticEnergy(1), KineticEnergy(2), KineticEnergy(3), PotentialEnergy(), DistancePower(1, 0, 0), DistancePower(0, 0, -1), Delta(1, 3)]
            wfs = [load_wavefunction(dir, 2)]; q(; kw...) = first.(ThreeBodyFC.Observables._matrix_elements(sys, wfs, ops; T=Wide512, kw...)[1]); x = q(); y = q(; components=false)
            @test all(abs.(x .- y) .< 1e-120 .* abs.(y)) && abs(sum(x[2:5]) - x[1]) < 1e-120
            ws = ThreeBodyFC.BodyFrame(sys, Wide512).w; ks, c = ThreeBodyFC._from_products(wfs[1].basis, reduce(hcat, [wfs[1].c])' |> Matrix, L, ws, 521)
            @test length(ks) <= m(few) * (1 + (sym isa Exchange)) && length(ks) < length(wfs[1].basis)
        end
        @test count_basis(sys, es; stages=2:2, component_stages=f, L=L, symmetry=sym, rule=kw.rule, io=devnull)[1].M == few.M
    end
    @test ThreeBodyFC.Angular.body_weight(3, 0, 0, (1 // 3, 2 // 3))[1][1] == (0, 0, 6) && length(ThreeBodyFC.Angular.body_weight(3, 0, 0, (1 // 3, 2 // 3))) == 1
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); e1 = ExponentSets([2.0], [2.0], [0.0])
    # with stage_offsets, set j of W_k uses stage s_k + offsets[j]
    for (ms, L) in ((("5", "9", "1"), 2), (("7", "7", "1"), 1))
        sys = ThreeBody(ms, coulomb(1, 1, -1)); sym = ms[1] == ms[2] ? Exchange(iseven(L) ? 1 : -1) : NoSymmetry()
        ck = (; L=L, symmetry=sym, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0), io=devnull); kw = (; T=Wide512, threshold=nothing, ck...)
        g = n -> ntuple(k -> max(n - k + 1, 1), L + 1)
        base = run_fc(sys, es; stages=1:2, component_stages=g, kw...); same = run_fc(sys, es; stages=2:2, component_stages=g, stage_offsets=[0, 0], kw...)[end]
        @test same.basis == base[2].basis || Set(same.basis) == Set(base[2].basis)
        up = run_fc(sys, es; stages=1:1, component_stages=g, stage_offsets=[1, 1], kw...)[end]
        ref = run_fc(sys, es; stages=1:1, component_stages=n -> g(n) .+ 1, kw...)[end]
        @test Set(up.basis) == Set(ref.basis) && abs(up.E - ref.E) < 1e-130
        one = run_fc(sys, es; stages=1:1, component_stages=g, stage_offsets=[1, 0], kw...)[end]
        @test m(base[1]) < m(one) < m(up) && up.E < one.E < base[1].E
        @test count_basis(sys, es; stages=1:1, component_stages=g, stage_offsets=[1, 0], ck...)[1].M == one.M
    end
    @test_throws ArgumentError run_fc(he, e1; stages=1:1, component_stages=n -> (n,), io=devnull)
    @test_throws ArgumentError run_fc(he, e1; stages=1:1, L=1, component_stages=n -> (n,), seed_components=0:1, io=devnull)
    @test_throws ArgumentError run_fc(he, e1; stages=1:1, L=1, component_stages=n -> (-1,), io=devnull)
end

@ts "complex rotation (He 1¹S independent of θ, 2s² resonance)" begin
    he = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))
    r = complex_rotation(he, ExponentSets([2.0, 2.0], [2.0, 1.0], zeros(2)); θs=[0.0, 0.3], window=(-3.0, -2.5), stages=3:3,
                         symmetry=Exchange(1), refine=[-2.9037 + 0im], io=devnull)
    @test all(abs(x.Eref[1] + 2.903724377) < 1e-5 for x in r) && abs(imag(r[1].Eref[1])) < 1e-40
    es = ExponentSets([2.0, 1.0, 1.0, 1.0, 0.5], [2.0, 1.0, 0.5, 0.25, 0.5], zeros(5))
    z = complex_rotation(he, es; θs=[0.3], window=(-0.79, -0.76), maxwidth=0.02, stages=3:3, symmetry=Exchange(1), io=devnull)[1].E
    @test any(abs(real(e) + 0.77787) < 1e-4 && abs(-2imag(e) - 0.00454) < 1e-4 for e in z)     # Ho 1981
end

@ts "default sets (default_sets, theory_sets)" begin
    c(z) = coulomb(-1, -1, z)
    he = ThreeBody(("1", "1", "Inf"), c(2))
    sets(r) = Set(zip(r.es.α, r.es.β, r.es.γ))
    d = default_sets(he)
    @test d.rule === :thK13 && d.inrange && length(d.es.α) == 5 && sets(d) == sets(theory_sets(he; n=1, L=0))
    @test sets(default_sets(he; symmetry=Exchange(-1))) == sets(theory_sets(he; n=2, L=0, spin=:triplet))
    @test sets(default_sets(he; L=1)) == sets(theory_sets(he; n=2, L=1)) && sets(default_sets(he; nstates=3)) == sets(theory_sets(he; n=3, L=0))
    he4 = default_sets(ThreeBody(("1", "1", "7294.3"), c(2)))
    @test he4.rule === :thK13 && !he4.inrange
    @test default_sets(ThreeBody(("1", "1", "Inf"), c(1))).rule === :v2 && default_sets(ThreeBody(("1", "1", "1"), c(1))).rule === :v6
    @test default_sets(ThreeBody(("1", "1", "1"), c(1)); L=1).rule === :simple
    @test default_sets(ThreeBody(("206.768262", "1.0", "7294.2996"), c(2))).rule === :simple
    rev = default_sets(ThreeBody(("Inf", "1", "1"), coulomb(2, -1, -1)))     # nucleus first: exponents in input numbering
    @test rev.rule === :thK13 && Set(zip(rev.es.γ, rev.es.α, rev.es.β)) == sets(d)
    buf = IOBuffer(); r = run_fc(he; stages=1:2, io=buf); log = String(take!(buf))
    s = run_fc(he; stages=1:3, sets=:simple, io=devnull)
    @test occursin("rule thK13", log) && r[2].E < s[3].E && r[2].Msolved < 3 * s[3].Msolved
    @test_throws ArgumentError run_fc(he; stages=1:1, sets=:other, io=devnull)
    # rules :thK10, :thK11, :thK13
    r = theory_sets(he; n=4, L=2, spin=:triplet, prune=false)
    @test r.rule == :thK10 && r.nstates == 2 && r.K == 2 && r.inrange && r.symmetry == Exchange(-1)
    @test r.es.α == [2.0, 2.0, 2.0, 1.75, 1.0, 1.0] && r.es.β[[1, 2, 3, 4, 6]] == [2.0, 0.25, 0.5, 0.0, 0.5] && r.es.γ[6] == 1.0
    q = theory_sets(he; n=4, L=1, spin=:triplet, deep=true)
    @test q.rule == :thK11 && q.es.α[6] == q.es.α[7] && isapprox(q.es.β[6], 2 - sqrt(2); atol=1e-6)
    t = theory_sets(he; n=4, L=2)
    @test t.rule == :thK13 && t.es.α == [2.0, 2.0, 1.875, 1.0, 1.0] && t.es.β == [0.25, 0.5, 0.125, 1.0, 1.0] && t.es.γ == [0.0, 0.0, 0.125, 1.0, 0.5]
    @test_throws ArgumentError theory_sets(he; n=3, L=1, deep=true, prune=true)
    @test_throws ArgumentError theory_sets(he; n=2, L=2)
    @test_throws ArgumentError theory_sets(ThreeBody(("1", "1", "Inf"), c(1)); n=2, L=1)
end

@ts "set_rule (sets without search)" begin
    D = ThreeBodyFC._dyadic
    r = set_rule(ThreeBody(("1", "1", "100"), coulomb(-1, -1, 2)); nsets=8)
    c = r.c
    @test r.Z == 2 && r.inrange && length(r.es.α) == 8 && r.es.α[1] == r.es.β[1] == c && r.es.γ[1] == 0
    @test r.es.α[6] == D(2√2 * c) && r.es.β[6] == D(√2 * c) && r.es.γ[6] == D(-c / √2)
    r1 = set_rule(ThreeBody(("1", "1", "100"), coulomb(-1, -1, 1)))
    @test r1.Z == 1 && r1.inrange && length(r1.es.α) == 4 && r1.es.γ[2] == D(-r1.c / 8) && r1.es.α[2] == D(r1.c / 2)
    @test set_rule(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2))).inrange
    D = ThreeBodyFC._dyadic
    rl = set_rule(ThreeBody(("1", "1", "0.001"), coulomb(-1, -1, 1)))
    @test rl.Z == 1 && rl.inrange && rl.family == :v7 && rl.es.α[1] == rl.c && all(rl.es.β[1:2] .== rl.c) && rl.es.γ[1] == 0 && rl.es.γ[3] == rl.c && isapprox(rl.es.γ[4], 2rl.c; atol=1e-5) && isapprox(rl.es.γ[2], rl.es.α[2]; atol=1e-5) && isapprox(rl.es.α[2], rl.c; atol=1e-5)
    for m in ("8", "60", "206.768262")                                               # v8
        r8 = set_rule(ThreeBody((m, m, "1"), coulomb(1, 1, -1))); M = parse(Float64, m); c8 = M / (M + 1); q8 = sqrt(M * c8 / 2)
        @test r8.inrange && r8.family == :v8 && isapprox(r8.es.α, c8 .* [0.65, 0.65, 1, 1]; atol=1e-5) && isapprox(r8.es.β, c8 .* [0.65, 0.65, 0.2, 0.2]; atol=1e-5)
        @test isapprox(r8.es.γ .+ min.(r8.es.α, r8.es.β), q8 .* [0.5, 1.2, 0.5, 1.2]; atol=1e-4)
    end
    ra8, rb8 = set_rule(ThreeBody(("1", "1", "0.025"), coulomb(-1, -1, 1))), set_rule(ThreeBody(("40", "40", "1"), coulomb(-1, -1, 1)))
    @test ra8.family == :v8 && isapprox(40 .* ra8.es.γ, rb8.es.γ; atol=1e-3)         # the rule scales with the masses
    @test set_rule(ThreeBody(("4", "4", "1"), coulomb(1, 1, -1))).family == :v5 && set_rule(ThreeBody(("1836.15", "1836.15", "1"), coulomb(1, 1, -1))).family == :v7
    r5 = set_rule(ThreeBody(("1", "1", "0.3"), coulomb(-1, -1, 1)))                  # v5
    @test r5.inrange && r5.family == :v5 && r5.es.α[2] == D(√2 * r5.c) && r5.es.β[3] == D(r5.c / √2)
    r6 = set_rule(ThreeBody(("1", "1", "0.85"), coulomb(-1, -1, 1)))
    @test r6.inrange && r6.family == :v6 && r6.es.α[2] == D(r6.c / 2) && r6.es.γ[4] == D(-r6.c / (16√2))
    @test !set_rule(ThreeBody(("1", "1", "0.6"), coulomb(-1, -1, 1))).inrange
    @test !set_rule(ThreeBody(("1", "1", "1.25"), coulomb(-1, -1, 1))).inrange
    @test set_rule(ThreeBody(("1", "1", "2.5"), coulomb(-1, -1, 1))).family == :v2 && set_rule(ThreeBody(("1", "1", "2.5"), coulomb(-1, -1, 1))).inrange
    @test !set_rule(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 4))).inrange
    @test !set_rule(ThreeBody(("1", "1", "2"), coulomb(-1, -1, 2))).inrange
    @test_throws ArgumentError set_rule(ThreeBody(("1", "1", "100"), coulomb(-1, -1, 1)); nsets=8)
    ra = set_rule(ThreeBody(("24", "1.0", "7294.2996"), coulomb(-1, -1, 2)))
    @test ra.family == :A_atomic && ra.Z == 2 && ra.inrange && all(ra.es.α .== ra.es.α[1]) && ra.es.β == [1.0, 2.0, 4.0] && isapprox(ra.w2, 0.384; atol=1e-3)
    @test set_rule(ThreeBody(("24", "1.0", "7294.2996"), coulomb(-1, -1, 3))).inrange && set_rule(ThreeBody(("24", "1.0", "250"), coulomb(-1, -1, 2))).inrange
    @test !set_rule(ThreeBody(("24", "1.0", "7294.2996"), coulomb(-1, -1, 5))).inrange
    @test !set_rule(ThreeBody(("24", "1.0", "100"), coulomb(-1, -1, 2))).inrange
    @test !set_rule(ThreeBody(("2", "1.0", "7294.2996"), coulomb(-1, -1, 2))).inrange
    @test !set_rule(ThreeBody(("206.768262", "1.0", "7294.2996"), coulomb(-1, -1, 2))).inrange
    rh = set_rule(ThreeBody(("22.0", "44.0", "1.0"), coulomb(1, 1, -1)))
    xh = 0.59 * (22 / 18)^0.6; c1h = 22 / 23
    @test rh.family == :v7 && rh.inrange && length(rh.es.α) == 4 && isapprox(rh.es.γ[2], xh * c1h; atol=1e-5) && isapprox(rh.es.γ[4], 2c1h; atol=1e-5) && rh.es.γ[1] == 0
    rn = set_rule(ThreeBody(("9.0", "13.5", "1.0"), coulomb(1, 1, -1)))
    @test rn.family == :v7 && rn.inrange && isapprox(rn.es.γ[2], 0.58 * rn.c; atol=1e-5) && rn.es.γ[1] == 0 && all(rn.es.γ[2:4] .> 0)
    @test !set_rule(ThreeBody(("6.0", "9.0", "1.0"), coulomb(1, 1, -1))).inrange
    @test !set_rule(ThreeBody(("9.0", "63.0", "1.0"), coulomb(1, 1, -1))).inrange
    @test set_rule(ThreeBody(("14.0", "84.0", "1.0"), coulomb(1, 1, -1))).family == :v7 && set_rule(ThreeBody(("14.0", "84.0", "1.0"), coulomb(1, 1, -1))).inrange   # μ_h = 12
    r20 = set_rule(ThreeBody(("20.0", "20.0", "1.0"), coulomb(1, 1, -1)); symmetry=NoSymmetry())     # μ_h = 10
    @test r20.family == :v7 && r20.inrange
    @test !set_rule(ThreeBody(("22.0", "440.0", "1.0"), coulomb(1, 1, -1))).inrange
    @test set_rule(ThreeBody(("27.58", "27.58", "1.0"), coulomb(1, 1, -1)); symmetry=NoSymmetry()).family == :v7
    @test set_rule(ThreeBody(("27.58", "27.58", "1.0"), coulomb(1, 1, -1))).family == :v7 && set_rule(ThreeBody(("17.75", "17.75", "1.0"), coulomb(1, 1, -1))).family == :v8
end

@ts "auto_form (compare function forms at the same Meff)" begin
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 1))
    r = auto_form(sys, default_exponents(sys); n=2, io=devnull)
    @test length(r.table) == 3 && r.table[3].rule.collect == :st && r.best.logvar.split && r.best.rule.collect != :st
    @test [s[2] for s in r.table[2].stages] == [s[2] for s in r.table[1].stages]
    @test r.table[2].stages[end][3] < r.table[1].stages[end][3]
    r2 = auto_form(sys, ExponentSets([1.0, 1.0], [1.0, 0.25], [0.0, 0.0]); n=1, symmetry=NoSymmetry(), io=devnull,
                   forms=[("log1", LogVariable(), FCRule()), ("w₂=1/2", LogVariable(0.0; w2=0.5), FCRule(dedup=false))])
    E1 = r2.table[1].stages[end][3]; E2 = r2.table[2].stages[end][3]
    @test length(r2.table) == 2 || E2 < E1
    for k in 3:length(r2.table)
        @test r2.table[k].logvar.w2 == r2.table[k-1].logvar.w2 / 2
        Ek = [t.stages[end][3] for t in r2.table[2:k-1]]
        @test Ek[end] == minimum(Ek) && Ek[end] < E1
    end
    Ew = [t.stages[end][3] for t in r2.table[2:end]]
    @test r2.best.logvar.w2 == (minimum(Ew) < E1 ? r2.table[1 + argmin(Ew)].logvar.w2 : 1.0)
end

@ts "kernel quadrature peak (_kq_range bisection + window) equals a full scan" begin
    I = ThreeBodyFC.Integrals
    function brute(tb, k1, Nu, Nv, Nw, cut)
        Emax = -Inf; imax = 1
        for i in eachindex(tb.s64)
            E = I._kq_E(tb, i, k1, Nu, Nv, Nw); E > Emax && (Emax = E; imax = i)
        end
        lo = imax; hi = imax
        while lo > 1 && I._kq_E(tb, lo - 1, k1, Nu, Nv, Nw) >= Emax - cut; lo -= 1; end
        while hi < length(tb.s64) && I._kq_E(tb, hi + 1, k1, Nu, Nv, Nw) >= Emax - cut; hi += 1; end
        (Emax, lo, hi, imax)
    end
    nbad = 0; ntot = 0
    for (eng, T) in ((KernelQuadrature(), Float64), (KernelQuadrature(BigFloat), BigFloat)), (ρu, ρv, ρw, cw) in ((1.0, 2.0, 3.0, 1.0), (0.05, 7.5, 0.3, 0.5), (40.0, 1e-3, 2.0, 2.0)), level in (0, 4)
        tb = I._kq_table(eng, T(ρu), T(ρv), T(ρw), T(cw), level)
        for k1 in (1, 2, 5, 17), Nu in (0, 1, 4, 13), Nv in (0, 2, 9), Nw in (0, 1, 6)
            ntot += 1
            I._kq_range(tb, k1, Nu, Nv, Nw, eng.cut) === brute(tb, k1, Nu, Nv, Nw, eng.cut) || (nbad += 1)
        end
    end
    @test ntot == 2 * 3 * 2 * 4 * 4 * 3 * 3 && nbad == 0
end

@ts "local order _local_order" begin
    st = [(k, M, big(-1) + big(M)^-5) for (k, M) in enumerate((100, 200, 400))]
    @test ThreeBodyFC._local_order(st) ≈ 5 atol = 1e-12
    @test isnan(ThreeBodyFC._local_order(st[1:2]))
    @test isnan(ThreeBodyFC._local_order([(1, 10, big(-1.0)), (2, 20, big(-1.0)), (3, 40, big(-1.0))]))
end

@ts "localization _peak_power" begin
    @test ThreeBodyFC._peak_power(3.9, 1.0, 0.0) == 0
    @test ThreeBodyFC._peak_power(6.0, 1.0, 0.0) == 1 == ThreeBodyFC._peak_power(6.0, 2.5, 0.0)
    @test ThreeBodyFC._peak_power(2.0739^2 / 0.07296, 1.0, 0.0) == 28
    @test ThreeBodyFC._peak_power(4.09, 2.0, 0.0) == 1
    @test ThreeBodyFC._peak_power(5.0, 1.0, -1.5) === nothing                        # 2γ + 2α ≤ 0
end

@ts "gauss_legendre01 terminates above 1086 bits" begin
    for bits in (256, 1088)
        x, w = setprecision(BigFloat, bits) do
            ThreeBodyFC.Integrals.gauss_legendre01(BigFloat, 24)
        end
        e = setprecision(BigFloat, bits) do
            maximum(abs(sum(w .* x .^ k) - 1 / BigFloat(k + 1)) for k in 0:47)
        end
        @test exponent(e + big(2.0)^-100000) < 8 - bits
    end
end

@ts "MPFR constants are computed before threads use them" begin
    setprecision(BigFloat, 1000) do
        ThreeBodyFC.Integrals.IntegralContext(BigFloat, KernelQuadrature(BigFloat))
        @test ThreeBodyFC.Integrals._MPFR_WARM[] >= 1000
    end
end

@ts "Gaussian in r₁₂ (η) with α ≠ β" begin
    I = ThreeBodyFC.Integrals
    setprecision(BigFloat, 256) do
        ctx = I.IntegralContext(BigFloat, KernelQuadrature(BigFloat), LogVariable()); ec = ThreeBodyFC.ElementCache{BigFloat}()
        w = I.gauss_weights(BigFloat, 4, 4, false)
        ABCD = [(0, 0, 0, 0), (2, 1, 0, 0), (1, 1, 3, -2), (3, 0, 1, -3), (0, 4, 2, 1)]
        for (a, b, c) in ((1.5, 0.5, 0.75), (0.25, 1.75, -0.125))          # without the Gaussian: the kernel route
            tab = I.gauss_table3(BigFloat, a, b, c, 0.0, (0, 4), 5, (-3, 6))
            @test all(abs(I.element_gauss(tab, w, k...) / element!(ec, ctx, k..., 0, a, b, c) - 1) < 1e-70 for k in ABCD)
        end
        # with the Gaussian: three-dimensional Gauss–Legendre sums in Float64
        tab = I.gauss_table3(BigFloat, 1.4, 0.3, -8.0, 2.0, (0, 4), 5, (-3, 6)); bat = I.gauss_table3(BigFloat, 0.3, 1.4, -8.0, 2.0, (0, 4), 5, (-3, 6))
        for (k, v) in ((0, 0, 0, 0) => 1.90732983208680e3, (2, 1, 0, 0) => 8.93419961374170e3, (0, 4, 2, 1) => 1.96873224252006e6)
            @test abs(I.element_gauss(tab, w, k...) / v - 1) < 1e-12
            @test abs(I.element_gauss(tab, w, k...) / I.element_gauss(bat, w, k[2], k[1], k[3], k[4]) - 1) < 1e-70
        end
    end
    # H₂⁺ with a valley and two one-sided sets: number type, bound and gain over the valley alone
    sys = ThreeBody(("1836.152701", "1836.152701", "1"), coulomb(1, 1, -1)); a = 1836.152701 / 1837.152701
    es = binary_exponents(ExponentSets([0.6695, a, a], [0.6695, 0.0, 0.0], [-2 * 5.9054 * 2.0, 0.6, 5.0]; η=[5.9054, 0.0, 0.0]))
    kw = (stages=2:2, rule=FCRule(seeds=[(0, 0, 0, 0, 0)], jmax=0), io=devnull, auto_precision=false)
    for (L, s, lo, hi) in ((0, 1, "-0.59713906312340", "-0.597135582326486"), (1, -1, "-0.596873738784279", "-0.596871538152990"))
        w = run_fc(sys, es; L=L, symmetry=Exchange(s), kw...)[1].E
        x = setprecision(() -> run_fc(sys, es; L=L, symmetry=Exchange(s), T=BigFloat, kw...)[1].E, BigFloat, 320)
        @test parse(BigFloat, lo) < w < parse(BigFloat, hi)
        @test abs(BigFloat(w) - x) < 1e-50
    end
    @test_throws ArgumentError ThreeBodyFC.check_exponents(ExponentSets([0.6, 1.0], [0.6, -0.5], [-9.0, 0.2]; η=[3.0, 0.0]))
end

@ts "gauss_table nodes are equally spaced (one rounded node left an error ∝ h)" begin
    t = ThreeBodyFC.gauss_table(BigFloat, 1.4720001220703125, -95.15512084960938, 22.940000534057617, (1, 14), (-4, 7))
    @test t.h > 1e-3
end

@ts "excited states without previous energies use the Cholesky path" begin
    es = binary_exponents(ExponentSets([1.0, 1.0, 1.0], [1.0, 0.5, 0.25], [0.0, 0.0, 0.0]))
    r = run_fc(ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)), es; stages=1:3, nstates=6, symmetry=Exchange(1), io=devnull)
    @test all(s -> s.method === :cholesky_lift && s.converged, r[end].states[2:end])
    @test issorted([s.E for s in r[end].states])
end

@ts "the precision is raised to the wide types" begin
    R = ThreeBodyFC._raised_type
    @test (R(Float64x4, 256), R(Wide256, 320), R(Wide256, 521), R(Wide512, 1024), R(Wide1024, 2048), R(BigFloat, 512)) ==
          (Wide256, WideFloat{8}, Wide512, Wide1024, BigFloat, BigFloat)
    @test [ThreeBodyFC._raised_name(W, 0) for W in ThreeBodyFC._WIDE_STEPS] == ["Wide256", "Wide364", "Wide512", "Wide676", "Wide1024"]
    # nearly equal sets: Wide256 fails at stage 4, which is solved again in Wide512
    sys = ThreeBody(("1", "1", "Inf"), coulomb(-1, -1, 2)); b = [1.75, 1.7578125, 1.765625]; io = IOBuffer(); d = mktempdir()
    es = ExponentSets(b, copy(b), [0.0, 0.0078125, 0.015625])
    r = run_fc(sys, es; stages=1:4, symmetry=Exchange(1), io=io, outdir=d)
    @test occursin("in Wide512", String(take!(io))) && r[end].E isa Wide512 && r[end].solution.method === :cholesky
    x = setprecision(() -> run_fc(sys, es; stages=4:4, symmetry=Exchange(1), T=BigFloat, io=devnull), BigFloat, 640)
    @test abs(BigFloat(r[end].E) - x[1].E) < 1e-70
    wf = load_wavefunction(d, 4)
    @test isdir(joinpath(d, "Wide512")) && eltype(wf.c) == Wide512
    v = expectation(sys, wf, [TotalEnergy()])[1]            # in the digits of the run, not of precision(BigFloat)
    @test v isa BigFloat && precision(v) == precision(Wide512) && abs(v - BigFloat(wf.E; precision=521)) < 1e-90
end

@ts "too few iterations: the iteration goes on from its last vector" begin
    si = ThreeBodyFC.lowest_eig_si; M = 40
    H = Matrix{T}(ThreeBodyFC.Diagonal(T[k == 1 ? 1 : 1 + T(k) / 10 for k in 1:M])) .+ T(1) / 1000; S = T[i == j for i in 1:M, j in 1:M]
    kw = (; chol! = ThreeBodyFC.chol_lower_persist!, maxit=6, rounds=2)
    a = si(H, S, T(-20); kw...); b = ThreeBodyFC._lowest(H, S, T(-20); kw...); c = si(H, S, T(0); maxit=300)
    @test !a[4] && b[4] && c[4] && b[3] > a[3]
    @test abs(b[1] - c[1]) < 1e-70
end

@ts "seed component hint for molecules with L ≥ 2" begin
    es = binary_exponents(ExponentSets([0.7], [0.7], [0.0])); hint(m, L; kw...) = (io = IOBuffer();
        run_fc(ThreeBody((m, m, "1"), coulomb(1, 1, -1)), es; stages=1:1, L=L, symmetry=Exchange(iseven(L) ? 1 : -1), io=io, kw...); occursin("seed_components=0:$L", String(take!(io))))
    @test hint("1836.152673426", 2) && !hint("1836.152673426", 2; seed_components=0:2) && !hint("1836.152673426", 1) && !hint("1", 2)
end

@ts "tables with a Gaussian: slow decay, large α − β" begin
    I = ThreeBodyFC.Integrals
    rel(x, y) = maximum(isnan(a) && isnan(b) ? 0.0 : Float64(abs(BigFloat(a) / BigFloat(b) - 1)) for (a, b) in zip(x.Q, y.Q))
    setprecision(BigFloat, 400) do
        for (a, b, c, η, p, m, q) in ((0.25, 1.75, -0.125, 0.0, (0, 4), 5, (-3, 6)), (30.0, 0.5, 0.25, 0.001, (1, 6), 9, (-4, 5)))
            t = I.gauss_table3(Wide256, a, b, c, η, p, m, q)
            @test rel(t, I.gauss_table3(BigFloat, a, b, c, η, p, m, q)) < 1e-77 && t.h > 1e-3
        end
        @test rel(I.gauss_table(Wide256, 40.0, -39.5, 0.01, (0, 8), (-6, 6)), I.gauss_table(BigFloat, 40.0, -39.5, 0.01, (0, 8), (-6, 6))) < 1e-77
        # E₁ against MPFR on both sides of the change from the series to the continued fraction
        W = Wide512; k = I._GaussConst{11}(1.0, 0.0, -1, 420)
        for x0 in (1e-20, 0.5, 15.0, 19.0, 21.0, 150.0, 900.0)
            xs = [W(x0) * (1 + W(l) / 23) for l in 0:7]; x = I.WideVec{11}(I.join_lanes(ntuple(l -> xs[l].c, 8)))
            v = I._e1(k, x, log(x) + I.WideVec(k.lna_γ), exp(-x))
            @test all(1:8) do l
                e = BigFloat(; precision=600); y = BigFloat(-xs[l]; precision=600)
                ccall((:mpfr_eint, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), e, y, Base.MPFR.MPFRRoundNearest)
                abs(BigFloat(v[l]; precision=600) / -e - 1) < 1e-110
            end
        end
    end
end

@ts "work on all threads with the first call of every kind alone" begin
    I = ThreeBodyFC.Integrals; n = 50; hits = zeros(Int, n); busy = Threads.Atomic{Int}(0); alone = trues(n)
    I._first_alone(n, i -> i % 3) do i
        Threads.atomic_add!(busy, 1); hits[i] += 1; alone[i] = i > 3 || busy[] == 1; Threads.atomic_sub!(busy, 1)
    end
    @test all(==(1), hits) && all(alone)
    I._first_alone(_ -> error(), 0, identity)
end
