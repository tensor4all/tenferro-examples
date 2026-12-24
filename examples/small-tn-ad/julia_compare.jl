# One CPU Julia AD route per process. All site and MPO axes are column-major.
using LinearAlgebra
using SHA
using Statistics

function parse_args(args)
    keys = ("--mode", "--input", "--fixture-sha256", "--repeats")
    length(args) == 8 && Set(args[1:2:end]) == Set(keys) ||
        error("usage: julia_compare.jl --mode MODE --input PATH --fixture-sha256 HEX --repeats R")
    options = Dict(zip(args[1:2:end], args[2:2:end]))
    mode = options["--mode"]
    mode in ("zygote_loops", "zygote_omeinsum", "enzyme") || error("unknown mode $mode")
    repeats = parse(Int, options["--repeats"])
    repeats > 0 || error("--repeats must be positive")
    return (; mode, repeats, path=options["--input"], digest=options["--fixture-sha256"])
end

function check_norm(n)
    isfinite(n) && abs(n - 1) < 1e-12 || error("invalid squared norm $n")
end

function norm_transfer(n, ket, bra)
    left, _, right = size(ket)
    t = n * reshape(ket, left, 2 * right)
    return transpose(reshape(bra, 2 * left, right)) * reshape(t, 2 * left, right)
end

read_f64(io) = reinterpret(Float64, ltoh(read(io, UInt64)))

function read_fixture(path, digest)
    raw = read(path)
    actual = bytes2hex(sha256(raw))
    actual == digest || error("SHA-256 mismatch, expected $digest, got $actual")
    length(raw) >= 56 || error("truncated fixture header")
    io = IOBuffer(raw)
    L, chi = Int(ltoh(read(io, UInt64))), Int(ltoh(read(io, UInt64)))
    params = ntuple(_ -> read_f64(io), 5)
    if params == (1.0, 1.0, 0.0, 0.0, 0.0)
        model = "heisenberg"
    elseif params == (1.0, 0.8, 0.3, 0.2, 0.1)
        model = "complex-dm"
    else
        error("invalid model parameters $params")
    end
    2 <= L <= bytesavailable(io) ÷ 32 && chi > 0 || error("invalid L=$L, chi=$chi or short input")
    sites = Array{ComplexF64,3}[]
    n = ones(ComplexF64, 1, 1)
    left = 1
    for i in 1:L
        k = min(i, L - i)
        right = k >= Sys.WORD_SIZE - 1 ? chi : min(chi, 1 << k)
        count = Base.Checked.checked_mul(Base.Checked.checked_mul(left, 2), right)
        count <= bytesavailable(io) ÷ 16 || error("truncated site $i")
        data = [complex(read_f64(io), read_f64(io)) for _ in 1:count]
        all(isfinite, data) || error("non-finite site $i")
        a = reshape(data, left, 2, right)
        push!(sites, a)
        n = norm_transfer(n, a, conj.(a))
        left = right
    end
    eof(io) || error("trailing fixture bytes")
    check_norm(only(n))
    return sites, params, (; sites=L, chi, model, shapes=map(size, sites), fixture_sha256=actual)
end

function mpo(L, params)
    j, jz, dz, hx, hz = params
    plus = [0.0 1.0; 0.0 0.0]
    minus = transpose(plus)
    z = [0.5 0.0; 0.0 -0.5]
    W = zeros(ComplexF64, 5, 2, 2, 5)  # left, bra, ket, right
    W[1, :, :, 1] = W[5, :, :, 5] = Matrix{ComplexF64}(I, 2, 2)
    W[2, :, :, 1] = plus
    W[3, :, :, 1] = minus
    W[4, :, :, 1] = z
    W[5, :, :, 1] = -hz * z - hx * (plus + minus) / 2
    W[5, :, :, 2] = (j - im * dz) * minus / 2
    W[5, :, :, 3] = (j + im * dz) * plus / 2
    W[5, :, :, 4] = jz * z
    operators = fill(W, L)
    operators[1] = W[5:5, :, :, :]
    operators[end] = W[:, :, :, 1:1]
    return operators
end

function matrix_transfer(n, e, ket, bra, W)
    left, _, right = size(ket)
    w, v = size(W, 1), size(W, 4)
    next_n = norm_transfer(n, ket, bra)
    # Pack the contracted axes together for each GEMM. The bra is already
    # conjugated, so its matrix transpose must leave the entries unchanged.
    u = reshape(permutedims(e, (1, 3, 2)), left * w, left) * reshape(ket, left, 2 * right)
    u1 = reshape(u, left, w, 2, right)  # i w s b
    x = reshape(permutedims(u1, (1, 4, 2, 3)), left * right, 2 * w)
    y = reshape(permutedims(W, (1, 3, 2, 4)), 2 * w, 2 * v)
    u2 = reshape(x * y, left, right, 2, v)  # i b t v
    z = reshape(permutedims(u2, (1, 3, 2, 4)), 2 * left, right * v)
    next_e = transpose(reshape(bra, 2 * left, right)) * z
    return next_n, reshape(next_e, right, right, v)  # j b v
end

function load_packages(mode)
    packages = mode == "enzyme" ? ("Enzyme",) :
               mode == "zygote_loops" ? ("Zygote",) : ("Zygote", "OMEinsum")
    for name in packages
        Base.find_package(name) === nothing &&
            error("$mode requires $name. Add $name to the active Julia project or omit this arm.")
    end
    if mode == "enzyme"
        @eval import Enzyme
    else
        @eval import Zygote
    end
    if mode == "zygote_omeinsum"
        # Delay macro expansion as well as the import until this arm is selected.
        @eval using OMEinsum: @ein_str
        @eval function einsum_transfer(n, e, ket, bra, W)
            t = ein"ia,asb->isb"(n, ket)
            next_n = ein"isj,isb->jb"(bra, t)
            u1 = ein"iaw,asb->iwsb"(e, ket)
            u2 = ein"iwsb,wtsv->ibtv"(u1, W)
            next_e = ein"itj,ibtv->jbv"(bra, u2)
            return next_n, next_e
        end
    end
end

function zygote_step(sites, operators, transfer)
    result = Zygote.withgradient(sites) do xs
        n = ones(ComplexF64, 1, 1)
        e = ones(ComplexF64, 1, 1, 1)
        for i in eachindex(xs)
            a = xs[i]
            n, e = transfer(n, e, a, conj.(a), operators[i])
        end
        energy = e[1] / n[1]
        return real(energy), energy, n[1]  # only the first component is seeded
    end
    return (; energy=result.val[2], norm=result.val[3], gradient=only(result.grad))
end

function enzyme_objective!(bras, operators, aux)
    n = ones(ComplexF64, 1, 1)
    e = ones(ComplexF64, 1, 1, 1)
    for i in eachindex(bras)
        b = bras[i]
        n, e = matrix_transfer(n, e, conj.(b), b, operators[i])
    end
    energy = e[1] / n[1]
    aux[1], aux[2], aux[3] = imag(energy), real(n[1]), imag(n[1])
    return real(energy)
end

function enzyme_step(bras, operators)
    db = Enzyme.make_zero(bras)
    aux = zeros(3)
    _, primal = Enzyme.autodiff(Enzyme.ReverseWithPrimal, enzyme_objective!, Enzyme.Active,
                                Enzyme.Duplicated(bras, db), Enzyme.Const(operators),
                                Enzyme.Duplicated(aux, zeros(3)))
    # Reverse AD of a real scalar gives Euclidean derivatives in the input
    # coordinates. For B = conj(A), dB = dE/dx - i dE/dy. Convert inside step.
    return (; energy=complex(primal, aux[1]), norm=complex(aux[2], aux[3]),
            gradient=map(g -> conj.(g), db))
end

function make_step(mode, sites, operators)
    if mode == "enzyme"
        bras = map(a -> conj.(a), sites)
        return () -> enzyme_step(bras, operators)
    end
    transfer = mode == "zygote_loops" ? matrix_transfer : einsum_transfer
    return () -> zygote_step(sites, operators, transfer)
end

function validate(out, sites, reference)
    e = out.energy
    isfinite(e) && abs(imag(e)) < 1e-14 || error("invalid Hermitian energy $e")
    check_norm(out.norm)
    de = abs(e - reference.energy)
    de <= 1e-12 * (1 + abs(reference.energy)) || error("energy changed by $de")
    length(out.gradient) == length(sites) || error("incomplete site gradient")
    for i in eachindex(sites)
        g, ref = out.gradient[i], reference.gradient[i]
        size(g) == size(sites[i]) || error("site $i gradient shape $(size(g)), expected $(size(sites[i]))")
        all(isfinite, g) || error("non-finite gradient at site $i")
        for k in eachindex(g)
            dg = abs(g[k] - ref[k])
            dg <= 1e-11 * (1 + abs(ref[k])) || error("site $i gradient[$k] changed by $dg")
        end
    end
end

function steady_samples(step, sites, first, repeats)
    validate(step(), sites, first)  # one untimed warmup
    samples = Vector{Int}(undef, repeats)
    for i in eachindex(samples)
        start = time_ns()
        result = step()
        samples[i] = Int(time_ns() - start)
        samples[i] > 0 || error("invalid duration for iteration $i")
        validate(result, sites, first)
    end
    return (; samples, min=minimum(samples), median=median(samples), max=maximum(samples))
end

function measure(step, sites, repeats)
    prime = time_ns()
    while time_ns() - prime < 30_000_000
    end
    # Keep both call sites opaque to inference until the cold timer starts.
    start = time_ns()
    first = Base.invokelatest(step)
    cold = Int(time_ns() - start)
    cold > 0 || error("invalid first-gradient duration")
    validate(first, sites, first)
    stats = Base.invokelatest(steady_samples, step, sites, first, repeats)
    values = (; energy=first.energy, norm=first.norm, gradient=map(vec, first.gradient))
    return (; time_to_first_grad_ns=cold, iter_ns=stats, first=values)
end

function affinity()
    Sys.islinux() || return nothing
    line = only(filter(s -> startswith(s, "Cpus_allowed_list:"), readlines("/proc/self/status")))
    cpus = Int[]
    for item in split(strip(split(line, ':')[2]), ',')
        bounds = parse.(Int, split(item, '-'))
        append!(cpus, first(bounds):last(bounds))
    end
    return cpus
end

# Serialize only the types in the report. Construct the entire line before
# writing to stdout so an invalid value cannot leave a partial JSON report.
json(::Nothing) = "null"
function json(x::Real)
    isfinite(x) || error("non-finite JSON number $x")
    return string(x)
end
function json(s::AbstractString)
    escaped = replace(s, r"[\x00-\x1f\x22\x5c]" => m -> "\\u" * string(Int(only(m)), base=16, pad=4))
    return "\"" * escaped * "\""
end
json(z::Complex) = json((real(z), imag(z)))
json(xs::Union{Tuple,AbstractVector}) = "[" * join((json(x) for x in xs), ",") * "]"
function json(row::Union{NamedTuple,AbstractDict})
    fields = (json(string(k)) * ":" * json(v) for (k, v) in pairs(row))
    return "{" * join(fields, ",") * "}"
end

function main(args)
    Threads.nthreads() == 1 || error("run Julia with --threads=1")
    BLAS.set_num_threads(1)
    BLAS.get_num_threads() == 1 || error("BLAS did not honor the single-thread budget")
    sites, params, meta = read_fixture(args.path, args.digest)
    step = make_step(args.mode, sites, mpo(meta.sites, params))
    row = measure(step, sites, args.repeats)
    environment = (; julia=string(VERSION), julia_executable=joinpath(Sys.BINDIR, Base.julia_exename()),
                   julia_threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
                   blas_config=string(BLAS.get_config()), affinity=affinity())
    report = (; meta..., engine_threads=1, warmup_iterations=1, repeats=args.repeats,
              environment, measurements=Dict("julia_" * args.mode => row))
    println(json(report))
end

# Separate top-level calls make the selected package methods visible to main.
const OPTIONS = parse_args(ARGS)
load_packages(OPTIONS.mode)
main(OPTIONS)
