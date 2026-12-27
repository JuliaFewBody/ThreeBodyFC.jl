# Process-level helpers: releasing memory to the OS and CPU time.

# Drop the threads' last-task references (assembly tables, Cholesky storage), run a full GC and return freed heap to the
# OS (malloc_trim, Linux). Only on the root task (not when auto_exponents evaluates candidates in parallel). With `M`, small
# matrices skip it.
_release!() = current_task() === Base.roottask ? (release_task_refs(); GC.gc(); _trim_heap(); nothing) : nothing
_release!(M::Integer) = M >= _RELEASE_MIN ? _release!() : nothing
const _RELEASE_MIN = 2000
_trim_heap() = (Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0); nothing)

"CPU time of this process in seconds (from /proc on Linux; NaN otherwise)."
function cputime()
    try
        f = split(read("/proc/self/stat", String))
        (parse(Int, f[14]) + parse(Int, f[15])) / 100
    catch
        NaN
    end
end
