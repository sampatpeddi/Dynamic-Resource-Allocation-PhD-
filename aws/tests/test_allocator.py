import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from allocator import ResourceAllocator, speedup


def test_useful_kmax_shrinks_as_overhead_grows():
    ks = [ResourceAllocator(kmax=8, alpha=a).useful_kmax() for a in (0.08, 0.27, 0.6, 1.15)]
    assert ks == sorted(ks, reverse=True) and ks[0] >= 6 and ks[-1] == 1


def test_never_uses_parallelism_that_is_slower_than_serial():
    a = ResourceAllocator(kmax=8, alpha=1.15)
    assert speedup(2, 1.15) < 1
    assert a.required(30, 0.5, 3).k == 1                 # tight deadline, but 2 workers would be slower


def test_memory_does_not_force_extra_workers_when_parallelism_is_poor():
    assert ResourceAllocator(kmax=8, alpha=1.15).required(30, 9.0, 25).k == 1


def test_smallest_k_that_meets_deadline():
    a = ResourceAllocator(kmax=8, alpha=0.08, margin=1.0, min_time=0.0)
    assert a.required(10, 0.5, 20).k == 1                # fits on one worker
    r = a.required(40, 0.5, 12)                          # needs several
    assert r.feasible and 1 < r.k < 8 and r.est_time <= 12
    assert a.required(40, 0.5, 12).k == next(k for k in range(1, 9) if 40 / speedup(k, 0.08) <= 12)


def test_unreachable_deadline_reports_infeasible_with_best_effort():
    r = ResourceAllocator(kmax=8, alpha=0.08, min_time=0.0).required(400, 0.5, 5)
    assert not r.feasible and r.k > 1
