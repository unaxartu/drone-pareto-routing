import itertools
import math

import pytest

from core.decoder import decode_pareto, decode_scalar, evaluate_sequence
from core.geometry import (convex_hull, offset_convex_vertices, orient, point_in_polygon,
                           segment_disk_length, segment_hits_polygon, segments_intersect)
from core.instance import Instance
from core.metrics import hypervolume_2d, hypervolume_3d, mean_pairwise_distance
from core.pareto import crowding_distance, dominates, fast_nondominated_sort, nondominated
from main import check_front, get_solver

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_orientation():
    assert orient((0, 0), (1, 0), (0, 1)) > 0
    assert orient((0, 0), (1, 0), (0, -1)) < 0
    assert orient((0, 0), (1, 1), (2, 2)) == 0


@pytest.mark.parametrize("seg1,seg2,expected", [
    (((0, 0), (10, 10)), ((0, 10), (10, 0)), True),
    (((0, 0), (5, 5)), ((5, 5), (10, 0)), True),
    (((0, 0), (10, 0)), ((5, 0), (15, 0)), True),
    (((0, 0), (4, 0)), ((5, 0), (9, 0)), False),
    (((0, 0), (10, 0)), ((0, 1), (10, 1)), False),
    (((0, 0), (10, 0)), ((5, 0), (5, 5)), True),
    (((0, 0), (10, 0)), ((5, 1), (5, 5)), False),
])
def test_segments_intersect(seg1, seg2, expected):
    assert segments_intersect(*seg1, *seg2) is expected
    assert segments_intersect(*seg2, *seg1) is expected


def test_point_in_polygon():
    assert point_in_polygon((5, 5), SQUARE)
    assert not point_in_polygon((15, 5), SQUARE)
    concave = [(0, 0), (10, 0), (10, 10), (5, 4), (0, 10)]
    assert not point_in_polygon((5, 8), concave)
    assert point_in_polygon((5, 2), concave)


def test_segment_hits_polygon():
    assert segment_hits_polygon((-5, 5), (15, 5), SQUARE)
    assert segment_hits_polygon((2, 2), (8, 8), SQUARE)
    assert not segment_hits_polygon((-5, -5), (-5, 15), SQUARE)


def test_segment_disk_length():
    assert segment_disk_length((-10, 0), (10, 0), (0, 0), 2) == pytest.approx(4)
    assert segment_disk_length((0, 0), (10, 0), (0, 0), 2) == pytest.approx(2)
    assert segment_disk_length((-10, 5), (10, 5), (0, 0), 2) == 0


def test_convex_hull_and_offsets():
    pts = [(0, 0), (10, 0), (10, 10), (0, 10), (5, 5), (3, 7)]
    assert set(convex_hull(pts)) == set(SQUARE)
    for p in offset_convex_vertices(SQUARE, 1.0):
        assert not point_in_polygon(p, SQUARE)


def test_dominance_and_filter():
    assert dominates((1, 1), (2, 2)) and not dominates((1, 3), (2, 2))
    class S:
        def __init__(self, f): self.objectives = f
    pts = [S((1, 5)), S((2, 2)), S((5, 1)), S((3, 3)), S((2, 2))]
    assert sorted(s.objectives for s in nondominated(pts)) == [(1, 5), (2, 2), (5, 1)]
    fronts = fast_nondominated_sort([(1, 5), (2, 2), (5, 1), (3, 3), (4, 4)])
    assert sorted(fronts[0]) == [0, 1, 2] and fronts[1] == [3] and fronts[2] == [4]
    cd = crowding_distance([(1, 5), (2, 2), (5, 1)])
    assert math.isinf(cd[0]) and math.isinf(cd[2]) and cd[1] > 0


def test_hypervolume():
    assert hypervolume_2d([(0.5, 0.5)], (1, 1)) == pytest.approx(0.25)
    assert hypervolume_2d([(0, 0.5), (0.5, 0)], (1, 1)) == pytest.approx(0.75)
    assert hypervolume_3d([(0.5, 0.5, 0.5)], (1, 1, 1)) == pytest.approx(0.125)
    assert hypervolume_3d([(0, 0, 0.5), (0.5, 0.5, 0)], (1, 1, 1)) == pytest.approx(0.5 + 0.25 * 0.5)
    assert mean_pairwise_distance([(0, 0), (3, 4)]) == pytest.approx(5)


@pytest.fixture(scope="module")
def small():
    return Instance.load("instances/scaling/scal_N06.json")


def test_instance_rebuild_matches_json(small):
    rebuilt = Instance.load("instances/scaling/scal_N06.json", rebuild=True)
    for i in range(small.n_nodes):
        for j in range(small.n_nodes):
            assert rebuilt.D[i][j] == pytest.approx(small.D[i][j], abs=1e-2)
    assert any(abs(small.C[i][j] - small.C[j][i]) > 1e-6 for i in range(small.n_nodes) for j in range(i))


def _brute_recharges(inst, perm):
    seq = [inst.hub] + list(perm) + [inst.hub]
    choices = [[-1] + [s for s in inst.chargers if s not in (seq[k], seq[k + 1])] for k in range(len(seq) - 1)]
    sols = []
    for combo in itertools.product(*choices):
        route = [inst.hub]
        for k, s in enumerate(combo):
            if s >= 0:
                route.append(s)
            route.append(seq[k + 1])
        d, r, n, ok, _ = evaluate_sequence(inst, route)
        if ok:
            sols.append((d, r, n))
    class S:
        def __init__(self, f): self.objectives = f
    return sorted(tuple(round(x, 6) for x in s.objectives) for s in nondominated([S(f) for f in sols]))


def test_decoder_is_exact(small):
    perm = small.destinations[:]
    for k in range(4):
        p = perm[k:] + perm[:k]
        got = sorted(tuple(round(x, 6) for x in r.objectives) for r in decode_pareto(small, p))
        assert got == _brute_recharges(small, p)


def test_scalar_decoder_consistent(small):
    p = small.destinations[::-1]
    best_pareto = min(r.distance for r in decode_pareto(small, p))
    best_scalar = min(l[1] for l in decode_scalar(small, p, 1.0, 0.0))
    assert best_scalar == pytest.approx(best_pareto)


@pytest.mark.parametrize("name", ["scal_N06", "scal_N07"])
def test_bb_equals_brute_force(name):
    inst = Instance.load(f"instances/scaling/{name}.json")
    res = get_solver("bb")(inst, time_limit=120)
    assert res["stats"]["proven_optimal"]
    allr = []
    for p in itertools.permutations(inst.destinations):
        allr += decode_pareto(inst, p)
    ref = sorted(tuple(round(x, 6) for x in r.objectives) for r in nondominated(allr))
    got = sorted(tuple(round(x, 6) for x in r.objectives) for r in res["front"])
    assert got == ref


@pytest.mark.parametrize("algo", ["bb", "geo", "mosa", "hybrid"])
def test_all_routes_feasible(algo):
    inst = Instance.load("instances/city_N10.json")
    res = get_solver(algo)(inst, seed=0, time_limit=20)
    assert res["front"]
    check_front(inst, res["front"])
    objs = [r.objectives for r in res["front"]]
    assert not any(dominates(a, b) for a in objs for b in objs)


def test_mosa_reproducible():
    inst = Instance.load("instances/scaling/scal_N08.json")
    a = get_solver("mosa")(inst, seed=7)["front"]
    b = get_solver("mosa")(inst, seed=7)["front"]
    assert [r.objectives for r in a] == [r.objectives for r in b]
