import pytest
import torch

from coresets import accrete
from coresets.pytorch import fps, voronoi_fps


def make_points(n_rows, dim=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n_rows, dim, dtype=torch.float64, generator=generator)


def separation_and_coverage(X, selected):
    distances = torch.cdist(X, X[selected])
    coverage = distances.min(dim=1).values.max().item()

    within = torch.cdist(X[selected], X[selected])
    within.fill_diagonal_(float("inf"))
    separation = within.min().item()

    return separation, coverage


def test_fps_picks_the_farthest_row():
    X = make_points(300)
    selected, epsilons, _, _ = fps(X, 20)

    for i in range(1, 20):
        to_selected = torch.cdist(X, X[selected[:i]]).min(dim=1).values
        assert int(to_selected.argmax()) == int(selected[i])
        assert torch.isclose(to_selected.max() ** 2, epsilons[i])


def test_voronoi_fps_matches_fps():
    X = make_points(500)

    plain = fps(X, 64)[0]
    pruned = voronoi_fps(X, 64)[0]

    assert torch.equal(plain, pruned)


def test_accrete_without_candidates_keeps_an_fps_anchor():
    X = make_points(256)
    anchor_order = fps(X, 256)[0]
    no_candidates = X[:0]

    coreset = accrete(X, no_candidates, anchor_order, max_level=8, verbose=False)

    for k in range(1, 9):
        assert set(coreset[: 2**k].tolist()) == set(anchor_order[: 2**k].tolist())


def test_accrete_levels_are_nested_and_keep_the_guarantee():
    X = make_points(400)
    X_anchor = X[:256]
    X_candidates = 3.0 * X[256:]
    anchor_order = fps(X_anchor, 256)[0]

    coreset = accrete(
        X_anchor,
        X_candidates,
        anchor_order,
        max_level=8,
        verbose=False,
    ).tolist()

    assert len(set(coreset)) == len(coreset) == 256
    assert any(index >= 256 for index in coreset)

    pool = torch.cat([X_anchor, X_candidates])

    for k in range(1, 9):
        separation, coverage = separation_and_coverage(pool, coreset[: 2**k])
        assert separation >= coverage * (1 - 1e-9)


def test_max_level_sets_the_number_of_points():
    X = make_points(100)
    anchor_order = fps(X, 100)[0]

    coreset = accrete(X, X[:0], anchor_order, max_level=5, verbose=False)
    assert len(coreset) == 2**5

    with pytest.raises(ValueError, match="needs 128 points"):
        accrete(X, X[:0], anchor_order, max_level=7, verbose=False)
