"""Unit tests for manifold.ica_lens (no GPU or network required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from manifold.ica_lens import (
    IcaComponentMeta,
    IcaExtractionRow,
    IcaLensConfig,
    IcaLensWeights,
    chunk_token_ids,
    load_ica_parquet,
    parse_components_meta,
    parse_ica_config,
    pool_chunk_vectors,
    project_activations,
    save_ica_parquet,
    top_steering_directions,
)
from manifold.types import Err, Ok


def _make_lens(apply_b_dec: bool = True) -> IcaLensWeights:
    cfg = IcaLensConfig(
        repo_id="test/repo",
        layer_index=15,
        hook_name="blocks.15.hook_resid_post",
        base_model="Qwen/Qwen3.5-9B-Base",
        d_in=3,
        d_sae=2,
        apply_b_dec_to_input=apply_b_dec,
        prepend_bos=True,
        context_size=1024,
        neuronpedia_id="test/15",
    )
    w_enc = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]], dtype=np.float64)
    w_dec = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64)
    b_dec = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    b_enc = np.zeros(2, dtype=np.float64)
    comps = (
        IcaComponentMeta(
            0, sign=-1, writing_norm=2.0, strength=0.3, skewness=-5.0, excess_kurtosis=50.0
        ),
        IcaComponentMeta(
            1, sign=1, writing_norm=4.0, strength=0.2, skewness=4.0, excess_kurtosis=30.0
        ),
    )
    return IcaLensWeights(cfg, w_enc, w_dec, b_dec, b_enc, comps)


def test_parse_ica_config_valid_and_invalid() -> None:
    raw: dict[str, object] = {
        "d_in": 4096,
        "d_sae": 4096,
        "apply_b_dec_to_input": True,
        "metadata": {
            "hook_name": "blocks.15.hook_resid_post",
            "model_name": "Qwen/Qwen3.5-9B-Base",
            "prepend_bos": True,
            "context_size": 1024,
            "neuronpedia_id": "qwen3.5-9b-pt/15-icalens-res",
        },
    }
    res = parse_ica_config(raw, repo_id="neuronpedia/icalens-qwen3.5-9b-pt", layer_index=15)
    assert isinstance(res, Ok)
    assert res.value.base_model == "Qwen/Qwen3.5-9B-Base"
    assert res.value.d_in == 4096

    bad = parse_ica_config(
        {"d_in": 0, "d_sae": 10, "metadata": {"hook_name": "h", "model_name": "m"}}, "r", 0
    )
    assert isinstance(bad, Err)


def test_parse_components_meta_guards() -> None:
    ok_res = parse_components_meta(
        {
            "components": [
                {
                    "index": 0,
                    "sign": -1,
                    "writing_norm": 1.25,
                    "strength": 0.4,
                    "skewness": -2.0,
                    "excess_kurtosis": 10.0,
                }
            ]
        }
    )
    assert isinstance(ok_res, Ok)
    assert len(ok_res.value) == 1

    bad_sign = parse_components_meta(
        {
            "components": [
                {
                    "index": 0,
                    "sign": 0,
                    "writing_norm": 1.0,
                    "strength": 0.1,
                    "skewness": 0.0,
                    "excess_kurtosis": 0.0,
                }
            ]
        }
    )
    assert isinstance(bad_sign, Err)


def test_project_activations_standardized_and_relu() -> None:
    lens = _make_lens(apply_b_dec=True)
    x = np.array([[3.0, 1.0, 0.5], [1.0, -3.0, 0.5]], dtype=np.float64)
    # x - b_dec = [[2, 2, 0], [0, -2, 0]]
    # pre_act = [[2, 4], [0, -4]]
    # scales = [-2, 4] -> standardized = [[-1, 1], [0, -1]]
    std = project_activations(x, lens, standardized=True, apply_relu=False)
    assert isinstance(std, Ok)
    np.testing.assert_allclose(std.value, np.array([[-1.0, 1.0], [0.0, -1.0]]))

    relu = project_activations(x, lens, apply_relu=True)
    assert isinstance(relu, Ok)
    np.testing.assert_allclose(relu.value, np.array([[2.0, 4.0], [0.0, 0.0]]))


def test_project_activations_rejects_nan_and_bad_shape() -> None:
    lens = _make_lens()
    nan_x = np.array([[1.0, np.nan, 0.0]], dtype=np.float64)
    assert isinstance(project_activations(nan_x, lens), Err)
    bad_shape = np.zeros((2, 4), dtype=np.float64)
    assert isinstance(project_activations(bad_shape, lens), Err)


def test_chunk_and_pool_vectors() -> None:
    chunks = chunk_token_ids(list(range(10)), chunk_size=4, overlap=1)
    assert isinstance(chunks, Ok)
    assert chunks.value == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]

    vecs = np.array([[1.0, 3.0], [5.0, 1.0]], dtype=np.float64)
    pooled = pool_chunk_vectors(vecs, [1, 3])
    assert isinstance(pooled, Ok)
    np.testing.assert_allclose(pooled.value, np.array([4.0, 1.5]))

    assert isinstance(pool_chunk_vectors(vecs, [0, 3]), Err)
    assert isinstance(pool_chunk_vectors(vecs, [1]), Err)


def test_top_steering_directions_are_unit_norm() -> None:
    lens = _make_lens()
    scores = np.array([[0.1, 5.0], [0.2, 4.0]], dtype=np.float64)
    res = top_steering_directions(scores, lens, k=2)
    assert isinstance(res, Ok)
    assert res.value[0].component_index == 1
    for item in res.value:
        np.testing.assert_allclose(np.linalg.norm(item.direction), 1.0)


def test_parquet_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "ica_test.parquet"
    rows = (
        IcaExtractionRow("d1", "USA", 2020, "ungd", 15, 100, 1, np.array([1.5, -2.5])),
        IcaExtractionRow("d2", "CHN", 2021, "ungd", 15, 250, 2, np.array([-0.5, 0.25])),
    )
    saved = save_ica_parquet(rows, path)
    assert isinstance(saved, Ok)
    loaded = load_ica_parquet(path)
    assert isinstance(loaded, Ok)
    assert len(loaded.value) == 2
    assert loaded.value[0].doc_id == "d1"
    np.testing.assert_allclose(loaded.value[1].scores, rows[1].scores)
