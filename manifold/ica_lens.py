"""Strictly typed ICA Lens loader, projection math, chunk pooling, and parquet I/O."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from manifold.types import Err, FloatArray, Ok, Result

DEFAULT_ICA_REPO = "neuronpedia/icalens-qwen3.5-9b-pt"
DEFAULT_LAYER_INDEX = 15
DEFAULT_HF_CACHE = Path(r"E:\~Projects\Personal-Bennico\governance-manifold\.cache\hf")


@dataclass(frozen=True, slots=True)
class IcaComponentMeta:
    """Per-component metadata from Neuronpedia icalens_components.json."""

    index: int
    sign: int
    writing_norm: float
    strength: float
    skewness: float
    excess_kurtosis: float


@dataclass(frozen=True, slots=True)
class IcaLensConfig:
    """Parsed SAELens cfg.json metadata for one ICA Lens layer."""

    repo_id: str
    layer_index: int
    hook_name: str
    base_model: str
    d_in: int
    d_sae: int
    apply_b_dec_to_input: bool
    prepend_bos: bool
    context_size: int
    neuronpedia_id: str


@dataclass(frozen=True, slots=True)
class IcaLensWeights:
    """Loaded ICA Lens projection matrices and component metadata."""

    config: IcaLensConfig
    w_enc: FloatArray
    w_dec: FloatArray
    b_dec: FloatArray
    b_enc: FloatArray
    components: tuple[IcaComponentMeta, ...]

    @property
    def d_in(self) -> int:
        return self.config.d_in

    @property
    def d_sae(self) -> int:
        return self.config.d_sae


@dataclass(frozen=True, slots=True)
class TextRecord:
    """Input document record for residual-stream ICA extraction."""

    doc_id: str
    iso3: str
    year: int
    channel: str
    text: str


@dataclass(frozen=True, slots=True)
class IcaExtractionRow:
    """Pooled ICA component scores for one extracted document."""

    doc_id: str
    iso3: str
    year: int
    channel: str
    layer_index: int
    n_tokens: int
    n_chunks: int
    scores: FloatArray


@dataclass(frozen=True, slots=True)
class SteeringDirection:
    """Unit-norm decoder direction for causal activation steering."""

    component_index: int
    direction: FloatArray
    sign: int
    writing_norm: float
    strength: float


def ensure_local_hf_env(hf_home: Path = DEFAULT_HF_CACHE) -> None:
    """Pin Hugging Face cache environment variables inside the repo cache."""
    resolved = str(hf_home.resolve())
    hub = str((hf_home / "hub").resolve())
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "hub").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = resolved
    os.environ["HF_HUB_CACHE"] = hub


def parse_ica_config(
    raw: dict[str, object],
    repo_id: str,
    layer_index: int,
) -> Result[IcaLensConfig]:
    """Parse and validate a SAELens cfg.json mapping into IcaLensConfig."""
    try:
        meta = cast(dict[str, object], raw["metadata"])
        d_in = int(cast(int, raw["d_in"]))
        d_sae = int(cast(int, raw["d_sae"]))
        hook_name = str(meta["hook_name"])
        base_model = str(meta["model_name"])
        apply_b_dec = bool(raw.get("apply_b_dec_to_input", True))
        prepend_bos = bool(meta.get("prepend_bos", True))
        context_size = int(cast(int, meta.get("context_size", 1024)))
        neuronpedia_id = str(meta.get("neuronpedia_id", ""))
    except (KeyError, TypeError, ValueError) as exc:
        return Err(message=f"Invalid cfg.json: {exc}", stage="parse_ica_config")

    if d_in <= 0 or d_sae <= 0:
        return Err(
            message=f"Dimensions must be positive, got d_in={d_in}, d_sae={d_sae}",
            stage="parse_ica_config",
        )
    return Ok(
        IcaLensConfig(
            repo_id=repo_id,
            layer_index=layer_index,
            hook_name=hook_name,
            base_model=base_model,
            d_in=d_in,
            d_sae=d_sae,
            apply_b_dec_to_input=apply_b_dec,
            prepend_bos=prepend_bos,
            context_size=context_size,
            neuronpedia_id=neuronpedia_id,
        )
    )


def parse_components_meta(raw: dict[str, object]) -> Result[tuple[IcaComponentMeta, ...]]:
    """Parse Neuronpedia icalens_components.json into typed component metadata."""
    items = raw.get("components")
    if not isinstance(items, list) or not items:
        return Err(message="components list missing or empty", stage="parse_components_meta")

    parsed: list[IcaComponentMeta] = []
    try:
        for entry in items:
            d = cast(dict[str, object], entry)
            sign = int(cast(int, d["sign"]))
            norm = float(cast(float, d["writing_norm"]))
            if sign not in (-1, 1) or norm <= 0.0:
                return Err(
                    message=f"Invalid sign={sign} or writing_norm={norm}",
                    stage="parse_components_meta",
                )
            parsed.append(
                IcaComponentMeta(
                    index=int(cast(int, d["index"])),
                    sign=sign,
                    writing_norm=norm,
                    strength=float(cast(float, d["strength"])),
                    skewness=float(cast(float, d["skewness"])),
                    excess_kurtosis=float(cast(float, d["excess_kurtosis"])),
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        return Err(message=f"Invalid component entry: {exc}", stage="parse_components_meta")
    return Ok(tuple(parsed))


def load_ica_lens_from_hf(
    repo_id: str = DEFAULT_ICA_REPO,
    layer_index: int = DEFAULT_LAYER_INDEX,
    hf_home: Path = DEFAULT_HF_CACHE,
) -> Result[IcaLensWeights]:
    """Download and load one ICA Lens layer from Hugging Face safetensors/json."""
    ensure_local_hf_env(hf_home)
    layer_dir = f"blocks.{layer_index}.hook_resid_post"
    try:
        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{layer_dir}/cfg.json"))
        comp_path = Path(
            hf_hub_download(repo_id=repo_id, filename=f"{layer_dir}/icalens_components.json")
        )
        wt_path = Path(
            hf_hub_download(repo_id=repo_id, filename=f"{layer_dir}/sae_weights.safetensors")
        )
        raw_cfg = cast(dict[str, object], json.loads(cfg_path.read_text(encoding="utf-8")))
        raw_comp = cast(dict[str, object], json.loads(comp_path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        return Err(message=f"Failed to download ICA Lens: {exc}", stage="load_ica_lens_from_hf")

    cfg_res = parse_ica_config(raw_cfg, repo_id=repo_id, layer_index=layer_index)
    if isinstance(cfg_res, Err):
        return cfg_res
    comp_res = parse_components_meta(raw_comp)
    if isinstance(comp_res, Err):
        return comp_res

    try:
        with safe_open(str(wt_path), framework="numpy", device="cpu") as f:
            w_enc = np.asarray(f.get_tensor("W_enc"), dtype=np.float64)
            w_dec = np.asarray(f.get_tensor("W_dec"), dtype=np.float64)
            b_dec = np.asarray(f.get_tensor("b_dec"), dtype=np.float64)
            b_enc = np.asarray(f.get_tensor("b_enc"), dtype=np.float64)
    except (OSError, KeyError, ValueError) as exc:
        return Err(message=f"Failed to read safetensors: {exc}", stage="load_ica_lens_from_hf")

    return validate_lens_weights(cfg_res.value, w_enc, w_dec, b_dec, b_enc, comp_res.value)


def validate_lens_weights(
    config: IcaLensConfig,
    w_enc: FloatArray,
    w_dec: FloatArray,
    b_dec: FloatArray,
    b_enc: FloatArray,
    components: tuple[IcaComponentMeta, ...],
) -> Result[IcaLensWeights]:
    """Verify matrix shapes and finiteness for loaded ICA Lens tensors."""
    expected_2d = (config.d_in, config.d_sae)
    expected_dec = (config.d_sae, config.d_in)
    if w_enc.shape != expected_2d or w_dec.shape != expected_dec:
        return Err(
            message=f"Shape mismatch: W_enc={w_enc.shape}, W_dec={w_dec.shape}",
            stage="validate_lens_weights",
        )
    if b_dec.shape != (config.d_in,) or b_enc.shape != (config.d_sae,):
        return Err(
            message=f"Bias shape mismatch: b_dec={b_dec.shape}, b_enc={b_enc.shape}",
            stage="validate_lens_weights",
        )
    if len(components) != config.d_sae:
        return Err(
            message=f"Component count {len(components)} != d_sae {config.d_sae}",
            stage="validate_lens_weights",
        )
    for arr in (w_enc, w_dec, b_dec, b_enc):
        if not np.all(np.isfinite(arr)):
            return Err(message="Non-finite value in ICA weights", stage="validate_lens_weights")
    return Ok(
        IcaLensWeights(
            config=config,
            w_enc=w_enc,
            w_dec=w_dec,
            b_dec=b_dec,
            b_enc=b_enc,
            components=components,
        )
    )


def project_activations(
    activations: FloatArray,
    lens: IcaLensWeights,
    *,
    standardized: bool = True,
    apply_relu: bool = False,
) -> Result[FloatArray]:
    """Project residual-stream activations [N, d_in] into ICA component space [N, d_sae]."""
    if activations.ndim != 2 or activations.shape[1] != lens.d_in:
        return Err(
            message=f"Expected shape [N, {lens.d_in}], got {activations.shape}",
            stage="project_activations",
        )
    if not np.all(np.isfinite(activations)):
        return Err(message="Input activations contain NaN or Inf", stage="project_activations")

    x = activations - lens.b_dec if lens.config.apply_b_dec_to_input else activations
    pre_act = x @ lens.w_enc + lens.b_enc
    if apply_relu:
        out = np.maximum(0.0, pre_act)
    elif standardized:
        scales = np.array(
            [c.sign * c.writing_norm for c in lens.components],
            dtype=np.float64,
        )
        out = pre_act / scales
    else:
        out = pre_act

    if not np.all(np.isfinite(out)):
        return Err(message="Projected scores contain NaN or Inf", stage="project_activations")
    return Ok(out)


def top_steering_directions(
    scores: FloatArray,
    lens: IcaLensWeights,
    k: int = 10,
) -> Result[tuple[SteeringDirection, ...]]:
    """Return top-k unit-norm decoder directions ranked by mean absolute score."""
    if scores.ndim != 2 or scores.shape[1] != lens.d_sae or scores.shape[0] == 0:
        return Err(
            message=f"Invalid scores shape {scores.shape} for d_sae={lens.d_sae}",
            stage="top_steering_directions",
        )
    k_clamped = max(1, min(k, lens.d_sae))
    mean_abs = np.mean(np.abs(scores), axis=0)
    top_idx = np.argsort(-mean_abs)[:k_clamped]
    directions: list[SteeringDirection] = []
    for raw_i in top_idx:
        idx = int(raw_i)
        vec = lens.w_dec[idx].copy()
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        meta = lens.components[idx]
        directions.append(
            SteeringDirection(
                component_index=idx,
                direction=vec,
                sign=meta.sign,
                writing_norm=meta.writing_norm,
                strength=meta.strength,
            )
        )
    return Ok(tuple(directions))


def chunk_token_ids(
    token_ids: Sequence[int],
    chunk_size: int,
    overlap: int = 0,
) -> Result[list[list[int]]]:
    """Split token IDs into deterministic overlapping chunks."""
    if chunk_size <= 0:
        return Err(message=f"chunk_size must be positive, got {chunk_size}", stage="chunk")
    if overlap < 0 or overlap >= chunk_size:
        return Err(message=f"Invalid overlap={overlap} for chunk_size={chunk_size}", stage="chunk")
    if not token_ids:
        return Err(message="token_ids must be non-empty", stage="chunk")

    step = chunk_size - overlap
    chunks: list[list[int]] = []
    start = 0
    total = len(token_ids)
    while start < total:
        end = min(start + chunk_size, total)
        chunks.append(list(token_ids[start:end]))
        if end == total:
            break
        start += step
    return Ok(chunks)


def pool_chunk_vectors(
    vectors: FloatArray,
    token_counts: Sequence[int],
) -> Result[FloatArray]:
    """Token-weighted mean pool over chunk activation vectors [C, D]."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        return Err(message=f"Expected non-empty 2D vectors, got {vectors.shape}", stage="pool")
    if len(token_counts) != vectors.shape[0]:
        return Err(
            message=f"token_counts length {len(token_counts)} != chunks {vectors.shape[0]}",
            stage="pool",
        )
    if not np.all(np.isfinite(vectors)):
        return Err(message="Chunk vectors contain NaN or Inf", stage="pool")

    weights = np.asarray(token_counts, dtype=np.float64)
    total = float(weights.sum())
    if np.any(weights <= 0.0) or total <= 0.0:
        return Err(message="All token counts must be strictly positive", stage="pool")

    pooled = (weights[:, None] * vectors).sum(axis=0) / total
    if not np.all(np.isfinite(pooled)):
        return Err(message="Pooled vector contains NaN or Inf", stage="pool")
    return Ok(pooled)


def save_ica_parquet(rows: Sequence[IcaExtractionRow], path: Path) -> Result[Path]:
    """Persist extracted document ICA scores into a compact parquet file."""
    if not rows:
        return Err(message="Cannot save empty rows to parquet", stage="save_ica_parquet")
    n_comp = rows[0].scores.shape[0]
    for row in rows:
        if row.scores.shape != (n_comp,) or not np.all(np.isfinite(row.scores)):
            return Err(
                message=f"Invalid scores for doc_id={row.doc_id}",
                stage="save_ica_parquet",
            )

    matrix = np.vstack([r.scores for r in rows]).astype(np.float32, copy=False)
    columns: dict[str, object] = {
        "doc_id": [r.doc_id for r in rows],
        "iso3": [r.iso3 for r in rows],
        "year": np.array([r.year for r in rows], dtype=np.int32),
        "channel": [r.channel for r in rows],
        "layer_index": np.array([r.layer_index for r in rows], dtype=np.int32),
        "n_tokens": np.array([r.n_tokens for r in rows], dtype=np.int32),
        "n_chunks": np.array([r.n_chunks for r in rows], dtype=np.int32),
    }
    for i in range(n_comp):
        columns[f"ica_{i:04d}"] = matrix[:, i]

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    pq.write_table(table, str(path), compression="zstd")
    return Ok(path)


def load_ica_parquet(path: Path) -> Result[tuple[IcaExtractionRow, ...]]:
    """Load extracted document ICA scores back from parquet."""
    if not path.exists():
        return Err(message=f"Parquet file not found: {path}", stage="load_ica_parquet")
    df = pd.read_parquet(str(path))
    score_cols = sorted(c for c in df.columns if c.startswith("ica_"))
    if not score_cols:
        return Err(message="No ica_* score columns found", stage="load_ica_parquet")
    matrix = df[score_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        return Err(message="Parquet contains NaN or Inf scores", stage="load_ica_parquet")

    rows: list[IcaExtractionRow] = []
    for i in range(len(df)):
        rows.append(
            IcaExtractionRow(
                doc_id=str(df["doc_id"].iat[i]),
                iso3=str(df["iso3"].iat[i]),
                year=int(df["year"].iat[i]),
                channel=str(df["channel"].iat[i]),
                layer_index=int(df["layer_index"].iat[i]),
                n_tokens=int(df["n_tokens"].iat[i]),
                n_chunks=int(df["n_chunks"].iat[i]),
                scores=matrix[i].copy(),
            )
        )
    return Ok(tuple(rows))
