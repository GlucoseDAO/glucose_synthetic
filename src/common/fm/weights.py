"""One downloader, one manifest, for every foundation model in the registry.

Reproducing a scored row means fetching *the same weights*, not merely the same
repository -- upstream repositories move. So each entry here carries a pinned
revision, ``glucose fm download`` records the revision it actually resolved, and
the recorded file is what a second person replays.

Registry: ``docs/metabonet/models/FOUNDATION_MODELS.md``. Entries exist for models we
have not implemented yet; a downloader is useful before an adapter exists,
because Stage 0 fills a shared ``HF_HOME`` from a node with internet and the
cluster then runs with ``HF_HUB_OFFLINE=1``.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class WeightSpec:
    """One downloadable checkpoint, pinned."""

    name: str
    repo_id: str
    revision: str | None
    group: str
    params: str
    note: str = ""
    gated: bool = False
    implemented: bool = False
    allow_patterns: tuple[str, ...] = field(default=())


# Revisions read from the Hugging Face API on 2026-09-13 and cross-checked
# against the registry. `revision=None` means nothing is pinned yet: the
# download records whatever sha it resolved, and that value belongs here.
FM_WEIGHTS: tuple[WeightSpec, ...] = (
    WeightSpec(
        name="citras-fm",
        repo_id="hitachi-nlp/citras-fm",
        revision="8633940936e1a401aa9d97d92cc0784fd6129ca6",
        group="citras",
        params="7.2M",
        note="Native 24-step horizon; past-only observed covariates.",
        implemented=True,
    ),
    WeightSpec(
        name="t0-alpha",
        repo_id="theforecastingcompany/t0-alpha",
        revision="9b02c5f4bb6c89ba15d9fa74554018fe6464220b",
        group="t0",
        params="102M",
        note=(
            "Ungated as of 2026-09-18: the repository reports `gated: false` and "
            "`private: false` to an anonymous API request, and model.safetensors at "
            "the pinned revision returns 406,601,492 bytes with a readable "
            "safetensors header over plain HTTPS with no token. It was genuinely "
            "gated earlier -- the download returned 403 on 2026-09-15 at 20:55 UTC "
            "and the wave-18 arms sat unlaunchable until Anton put a Hugging Face "
            "token on the server on 2026-09-16 -- so this flag records that upstream "
            "opened the repository, not that the earlier reading was wrong."
        ),
        implemented=True,
    ),
    WeightSpec(
        name="chronos-2-small",
        repo_id="autogluon/chronos-2-small",
        revision="ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
        group="chronos",
        params="28M",
        note="Start here; confirm findings on amazon/chronos-2.",
        implemented=True,
    ),
    WeightSpec(
        name="chronos-2",
        repo_id="amazon/chronos-2",
        revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
        group="chronos",
        params="120M",
        note="Past and known-future covariates; first-party fine-tune.",
        implemented=True,
    ),
    WeightSpec(
        name="tabpfn-v2-regressor",
        repo_id="Prior-Labs/TabPFN-v2-reg",
        revision="4972a65a1b30806315c6f92499959ffbfc69a673",
        group="tabpfn",
        params="~11M",
        note=(
            "The regression backbone, 44 MB. The default checkpoint of the family, and "
            "the reason is its prior: documented synthetic data from structural causal "
            "models, so no glucose cohort can be inside it and a contamination test can "
            "rest on it. An earlier note here said it is the only version a headless "
            "node can fetch; that was wrong, and tabpfn_baselines/backend.py carries "
            "the correction."
        ),
        implemented=True,
        allow_patterns=("tabpfn-v2-regressor.ckpt", "config.json", "README.md"),
    ),
    WeightSpec(
        name="tabpfn-v2.5-regressor",
        repo_id="Prior-Labs/tabpfn_2_5",
        revision="6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b",
        group="tabpfn",
        params="~11M",
        note=(
            "The v2.5 regressor, 41 MB, loaded by W23.2. Its inference config declares "
            "50,000 samples and 2,000 features where v2 declares 10,000 and 500, so the "
            "32,768-row context this family runs is inside the regime v2.5 was fitted "
            "for and three times outside v2's. The package would accept a licence in a "
            "browser before downloading it, which is why the login node stages it "
            "instead with slurm/prepare_tabpfn_weights.sh; the repository itself is "
            "ungated and the file resolves with no token."
        ),
        implemented=True,
        allow_patterns=(
            "tabpfn-v2.5-regressor-v2.5_default.ckpt",
            "config.json",
            "README.md",
        ),
    ),
    WeightSpec(
        name="timesfm-3.0",
        repo_id="google/timesfm-3.0-pytorch",
        revision="43046b85ec22d584a13f8098c2ed39c889e129c2",
        group="timesfm",
        params="331M",
        note="No adapter yet. Top of fev-bench covariate-informed.",
    ),
    WeightSpec(
        name="timesfm-2.5",
        repo_id="google/timesfm-2.5-200m-pytorch",
        revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
        group="timesfm",
        params="200M",
        note="No adapter yet. The fallback with a documented LoRA example.",
    ),
    WeightSpec(
        name="toto-2.0-22m",
        repo_id="Datadog/Toto-2.0-22m",
        revision="685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
        group="toto",
        params="21.9M",
        note="No adapter yet. Strongest of the small models at 5-min cadence.",
    ),
    WeightSpec(
        name="toto-2.0-4m",
        repo_id="Datadog/Toto-2.0-4m",
        revision="8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",
        group="toto",
        params="4M",
        note="No adapter yet.",
    ),
    WeightSpec(
        name="tirex-2",
        repo_id="NX-AI/TiRex-2",
        revision="05e5b26db52bfb256f1ae1bdf785589850482de3",
        group="tirex2",
        params="~95M",
        note="No adapter yet. Separate env: JIT CUDA + Triton kernels, needs nvcc.",
    ),
    WeightSpec(
        name="patchtst-fm-r2",
        repo_id="ibm-granite/granite-timeseries-patchtst-fm-r2",
        revision="b125275f9204d37cbb81fe47b9cf5e08a521e829",
        group="granite",
        params="385M",
        note="No adapter yet. Glucose-only: no covariate conditioning.",
    ),
    WeightSpec(
        name="ttm-r2",
        repo_id="ibm-granite/granite-timeseries-ttm-r2",
        revision="d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f",
        group="granite",
        params="~1M",
        note="No adapter yet. Pin the BRANCH too: main is the 512-96 variant.",
    ),
    WeightSpec(
        name="flowstate-r1",
        repo_id="ibm-granite/granite-timeseries-flowstate-r1",
        revision="05effc6cb39ee16dce9dd0064ed1a76e4b8ff464",
        group="granite",
        params="9M / 18.5M (r1.1)",
        note="No adapter yet. Load r1.1 with revision='r1.1'.",
    ),
)

WEIGHTS_MANIFEST = Path("docs/metabonet/results/fm_weights.json")


def find_spec(name: str) -> WeightSpec:
    """Look one up by name, with a helpful error listing the alternatives."""
    for spec in FM_WEIGHTS:
        if spec.name == name:
            return spec
    known = ", ".join(s.name for s in FM_WEIGHTS)
    raise KeyError(f"Unknown model {name!r}. Known: {known}")


def specs_for(
    names: Sequence[str] | None = None,
    *,
    group: str | None = None,
    implemented_only: bool = False,
) -> tuple[WeightSpec, ...]:
    """Select entries by name, by dependency group, or by adapter status."""
    chosen: Iterable[WeightSpec]
    chosen = [find_spec(n) for n in names] if names else FM_WEIGHTS
    if group is not None:
        chosen = [s for s in chosen if s.group == group]
    if implemented_only:
        chosen = [s for s in chosen if s.implemented]
    return tuple(chosen)


def download_weights(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    allow_patterns: Sequence[str] | None = None,
) -> tuple[Path, str]:
    """Fetch a checkpoint into the cache without loading it; return (path, sha).

    Shared by every foundation-model package so one bug fix reaches all of them.
    """
    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        allow_patterns=list(allow_patterns) if allow_patterns else None,
    )
    path = Path(local)
    # The cache lays snapshots out as .../snapshots/<commit sha>/
    resolved = path.name if path.parent.name == "snapshots" else (revision or "unknown")
    return path, resolved


def record_manifest(
    entries: Sequence[dict],
    *,
    manifest_path: Path | None = None,
) -> Path:
    """Merge resolved revisions into the tracked manifest, newest wins.

    The manifest is what makes a run reproducible by someone who was not here:
    it names the sha each row was actually scored against.
    """
    from common.paths import resolve_project_path

    target = (
        Path(manifest_path)
        if manifest_path is not None
        else resolve_project_path(WEIGHTS_MANIFEST)
    )
    existing: dict[str, dict] = {}
    if target.is_file():
        loaded = json.loads(target.read_text())
        existing = {row["name"]: row for row in loaded.get("weights", [])}
    for entry in entries:
        existing[entry["name"]] = entry
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weights": [existing[k] for k in sorted(existing)],
    }
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target
