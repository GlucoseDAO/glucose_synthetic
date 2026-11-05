"""``glucose fm`` -- one place to fetch and pin foundation-model weights.

Stage 0 runs ``glucose fm download --all`` on a node with internet; the cluster
then runs with ``HF_HUB_OFFLINE=1`` against the shared ``HF_HOME``. The resolved
revisions land in a tracked manifest so a second person can replay the exact
checkpoints a leaderboard row was scored against.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from common.fm.weights import (
    FM_WEIGHTS,
    WEIGHTS_MANIFEST,
    download_weights,
    record_manifest,
    specs_for,
)

app = typer.Typer(
    help="Foundation-model weight downloads and pins (registry section 5).",
    no_args_is_help=True,
)


@app.command("list")
def list_models(
    group: Optional[str] = typer.Option(None, "--group", help="Filter by dep group."),
    implemented: bool = typer.Option(
        False, "--implemented", help="Only models with an adapter in this repo."
    ),
) -> None:
    """Show every registry checkpoint, its pin, and whether an adapter exists."""
    specs = specs_for(group=group, implemented_only=implemented)
    if not specs:
        typer.echo("No models match that filter.")
        raise typer.Exit(code=1)
    typer.echo(f"{'NAME':<18} {'PARAMS':<18} {'GROUP':<9} {'ADAPTER':<8} REPO")
    for spec in specs:
        adapter = "yes" if spec.implemented else "-"
        flag = " [gated]" if spec.gated else ""
        typer.echo(
            f"{spec.name:<18} {spec.params:<18} {spec.group:<9} {adapter:<8} "
            f"{spec.repo_id}{flag}"
        )
    typer.echo(f"\n{len(specs)} checkpoint(s). Pins recorded in {WEIGHTS_MANIFEST}.")


@app.command("download")
def download(
    model: Optional[list[str]] = typer.Option(
        None, "--model", help="Model name(s) from `glucose fm list`. Repeatable."
    ),
    group: Optional[str] = typer.Option(None, "--group", help="Fetch a whole group."),
    all_models: bool = typer.Option(False, "--all", help="Fetch every checkpoint."),
    implemented: bool = typer.Option(
        False, "--implemented", help="Only models with an adapter in this repo."
    ),
    cache_dir: Optional[Path] = typer.Option(
        None, "--cache-dir", help="Weights cache; defaults to HF_HOME."
    ),
    unpinned: bool = typer.Option(
        False,
        "--unpinned",
        help="Ignore recorded revisions and take each repo's current head.",
    ),
    record: bool = typer.Option(
        True, "--record/--no-record", help="Write resolved revisions to the manifest."
    ),
) -> None:
    """Pre-fill the weights cache and record the revisions actually resolved."""
    if not (model or group or all_models or implemented):
        raise typer.BadParameter("Pass --model, --group, --implemented or --all.")
    specs = specs_for(model, group=group, implemented_only=implemented)

    entries: list[dict] = []
    failures: list[tuple[str, str]] = []
    for spec in specs:
        revision = None if unpinned else spec.revision
        label = f"{spec.name} ({spec.repo_id})"
        typer.echo(f"-> {label}{' [gated]' if spec.gated else ''}")
        try:
            path, sha = download_weights(
                spec.repo_id,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=spec.allow_patterns or None,
            )
        except Exception as exc:  # network, auth, or a moved repo
            hint = ""
            if spec.gated:
                hint = (
                    "  accept the conditions on the model page, then "
                    "`hf auth login` or export HF_TOKEN"
                )
            typer.echo(f"   FAILED: {type(exc).__name__}: {exc}")
            if hint:
                typer.echo(hint)
            failures.append((spec.name, f"{type(exc).__name__}: {exc}"))
            continue
        typer.echo(f"   path     : {path}")
        typer.echo(f"   revision : {sha}")
        if spec.revision and sha != spec.revision:
            typer.echo(
                f"   NOTE: resolved sha differs from the pin {spec.revision};"
                " update FM_WEIGHTS if this is intended."
            )
        entries.append(
            {
                "name": spec.name,
                "repo_id": spec.repo_id,
                "revision": sha,
                "pinned": spec.revision,
                "group": spec.group,
                "params": spec.params,
                # No resolved path here. It is machine-specific -- it was recording one
                # developer's $HOME and another's cluster scratch into a tracked file -- and it
                # is not what makes a run reproducible: repo_id + revision is. The local
                # location is HF_HOME's business, and `glucose fm status` reports it.
            }
        )

    if entries and record:
        target = record_manifest(entries)
        typer.echo(f"\nRecorded {len(entries)} revision(s) in {target}")
    if failures:
        typer.echo(f"\n{len(failures)} download(s) failed:")
        for name, reason in failures:
            typer.echo(f"  {name}: {reason}")
        raise typer.Exit(code=1)


@app.command("status")
def status(
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir"),
) -> None:
    """Report which pinned checkpoints are already in the local cache."""
    from huggingface_hub import snapshot_download

    typer.echo(f"{'NAME':<18} {'CACHED':<8} REVISION")
    missing = 0
    for spec in FM_WEIGHTS:
        try:
            snapshot_download(
                repo_id=spec.repo_id,
                revision=spec.revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=True,
            )
            state = "yes"
        except Exception:
            state = "no"
            missing += 1
        typer.echo(f"{spec.name:<18} {state:<8} {spec.revision or '(unpinned)'}")
    typer.echo(f"\n{len(FM_WEIGHTS) - missing}/{len(FM_WEIGHTS)} cached.")


if __name__ == "__main__":  # pragma: no cover
    app()
