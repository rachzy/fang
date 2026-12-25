"""The ``fang`` command line interface."""

from __future__ import annotations

import contextlib
import json
import signal
import sys
from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .artifacts import check_run_destination, validate_run_id
from .config import Config, available_configs, is_release_recipe, load_config
from .data import Dataset, load_dataset, validate_dataset
from .errors import ConfigError, TransitExoplanetMLError
from .evaluate import evaluate_dataset
from .predict import predict_dataset, prediction_counts
from .schema import load_schema
from .stacking import reported_models
from .training import (
    train_model,
    write_evaluation_artifacts,
    write_training_artifacts,
)

app = typer.Typer(
    name="fang",
    help=(
        "Screen transit exoplanet candidates with a star-grouped stacked classifier. "
        "potential_probability is a screening score, not scientific confirmation."
    ),
    no_args_is_help=True,
    add_completion=False,
)

DataDir = Annotated[
    Path, typer.Option("--data-dir", help="Directory of <star-name>_<YYYYMMDD>.csv files.")
]
ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Override the packaged configuration YAML.")
]
ConfigNameOpt = Annotated[
    str | None,
    typer.Option(
        "--config-name",
        help="Use a packaged config by name (see `fang configs`). Excludes --config.",
    ),
]
SchemaOpt = Annotated[
    Path | None, typer.Option("--schema", help="Override the packaged feature schema YAML.")
]
HoldoutOpt = Annotated[
    Path | None,
    typer.Option("--holdout-manifest", envvar="FANG_HOLDOUT_MANIFEST",
                 help="Shaula holdout_stars.csv. Required for recipe-v6 and seed variants."),
]
CrossIdsOpt = Annotated[
    Path | None,
    typer.Option("--cross-ids", envvar="FANG_CROSS_IDS",
                 help="Shaula data/stars/cross_ids.csv: group folds by physical star and refuse "
                      "other IDs of holdout stars (except holdout_seen_overlaps.csv pairs)."),
]
QuietOpt = Annotated[bool, typer.Option("--quiet", help="Suppress progress output.")]


def _training_data(
    data_dir: Path,
    schema: Path | None,
    config: Config,
    manifest: Path | None,
    cross_ids: Path | None = None,
) -> Dataset:
    if manifest is None and is_release_recipe(config):
        raise ConfigError("recipe-v6 requires --holdout-manifest or FANG_HOLDOUT_MANIFEST")
    selected = load_schema(schema)
    if schema is not None and not selected.compatible_with(load_schema()):
        raise ConfigError("Incompatible training schema. Only excluded metadata may change.")
    return load_dataset(
        data_dir,
        mode="train",
        schema=selected,
        holdout_manifest=manifest,
        cross_ids=cross_ids,
    )


def _echo(message: str) -> None:
    typer.echo(message)


def _progress(quiet: bool):
    if quiet:
        return None

    def emit(message: str) -> None:
        typer.echo(message, err=True)

    return emit


def _fail(exc: Exception) -> None:
    typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _load_config(path: Path | None, name: str | None):
    if path is not None and name is not None:
        raise ConfigError("--config and --config-name are mutually exclusive; pass one.")
    return load_config(path, name=name)


def _exit_on_sigterm() -> None:
    """Turn SIGTERM (``docker stop``) into a normal exit so cleanup handlers run."""

    def handle(signum, frame) -> None:
        sys.exit(128 + signum)

    # signal() raises ValueError off the main thread, e.g. under an embedding test runner.
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGTERM, handle)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    try:
        return "n/a" if value != value else f"{value:.4f}"  # NaN check
    except TypeError:  # pragma: no cover - defensive
        return str(value)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[
        bool, typer.Option("--version", help="Print the package version and exit.")
    ] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def validate(
    data_dir: DataDir,
    mode: Annotated[
        str, typer.Option("--mode", help="train requires labels and statuses; predict does not.")
    ] = "train",
    holdout_manifest: HoldoutOpt = None,
    cross_ids: CrossIdsOpt = None,
    schema: SchemaOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit the summary as JSON.")] = False,
) -> None:
    """Check a data directory against the versioned data contract."""
    try:
        summary = validate_dataset(
            data_dir, mode=mode, schema=load_schema(schema), holdout_manifest=holdout_manifest,
            cross_ids=cross_ids,
        )
    except TransitExoplanetMLError as exc:
        _fail(exc)
        return

    if as_json:
        _echo(json.dumps(summary, indent=2))
        return

    typer.secho(f"OK  {data_dir} passes the {mode} contract.", fg=typer.colors.GREEN)
    _echo(f"  schema version : {summary['schema_version']}")
    _echo(f"  files / stars  : {summary['n_files']} / {summary['n_stars']}")
    _echo(f"  candidate rows : {summary['n_rows']}")
    if summary["n_files_without_candidates"]:
        _echo(f"  no candidates  : {summary['n_files_without_candidates']} files skipped")
    if summary["n_unlabelled"]:
        verb = "dropped" if mode == "train" else "kept"
        _echo(f"  unlabelled     : {summary['n_unlabelled']} rows {verb}")
    _echo(f"  model features : {summary['n_features']}")
    if "n_positive" in summary:
        _echo(
            f"  labels         : {summary['n_positive']} CONFIRMED / "
            f"{summary['n_negative']} FALSE-POSITIVE"
        )
        if "status_counts" in summary:
            _echo(f"  status counts  : {summary['status_counts']}")


@app.command()
def evaluate(
    data_dir: DataDir,
    output_dir: Annotated[
        Path, typer.Option(
            "--output-dir", help="Base directory; each report gets a timestamped run subdirectory."
        )
    ],
    config: ConfigOpt = None,
    config_name: ConfigNameOpt = None,
    holdout_manifest: HoldoutOpt = None,
    cross_ids: CrossIdsOpt = None,
    schema: SchemaOpt = None,
    quiet: QuietOpt = False,
) -> None:
    """Run nested, star-grouped evaluation and write the full report."""
    try:
        resolved = _load_config(config, config_name)
        dataset = _training_data(data_dir, schema, resolved, holdout_manifest, cross_ids)
        result = evaluate_dataset(
            dataset=dataset, config=resolved, progress=_progress(quiet)
        )
        written = write_evaluation_artifacts(
            result, Path(output_dir), seed=resolved.seed
        )
    except TransitExoplanetMLError as exc:
        _fail(exc)
        return

    _echo("")
    _echo(
        f"Nested evaluation: {result.n_outer_folds} outer folds, "
        f"inner folds {result.inner_folds_per_outer}, "
        f"{result.dataset_summary['n_stars']} stars, "
        f"{result.dataset_summary['n_rows']} candidates."
    )
    metric = resolved.selection["metric"]
    scores = result.selection_scores(metric)
    would_ship = result.would_ship()
    fold_ap = result.fold_ap_summary()

    _echo("")
    _echo(
        f"{'model':22s} {'precision':>10s} {'recall':>8s} {'F2':>8s} "
        f"{'R@P':>8s} {'AP pooled':>10s} {'AP mean':>8s} {'ROC-AUC':>8s}"
    )
    for name in reported_models(resolved):
        metrics = result.pooled_metrics[name]
        marker = " *" if name == would_ship else "  "
        _echo(
            f"{name:20s}{marker} {_fmt(metrics['precision']):>10s} "
            f"{_fmt(metrics['recall']):>8s} {_fmt(metrics['f2']):>8s} "
            f"{_fmt(metrics['recall_at_precision']):>8s} "
            f"{_fmt(metrics['average_precision']):>10s} {_fmt(fold_ap[name]['mean']):>8s} "
            f"{_fmt(metrics['roc_auc']):>8s}"
        )
    _echo(
        f"R@P: best recall at precision >= {resolved.min_precision:.2f}, "
        "independent of the saved thresholds."
    )
    _echo("\nIndividual outer-fold AP (AP mean averages scorable folds equally):")
    fold_table = result.fold_ap_table().pivot(
        index="model", columns="outer_fold", values="average_precision"
    )
    _echo(f"{'model':22s} " + " ".join(
        f"{'fold ' + str(index):>8s}" for index in range(result.n_outer_folds)
    ))
    for name in reported_models(resolved):
        _echo(f"{name:22s} " + " ".join(
            f"{_fmt(fold_table.loc[name, index]):>8s}" for index in range(result.n_outer_folds)
        ))
    _echo("")
    _echo(f"* highest {metric}; `train` would ship this model")

    missions = result.mission_table()
    if not missions.empty and missions["mission"].nunique() > 1:
        _echo("\nPer mission (held-out, at each row's saved threshold):")
        _echo(
            f"{'mission':8s} {'model':14s} {'n+':>5s} {'precision':>10s} {'recall':>8s} "
            f"{'R@P':>8s} {'AP':>8s} {'TP':>5s} {'FP':>5s}"
        )
        for row in missions.itertuples(index=False):
            _echo(
                f"{row.mission:8s} {row.model:14s} {row.n_positive:5d} "
                f"{_fmt(row.precision):>10s} {_fmt(row.recall):>8s} "
                f"{_fmt(row.recall_at_precision):>8s} {_fmt(row.average_precision):>8s} "
                f"{row.tp:5d} {row.fp:5d}"
            )
    for mission, precision in result.missions_below_floor().items():
        typer.secho(
            f"WARNING: {would_ship} precision on {mission} is {precision:.3f}, below the "
            f"{resolved.min_precision:.2f} floor.",
            fg=typer.colors.YELLOW,
        )

    ranked = sorted(
        ((n, s) for n, s in scores.items() if s == s), key=lambda row: -row[1]
    )
    margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
    _report_selection_bias(margin, len(resolved.selection_candidates))

    _echo(f"\nWrote {len(written)} files to {written[0].parent}")


def _report_selection_bias(margin: float | None, n_candidates: int) -> None:
    """Warn that a metric used to choose the winner also over-rates it."""
    typer.secho(
        f"NOTE: the winner was chosen on the same held-out score that is reported for "
        f"it. Taking the best of {n_candidates} correlated estimates biases that score "
        "upward, so treat it as an optimistic estimate of future performance.",
        fg=typer.colors.YELLOW,
    )
    if margin is not None and margin < 0.02:
        typer.secho(
            f"NOTE: the winning margin over the runner-up is only {margin:.4f}. That is "
            "well inside the bootstrap intervals, so the ranking is not stable -- a "
            "different sample of stars would likely pick a different model.",
            fg=typer.colors.YELLOW,
        )


@app.command()
def train(
    data_dir: DataDir,
    artifact_dir: Annotated[
        Path,
        typer.Option(
            "--artifact-dir",
            help="Base directory; a run-id subdirectory is created inside it.",
        ),
    ],
    config: ConfigOpt = None,
    config_name: ConfigNameOpt = None,
    holdout_manifest: HoldoutOpt = None,
    cross_ids: CrossIdsOpt = None,
    schema: SchemaOpt = None,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Name the run directory (<UTC YYYYMMDDTHHMMSSZ>-<hex>). Default: generated.",
        ),
    ] = None,
    skip_evaluation: Annotated[
        bool,
        typer.Option(
            "--skip-evaluation",
            help="Fit without the nested evaluation. The artifact then lacks honest metrics.",
        ),
    ] = False,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace an existing run directory.")
    ] = False,
    quiet: QuietOpt = False,
) -> None:
    """Train the production stack and save an immutable artifact directory.

    The run directory appears only once every file is written, and any failure
    exits non-zero, so it is safe to run detached.
    """
    _exit_on_sigterm()
    try:
        if run_id is not None:
            validate_run_id(run_id)
            check_run_destination(artifact_dir, run_id, overwrite=overwrite)
        resolved = _load_config(config, config_name)
        dataset = _training_data(data_dir, schema, resolved, holdout_manifest, cross_ids)
        run = train_model(
            dataset=dataset,
            config=resolved,
            run_evaluation=not skip_evaluation,
            progress=_progress(quiet),
            run_id=run_id,
        )
        run = write_training_artifacts(run, artifact_dir, overwrite=overwrite)
    except TransitExoplanetMLError as exc:
        _fail(exc)
        return

    report = run.report
    selection = run.bundle.selection
    selected = report["models"][selection.selected_model]["crossfit_metrics"]
    _echo("")
    typer.secho(f"Trained run {run.bundle.run_id}", fg=typer.colors.GREEN)
    _echo(f"  stars / candidates : {len(run.bundle.train_stars)} / {report['dataset']['n_rows']}")
    typer.secho(
        f"  shipping model     : {selection.selected_model}", fg=typer.colors.GREEN, bold=True
    )
    _echo(
        f"  chosen by          : {selection.metric} on {selection.score_source} "
        f"(strategy: {selection.strategy})"
    )
    _echo("  ranking            : " + ", ".join(
        f"{name} {_fmt(score)}" for name, score in selection.ranked
    ))
    _echo(f"  saved threshold    : {run.bundle.threshold:.6f} (pooled)")
    for mission, value in sorted(run.bundle.mission_thresholds.items()):
        _echo(f"  {mission.lower() + ' threshold':19s}: {value:.6f}")
    _echo(
        f"  cross-fitted       : precision {_fmt(selected['precision'])}, "
        f"recall {_fmt(selected['recall'])}, AP {_fmt(selected['average_precision'])}, "
        f"R@P {_fmt(selected['recall_at_precision'])}"
    )
    _echo(f"  artifacts          : {run.artifact_dir} ({len(run.written)} files)")
    _echo("")
    if selection.strategy == "best":
        _report_selection_bias(selection.margin, len(selection.candidates))


@app.command()
def configs(
    as_json: Annotated[bool, typer.Option("--json", help="Emit a JSON array.")] = False,
) -> None:
    """List the packaged configs that --config-name accepts, one per line."""
    names = available_configs()
    if as_json:
        _echo(json.dumps(names))
        return
    for name in names:
        _echo(name)


@app.command()
def predict(
    model_dir: Annotated[
        Path, typer.Option("--model-dir", help="Artifact directory or path to model.joblib.")
    ],
    data_dir: DataDir,
    output: Annotated[
        Path, typer.Option("--output", help="Destination CSV for the consolidated predictions.")
    ] = Path("predictions.csv"),
    schema: SchemaOpt = None,
) -> None:
    """Score unseen candidate files into one consolidated prediction CSV."""
    try:
        frame = predict_dataset(
            model_dir,
            data_dir=data_dir,
            output=output,
            schema=load_schema(schema) if schema else None,
        )
    except (TransitExoplanetMLError, FileNotFoundError) as exc:
        _fail(exc)
        return

    counts = prediction_counts(frame)
    typer.secho(f"Wrote {counts['n_rows']} predictions to {output}", fg=typer.colors.GREEN)
    _echo(f"  stars     : {counts['n_stars']}")
    _echo(f"  POTENTIAL : {counts['POTENTIAL']}")
    _echo(f"    which star? : {counts['WHICH_STAR']}")
    _echo(f"    unchecked   : {counts['UNCHECKED']}")
    _echo(f"  UNLIKELY  : {counts['UNLIKELY']}")
    used = sorted(frame["decision_threshold"].unique())
    _echo("  threshold : " + ", ".join(f"{value:.6f}" for value in used))
    _echo("")
    _echo(
        "POTENTIAL is a screening flag from a model trained on literature-derived "
        "labels. It is not a confirmation. WHICH_STAR in host_check: the same signal is also "
        "a TOI on another star of the same TESS pixel. CLEAR only means none is known."
    )


if __name__ == "__main__":  # pragma: no cover
    app()
