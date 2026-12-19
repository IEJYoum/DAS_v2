"""
New DAS master controller.

This file intentionally re-drafts the core orchestration patterns from
IFanalysisPackage5 into a clean, state-aware controller:
- menu dispatch
- loading/saving routines
- session-level state tracking via logdf/state_code
"""

from __future__ import annotations

import builtins
from copy import deepcopy
import importlib
import importlib.util
import math
import os
import sys
import traceback
import webbrowser
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import pandas as pd

_IFA_ROOT = Path(__file__).resolve().parent
_BOOTSTRAP_DIRS = [
    _IFA_ROOT / "support",
    _IFA_ROOT / "analysis",
    _IFA_ROOT / "visualization",
    _IFA_ROOT / "data_extraction",
    _IFA_ROOT / "Machine_Learning",
]
for _bootstrap_dir in _BOOTSTRAP_DIRS:
    _bootstrap_text = str(_bootstrap_dir)
    if _bootstrap_text not in sys.path:
        sys.path.insert(0, _bootstrap_text)

import frontend
import io_adapter as io
import recipe_v0 as recipe
import recipe_actions_v0 as recipe_actions
import spine
from path_compat import is_foreign_path_text, native_path_text, resolve_native_path
from shared_utils import (
    append_artifact_manifest_row,
    checkChange,
    load_key_value_config,
    normalize_primary_labels,
    saveF,
    save_project_config_updates,
    write_key_value_config,
    write_figure_summary_companion,
)
from das_config import DAS_CONFIG_PATH, load_das_config, save_das_config_updates
from study_thresholds import merge_study_threshold_files, write_merged_study_thresholds
from state_log import (
    build_figure_id,
    build_param_code,
    get_df_state_code,
    get_obs_state_code,
    get_state_code,
    log_action,
    make_logdf,
    state_snapshot,
)


TRIPLET_FILES = {
    "df": "_df.csv",
    "obs": "_obs.csv",
    "dfxy": "_dfxy.csv",
}

DEFAULT_PROJECT_ROOT = Path.cwd().resolve()
APP_STATE_DIR = (Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "IF_Analysis" / "New_DAS").resolve()
DATAFOLDER = str(DEFAULT_PROJECT_ROOT).replace("\\", "/")
SAVEFOLDER = DATAFOLDER.replace("\\", "/")
FIGUREFOLDER = str((DEFAULT_PROJECT_ROOT / "temp").resolve()).replace("\\", "/")
TSTEM = "u54_05"
TPATH = ""
DEFAULT_RUNMODE = "Koei"
PROJECTS_FILE = (APP_STATE_DIR / "projects.csv").resolve()
PROJECT_COLUMNS = ["data_folder", "stem", "changed_at", "source_action", "session"]
PROJECT_CONFIG_FILE = "project_config.txt"
MASTER_CONFIG_PATH = (APP_STATE_DIR / PROJECT_CONFIG_FILE).resolve()
SAFE_FALLBACK_PROJECT_ROOT = (APP_STATE_DIR / "fallback_project").resolve()
FALLBACK_CONFIG_KEYS = ("fallback_data_folder", "fallback_project_folder", "safe_fallback_project_folder")
TABULAR_IMPORT_SOURCE_CONFIG_KEY = "tabular_import_source"
PIXEL_SIZE_CONFIG_KEY = "pixel_size_um"

_LEGACY_IFA5 = None
_FEATURE_EXTRACTION_IFA = None
_SPECTRAL_FLOW_IFA = None
_TABULAR_INGEST = None
_PROJECTS_DF_CACHE: Optional[pd.DataFrame] = None
_MASTER_CONFIG_CACHE: Optional[dict[str, str]] = None
_PROJECT_CONFIG_CACHE: dict[str, dict[str, str]] = {}
_REPORTED_PROJECT_FALLBACKS: set[str] = set()

if __spec__ is None and "__file__" in globals():
    __spec__ = importlib.util.spec_from_file_location(__name__, __file__)
    if __spec__ is not None:
        __loader__ = __spec__.loader
@dataclass
class SessionState:
    """Live in-memory state for one analysis session."""

    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    obs: pd.DataFrame = field(default_factory=pd.DataFrame)
    dfxy: pd.DataFrame = field(default_factory=pd.DataFrame)
    logdf: pd.DataFrame = field(default_factory=make_logdf)
    stem: str = TSTEM
    project_root: Path = field(default_factory=lambda: Path(DATAFOLDER).resolve())
    build_folder: Path = field(default_factory=lambda: Path(DATAFOLDER).resolve())
    data_folder: Path = field(default_factory=lambda: Path(SAVEFOLDER).resolve())
    figure_folder: Path = field(default_factory=lambda: Path(FIGUREFOLDER).resolve())
    segmentation_root: Optional[Path] = None
    suppress_plot_windows: bool = False
    runmode: str = DEFAULT_RUNMODE
    pixel_size_um: Optional[float] = None
    home_df: Optional[pd.DataFrame] = None
    home_obs: Optional[pd.DataFrame] = None
    home_dfxy: Optional[pd.DataFrame] = None
    home_logdf: Optional[pd.DataFrame] = None
    home_stem: Optional[str] = None
    triplet_dirty: bool = False
    recipe_recording: list[dict] = field(default_factory=list)

    def state_code(self) -> str:
        return get_state_code(self.logdf)

    def df_state_code(self) -> str:
        return get_df_state_code(self.logdf)

    def obs_state_code(self) -> str:
        return get_obs_state_code(self.logdf)

    def state_codes(self) -> dict[str, str]:
        return state_snapshot(self.logdf)

    def has_data(self) -> bool:
        return not self.df.empty

    def shape(self) -> Tuple[int, int]:
        return _shape_of(self.df)


def main(
    default_folder: str | Path | None = None,
    figure_folder: str | Path | None = None,
    *,
    build_folder: str | Path | None = None,
    stem: str | None = None,
    use_html: bool = False,
    open_browser: bool = False,
    html_port: int = 8765,
    suppress_plot_windows: bool = False,
    runmode: str = DEFAULT_RUNMODE,
) -> SessionState:
    """
    Entry point.
    """
    screen = None
    if use_html:
        screen = frontend.start_server(port=html_port, open_browser=open_browser)
        io.init_gui(screen, frontend)
    else:
        io.init_terminal()
    io.clear_log()

    initial = _resolve_initial_context(
        default_folder=default_folder,
        figure_folder=figure_folder,
        build_folder=build_folder,
        stem=stem,
    )
    state = SessionState(
        stem=initial["stem"],
        project_root=initial["project_root"],
        build_folder=initial["build_folder"],
        data_folder=initial["data_folder"],
        figure_folder=initial["figure_folder"],
        suppress_plot_windows=suppress_plot_windows,
        runmode=str(runmode or DEFAULT_RUNMODE),
    )
    return _run_session(state, screen=screen)


def main_ds(
    default_folder: str | Path | None = None,
    figure_folder: str | Path | None = None,
    *,
    build_folder: str | Path | None = None,
    stem: str | None = None,
    session_root: str | Path | None = None,
    session_id: str | None = None,
    poll_interval_sec: float = 0.25,
    runmode: str = DEFAULT_RUNMODE,
) -> SessionState:
    """
    Convenience entrypoint for the DS-backed file transport.
    """
    resolved_session_root = Path(session_root).expanduser().resolve() if session_root is not None else (APP_STATE_DIR / "_ds_sessions")
    io.init_ds(
        str(resolved_session_root),
        session_id=session_id,
        poll_interval_sec=float(poll_interval_sec),
        session_meta={"launcher": "run_ds"},
    )
    io.clear_log()
    initial = _resolve_initial_context(
        default_folder=default_folder,
        figure_folder=figure_folder,
        build_folder=build_folder,
        stem=stem,
    )
    state = SessionState(
        stem=initial["stem"],
        project_root=initial["project_root"],
        build_folder=initial["build_folder"],
        data_folder=initial["data_folder"],
        figure_folder=initial["figure_folder"],
        suppress_plot_windows=True,
        runmode=str(runmode or DEFAULT_RUNMODE),
    )
    return _run_session(state, close_ds_on_exit=True)


def _configured_pixel_size_um() -> Optional[float]:
    """Return the valid machine-local pixel size, or None when it is unset."""
    text = str(load_das_config().get(PIXEL_SIZE_CONFIG_KEY, "")).strip()
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _load_or_prompt_pixel_size_um() -> float:
    """Read the one machine-local spatial scale; prompt only when it is missing."""
    value = _configured_pixel_size_um()
    while value is None:
        raw = io.iget("pixel size (um per pixel): ")
        try:
            candidate = float(str(raw).strip())
        except (TypeError, ValueError):
            candidate = None
        if candidate is None or not math.isfinite(candidate) or candidate <= 0:
            io.iprint("Pixel size must be a positive number, for example 0.325.")
            continue
        value = candidate
        save_das_config_updates({PIXEL_SIZE_CONFIG_KEY: format(value, ".12g")})
        io.iprint(f"Saved pixel size to {DAS_CONFIG_PATH}")
    io.iprint(f"Pixel size: {format(value, '.12g')} um per pixel ({DAS_CONFIG_PATH})")
    return value


def _run_session(
    state: SessionState,
    *,
    screen: Any = None,
    close_ds_on_exit: bool = False,
) -> SessionState:
    ds_close_reason = "completed"
    try:
        io.iprint("DAS_v2 controller")
        state.pixel_size_um = _load_or_prompt_pixel_size_um()
        _first_run_base_folder_setup(state)
        previous_data_folder = state.data_folder
        _adopt_project_context(
            state,
            data_folder=state.data_folder,
            build_folder=state.build_folder,
            figure_folder=state.figure_folder,
            update_master=not _is_fallback_project_folder(state.data_folder),
        )
        if not _same_folder(previous_data_folder, state.data_folder):
            state.stem = _preferred_stem_for_folder(state.data_folder)
        session_log_path = io.start_session_log(state.project_root)
        io.iprint(f"Project root: {state.project_root}")
        io.iprint(f"Data folder: {state.data_folder}")
        io.iprint(f"Figure folder: {state.figure_folder}")
        io.iprint(f"Run mode: {state.runmode}")
        if session_log_path:
            io.iprint(f"Session log: {session_log_path}")
        io.flush_session_log()

        spine.run_session(
            state,
            startup_menu=startup_menu,
            main_menu=main_menu,
        )
        io.iprint("Session ended.")
        return state
    except io.UserAbortError:
        ds_close_reason = "aborted"
        io.iprint("Session ended.")
        if not close_ds_on_exit:
            io.init_terminal()
        return state
    except Exception:
        ds_close_reason = "failed"
        if close_ds_on_exit:
            io.close_ds(ds_close_reason)
            close_ds_on_exit = False
        raise
    finally:
        io.flush_session_log(force=True)
        if screen is not None:
            frontend.stop_server(screen)
        if close_ds_on_exit:
            io.close_ds(ds_close_reason)


def main_html(
    default_folder: str | Path | None = None,
    figure_folder: str | Path | None = None,
    *,
    build_folder: str | Path | None = None,
    stem: str | None = None,
    open_browser: bool = True,
    html_port: int = 8765,
    runmode: str = DEFAULT_RUNMODE,
) -> SessionState:
    """
    Convenience entrypoint for the browser-backed UI.
    """
    return main(
        default_folder=default_folder,
        figure_folder=figure_folder,
        build_folder=build_folder,
        stem=stem,
        use_html=True,
        open_browser=open_browser,
        html_port=html_port,
        suppress_plot_windows=True,
        runmode=runmode,
    )


def _normalize_path_text(path_like: str | Path) -> str:
    return str(Path(path_like).expanduser().resolve())


def _normalize_controller_param_value(value: object) -> object | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return _normalize_path_text(value)
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            normalized = _normalize_controller_param_value(item)
            if normalized is not None:
                out.append(normalized)
        return out
    if isinstance(value, (bool, int, float)):
        return value
    text = str(value).strip()
    return text if text != "" else None


def _build_controller_action_params(
    state: SessionState,
    *,
    outcome: str,
    data_folder: str | Path | None = None,
    include_figure_folder: bool = False,
    figure_folder: str | Path | None = None,
    extra: Optional[dict[str, object]] = None,
) -> dict[str, object]:
    params: dict[str, object] = {
        "outcome": str(outcome),
        "stem": str(state.stem),
        "data_folder": _normalize_path_text(data_folder if data_folder is not None else state.data_folder),
    }
    if include_figure_folder:
        params["figure_folder"] = _normalize_path_text(figure_folder if figure_folder is not None else state.figure_folder)
    if not extra:
        return params
    for key, value in extra.items():
        normalized = _normalize_controller_param_value(value)
        if normalized is not None:
            params[str(key)] = normalized
    return params


def _preview_values(values: object, *, limit: int = 6) -> str:
    if values is None:
        return "[]"
    items = []
    for value in values if isinstance(values, (list, tuple)) else [values]:
        text = str(value).strip()
        if text:
            items.append(text)
    if not items:
        return "[]"
    shown = items[:limit]
    suffix = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return "[" + ", ".join(shown) + "]" + suffix


def _print_current_data_summary(state: SessionState, *, folder: str | Path | None = None) -> None:
    data_folder = _normalize_path_text(folder if folder is not None else state.data_folder)
    io.iprint(
        f"Current data: stem={state.stem} | folder={data_folder} | shape={state.shape()} | state={state.state_code()}"
    )


def _print_loaded_target_summary(label: str, target: str | Path | None) -> None:
    if target is None:
        return
    text = str(target).strip()
    if not text:
        return
    io.iprint(f"{label}: {_normalize_path_text(text)}")


def _print_obs_action_summary(legacy_meta: dict[str, object]) -> None:
    action_kind = str(legacy_meta.get("obs_action_kind") or "").strip()
    if action_kind == "combine_prepared_obs":
        parts = [
            f"source={str(legacy_meta.get('last_selected_path') or legacy_meta.get('last_selected_dir') or legacy_meta.get('obs_source_stem') or '[unknown]').strip()}",
            f"matched_rows={int(legacy_meta.get('obs_match_count') or 0)}",
        ]
        added_cols = legacy_meta.get("obs_added_cols")
        filled_existing_cols = legacy_meta.get("obs_filled_existing_cols")
        updated_cols = legacy_meta.get("obs_updated_cols")
        if added_cols:
            parts.append(f"added_cols={_preview_values(added_cols)}")
        if filled_existing_cols:
            parts.append(f"filled_existing_cols={_preview_values(filled_existing_cols)}")
        if updated_cols:
            parts.append(f"updated_cols={_preview_values(updated_cols)}")
        io.iprint("Obs combine from prepared data: " + " | ".join(parts))
        return

    if action_kind == "import_obs_table":
        parts = [
            f"source={str(legacy_meta.get('obs_source_file') or '[unknown]').strip()}",
            f"old_key={str(legacy_meta.get('obs_old_key') or '[unknown]').strip()}",
            f"new_key={str(legacy_meta.get('obs_new_key') or '[unknown]').strip()}",
            f"matched_values={int(legacy_meta.get('obs_match_value_count') or 0)}",
            f"matched_rows={int(legacy_meta.get('obs_match_row_count') or 0)}",
        ]
        added_cols = legacy_meta.get("obs_added_cols")
        renamed_conflicts = legacy_meta.get("obs_renamed_conflicts")
        if added_cols:
            parts.append(f"added_cols={_preview_values(added_cols)}")
        if renamed_conflicts:
            parts.append(f"renamed_conflicts={_preview_values(renamed_conflicts)}")
        io.iprint("Obs import from table: " + " | ".join(parts))


def _write_artifact_stub(
    manifest_folder: str | Path,
    *,
    artifact_kind: str,
    source_module: str,
    source_function: str,
    action_label: str,
    stem: str,
    state_code_ref: str,
    artifact_path: str | Path | None = None,
    artifact_prefix: str | Path | None = None,
    replay_ref: str | Path | None = None,
    extra: Optional[dict[str, object]] = None,
    summary_text: str | None = None,
) -> None:
    row: dict[str, object] = {
        "artifact_kind": artifact_kind,
        "source_module": source_module,
        "source_function": source_function,
        "action_label": action_label,
        "stem": stem,
        "state_code_ref": state_code_ref,
    }
    if artifact_path is not None:
        row["artifact_path"] = artifact_path
    if artifact_prefix is not None:
        row["artifact_prefix"] = artifact_prefix
    if replay_ref is not None:
        row["replay_ref"] = replay_ref
    if summary_text is not None:
        row["summary_text"] = summary_text
    if extra:
        row.update(extra)
    try:
        append_artifact_manifest_row(manifest_folder, row)
    except Exception as exc:
        io.dprint(f"Artifact stub write failed ({artifact_kind}): {exc}")


def _load_projects_df() -> pd.DataFrame:
    global _PROJECTS_DF_CACHE
    if _PROJECTS_DF_CACHE is not None:
        return _PROJECTS_DF_CACHE.copy()

    if not PROJECTS_FILE.is_file():
        empty = pd.DataFrame(columns=PROJECT_COLUMNS)
        _PROJECTS_DF_CACHE = empty.copy()
        return empty
    try:
        raw = pd.read_csv(PROJECTS_FILE, dtype=object).fillna("")
    except Exception:
        empty = pd.DataFrame(columns=PROJECT_COLUMNS)
        _PROJECTS_DF_CACHE = empty.copy()
        return empty

    rewrite = False
    df = raw.copy()
    if "data_folder" not in df.columns:
        return pd.DataFrame(columns=PROJECT_COLUMNS)
    if "stem" not in df.columns:
        df["stem"] = ""
        rewrite = True
    if "changed_at" not in df.columns:
        df["changed_at"] = df["last_used_at"].astype(str) if "last_used_at" in df.columns else ""
        rewrite = True
    if "source_action" not in df.columns:
        df["source_action"] = df["last_action"].astype(str) if "last_action" in df.columns else ""
        rewrite = True
    if "session" not in df.columns:
        df["session"] = ""
        rewrite = True

    df = df.loc[:, PROJECT_COLUMNS].copy()
    df["data_folder"] = df["data_folder"].astype(str).str.strip()
    df["stem"] = df["stem"].astype(str)
    df["changed_at"] = df["changed_at"].astype(str)
    df["source_action"] = df["source_action"].astype(str)
    df["session"] = df["session"].astype(str)
    df = df.loc[df["data_folder"] != ""].copy()
    if not df.empty:
        df = df.sort_values("changed_at", ascending=False, kind="stable").reset_index(drop=True)
        folder_keys = df["data_folder"].fillna("").astype(str).str.strip().str.lower()
        df = df.loc[~folder_keys.duplicated()].reset_index(drop=True)
    if rewrite or list(raw.columns) != PROJECT_COLUMNS:
        _save_projects_df(df)
        return _PROJECTS_DF_CACHE.copy() if _PROJECTS_DF_CACHE is not None else df.copy()
    _PROJECTS_DF_CACHE = df.copy()
    return df


def _save_projects_df(df: pd.DataFrame) -> None:
    global _PROJECTS_DF_CACHE
    PROJECTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out = df.loc[:, PROJECT_COLUMNS].copy() if len(df.columns) else pd.DataFrame(columns=PROJECT_COLUMNS)
    if not out.empty:
        usable = out["data_folder"].apply(
            lambda value: _resolve_usable_folder(value, "projects.csv data_folder", log_ignore=False) is not None
        )
        out = out.loc[usable].reset_index(drop=True)
    out.to_csv(PROJECTS_FILE, index=False)
    _PROJECTS_DF_CACHE = out.reset_index(drop=True).copy()


def _get_latest_project_record() -> Optional[dict]:
    projects = _load_projects_df()
    if projects.empty:
        return None
    return projects.iloc[0].to_dict()


def _load_config_file(path: str | Path) -> dict[str, str]:
    return load_key_value_config(path)


def _write_config_file(path: str | Path, values: dict[str, str]) -> None:
    write_key_value_config(
        path,
        values,
        header="# DAS_v2 project config",
    )


def _resolve_usable_folder(path_like: object, label: str, *, log_ignore: bool = True) -> Optional[Path]:
    text = native_path_text(path_like)
    if text == "":
        return None
    if is_foreign_path_text(text):
        if log_ignore:
            io.dprint(f"Ignoring foreign {label}: {path_like}")
        return None
    try:
        path = Path(text).expanduser().resolve()
    except Exception as exc:
        if log_ignore:
            io.dprint(f"Ignoring unusable {label}: {text} ({exc})")
        return None
    try:
        anchor = path.anchor
        if anchor and not Path(anchor).exists():
            if log_ignore:
                io.dprint(f"Ignoring unusable {label}: {path} (missing drive/root {anchor})")
            return None
    except Exception as exc:
        if log_ignore:
            io.dprint(f"Ignoring unusable {label}: {path} ({exc})")
        return None
    return path


def _folder_is_readable(path: Path, label: str, *, log_ignore: bool = True) -> bool:
    try:
        if not path.is_dir():
            if log_ignore:
                io.dprint(f"Ignoring unusable {label}: {path} (not a folder)")
            return False
        with os.scandir(path) as entries:
            next(entries, None)
        return True
    except (PermissionError, OSError, FileNotFoundError) as exc:
        if log_ignore:
            io.dprint(f"Ignoring unusable {label}: {path} ({exc})")
        return False


def _resolve_existing_readable_folder(path_like: object, label: str, *, log_ignore: bool = True) -> Optional[Path]:
    path = _resolve_usable_folder(path_like, label, log_ignore=log_ignore)
    if path is None:
        return None
    if not _folder_is_readable(path, label, log_ignore=log_ignore):
        return None
    return path


def _configured_fallback_folder_text(master: Optional[dict[str, str]] = None) -> str:
    config = _load_master_config() if master is None else master
    for key in FALLBACK_CONFIG_KEYS:
        text = str(config.get(key, "")).strip()
        if text:
            return text
    return ""


def _ensure_fallback_project_folder(master: Optional[dict[str, str]] = None) -> Path:
    config = _load_master_config() if master is None else master
    candidates = []
    configured = _configured_fallback_folder_text(config)
    if configured:
        candidates.append(configured)
    candidates.extend([SAFE_FALLBACK_PROJECT_ROOT, DEFAULT_PROJECT_ROOT])

    for candidate in candidates:
        path = _resolve_usable_folder(candidate, "fallback project folder")
        if path is None:
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as exc:
            io.dprint(f"Ignoring unusable fallback project folder: {path} ({exc})")
            continue
        if _folder_is_readable(path, "fallback project folder"):
            return path
    raise RuntimeError("No usable DAS fallback project folder is available.")


def _report_project_folder_fallback(label: str, attempted: object, fallback: Path) -> None:
    attempted_text = str(attempted or "").strip() or "[unset]"
    key = os.path.normcase(attempted_text) + "->" + os.path.normcase(str(fallback))
    if key in _REPORTED_PROJECT_FALLBACKS:
        return
    _REPORTED_PROJECT_FALLBACKS.add(key)
    io.iprint(f"{label} unavailable: {attempted_text}")
    io.iprint(f"Starting from recovery project folder: {fallback}")


def _use_fallback_project_folder(label: str, attempted: object, master: Optional[dict[str, str]] = None) -> Path:
    fallback = _ensure_fallback_project_folder(master)
    _report_project_folder_fallback(label, attempted, fallback)
    return fallback


def _is_fallback_project_folder(path_like: object, master: Optional[dict[str, str]] = None) -> bool:
    candidates: list[object] = [SAFE_FALLBACK_PROJECT_ROOT]
    configured = _configured_fallback_folder_text(master)
    if configured:
        candidates.append(configured)
    return any(_same_folder(path_like, candidate) for candidate in candidates)


def _require_usable_folder(path_like: object, label: str) -> Path:
    path = _resolve_usable_folder(path_like, label, log_ignore=False)
    if path is None:
        raise FileNotFoundError(f"{label} has an unavailable drive/root: {path_like}")
    return path


def _same_folder(a: object, b: object) -> bool:
    pa = _resolve_usable_folder(a, "path", log_ignore=False)
    pb = _resolve_usable_folder(b, "path", log_ignore=False)
    if pa is None or pb is None:
        return False
    return os.path.normcase(str(pa)) == os.path.normcase(str(pb))


def _load_master_config() -> dict[str, str]:
    global _MASTER_CONFIG_CACHE
    if _MASTER_CONFIG_CACHE is not None:
        return dict(_MASTER_CONFIG_CACHE)
    config = _load_config_file(MASTER_CONFIG_PATH)
    _MASTER_CONFIG_CACHE = dict(config)
    return dict(_MASTER_CONFIG_CACHE)


def _save_master_config(data_folder: str | Path, figure_folder: str | Path) -> None:
    global _MASTER_CONFIG_CACHE
    if io.is_headless():
        return
    data_path = _resolve_usable_folder(data_folder, "master data_folder")
    if data_path is None:
        io.dprint(f"Skipping master config write; unusable data_folder: {data_folder}")
        return
    figure_path = _resolve_usable_folder(figure_folder, "master figure_folder")
    if figure_path is None:
        figure_path = _default_figure_folder(data_path)
    values = {
        "data_folder": _normalize_path_text(data_path),
        "figure_folder": _normalize_path_text(figure_path),
    }
    _write_config_file(
        MASTER_CONFIG_PATH,
        values,
    )
    _MASTER_CONFIG_CACHE = dict(values)


def _load_project_config(data_folder: str | Path) -> dict[str, str]:
    resolved = Path(data_folder).expanduser().resolve()
    key = str(resolved)
    cached = _PROJECT_CONFIG_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    config_path = resolved / PROJECT_CONFIG_FILE
    values = _load_config_file(config_path)
    _PROJECT_CONFIG_CACHE[key] = dict(values)
    return dict(values)


def _load_inherited_project_value(data_folder: str | Path, key: str) -> str:
    current = Path(data_folder).expanduser().resolve()
    while True:
        config = _load_project_config(current)
        text = str(config.get(key, "")).strip()
        if text:
            return text
        parent = current.parent
        if parent == current:
            return ""
        current = parent


def _save_project_config(
    data_folder: str | Path,
    figure_folder: str | Path,
    *,
    segmentation_root: str | Path | None = None,
    confirm_data_folder: bool = False,
) -> None:
    if io.is_headless():
        return
    resolved = _resolve_usable_folder(data_folder, "project data_folder")
    if resolved is None:
        io.dprint(f"Skipping project config write; unusable data_folder: {data_folder}")
        return
    figure_path = _resolve_usable_folder(figure_folder, "project figure_folder")
    if figure_path is None:
        figure_path = _default_figure_folder(resolved)
    config_path = resolved / PROJECT_CONFIG_FILE
    values = _load_config_file(config_path)
    if confirm_data_folder:
        values["data_folder"] = _normalize_path_text(resolved)
    values["figure_folder"] = _normalize_path_text(figure_path)
    if segmentation_root is not None:
        segmentation_path = _resolve_usable_folder(segmentation_root, "segmentation_root")
        if segmentation_path is not None:
            values["segmentation_root"] = _normalize_path_text(segmentation_path)
        else:
            values.pop("segmentation_root", None)
    elif not str(values.get("segmentation_root", "")).strip():
        values.pop("segmentation_root", None)
    _write_config_file(
        config_path,
        values,
    )
    _PROJECT_CONFIG_CACHE[str(resolved)] = {
        str(k): str(v).strip()
        for k, v in values.items()
        if str(v).strip() != ""
    }


def _save_project_current_stem(data_folder: str | Path, stem: str) -> None:
    resolved = _resolve_usable_folder(data_folder, "project data_folder")
    if resolved is None:
        io.dprint(f"Skipping current stem write; unusable data_folder: {data_folder}")
        return
    config_path = resolved / PROJECT_CONFIG_FILE
    values = _load_config_file(config_path)
    text = str(stem or "").strip()
    if text == "":
        values.pop("current_stem", None)
    else:
        values["current_stem"] = text
    _write_config_file(config_path, values)
    _PROJECT_CONFIG_CACHE[str(resolved)] = {
        str(k): str(v).strip()
        for k, v in values.items()
        if str(v).strip() != ""
    }


def _save_project_config_updates(data_folder: str | Path, updates: dict[str, object]) -> None:
    """Update arbitrary project-only defaults while keeping the controller cache current."""

    resolved = _resolve_usable_folder(data_folder, "project data_folder")
    if resolved is None:
        io.dprint(f"Skipping project config update; unusable data_folder: {data_folder}")
        return
    values = save_project_config_updates(
        resolved,
        updates,
        filename=PROJECT_CONFIG_FILE,
        header="# DAS_v2 project config",
    )
    _PROJECT_CONFIG_CACHE[str(resolved)] = {
        str(key): str(value).strip()
        for key, value in values.items()
        if str(value).strip() != ""
    }


def invalidate_project_config(folder: str | Path) -> None:
    """Callback for runtimes that save shared project settings outside this module."""
    _PROJECT_CONFIG_CACHE.pop(str(Path(folder).expanduser().resolve()), None)


def _stem_triplet_exists(data_folder: str | Path, stem: str) -> bool:
    text = str(stem or "").strip()
    if text == "":
        return False
    try:
        folder = Path(data_folder).expanduser().resolve()
        return (
            (folder / f"{text}{TRIPLET_FILES['df']}").is_file()
            and (folder / f"{text}{TRIPLET_FILES['obs']}").is_file()
            and (folder / f"{text}{TRIPLET_FILES['dfxy']}").is_file()
        )
    except (PermissionError, OSError, FileNotFoundError):
        return False


def _next_spectral_test_stem(data_folder: str | Path) -> str:
    folder = Path(data_folder).expanduser().resolve()
    for idx in range(1, 10000):
        stem = f"test{idx}"
        if not _stem_triplet_exists(folder, stem) and not (folder / f"{stem}_spectral_eval_metrics.jsonl").is_file():
            return stem
    return "test"


def _load_preferred_project_stem(data_folder: str | Path) -> str:
    config = _load_project_config(data_folder)
    configured = str(config.get("current_stem", "")).strip()
    if configured != "":
        return configured
    projects = _load_projects_df()
    if projects.empty:
        return ""
    folder = _resolve_usable_folder(data_folder, "project data_folder", log_ignore=False)
    if folder is None:
        return ""
    folder_key = str(folder).strip().lower()
    keys = projects["data_folder"].fillna("").astype(str).str.strip().str.lower()
    match = projects.loc[keys == folder_key]
    if match.empty:
        return ""
    return str(match.iloc[0].get("stem", "")).strip()


def _remember_current_stem(state: SessionState, stem: str | None = None, *, last_action: str = "set_current_stem") -> None:
    if io.is_headless():
        return
    text = str(state.stem if stem is None else stem).strip()
    if text == "":
        return
    state.stem = text
    _save_project_current_stem(state.data_folder, text)
    _record_project_use(state, last_action=last_action)


def _preferred_stem_for_folder(data_folder: str | Path) -> str:
    preferred = _load_preferred_project_stem(data_folder)
    if _stem_triplet_exists(data_folder, preferred):
        return preferred
    folder = _resolve_usable_folder(data_folder, "project data_folder", log_ignore=False)
    latest = find_latest_stem(folder) if folder is not None else None
    if latest is not None:
        return latest
    return preferred or TSTEM


def _looks_like_full_path(text: str) -> bool:
    if text.startswith("\\"):
        return True
    if len(text) >= 2 and text[1] == ":":
        return True
    return ("/" in text) or ("\\" in text) or text.startswith(".")


def _default_figure_folder(data_folder: Path) -> Path:
    return (data_folder / "temp").resolve()


def _resolve_figure_folder_input(raw: str, data_folder: Path) -> Path:
    text = str(raw).strip()
    if text == "":
        return _default_figure_folder(data_folder)
    if _looks_like_full_path(text):
        return Path(text).expanduser().resolve()
    return (data_folder / text).resolve()


def _figure_prompt_default(current_figure_folder: Path, data_folder: Path) -> str:
    default_figure = _default_figure_folder(data_folder)
    try:
        rel = current_figure_folder.resolve().relative_to(data_folder.resolve())
        if current_figure_folder.resolve() == default_figure:
            return "temp"
        return str(rel).replace("\\", "/")
    except Exception:
        return str(current_figure_folder)


def _prompt_project_root(current: str | Path, label: str, *, force_prompt: bool = False) -> Path:
    if force_prompt:
        selected = io.iget(f"{label} [{current}]: ", default=str(current)).strip()
        if selected == "":
            selected = str(current)
    else:
        selected = checkChange(str(current), label, input_fn=io.iget).strip()
        if selected == "":
            selected = str(current)
    root = _require_usable_folder(selected, label)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _prompt_figure_folder(current: Path, data_folder: Path) -> Path:
    default_value = _figure_prompt_default(current, data_folder)
    selected = checkChange(default_value, "figure/output folder", input_fn=io.iget).strip()
    figure_folder = _resolve_figure_folder_input(selected or default_value, data_folder)
    figure_folder = _require_usable_folder(figure_folder, "figure/output folder")
    figure_folder.mkdir(parents=True, exist_ok=True)
    return figure_folder


def _project_folder_is_confirmed(data_folder: str | Path) -> bool:
    folder = _resolve_usable_folder(data_folder, "project data_folder", log_ignore=False)
    if folder is None:
        return False
    configured = str(_load_project_config(folder).get("data_folder", "")).strip()
    return configured != "" and _same_folder(configured, folder)


def _confirm_project_folder(state: SessionState) -> None:
    _save_project_config(
        state.data_folder,
        state.figure_folder,
        segmentation_root=state.segmentation_root,
        confirm_data_folder=True,
    )


def _session_log_is_in_project(state: SessionState) -> bool:
    current = str(io.get_session_log_path() or "").strip()
    if current == "":
        return False
    try:
        current_dir = Path(current).expanduser().resolve().parent
        target_dir = (state.project_root / "session_logs").resolve()
    except OSError:
        return False
    return current_dir == target_dir


def _ensure_session_log_in_project(state: SessionState) -> None:
    if _session_log_is_in_project(state):
        return
    session_log_path = io.start_session_log(state.project_root)
    if session_log_path:
        io.iprint(f"Session log: {session_log_path}")
        io.flush_session_log(force=True)


def _ensure_prepare_data_project_context(state: SessionState) -> None:
    if _project_folder_is_confirmed(state.data_folder):
        _ensure_session_log_in_project(state)
        return

    selected = _prompt_project_root(state.data_folder, "project output folder")
    changed = not _same_folder(selected, state.data_folder)
    if changed:
        _adopt_project_context(state, data_folder=selected, build_folder=selected)
        state.stem = _preferred_stem_for_folder(state.data_folder)
    _confirm_project_folder(state)
    _record_project_use(state, last_action="prepare_data_project_confirmed")
    _ensure_session_log_in_project(state)
    if changed:
        io.iprint(f"Project root set to: {state.data_folder}")
    else:
        io.iprint(f"Project root confirmed: {state.data_folder}")


def _adopt_project_context_once(
    state: SessionState,
    *,
    data_folder: Path,
    figure_folder: Optional[Path] = None,
    build_folder: Optional[Path] = None,
    segmentation_root: Optional[Path] = None,
    update_master: bool = True,
) -> None:
    data_path = _require_usable_folder(data_folder, "data folder")
    build_path = _require_usable_folder(build_folder, "build folder") if build_folder is not None else data_path
    config = _load_project_config(data_path)
    master_config = _load_master_config()
    if figure_folder is None:
        figure_path = None
        configured = str(config.get("figure_folder", "")).strip()
        if configured:
            figure_path = _resolve_usable_folder(configured, "configured figure_folder")
        if figure_path is None and _same_folder(master_config.get("data_folder", ""), data_path):
            master_figure = str(master_config.get("figure_folder", "")).strip()
            if master_figure:
                figure_path = _resolve_usable_folder(master_figure, "master figure_folder")
        if figure_path is None:
            figure_path = _default_figure_folder(data_path)
    else:
        figure_path = _require_usable_folder(figure_folder, "figure folder")
    if segmentation_root is None:
        configured_segmentation = _load_inherited_project_value(data_path, "segmentation_root")
        segmentation_path = _resolve_usable_folder(configured_segmentation, "configured segmentation_root") if configured_segmentation else None
    else:
        segmentation_path = _require_usable_folder(segmentation_root, "segmentation root")
    data_path.mkdir(parents=True, exist_ok=True)
    build_path.mkdir(parents=True, exist_ok=True)
    figure_path.mkdir(parents=True, exist_ok=True)
    state.data_folder = data_path
    state.project_root = state.data_folder
    state.build_folder = build_path
    state.figure_folder = figure_path
    state.segmentation_root = segmentation_path
    if update_master:
        _save_master_config(state.data_folder, state.figure_folder)
    _save_project_config(
        state.data_folder,
        state.figure_folder,
        segmentation_root=state.segmentation_root,
    )


def _adopt_project_context(
    state: SessionState,
    *,
    data_folder: Path,
    figure_folder: Optional[Path] = None,
    build_folder: Optional[Path] = None,
    segmentation_root: Optional[Path] = None,
    update_master: bool = True,
) -> None:
    try:
        _adopt_project_context_once(
            state,
            data_folder=data_folder,
            figure_folder=figure_folder,
            build_folder=build_folder,
            segmentation_root=segmentation_root,
            update_master=update_master,
        )
        return
    except (PermissionError, OSError, FileNotFoundError) as exc:
        if io.is_headless():
            raise
        fallback = _use_fallback_project_folder("Project folder", data_folder)
        io.dprint(f"Recovering from project context load failure: {exc}")
        _adopt_project_context_once(
            state,
            data_folder=fallback,
            build_folder=fallback,
            figure_folder=None,
            segmentation_root=None,
            update_master=False,
        )


def _record_project_use(
    state: SessionState,
    *,
    last_action: str,
) -> None:
    if io.is_headless():
        return
    if _resolve_usable_folder(state.data_folder, "project history data_folder") is None:
        io.dprint(f"Skipping projects.csv write; unusable data_folder: {state.data_folder}")
        return
    projects = _load_projects_df().loc[:, PROJECT_COLUMNS].copy()
    data_folder = _normalize_path_text(state.data_folder)
    session_text = ""
    if not projects.empty:
        keys = projects["data_folder"].fillna("").astype(str).str.strip().str.lower()
        match = keys == data_folder.strip().lower()
        if bool(match.any()):
            session_text = str(projects.loc[match, "session"].iloc[0]).strip()
            projects = projects.loc[~match].reset_index(drop=True)
    row = {
        "data_folder": data_folder,
        "stem": str(state.stem),
        "changed_at": datetime.now().isoformat(timespec="seconds"),
        "source_action": str(last_action),
        "session": session_text,
    }
    projects = pd.concat([pd.DataFrame([row], columns=PROJECT_COLUMNS), projects], ignore_index=True, sort=False)
    _save_projects_df(projects)
    written = _load_projects_df()
    if written.empty:
        io.dprint("projects.csv write verification failed: file is empty")
        return
    latest_folder = str(written.iloc[0]["data_folder"]).strip().lower()
    if latest_folder != str(state.data_folder).strip().lower():
        io.dprint("projects.csv write verification failed:", PROJECTS_FILE)


def _resolve_initial_context(
    *,
    default_folder: str | Path | None,
    figure_folder: str | Path | None,
    build_folder: str | Path | None,
    stem: str | None,
) -> dict:
    default_folder = None if default_folder is None or str(default_folder).strip() == "" else default_folder
    figure_folder = None if figure_folder is None or str(figure_folder).strip() == "" else figure_folder
    build_folder = None if build_folder is None or str(build_folder).strip() == "" else build_folder
    stem = None if stem is None or str(stem).strip() == "" else stem

    latest = None
    master = _load_master_config()
    if default_folder is not None:
        data_folder = _require_usable_folder(default_folder, "data folder")
    else:
        master_folder = str(master.get("data_folder", "")).strip()
        master_data_folder = _resolve_existing_readable_folder(master_folder, "master data_folder") if master_folder else None
        if master_data_folder is not None:
            data_folder = master_data_folder
        else:
            projects = _load_projects_df()
            chosen_row = None
            fallback_row = None
            for _, row in projects.iterrows():
                folder_text = str(row.get("data_folder", "")).strip()
                if folder_text == "":
                    continue
                candidate = _resolve_existing_readable_folder(folder_text, "projects.csv data_folder")
                if candidate is None:
                    continue
                row_dict = row.to_dict()
                if fallback_row is None:
                    fallback_row = row_dict
                remembered_stem = str(row_dict.get("stem", "")).strip()
                remembered_triplet = _stem_triplet_exists(candidate, remembered_stem)
                if remembered_triplet or find_latest_stem(candidate) is not None:
                    chosen_row = row_dict
                    break
            latest = chosen_row or fallback_row
            if latest:
                latest_folder = str(latest.get("data_folder", "")).strip()
                data_folder = (
                    _resolve_existing_readable_folder(latest_folder, "latest project data_folder")
                    or _use_fallback_project_folder("Latest project folder", latest_folder, master)
                )
            elif master_folder or not projects.empty:
                data_folder = _use_fallback_project_folder("Project folder", master_folder or "projects.csv entries", master)
            else:
                data_folder = DEFAULT_PROJECT_ROOT
    if latest is None:
        projects = _load_projects_df()
        if not projects.empty:
            folder_series = projects["data_folder"].fillna("").astype(str).str.strip().str.lower()
            matching = projects.loc[folder_series == str(data_folder).strip().lower()]
            if not matching.empty:
                latest = matching.iloc[0].to_dict()
    config = _load_project_config(data_folder)
    if figure_folder is not None:
        figure_path = _require_usable_folder(figure_folder, "figure folder")
    else:
        figure_path = None
        configured_figure = str(config.get("figure_folder", "")).strip()
        if configured_figure:
            figure_path = _resolve_usable_folder(configured_figure, "configured figure_folder")
        if figure_path is None and _same_folder(master.get("data_folder", ""), data_folder):
            master_figure = str(master.get("figure_folder", "")).strip()
            if master_figure:
                figure_path = _resolve_usable_folder(master_figure, "master figure_folder")
        if figure_path is None:
            figure_path = _default_figure_folder(data_folder)
    build_path = _require_usable_folder(build_folder, "build folder") if build_folder is not None else data_folder
    configured_stem = _load_preferred_project_stem(data_folder)
    remembered_stem = str(latest.get("stem")) if latest and latest.get("stem") else ""
    configured_triplet = _stem_triplet_exists(data_folder, configured_stem)
    remembered_triplet = _stem_triplet_exists(data_folder, remembered_stem)
    latest_stem = find_latest_stem(data_folder)
    if stem is not None:
        stem_value = stem
    elif configured_triplet:
        stem_value = configured_stem
    elif remembered_triplet:
        stem_value = remembered_stem
    else:
        stem_value = latest_stem or configured_stem or remembered_stem or TSTEM
    return {
        "project_root": data_folder,
        "data_folder": data_folder,
        "build_folder": build_path,
        "figure_folder": figure_path,
        "stem": stem_value,
    }


def headless_state(project_folder, *, require_pixel_size=True) -> SessionState:
    """Construct an explicit project session without startup discovery or writes."""
    root = resolve_native_path(project_folder, must_exist=True, kind="directory")
    pixel_size = _configured_pixel_size_um()
    if pixel_size is None and require_pixel_size:
        raise recipe.RecipeError("Set pixel size once in DAS before running a headless recipe")
    return SessionState(project_root=root, data_folder=root, build_folder=root,
                        figure_folder=_default_figure_folder(root), stem="",
                        pixel_size_um=pixel_size, suppress_plot_windows=True)


def perform_action(state, action_id, row=None, *, index=None):
    """The root menus and recipe replay use the same controller action call."""
    action = recipe_actions.get_action(action_id)
    if not action.replayable:
        action.resolve()(state)
        if action_id != "home.recipes":
            io.iprint("Recipe recording: this controller entry is not ported yet.")
        return None
    position = len(state.recipe_recording) if index is None else index
    with recipe.step(action_id, row, index=position, recording=True,
                     scope={"stem_before": state.stem}) as frame:
        result = action.resolve()(state, **frame.row.get("with", {}))
        frame.scope.update(stem_after=state.stem, shape=list(state.shape()),
                           data_folder=str(state.data_folder))
        if result is False and io.is_headless():
            raise recipe.RecipeError(f"Action {action_id} did not complete")
    if result is not False and frame.status == "ok":
        state.recipe_recording.append(frame.row)
    return frame


def _recipe_input_identity(state):
    members = []
    for suffix in TRIPLET_FILES.values():
        path = state.data_folder / (state.stem + suffix)
        if path.is_file():
            stat = path.stat()
            members.append({"path": str(path), "bytes": stat.st_size,
                            "modified_ns": stat.st_mtime_ns})
    return {"stem": state.stem, "members": members}


def replay_recipe(state, payload, *, source=None):
    """Check first, then replay ordinary root actions and retain their evidence."""
    recipe.check(payload, project=state.data_folder, interactive=not io.is_headless())
    effective = deepcopy(payload)
    with recipe.run_record(payload, state.data_folder, source=source,
                           pixel_size_um=state.pixel_size_um,
                           devmode=False if io.is_headless() else None,
                           stem=state.stem, inputs=[]) as run:
        for index, row in enumerate(payload["steps"]):
            before = len(state.recipe_recording)
            frame = perform_action(state, row["do"], row, index=index)
            effective["steps"][index] = deepcopy(frame.row)
            run.write_recipe(effective)
            if row["do"] in {"home.load_prepared_data", "home.load_latest"}:
                run.metadata["inputs"].append(_recipe_input_identity(state))
            run.metadata["stem"] = state.stem
            if not io.is_headless() and _LEGACY_IFA5 is not None:
                run.metadata["devmode"] = {"processing": _LEGACY_IFA5.ifp.DEVMODE,
                                           "visualization": _LEGACY_IFA5.ifv.DEVMODE}
            if len(state.recipe_recording) > before:
                state.recipe_recording[-1]["source"] = {"name": payload["name"],
                                                        "date": datetime.now(timezone.utc).isoformat()}
            if frame.status in {"failed", "interrupted"}:
                break
            if state.triplet_dirty:
                spine.capture_home_baseline(state)
    io.iprint(f"Recipe {payload['name']}: {run.metadata['status']} | {run.folder}")
    return run


def recipe_menu(state):
    while True:
        choice = menu_index("Recipes", ["run saved recipe", "save recording", "clear recording"])
        if choice is None:
            return
        try:
            if choice == 0:
                files = sorted(recipe.recipe_files(state.data_folder).items())
                project_recipes = (state.data_folder / "recipes").resolve()
                labels = [f"[{'project' if path.parent.resolve() == project_recipes else 'example'}] {name}"
                          for name, path in files]
                selected = menu_index("Saved recipes", labels)
                if selected is not None:
                    path = files[selected][1]
                    io.iprint(f"Recipe file: {path}")
                    replay_recipe(state, recipe.load_recipe(path), source=str(path))
            elif choice == 1:
                name = io.iget("recipe name (blank cancel): ").strip()
                if name:
                    description = io.iget("description (blank none): ")
                    path = recipe.save_recipe({"name": name, "description": description,
                                               "steps": state.recipe_recording}, state.data_folder)
                    io.iprint(f"Saved recipe: {path}")
            else:
                state.recipe_recording.clear()
                io.iprint("Recipe recording cleared.")
        except (OSError, ValueError) as exc:
            io.iprint(f"Recipe operation failed: {exc}")


def main_menu(state: SessionState) -> bool:
    io.flush_session_log()
    ids = ["home.data_editing", "home.analysis", "home.visualization", "home.svm",
           "home.old_tool", "home.html", "home.roi_mailbox", "home.threshold_updates",
           "home.recipes"]
    idx = menu_index("Main Menu", [recipe_actions.get_action(key).label for key in ids])
    io.flush_session_log()
    if idx is None:
        return not _confirm_quit()
    perform_action(state, ids[idx])
    return True


def menu(title: str, options: Sequence[Tuple[str, Optional[Callable[[], None]]]]) -> Optional[Callable[[], None]]:
    """
    Generic integer menu dispatcher.
    Returns selected callable or None (exit).
    """
    io.iprint("")
    io.iprint(title)
    io.iprint("-" * len(title))
    for idx, (label, _) in enumerate(options):
        io.iprint(f"{idx}: {label}")

    while True:
        raw = io.iget("number (blank to go back): ", default="").strip()
        if raw == "":
            return None
        if not raw.isdigit():
            io.iprint("Please enter an integer option.")
            continue
        idx = int(raw)
        if idx < 0 or idx >= len(options):
            io.iprint("Invalid option.")
            continue
        _, callback = options[idx]
        return callback


def _build_numeric_prompt_options(
    options: Sequence[str],
    descriptions: Optional[Sequence[str]] = None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for idx, label in enumerate(options):
        row = {
            "value": str(idx),
            "label": str(label),
        }
        if descriptions is not None and idx < len(descriptions):
            desc = str(descriptions[idx] or "").strip()
            if desc != "":
                row["description"] = desc
        rows.append(row)
    return rows


def menu_index(
    title: str,
    options: Sequence[str],
    *,
    option_descriptions: Optional[Sequence[str]] = None,
) -> Optional[int]:
    """
    Integer menu with legacy-style prompt wording.
    """
    io.iprint("menu")
    io.iprint(title)
    io.iprint("")
    for idx, label in enumerate(options):
        io.iprint(f"{idx} : {label}")
    io.iprint("send non-int when done (return df)")
    prompt_meta = None
    if option_descriptions is not None:
        prompt_meta = {"options": _build_numeric_prompt_options(options, option_descriptions)}
    while True:
        raw = io.iget("number: ", default="", prompt_meta=prompt_meta).strip()
        if not raw.isdigit():
            return None
        idx = int(raw)
        if idx < 0 or idx >= len(options):
            io.iprint("Invalid option.")
            continue
        return idx


def _confirm_quit() -> bool:
    return io.iget("quit? (y): ", default="").strip().lower() == "y"


def startup_menu(state: SessionState) -> bool:
    ids = ["home.set_project", "home.prepare", "home.load_prepared_data",
           "home.load_latest", "home.recipes", "home.classifier"]
    while True:
        io.flush_session_log()
        latest = find_latest_stem(state.data_folder)
        options = [recipe_actions.get_action(key).label for key in ids]
        options[3] += " [" + (latest or "[none]") + "]"
        idx = menu_index("Startup", options,
                         option_descriptions=[recipe_actions.get_action(key).description for key in ids])
        io.flush_session_log()
        if idx is None:
            if _confirm_quit():
                return False
            continue
        perform_action(state, ids[idx])
        if state.has_data():
            return True


def loading_menu(state: SessionState) -> None:
    """
    Convenience loading menu preserved for the new framework.
    """
    functions = [
        set_data_folder,
        set_figure_folder,
        set_current_stem,
        preload_current_stem,
        load_by_stem,
        load_latest,
        startup_feature_extraction,
        import_explicit_paths,
        auto_clean_full,
        save_current,
        startup_spectral_flow_import,
    ]
    while True:
        io.flush_session_log()
        latest = find_latest_stem(state.data_folder)
        latest_label = latest if latest is not None else "[none]"
        current_label = str(state.stem).strip() or "[unset]"
        options = [
            "Set Data Folder",
            "Set Figure Folder",
            "Set Current Stem",
            "Preload Current Stem [" + current_label + "]",
            "Load Triplet By Stem",
            "Load Most Recent Triplet [" + latest_label + "]",
            "Feature Extraction",
            "Import Explicit CSV Paths",
            "Auto Clean Full (aggressive)",
            "Save Triplet",
            "Load/Clean Spectral Flow Data",
        ]
        idx = menu_index("Loading / Data Menu", options)
        io.flush_session_log()
        if idx is None:
            return
        functions[idx](state)


def _infer_loaded_project_root(meta: Optional[dict], fallback: Path) -> Path:
    if meta:
        selected_dir = str(meta.get("last_selected_dir", "")).strip()
        if selected_dir:
            return Path(selected_dir).resolve()
    return Path(fallback).resolve()


def _first_run_base_folder_setup(state: SessionState) -> None:
    master = _load_master_config()
    configured_folder = str(master.get("data_folder", "")).strip()
    if configured_folder:
        configured_path = _resolve_existing_readable_folder(configured_folder, "configured default project folder", log_ignore=False)
        if configured_path is not None:
            return
        current_path = _resolve_existing_readable_folder(state.data_folder, "current project folder", log_ignore=False)
        if current_path is not None:
            return
    io.iprint("First-run setup")
    io.iprint("Choose the default project folder IF_Analysis should use for data and output.")
    io.iprint("You can change this later by choosing a different project folder during load or preparation steps.")
    data_folder = _prompt_project_root(state.data_folder, "default project folder", force_prompt=True)
    _adopt_project_context(state, data_folder=data_folder, build_folder=data_folder)
    state.stem = _preferred_stem_for_folder(state.data_folder)
    _record_project_use(state, last_action="set_base_folder")
    io.iprint(f"Base folder set to: {state.data_folder}")


def startup_set_base_folder(state: SessionState) -> None:
    data_folder = _prompt_project_root(state.data_folder, "base folder")
    _adopt_project_context(state, data_folder=data_folder, build_folder=data_folder)
    state.stem = _preferred_stem_for_folder(state.data_folder)
    _record_project_use(state, last_action="set_base_folder")
    io.iprint(f"Base folder set to: {state.data_folder}")


def startup_build_data(state: SessionState) -> None:
    data_folder = _prompt_project_root(state.data_folder, "project output folder")
    _adopt_project_context(state, data_folder=data_folder, build_folder=data_folder)
    _record_project_use(state, last_action="tabular_ingest_setup")
    _run_tabular_ingest(state)


def startup_prepare_data(state: SessionState) -> None:
    _ensure_prepare_data_project_context(state)
    functions = [
        startup_image_registration,
        startup_cell_segmentation,
        startup_feature_extraction,
        startup_build_data,
        startup_import_rna_data,
        startup_spectral_flow_import,
        lambda state: perform_action(state, 'home.nimbus'),
        lambda state: perform_action(state, 'home.stain_correction'),
        lambda state: perform_action(state, 'home.feature_extraction'),
    ]
    options = [
        "image registration",
        "cell segmentation",
        "stain correction and feature extraction (legacy)",
        "format tabular data (formerly import and clean data)",
        "high-plex feature reduction (RNA path)",
        "Spectral deconvolution (Spectral flow path)",
        "Nimbus marker positivity (external model; recipes)",
        "stain correction (AF subtraction; recipes)",
        "feature extraction from corrected/raw images (recipes)",
    ]
    descriptions = [
        "Register raw or per-round image stacks into a registered image set for downstream extraction.",
        "Generate cell and nuclei segmentation masks for downstream feature extraction.",
        "Run stain correction and extract per-cell features from registered images plus masks.",
        "Build and clean a tabular dataset from raw input tables using the legacy import-and-clean path.",
        "Run the RNA / high-plex reduction path.",
        "Run the spectral flow import and deconvolution path.",
        "Run Nimbus marker-expression inference from explicit image/mask scenes without changing CNN models or the live triplet.",
        "Preview explicit stain/AF pairs or subtract AF using shared recursive source discovery.",
        "Measure named corrected/raw stains using existing cell and nuclear segmentation masks.",
    ]
    while True:
        idx = menu_index("Prepare Data", options, option_descriptions=descriptions)
        if idx is None:
            return
        functions[idx](state)
        if state.has_data():
            return


def startup_stain_correction(state: SessionState, sources=None, references=None,
                             associations=None, scaling=None, output_root=None,
                             preview_only=None, workers=None):
    from support.ingest_sources import prompt_source_specs, join_source_specs
    from support.project_config import load_project_settings, save_project_settings
    from support.shared_utils import flexMenu
    from data_extraction.stain_correction import scaling_settings

    supplied_recipe = recipe.current_step() is not None and "with" in recipe.current_step().row
    values, _ = load_project_settings(state.data_folder)

    def source_prompt(key):
        return prompt_source_specs(values.get(key, str(state.build_folder / "**" / "Registered*.tif")),
            input_fn=io.iget, print_fn=io.iprint, want="files", base_dir=state.data_folder)

    def association_prompt():
        result = {}
        for marker in flexMenu("target marker name", input_fn=io.iget):
            rounds = flexMenu(f"AF reference round for {marker} (e.g. R0 or R6Q)", input_fn=io.iget)
            result[marker] = dict(reference_rounds=rounds)
        return result

    def scaling_prompt():
        method = checkChange("quantile_softcap", "AF scaling method (fixed/quantile_softcap)", input_fn=io.iget)
        if method == "fixed":
            return dict(method=method, factor=float(checkChange("1", "AF scale factor", input_fn=io.iget)))
        if method == "quantile_softcap":
            return dict(method=method,
                quantile=float(checkChange("0.997", "intensity quantile", input_fn=io.iget)),
                cap=float(checkChange("2", "scale soft cap", input_fn=io.iget)),
                tau=float(checkChange("0.5", "soft-cap tau", input_fn=io.iget)))
        raise recipe.RecipeError(f"Unknown AF scaling method: {method}")

    sources = recipe.ask("sources", sources, lambda: source_prompt("stain_correction_sources"))
    references = recipe.ask("references", references, lambda: source_prompt("stain_correction_references"))
    associations = recipe.ask("associations", associations, association_prompt)
    # Saved recipes can omit scaling in every transport. A fresh interactive
    # action still offers DAS controls, starting from the curated defaults.
    if scaling is None and (io.is_headless() or supplied_recipe):
        scaling = scaling_settings()
    scaling = recipe.ask("scaling", scaling, scaling_prompt)
    scaling = scaling_settings(scaling)
    output_root = recipe.ask("output_root", output_root, lambda: checkChange(
        values.get("stain_correction_output_root", str(state.data_folder / "stain_correction")),
        "stain correction output root", input_fn=io.iget))
    preview_only = recipe.ask("preview_only", preview_only, "preview pairs only? (y/n): ")
    workers = recipe.ask("workers", 1 if workers is None else workers)
    if recipe.collecting():
        return state

    module = importlib.import_module("data_extraction.stain_correction")
    owner = recipe.current_step()
    try:
        io.reset_progress(0, "Resolving stain/AF pairs")
        product = module.run(sources=sources, references=references, associations=associations,
            scaling=scaling, output_root=output_root, preview_only=preview_only,
            workers=workers,
            base_dir=state.data_folder, recipe_reference=recipe.run_reference(),
            output_callback=owner.outputs.append if owner is not None else None,
            print_fn=io.iprint, progress=io.tick_progress, start_progress=io.reset_progress)
    finally:
        io.clear_progress()
    if preview_only == "n":
        save_project_settings(state.data_folder, {
            "stain_correction_sources": join_source_specs(sources),
            "stain_correction_references": join_source_specs(references),
            "stain_correction_output_root": str(Path(product).parent.parent),
        }, on_update=invalidate_project_config)
    io.iprint("Stain correction result:", product)
    return product


def startup_recipe_feature_extraction(state: SessionState, corrected_result=None, corrected_markers=None,
                                     raw_sources=None, segmentation_root=None, output_root=None,
                                     settings=None, preview_only=None, wait_for_inputs=None):
    from support.shared_utils import flexMenu
    from support.ingest_sources import prompt_source_specs
    def raw_prompt():
        rows = {}
        for marker in flexMenu("raw marker to extract", input_fn=io.iget):
            rows[marker] = dict(sources=prompt_source_specs("", input_fn=io.iget,
                print_fn=io.iprint, want="files", base_dir=state.data_folder))
        return rows
    corrected_result = recipe.ask("corrected_result", corrected_result, "completed AF result.json (blank for raw-only): ")
    corrected_markers = recipe.ask("corrected_markers", corrected_markers,
                                 lambda:flexMenu("corrected marker to extract", input_fn=io.iget))
    raw_sources = recipe.ask("raw_sources", raw_sources, raw_prompt)
    segmentation_root = recipe.ask("segmentation_root", segmentation_root,
        lambda:checkChange(str(state.segmentation_root or ""), "segmentation root", input_fn=io.iget))
    output_root = recipe.ask("output_root", output_root,
        lambda:checkChange(str(state.data_folder/"features"), "feature output root", input_fn=io.iget))
    settings = recipe.ask("settings", {} if settings is None else settings)
    preview_only = recipe.ask("preview_only", "n" if preview_only is None else preview_only)
    wait_for_inputs = recipe.ask("wait_for_inputs", "n" if wait_for_inputs is None else wait_for_inputs)
    if recipe.collecting():
        return state
    module = importlib.import_module("data_extraction.feature_extraction_recipe")
    owner = recipe.current_step()
    product = module.run(corrected_result=corrected_result, corrected_markers=corrected_markers,
        raw_sources=raw_sources, segmentation_root=segmentation_root, output_root=output_root,
        settings=settings, preview_only=preview_only, wait_for_inputs=wait_for_inputs, base_dir=state.data_folder,
        recipe_reference=recipe.run_reference(), output_callback=owner.outputs.append if owner else None,
        print_fn=io.iprint)
    io.iprint("Feature extraction result:", product)
    return product


def startup_image_registration(state: SessionState) -> None:
    old_input = builtins.input
    old_print = builtins.print
    old_cwd = os.getcwd()
    registration_completed = False
    builtins.input = io.iget
    builtins.print = io.legacy_print
    try:
        os.chdir(str(state.build_folder))
        result = importlib.import_module("registration").main(
            project_folder=state.project_root,
            input_fn=io.iget,
            print_fn=io.legacy_print,
        )
        registration_completed = result is not False
    finally:
        builtins.input = old_input
        builtins.print = old_print
        os.chdir(old_cwd)
    if registration_completed:
        _launch_manual_roi_shift_adjuster()


def _launch_manual_roi_shift_adjuster() -> None:
    adjuster_path = _IFA_ROOT / "misc mIHC utility" / "manual_roi_shift_adjuster.html"
    if not adjuster_path.exists():
        io.iprint(f"Manual ROI shift adjuster not found: {adjuster_path}")
        return
    webbrowser.open(adjuster_path.resolve().as_uri())
    io.iprint(f"Launched manual ROI shift QC page: {adjuster_path}")
    io.iprint("If manual correction is needed, export adjustments from the page and run apply_manual_roi_shifts.py.")


def startup_cell_segmentation(state: SessionState) -> None:
    options = [
        "StarDist segmentation",
        "Mesmer segmentation",
        "segmentation model training (standalone)",
        "Cellpose segmentation (stub)",
        "custom CNN segmentation",
    ]
    descriptions = [
        "Run the current StarDist wrapper on one folder containing a DAPI/nuclear image.",
        "Run the existing Mesmer DAS path.",
        "Print the standalone training script and model-folder locations.",
        "Placeholder for a future Cellpose runtime.",
        "Predict one ROI using an existing custom CNN checkpoint.",
    ]
    idx = menu_index("Cell Segmentation", options, option_descriptions=descriptions)
    if idx is None:
        return
    if idx == 0:
        _run_stardist_segmentation(state)
    elif idx == 1:
        _run_mesmer_segmentation(state)
    elif idx == 2:
        importlib.import_module("segmentation_bridge").print_training_standalone_note()
    elif idx == 3:
        io.iprint("Cellpose segmentation is not wired yet.")
    elif idx == 4:
        output = importlib.import_module('segmentation_bridge').run_custom_interactive(
            project_root=state.data_folder, default_output=state.build_folder / 'segmentation_custom',
            input_fn=io.iget, print_fn=io.iprint, config_changed=invalidate_project_config)
        if output is not None:
            _adopt_project_context(state, data_folder=state.data_folder, build_folder=state.build_folder,
                figure_folder=state.figure_folder, segmentation_root=Path(output))


def _classifier_sources_prompt(state, mode='predict'):
    """Collect files/columns through DAS; source JSON remains an advanced import."""
    from CLASSIFIER.gui_sources import prompt_sources
    return prompt_sources(state, mode, menu_index)


def _classifier_training_prompt(mode):
    if mode not in {'train_test','tune_test'}:
        return {}
    from CLASSIFIER.run_project import EPOCHS, TUNE_LR, TRAIN_SETTINGS
    return {'epochs':int(checkChange(str(EPOCHS),'epochs',input_fn=io.iget)),
            'batch_size':int(checkChange(str(TRAIN_SETTINGS['batch_size']),'batch size',input_fn=io.iget)),
            'lr':float(checkChange(str(TUNE_LR if mode=='tune_test' else 1e-3),'learning rate',input_fn=io.iget))}


def _classifier_inference_prompt(mode, sources):
    """Collect optional deployment products through the shared GUI/recipe hooks."""
    if mode=='prepare':
        return {}
    training = mode in {'train_test','tune_test'}
    choices = ['Held-out test only' if training else 'Selected test ROIs',
               'Predict all selected ROIs after training' if training else 'All selected ROIs']
    if any(s.get('adapter')=='das_triplet' for s in sources):
        choices.append('All selected ROIs + DAS triplet export')
    index = menu_index('Classifier output scope', choices)
    if index is None or index==0:
        return {}
    settings = {'predict_all_after_training':True} if training else {'prediction_split':'all'}
    if index==2:
        settings['export_triplet'] = True
    io.iprint('Whole-dataset output includes train/validation/reserved ROIs in the source selection. '
              'CSV output is enabled; extra deployment PNGs are disabled. Existing labels are preserved.')
    return settings


def startup_cell_classifier(state: SessionState, mode=None, sources=None, checkpoint=None,
                            output_root=None, training=None, inference=None, run_name=None, tree_model=None):
    """Recipe and GUI bind the same six answers, then call the central launcher."""
    def pick_mode():
        modes = ['predict','prepare','train_test','tune_test']
        index = menu_index('Classifier mode', modes, option_descriptions=[
            'Forward pass and scoring only; no training.', 'Stage inputs and preview without training.',
            'Train a fresh model, validate and test.', 'Tune a parent with a fresh optimizer, validate and test.'])
        return modes[index] if index is not None else ''
    def pick_checkpoint():
        if mode not in {'predict','tune_test'}:
            return ''
        from CLASSIFIER.run_project import CHECKPOINT, project_default
        from support.project_config import load_project_settings
        values, _ = load_project_settings(state.data_folder)
        default = values.get('classifier_checkpoint') or project_default('classifier_checkpoint', CHECKPOINT)
        return checkChange(default or '','parent checkpoint',input_fn=io.iget)
    def pick_output():
        from CLASSIFIER.run_project import OUTPUT_ROOT, project_default
        from support.project_config import load_project_settings
        values, _ = load_project_settings(state.data_folder)
        default = values.get('classifier_output_root') or project_default('classifier_output_root', OUTPUT_ROOT)
        return checkChange(default or '','classifier output root',input_fn=io.iget)
    mode = recipe.ask('mode', mode, pick_mode)
    if not mode:
        return False
    sources = recipe.ask('sources', sources, lambda: _classifier_sources_prompt(state, mode))
    if not sources:
        return False
    checkpoint = recipe.ask('checkpoint', checkpoint, pick_checkpoint)
    output_root = recipe.ask('output_root', output_root, pick_output)
    training = recipe.ask('training', training, lambda: _classifier_training_prompt(mode))
    inference = recipe.ask('inference', inference, lambda: _classifier_inference_prompt(mode, sources))
    if run_name is not None:  # recipe-only; the GUI keeps <dataset>_<mode> folder names
        run_name = recipe.ask('run_name', run_name)
    if tree_model is not None:  # recipe-only: one model of a classifier tree (CLASSIFIER/tree)
        tree_model = recipe.ask('tree_model', tree_model)
    if recipe.collecting():
        return state
    if mode in {'predict','tune_test'} and not checkpoint:
        raise recipe.RecipeError('Classifier predict/tune_test requires an explicit checkpoint')
    project = importlib.import_module('CLASSIFIER.run_project')
    out = project.main(mode=mode, sources=sources, checkpoint=checkpoint,
        output_root=output_root, training=training, inference=inference, run_name=run_name,
        tree_model=tree_model, project_root=state.data_folder, base_dir=state.data_folder, interactive=False,
        config_changed=invalidate_project_config, input_fn=io.iget, print_fn=io.iprint)
    product = Path(out)/'result.json'
    if not product.is_file():
        raise recipe.RecipeError('Classifier returned without result.json')
    import json
    result = json.loads(product.read_text(encoding='utf-8'))
    if result.get('status')!='complete':
        raise recipe.RecipeError('Classifier did not produce a completed result')
    from support.project_config import save_project_settings
    save_project_settings(state.data_folder, {'classifier_gui_sources':json.dumps(sources)},
                          on_update=invalidate_project_config)
    owner = recipe.current_step()
    if owner is not None:
        owner.outputs.append(str(product))
        if result.get('deployment_predictions'):
            owner.outputs.append(result['deployment_predictions'])
        for exported in result.get('triplet_exports', []):
            owner.outputs.extend(exported['files'].values())
            owner.outputs.append(exported['annotations'])
        result['recipe'] = recipe.run_reference()
        from CLASSIFIER.outputs import write_json
        write_json(product,result)
    io.iprint('Classifier result:', product)
    return out


def startup_nimbus(state: SessionState, source_manifest=None, markers=None, mask_role=None,
                  nimbus_python=None, output_root=None, settings=None, preview_only=None,
                  sources=None, scenes=None, triplet=None, reporting=None, reuse_result=None,
                  mode=None, training=None):
    """Recipe-aware wrapper for the separate Nimbus marker-expression runtime."""
    import json
    from support.project_config import load_project_settings, save_project_settings, select_project_path
    from support.shared_utils import flexMenu

    values, _ = load_project_settings(state.data_folder)

    try:
        previous_sources=json.loads(values.get('nimbus_sources','[]'))
    except (ValueError,TypeError):
        previous_sources=[]
    reuse_patterns=False

    def pick_source_manifest():
        nonlocal reuse_patterns
        choices=['Image folders and filename patterns','Existing source JSON / extraction result']
        if previous_sources:
            choices.append('Reuse saved folder/pattern sources')
        selected=menu_index('Nimbus input source',choices)
        reuse_patterns=selected==2
        if selected in (0,2):
            return ''
        return checkChange(values.get("nimbus_source_manifest", ""),
                           "Nimbus source JSON or feature-extraction result.json", input_fn=io.iget)

    def pick_sources():
        if reuse_patterns:
            return deepcopy(previous_sources)
        image=select_project_path('', 'Nimbus image root',base_dir=state.data_folder,
            must_exist=True,kind='directory',interactive=True,input_fn=io.iget,print_fn=io.iprint)
        mask=select_project_path(state.segmentation_root or image,'Nimbus mask root',base_dir=state.data_folder,
            must_exist=True,kind='directory',interactive=True,input_fn=io.iget,print_fn=io.iprint)
        names=flexMenu('Marker name to score',input_fn=io.iget)
        patterns={name:checkChange('{scene_id}/*'+name+'*.tif*',name+' image pattern',input_fn=io.iget) for name in names}
        mask_pattern=checkChange('{scene_id}/*label*.tif*','Nimbus mask pattern',input_fn=io.iget)
        rows=flexMenu('ROI name (scene_id); use recipes for extra slide/roi tokens',input_fn=io.iget)
        return [dict(image_root=str(image),mask_root=str(mask),marker_patterns=patterns,
                     mask_pattern=mask_pattern,scenes=rows)]

    def pick_triplet():
        selected=menu_index('Nimbus DAS export',['Scores only','Save a new annotated DAS triplet'])
        if selected!=1:
            return {}
        folder=checkChange(str(state.data_folder),'Saved triplet folder',input_fn=io.iget)
        stem=checkChange(state.stem,'Saved triplet stem',input_fn=io.iget)
        return dict(folder=folder,stem=stem,
            scene_column=checkChange('slide_scene','Triplet scene column',input_fn=io.iget),
            object_column=checkChange('seg_label','Triplet numeric mask-ID column',input_fn=io.iget),
            object_table=checkChange('obs','Triplet object table (obs/df/dfxy/index)',input_fn=io.iget),
            unmatched_policy='exclude' if menu_index('Mask objects missing from triplet',
                ['Exclude from export; preserve raw scores','Require every mask object in triplet'])==0 else 'error')

    def pick_reporting():
        choice=menu_index('Nimbus visual debug / scoring',
            ['Visual debug only','Visual debug and compare saved triplet labels','Disable reports'])
        if choice==2:
            return {'enabled':False}
        if choice!=1:
            return {}
        target=dict(folder=checkChange(str(state.data_folder),'Truth triplet folder',input_fn=io.iget),
                    stem=checkChange(state.stem,'Truth triplet stem',input_fn=io.iget),
                    scene_column=checkChange('slide_scene','Truth scene column',input_fn=io.iget),
                    object_column=checkChange('seg_label','Truth mask-ID column',input_fn=io.iget),
                    object_table=checkChange('obs','Truth object table',input_fn=io.iget))
        columns=flexMenu('Truth obs column to compare (each scored separately)',input_fn=io.iget)
        names=markers or list(dict.fromkeys(m for source in sources for m in source.get('marker_patterns',{})))
        if not names:
            names=flexMenu('Selected Nimbus marker to map to a cell class',input_fn=io.iget)
        mapping={m:checkChange('','Class represented by '+m+' (e.g. IMMUNE/EPI)',input_fn=io.iget) for m in names}
        rule=menu_index('Nimbus cell-class decision', ['Highest score (forced choice)',
            'Marker cutoffs; neither positive is Other','Fit cutoffs to a truth column (exploratory)'])
        decision={}
        if rule==1:
            decision={'thresholds':{m:float(checkChange('0.5',m+' cutoff',input_fn=io.iget)) for m in names}}
        elif rule==2:
            decision={'fit_column':checkChange(columns[0] if columns else '',
                'Truth column for maximum-agreement fitting',input_fn=io.iget)}
            io.iprint('Cutoffs will be fitted on the selected ROI labels. Agreement is optimistic, not held-out validation.')
        else:
            io.iprint('Highest-score comparison forces a class even when all scores are low.')
        return dict(triplet=target,truth_columns=columns,marker_classes=mapping,decision=decision)

    def pick_markers():
        return flexMenu("Nimbus marker name (blank uses all manifest markers)", input_fn=io.iget)

    def pick_mask_role():
        choices = ["cell", "nucleus"]
        current = str(values.get("nimbus_mask_role", "cell")).strip().lower()
        if current not in choices:
            current = "cell"
        selected = menu_index("Nimbus segmentation mask role", choices,
                              option_descriptions=["Use the whole-cell mask and matching seg_label namespace.",
                                                   "Use a nuclear mask only when its labels match downstream objects."])
        return choices[selected] if selected is not None else current

    def pick_python():
        return checkChange(values.get("nimbus_python", ""), "Nimbus Python interpreter", input_fn=io.iget)

    def pick_output():
        return checkChange(values.get("nimbus_output_root", str(state.data_folder / "nimbus")),
                           "Nimbus output root", input_fn=io.iget)

    def pick_settings():
        # Routine GUI choices are ordinary routed prompts; advanced controls
        # remain named recipe settings, without asking the user to edit JSON.
        return dict(checkpoint=checkChange('latest','Nimbus checkpoint name or full tuned .pt path',input_fn=io.iget),
            device=checkChange('auto','Nimbus device',input_fn=io.iget),
            magnification=float(checkChange('20','Source magnification (confirm acquisition)',input_fn=io.iget)))

    def pick_training():
        if mode != 'tune_test':
            return {}
        io.iprint('Nimbus fine-tuning uses lineage-derived marker proxies. Artifact, disagreement and background are ignored.')
        splits={key:flexMenu('Nimbus '+key+' ROI name (whole ROI)',input_fn=io.iget)
                for key in ('train','val','test')}
        label_sources=[]
        while True:
            route=menu_index('Nimbus training labels', ['Saved DAS triplet','One aggregate CSV','Per-ROI classified CSVs'])
            label_scenes=flexMenu('ROI name supplied by this label source (include test for scoring)',input_fn=io.iget)
            source=dict(adapter='das_triplet' if route==0 else 'classified_csv',scenes=label_scenes,
                scene_column=checkChange('slide_scene','Label scene column',input_fn=io.iget),
                object_column=checkChange('ObjectNumber','Label numeric mask-ID column',input_fn=io.iget),
                label_column=checkChange('auto','Label column (auto prefers DAS_unet_labels, else agreement)',input_fn=io.iget))
            if route==0:
                source.update(triplet_folder=checkChange(str(state.data_folder),'Labels triplet folder',input_fn=io.iget),
                    triplet_stem=checkChange(state.stem,'Labels triplet stem',input_fn=io.iget),
                    object_table=checkChange('obs','Labels object table (obs/df/dfxy/index)',input_fn=io.iget))
            elif route==1:
                source['labels_csv']=checkChange('','Aggregate labels CSV path',input_fn=io.iget)
            else:
                source.update(csv_root=checkChange(str(state.data_folder),'Classified CSV root',input_fn=io.iget),
                    csv_pattern=checkChange('{scene_id}.csv','Classified CSV pattern',input_fn=io.iget))
                # A per-ROI CSV need not repeat its scene identity in a column.
                source['scene_column']=None
            label_sources.append(source)
            if menu_index('Additional label sources', ['Done','Add another triplet/CSV source'])!=1:
                break
        names=markers or list(dict.fromkeys(m for source in sources for m in source.get('marker_patterns',{})))
        if not names:
            names=flexMenu('Nimbus training marker name',input_fn=io.iget)
        mapping={name:checkChange('IMMUNE' if '45' in name else 'EPI',
            'Proxy lineage for '+name+' (IMMUNE/EPI)',input_fn=io.iget) for name in names}
        return dict(labels=label_sources,splits=splits,marker_classes=mapping,
            epochs=int(checkChange('10','Nimbus maximum epochs (best validation checkpoint wins)',input_fn=io.iget)),
            lr=float(checkChange('0.00001','Nimbus learning rate',input_fn=io.iget)),
            tile_px=int(checkChange('256','Nimbus training tile pixels at model scale',input_fn=io.iget)))

    reuse_result = recipe.ask('reuse_result',reuse_result if reuse_result is not None else ('' if io.is_headless() else None),
        lambda: '' if menu_index('Nimbus scores',['Run model','Reuse a completed result.json'])==0 else
            checkChange('','Completed Nimbus result.json',input_fn=io.iget))
    mode = recipe.ask('mode',mode if mode is not None else ('predict' if io.is_headless() or reuse_result else None),
        lambda:'tune_test' if menu_index('Nimbus operation',['Forward prediction','Fine-tune then test on held-out ROIs'])==1 else 'predict')
    if reuse_result:
        previous_path=resolve_native_path(reuse_result,base_dir=state.data_folder,must_exist=True,kind='file')
        previous=json.loads(Path(previous_path).read_text(encoding='utf-8'))
        if previous.get('status')!='complete':
            raise recipe.RecipeError('Reuse requires a completed Nimbus result.json')
        if source_manifest is None and not sources:
            source_manifest=str(previous_path)
            sources=[]
        if scenes is None:
            scenes=[]
        if markers is None:
            markers=previous['markers']
        if mask_role is None:
            mask_role=previous['mask_role']
        if settings is None:
            settings=previous['settings']
    if source_manifest is None and sources:
        source_manifest=''
    source_manifest = recipe.ask("source_manifest", source_manifest, pick_source_manifest)
    sources = recipe.ask('sources', sources if sources is not None else ([] if source_manifest else None),pick_sources)
    scenes = recipe.ask('scenes', scenes if scenes is not None else ([] if io.is_headless() else None),
                        lambda:flexMenu('ROI to include (blank selects all source ROIs)',input_fn=io.iget))
    markers = recipe.ask("markers", markers if markers is not None else ([] if io.is_headless() else None), pick_markers)
    mask_role = recipe.ask("mask_role", mask_role, pick_mask_role)
    preview_only = recipe.ask("preview_only", preview_only if preview_only is not None else ('n' if io.is_headless() else None),
        lambda:'y' if menu_index('Nimbus execution',['Preview sources','Run Nimbus'])==0 else 'n')
    if nimbus_python is None and (preview_only=='y' or reuse_result or io.is_headless()):
        nimbus_python=values.get('nimbus_python','')
    nimbus_python = recipe.ask("nimbus_python", nimbus_python, pick_python)
    output_root = recipe.ask("output_root", output_root, pick_output)
    settings = recipe.ask("settings", settings if settings is not None else ({} if io.is_headless() else None), pick_settings)
    triplet = recipe.ask('triplet',triplet if triplet is not None else ({} if io.is_headless() else None),pick_triplet)
    reporting = recipe.ask('reporting',reporting if reporting is not None else ({} if io.is_headless() else None),pick_reporting)
    training = recipe.ask('training',training if training is not None else ({} if io.is_headless() or mode=='predict' else None),pick_training)
    if recipe.collecting():
        return state
    module = importlib.import_module("data_extraction.nimbus_bridge")
    owner = recipe.current_step()
    product = module.run(source_manifest=source_manifest, sources=sources,scenes=scenes,triplet=triplet,
        reporting=reporting,reuse_result=reuse_result,mode=mode,training=training,
        markers=markers, mask_role=mask_role,
        nimbus_python=nimbus_python, output_root=output_root, settings=settings, preview_only=preview_only,
        base_dir=state.data_folder, recipe_reference=recipe.run_reference(),
        output_callback=owner.outputs.append if owner is not None else None, print_fn=io.iprint)
    result=json.loads(Path(product).read_text(encoding='utf-8'))
    if result.get('status') != ('preflight' if preview_only=='y' else 'complete'):
        raise recipe.RecipeError('Nimbus did not publish a successful result')
    if preview_only == "n" and not reuse_result:
        save_project_settings(state.data_folder, {"nimbus_source_manifest": str(source_manifest),
            "nimbus_python": str(nimbus_python), "nimbus_output_root": str(Path(output_root)),
            'nimbus_sources':json.dumps(sources),
            "nimbus_mask_role": str(mask_role)}, on_update=invalidate_project_config)
    if owner is not None and result.get('triplet_export'):
        owner.outputs.extend(result['triplet_export']['files'].values())
        owner.outputs.append(result['triplet_export']['annotations'])
    if owner is not None and result.get('long_results'):
        owner.outputs.append(result['long_results'])
    if owner is not None and result.get('training'):
        owner.outputs.extend([result['training']['targets'],result['training']['plan']])
        tuned=result.get('worker_result',{}).get('training')
        if tuned:
            owner.outputs.extend(tuned[key] for key in ('best_checkpoint','last_checkpoint','history'))
    if owner is not None and result.get('reports'):
        owner.outputs.extend([result['reports'][key] for key in ('predictions','metrics','summary')])
        owner.outputs.extend(result['reports']['files'])
    io.iprint("Nimbus result:", product)
    return product


def _default_stardist_input_folder(state: SessionState) -> Path:
    config = _load_project_config(state.data_folder)
    configured = str(config.get("seg_input_folder", "")).strip()
    if configured:
        path = _resolve_usable_folder(configured, "configured StarDist image folder")
        if path is not None:
            return path

    registered = state.build_folder / "registeredImages"
    if registered.is_dir():
        return registered
    return state.build_folder


def _run_stardist_segmentation(state: SessionState) -> None:
    default_input = _default_stardist_input_folder(state)
    default_output = state.segmentation_root or (state.build_folder / "segmentation_stardist")
    old_input = builtins.input
    old_print = builtins.print
    old_cwd = os.getcwd()
    builtins.input = io.iget
    builtins.print = io.legacy_print
    try:
        os.chdir(str(state.build_folder))
        output_root = importlib.import_module("segmentation_bridge").run_stardist_interactive(
            default_input=default_input,
            default_output=default_output,
            project_root=state.data_folder,
            input_fn=io.iget,
            print_fn=io.iprint,
            config_changed=invalidate_project_config,
        )
    finally:
        builtins.input = old_input
        builtins.print = old_print
        os.chdir(old_cwd)
    if isinstance(output_root, list):
        state.segmentation_root = None
        io.iprint(f"segmentation completed in {len(output_root)} per-source sibling folders")
    elif output_root is not None:
        _adopt_project_context(
            state,
            data_folder=state.data_folder,
            build_folder=state.build_folder,
            figure_folder=state.figure_folder,
            segmentation_root=Path(output_root).resolve(),
        )
        io.iprint(f"segmentation root set to: {state.segmentation_root}")


def _run_mesmer_segmentation(state: SessionState) -> None:
    old_input = builtins.input
    old_print = builtins.print
    old_cwd = os.getcwd()
    builtins.input = io.iget
    builtins.print = io.legacy_print
    try:
        os.chdir(str(state.build_folder))
        importlib.import_module("mesmer_DAS").main()
    finally:
        builtins.input = old_input
        builtins.print = old_print
        os.chdir(old_cwd)


def startup_feature_extraction(state: SessionState) -> None:
    old_shape = state.shape()

    def _on_project_selected(meta: dict) -> None:
        data_folder = Path(str(meta.get("data_folder") or meta.get("project_root") or state.data_folder)).resolve()
        figure_folder = Path(str(meta.get("figure_folder") or state.figure_folder)).resolve()
        _adopt_project_context(
            state,
            data_folder=data_folder,
            figure_folder=figure_folder,
            build_folder=data_folder,
            segmentation_root=Path(str(meta["segmentation_root"])).resolve() if meta.get("segmentation_root") else state.segmentation_root,
        )
        if meta.get("stem"):
            state.stem = str(meta["stem"])
        _record_project_use(state, last_action="feature_extraction_setup")

    try:
        feature_module = load_feature_extraction_ifa()
        with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as legacy:
            result = feature_module.run_with_legacy(
                legacy,
                state.df,
                state.obs,
                state.dfxy,
                project_defaults={
                    "data_folder": str(state.data_folder),
                    "build_folder": str(state.build_folder),
                    "figure_folder": str(state.figure_folder),
                },
                project_selected_cb=_on_project_selected,
            )
        run_meta = result[3] if isinstance(result, tuple) and len(result) >= 4 and isinstance(result[3], dict) else {}
        df, obs, dfxy = _extract_triplet_result(result)
    except io.UserAbortError:
        raise
    except Exception as exc:
        _report_legacy_error("feature_extraction", exc)
        return

    if run_meta.get("data_folder") or run_meta.get("project_root"):
        _adopt_project_context(
            state,
            data_folder=Path(str(run_meta.get("data_folder") or run_meta.get("project_root"))).resolve(),
            figure_folder=Path(run_meta["figure_folder"]).resolve() if run_meta.get("figure_folder") else state.figure_folder,
            segmentation_root=Path(str(run_meta["segmentation_root"])).resolve() if run_meta.get("segmentation_root") else state.segmentation_root,
        )
    if run_meta.get("stem"):
        state.stem = str(run_meta["stem"])

    if df is None or obs is None or dfxy is None:
        io.iprint("Feature extraction returned no data.")
        return

    df, obs, dfxy = align_triplet(df, obs, dfxy)
    if df.empty:
        io.iprint("Feature extraction returned no rows.")
        return

    obs = normalize_primary_labels(obs.astype(str))
    state.df = df
    state.obs = obs
    state.dfxy = dfxy
    state.logdf = make_logdf()
    state.logdf = log_action(
        state.logdf,
        module="feature_extraction_ifa",
        function="run_with_legacy",
        action_label="feature_extraction",
        params=_build_controller_action_params(
            state,
            outcome="triplet_loaded",
            include_figure_folder=True,
            extra={
                "project_root": state.project_root,
                "images_root": run_meta.get("images_root"),
                "segmentation_root": run_meta.get("segmentation_root"),
                "feature_output_root": run_meta.get("feature_output_root"),
                "combined_csv_path": run_meta.get("combined_csv_path"),
                "combined_exists_pre_run": run_meta.get("combined_exists_pre_run"),
                "existing_output_hits": run_meta.get("existing_output_hits"),
                "overwrite_outputs": run_meta.get("overwrite_outputs"),
                "resolved_cores": run_meta.get("resolved_cores"),
                "resume_core_tables": run_meta.get("resume_core_tables"),
            },
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="df_mutating",
    )
    if run_meta.get("combined_csv_path"):
        io.iprint(f"Loaded combined extracted table: {run_meta['combined_csv_path']}")
    _print_current_data_summary(state)
    spine.mark_triplet_dirty(state)


def startup_spectral_flow_import(state: SessionState) -> None:
    old_shape = state.shape()
    try:
        ds_mode = getattr(io, "_MODE", "") == "ds"
        spectral_stem = _next_spectral_test_stem(state.data_folder) if ds_mode else str(state.stem)
        show_bridge_progress = _SPECTRAL_FLOW_IFA is None
        if show_bridge_progress:
            io.reset_progress(1, "Spectral import | loading spectral bridge")
        spectral_module = load_spectral_flow_ifa()
        if show_bridge_progress:
            io.tick_progress("Spectral import | spectral bridge ready")
            io.clear_progress()

        def _spectral_get_file(start_path, showAll=False, extension=".csv"):
            if getattr(io, "_MODE", "") == "ds":
                io.iprint("DS spectral import: using the configured raw input folder directly.")
                return [str(start_path)]
            show_legacy_progress = _LEGACY_IFA5 is None
            if show_legacy_progress:
                io.reset_progress(2, "Spectral import | loading legacy file picker")
            try:
                with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as legacy:
                    if show_legacy_progress:
                        io.tick_progress("Spectral import | legacy file picker loaded")
                        io.clear_progress()
                    return legacy.getFile(start_path, showAll=showAll, extension=extension)
            except Exception as exc:
                io.iprint(f"Legacy spectral file picker unavailable; using selected folder directly: {exc}")
                return [str(start_path)]
            finally:
                if show_legacy_progress:
                    io.clear_progress()

        def _spectral_progress_reset(max_ticks, phase):
            io.reset_progress(max_ticks, phase)

        def _spectral_progress_tick(phase):
            io.tick_progress(phase)

        def _spectral_progress_clear():
            io.clear_progress()

        result = spectral_module.run_interactive(
            state.df,
            state.obs,
            state.dfxy,
            project_defaults={
                "data_folder": str(state.data_folder),
                "build_folder": str(state.build_folder),
                "stem": spectral_stem,
                "spectral_stem": spectral_stem,
                "spectral_ignore_remembered_stem": ds_mode,
            },
            log_input=io.iget,
            print_fn=io.iprint,
            get_file_fn=_spectral_get_file,
            progress_reset_fn=_spectral_progress_reset,
            progress_tick_fn=_spectral_progress_tick,
            progress_clear_fn=_spectral_progress_clear,
            save_outputs=False,
        )
        run_meta = result[3] if isinstance(result, tuple) and len(result) >= 4 and isinstance(result[3], dict) else {}
        df, obs, dfxy = _extract_triplet_result(result)
    except io.UserAbortError:
        io.clear_progress()
        raise
    except Exception as exc:
        io.clear_progress()
        _report_legacy_error("spectral_flow_import", exc)
        return

    if df is None or obs is None or dfxy is None:
        io.iprint("Spectral flow import returned no data.")
        return

    data_folder_text = str(run_meta.get("data_folder") or run_meta.get("project_root") or state.data_folder).strip()
    if data_folder_text:
        data_folder = Path(data_folder_text).expanduser().resolve()
        input_folder_text = str(run_meta.get("input_folder") or run_meta.get("input_root") or "").strip()
        build_folder = data_folder
        if input_folder_text:
            input_folder = Path(input_folder_text).expanduser().resolve()
            build_folder = input_folder if input_folder.is_dir() else input_folder.parent
        _adopt_project_context(state, data_folder=data_folder, build_folder=build_folder)
    if str(run_meta.get("stem") or "").strip():
        state.stem = str(run_meta["stem"]).strip()

    df, obs, dfxy = align_triplet(df, obs, dfxy)
    if df.empty:
        io.iprint("Spectral flow import returned no rows.")
        return

    obs = normalize_primary_labels(obs.astype(str))
    state.df = df
    state.obs = obs
    state.dfxy = dfxy
    state.logdf = make_logdf()
    expected_audit_paths = {
        key: str(value)
        for key, value in spectral_module.load_core().spectral_audit_paths(state.data_folder, state.stem).items()
    }
    state.logdf = log_action(
        state.logdf,
        module="spectral_flow_ifa",
        function="run_interactive",
        action_label="spectral_flow_import",
        params=_build_controller_action_params(
            state,
            outcome="triplet_loaded",
            extra={
                "input_root": run_meta.get("input_root"),
                "input_folder": run_meta.get("input_folder"),
                "input_mode": run_meta.get("input_mode"),
                "input_sources": run_meta.get("input_sources"),
                "input_paths": run_meta.get("input_paths"),
                "input_file_types": run_meta.get("input_file_types"),
                "strategy": run_meta.get("strategy"),
                "event_limit_per_file": run_meta.get("event_limit_per_file"),
                "mixed_detector_cache_path": run_meta.get("mixed_detector_cache_path"),
                "detector_columns": run_meta.get("detector_columns"),
                "scatter_columns": run_meta.get("scatter_columns"),
                "warnings": run_meta.get("warnings"),
                "spectral_settings_path": expected_audit_paths.get("spectral_settings_path"),
                "spectral_audit_path": expected_audit_paths.get("spectral_audit_path"),
                "spectral_matrix_path": expected_audit_paths.get("spectral_matrix_path"),
                "spectral_marker_quality_path": expected_audit_paths.get("spectral_marker_quality_path"),
                "spectral_marker_pair_structure_path": expected_audit_paths.get("spectral_marker_pair_structure_path"),
                "spectral_crosstalk_suspicion_path": expected_audit_paths.get("spectral_crosstalk_suspicion_path"),
                "spectral_eval_summary_path": expected_audit_paths.get("spectral_eval_summary_path"),
                "spectral_eval_metrics_jsonl_path": expected_audit_paths.get("spectral_eval_metrics_jsonl_path"),
            },
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="df_mutating",
    )
    triplet_paths = save_triplet(state.data_folder, state.stem, state.df, state.obs, state.dfxy)
    audit_paths = spectral_module.load_core().write_audit_artifacts(state.data_folder, state.stem, run_meta)
    _write_artifact_stub(
        state.data_folder,
        artifact_kind="spectral_evaluation",
        source_module="spectral_flow_ifa",
        source_function="run_interactive",
        action_label="spectral_flow_import",
        stem=state.stem,
        state_code_ref=state.state_code(),
        artifact_path=audit_paths.get("spectral_eval_summary_path"),
        artifact_prefix=state.data_folder / state.stem,
        extra={
            "artifact_group": "spectral_flow_import",
            "strategy": run_meta.get("strategy"),
            "input_folder": run_meta.get("input_folder"),
            "input_mode": run_meta.get("input_mode"),
            "event_limit_per_file": run_meta.get("event_limit_per_file"),
            "mixed_detector_cache_path": run_meta.get("mixed_detector_cache_path"),
            "spectral_settings_path": audit_paths.get("spectral_settings_path"),
            "spectral_audit_path": audit_paths.get("spectral_audit_path"),
            "spectral_matrix_path": audit_paths.get("spectral_matrix_path"),
            "spectral_marker_quality_path": audit_paths.get("spectral_marker_quality_path"),
            "spectral_marker_pair_structure_path": audit_paths.get("spectral_marker_pair_structure_path"),
            "spectral_crosstalk_suspicion_path": audit_paths.get("spectral_crosstalk_suspicion_path"),
            "spectral_eval_summary_path": audit_paths.get("spectral_eval_summary_path"),
            "spectral_eval_metrics_jsonl_path": audit_paths.get("spectral_eval_metrics_jsonl_path"),
        },
        summary_text=f"Spectral import DS-readable summary and optional diagnostics for stem {state.stem}.",
    )
    io.iprint(f"Spectral flow import loaded data: {state.shape()} | state={state.state_code()}")
    io.iprint(f"Saved triplet stem: {state.stem}")
    io.iprint(f"Saved df: {triplet_paths['df_path']}")
    if audit_paths.get("spectral_audit_path"):
        io.iprint(f"Saved spectral audit: {audit_paths['spectral_audit_path']}")
    if audit_paths.get("spectral_eval_summary_path"):
        io.iprint(f"Saved spectral evaluation summary: {audit_paths['spectral_eval_summary_path']}")
    if audit_paths.get("spectral_eval_metrics_jsonl_path"):
        io.iprint(f"Saved spectral metrics: {audit_paths['spectral_eval_metrics_jsonl_path']}")
    _print_current_data_summary(state)
    spine.mark_triplet_dirty(state)


def startup_load_prepared_data(state: SessionState, stem=None, folder=None):
    def pick_stem():
        nonlocal folder
        selected = _pick_prepared_triplet_member(state)
        if selected is None:
            return ""
        if selected.parent != state.data_folder:
            folder = str(selected.parent)
        return _stem_from_triplet_member(selected)

    stem = recipe.ask("stem", stem, pick_stem)
    if not stem:
        return False
    if folder is not None:
        folder = recipe.ask("folder", folder)
    target = resolve_native_path(folder, base_dir=state.data_folder,
                                 must_exist=True, kind="directory") if folder is not None else state.data_folder
    io.iprint(f"Loading prepared data: folder={target} | stem={stem}")
    loaded = _load_triplet_into_state(
        state, target, stem, action_function="startup_load_prepared_data",
        action_label="load_prepared_triplet", summary_label="Loaded prepared triplet",
        remember_as_current=not io.is_headless())
    if not loaded and (io.is_headless() or recipe.current_step() is not None):
        raise recipe.RecipeError(
            f"Could not load prepared triplet '{stem}' from {target}. "
            f"Expected {stem}_df.csv, {stem}_obs.csv and {stem}_dfxy.csv.")
    return loaded


def startup_preload_stem(state: SessionState) -> None:
    io.iprint(f"Preloading stem {state.stem} from {state.data_folder}")
    _load_triplet_into_state(
        state,
        state.data_folder,
        state.stem,
        action_function="startup_preload_stem",
        action_label="preload_triplet",
        summary_label="Loaded current stem",
    )


def startup_import_rna_data(state: SessionState) -> None:
    _run_legacy_rna_import(state)


def startup_load_last(state: SessionState) -> None:
    latest = find_latest_stem(state.data_folder)
    if latest is None:
        if io.is_headless():
            raise recipe.RecipeError("No saved triplet found in this project")
        io.iprint("No saved triplet found in folder.")
        return False
    io.iprint(f"Loading most recent save: {latest}")
    return _load_triplet_into_state(
        state,
        state.data_folder,
        latest,
        action_function="startup_load_last",
        action_label="load_latest_triplet",
        summary_label="Loaded most recent save",
    )


def legacy_data_editing_menu(state: SessionState) -> None:
    _run_legacy_data_editing(state)


def open_processing_menu(state: SessionState, repeat_column=None, key_strings=None):
    if not state.has_data():
        raise recipe.RecipeError("Load data before analysis")
    return _run_legacy_processing(state, repeat_column=repeat_column, key_strings=key_strings)


def open_visualization_menu(state: SessionState, save_folder=None, repeat_column=None,
                            key_strings=None, categories=None, autoclean=None):
    if not state.has_data():
        raise recipe.RecipeError("Load data before visualization")
    return _run_legacy_visualization(
        state, save_folder=save_folder, repeat_column=repeat_column,
        key_strings=key_strings, categories=categories, autoclean=autoclean)


def open_svm_menu(state: SessionState) -> None:
    _run_legacy_svm(state)


def open_old_tool_menu(state: SessionState) -> None:
    _run_legacy_old_tool(state)


def open_html_menu(state: SessionState) -> None:
    _run_legacy_html(state)


def check_roi_mailbox(state: SessionState) -> None:
    """Apply downloaded viewer ROI patches only when the user asks for them."""
    if recipe.collecting():
        return state
    if not isinstance(state.obs, pd.DataFrame) or state.obs.empty:
        io.iprint("No observation table is loaded.")
        return False
    ifa5 = load_legacy_ifa5()
    list_fn = getattr(ifa5, "_list_roi_mailbox_patch_paths", None)
    ingest_fn = getattr(ifa5, "_check_and_ingest_roi_mailbox", None)
    if not callable(list_fn) or not callable(ingest_fn):
        raise RuntimeError("Legacy ROI mailbox helpers are unavailable.")

    _root, mailbox_dir, patch_paths = list_fn(str(Path(state.data_folder).resolve()))
    io.iprint(f"ROI mailbox: {mailbox_dir}")
    if not patch_paths:
        io.iprint("No ROI mailbox patch files found.")
        return
    io.iprint(f"ROI mailbox files ({len(patch_paths)}):")
    for patch_path in patch_paths:
        io.iprint("- " + str(patch_path))

    old_shape = state.shape()
    original_obs = state.obs
    out = ingest_fn(original_obs, str(Path(state.data_folder).resolve()), log_fn=io.iprint)
    if not isinstance(out, pd.DataFrame) or out.equals(original_obs):
        io.iprint("ROI mailbox check completed; no observation labels changed.")
        return

    state.obs = normalize_primary_labels(out.astype(str))
    state.logdf = log_action(
        state.logdf,
        module="IFA",
        function="_check_and_ingest_roi_mailbox",
        action_label="check_roi_mailbox",
        params=_build_controller_action_params(
            state,
            outcome="roi_mailbox_applied",
            extra={"mailbox_dir": str(mailbox_dir), "patch_paths": [str(path) for path in patch_paths]},
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="obs_only",
    )
    spine.mark_triplet_dirty(state)
    io.iprint(f"ROI mailbox labels applied | state={state.state_code()}")


def import_study_threshold_updates(state: SessionState) -> None:
    """Merge downloaded threshold updates into the one CSV SamType already reads."""
    resources_dir = Path(state.data_folder).resolve() / "resources"
    canonical_path = resources_dir / "studythresholds.csv"
    source_paths: list[Path] = []
    if canonical_path.is_file():
        source_paths.append(canonical_path)
        io.iprint(f"Using existing study thresholds as the base: {canonical_path}")

    io.iprint("Enter threshold update CSV files in application order. Blank finishes the list.")
    while True:
        raw_path = io.iget("threshold update CSV path [blank = done]: ", default="").strip()
        if raw_path == "":
            break
        path = Path(raw_path).expanduser()
        if not path.is_file():
            io.iprint(f"Threshold CSV not found: {path}")
            continue
        source_paths.append(path.resolve())

    supplied_count = len(source_paths) - (1 if canonical_path.is_file() else 0)
    if supplied_count <= 0:
        io.iprint("No threshold update files selected; existing study thresholds were left unchanged.")
        return
    try:
        merged, summary = merge_study_threshold_files(source_paths)
        written = write_merged_study_thresholds(merged, canonical_path)
    except Exception as exc:
        io.iprint(f"Study threshold update import failed: {exc}")
        return

    state.logdf = log_action(
        state.logdf,
        module="support.study_thresholds",
        function="merge_study_threshold_files",
        action_label="import_study_threshold_updates",
        params=_build_controller_action_params(
            state,
            outcome="study_thresholds_written",
            extra={**summary, "destination": str(written)},
        ),
        in_shape=state.shape(),
        out_shape=state.shape(),
        event_kind="param_only",
        advance_state=False,
    )
    io.iprint(
        "Study thresholds written: "
        + str(written)
        + f" | sources={summary['source_count']} | overrides={summary['override_count']}"
    )


def load_legacy_ifa5():
    global _LEGACY_IFA5
    if _LEGACY_IFA5 is not None:
        return _LEGACY_IFA5

    path = (_IFA_ROOT / "IFA.py").resolve()
    old_chdir = os.chdir
    old_cwd = os.getcwd()

    def _safe_chdir(target):
        try:
            old_chdir(target)
        except FileNotFoundError:
            return

    os.chdir = _safe_chdir
    try:
        _LEGACY_IFA5 = _import_module_from_path(path, module_name="legacy_IFanalysisPackage5")
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        raise RuntimeError(
            f"Missing dependency while importing legacy runtime: {missing}. "
            "Install required legacy dependencies to run analysis/visualization."
        ) from exc
    finally:
        os.chdir = old_chdir
        old_chdir(old_cwd)
    return _LEGACY_IFA5


def load_feature_extraction_ifa():
    global _FEATURE_EXTRACTION_IFA
    if _FEATURE_EXTRACTION_IFA is not None:
        return _FEATURE_EXTRACTION_IFA

    path = (_IFA_ROOT / "data_extraction" / "feature_extraction_ifa.py").resolve()
    _FEATURE_EXTRACTION_IFA = _import_module_from_path(path, module_name="feature_extraction_ifa_runtime")
    return _FEATURE_EXTRACTION_IFA


def load_spectral_flow_ifa():
    global _SPECTRAL_FLOW_IFA
    if _SPECTRAL_FLOW_IFA is not None:
        return _SPECTRAL_FLOW_IFA

    path = (_IFA_ROOT / "data_extraction" / "spectral_flow_ifa.py").resolve()
    _SPECTRAL_FLOW_IFA = _import_module_from_path(path, module_name="spectral_flow_ifa_runtime")
    return _SPECTRAL_FLOW_IFA


def load_tabular_ingest():
    global _TABULAR_INGEST
    if _TABULAR_INGEST is not None:
        return _TABULAR_INGEST

    path = (_IFA_ROOT / "data_extraction" / "tabular_ingest.py").resolve()
    _TABULAR_INGEST = _import_module_from_path(path, module_name="tabular_ingest_runtime")
    return _TABULAR_INGEST


@contextmanager
def legacy_ifa5_context(
    state: SessionState,
    *,
    suppress_plot_windows: Optional[bool] = None,
):
    module = load_legacy_ifa5()
    if state.pixel_size_um is None:
        state.pixel_size_um = _load_or_prompt_pixel_size_um()
    if suppress_plot_windows is None:
        suppress_plot_windows = bool(state.suppress_plot_windows)
    old_input = builtins.input
    old_log_input = module.logInput
    old_datafolder = module.DATAFOLDER
    old_savefolder = module.SAVEFOLDER
    old_tstem = module.TSTEM
    old_runmode = getattr(module, "RUNMODE", DEFAULT_RUNMODE)
    old_ifv_spath = getattr(getattr(module, "ifv", None), "SPATH", None)
    had_ifv_meta = hasattr(getattr(module, "ifv", None), "_new_das_meta") if getattr(module, "ifv", None) is not None else False
    old_ifv_meta = getattr(getattr(module, "ifv", None), "_new_das_meta", None)
    old_ifp_spath = getattr(getattr(module, "ifp", None), "SPATH", None)
    old_ifp_pxsize = getattr(getattr(module, "ifp", None), "PXSIZE", None)
    devmode_values = [(part, getattr(part, "DEVMODE", False))
                      for part in (getattr(module, "ifp", None), getattr(module, "ifv", None))
                      if part is not None]
    if io.is_headless():
        for part, _old_value in devmode_values:
            part.DEVMODE = False
    old_cm_pxsize = getattr(getattr(module, "cm", None), "PXSIZE", None)
    had_ifp_meta = hasattr(getattr(module, "ifp", None), "_new_das_meta") if getattr(module, "ifp", None) is not None else False
    old_ifp_meta = getattr(getattr(module, "ifp", None), "_new_das_meta", None)
    had_cvh_meta = hasattr(getattr(module, "cvh", None), "_new_das_meta") if getattr(module, "cvh", None) is not None else False
    old_cvh_meta = getattr(getattr(module, "cvh", None), "_new_das_meta", None)
    old_navigate = getattr(module, "navigate", None)
    old_getfile = getattr(module, "getFile", None)
    old_cwd = os.getcwd()
    core_dir = _IFA_ROOT.resolve()
    patched_print_modules: list[tuple[object, bool, object]] = []
    patched_ids: set[int] = set()
    patched_show_targets: list[tuple[object, object, object]] = []
    patched_show_ids: set[int] = set()
    legacy_meta = {
        "last_selected_path": "",
        "last_selected_dir": "",
        "data_folder": str(state.data_folder),
        "build_folder": str(state.build_folder),
        "figure_folder": str(state.figure_folder),
        "segmentation_root": str(state.segmentation_root) if state.segmentation_root is not None else "",
        "dataset_stem": str(state.stem),
        "runmode": str(state.runmode),
    }

    def _legacy_input(prompt: str = "", default: str = None, *, prompt_meta=None) -> str:
        return io.iget(prompt, default=default, prompt_meta=prompt_meta)

    def _legacy_print(*parts, sep: str = " ", end: str = "\n", file=None, flush: bool = False, **kwargs):
        io.legacy_print(*parts, sep=sep, end=end, file=file, flush=flush, **kwargs)

    def _patch_module_print(target) -> None:
        if target is None:
            return
        ident = id(target)
        if ident in patched_ids:
            return
        dct = getattr(target, "__dict__", None)
        if dct is None:
            return
        had_print = "print" in dct
        old_print = dct.get("print")
        dct["print"] = _legacy_print
        patched_ids.add(ident)
        patched_print_modules.append((target, had_print, old_print))

    def _patch_module_show(target) -> None:
        if target is None or not suppress_plot_windows:
            return
        plt_obj = getattr(target, "plt", None)
        if plt_obj is None:
            return
        ident = id(plt_obj)
        if ident in patched_show_ids:
            return
        old_show = getattr(plt_obj, "show", None)
        old_close = getattr(plt_obj, "close", None)
        if not callable(old_show) or not callable(old_close):
            return

        def _suppressed_show(*args, **kwargs):
            # Non-interactive launchers should not open desktop windows, but we
            # also should not mutate figure state mid-function.
            return None

        plt_obj.show = _suppressed_show
        patched_show_ids.add(ident)
        patched_show_targets.append((plt_obj, old_show, old_close))

    def _record_selected_path(path_value) -> None:
        if path_value in (None, "", "done"):
            return
        candidate = path_value[0] if isinstance(path_value, list) and path_value else path_value
        try:
            resolved = Path(str(candidate)).expanduser().resolve()
        except Exception:
            return
        legacy_meta["last_selected_path"] = str(resolved)
        legacy_meta["last_selected_dir"] = str(resolved.parent if resolved.is_file() else resolved)

    for loaded in list(sys.modules.values()):
        path = getattr(loaded, "__file__", None)
        if not path:
            continue
        try:
            resolved = Path(path).resolve()
        except Exception:
            continue
        if str(resolved).startswith(str(core_dir)):
            _patch_module_print(loaded)

    # Ensure direct legacy handles are patched even if missing __file__ metadata.
    _patch_module_print(module)
    _patch_module_print(getattr(module, "ifp", None))
    _patch_module_print(getattr(module, "ifv", None))
    _patch_module_print(getattr(module, "cm", None))
    _patch_module_print(getattr(module, "sv", None))
    _patch_module_print(getattr(module, "cvh", None))
    _patch_module_print(getattr(module, "RAT", None))
    _patch_module_show(module)
    _patch_module_show(getattr(module, "ifp", None))
    _patch_module_show(getattr(module, "ifv", None))
    _patch_module_show(getattr(module, "cm", None))
    _patch_module_show(getattr(module, "sv", None))
    _patch_module_show(getattr(module, "cvh", None))
    _patch_module_show(getattr(module, "RAT", None))

    builtins.input = _legacy_input
    module.logInput = _legacy_input
    module.DATAFOLDER = str(state.build_folder).replace("\\", "/")
    module.SAVEFOLDER = str(state.data_folder).replace("\\", "/")
    module.TSTEM = state.stem
    module.RUNMODE = str(state.runmode)
    module._new_das_meta = legacy_meta
    if getattr(module, "ifv", None) is not None:
        module.ifv.SPATH = str(state.figure_folder).replace("\\", "/")
        module.ifv._new_das_meta = legacy_meta
    if getattr(module, "ifp", None) is not None:
        module.ifp.SPATH = str(state.figure_folder).replace("\\", "/")
        module.ifp._new_das_meta = legacy_meta
        module.ifp.PXSIZE = float(state.pixel_size_um)
    if getattr(module, "cm", None) is not None:
        module.cm.PXSIZE = float(state.pixel_size_um)
    if getattr(module, "cvh", None) is not None:
        module.cvh._new_das_meta = legacy_meta
    if callable(old_navigate):
        def _navigate_wrapper(*args, **kwargs):
            out = old_navigate(*args, **kwargs)
            _record_selected_path(out)
            return out
        module.navigate = _navigate_wrapper
    if callable(old_getfile):
        def _getfile_wrapper(*args, **kwargs):
            out = old_getfile(*args, **kwargs)
            _record_selected_path(out)
            return out
        module.getFile = _getfile_wrapper

    try:
        os.chdir(str(state.data_folder))
    except Exception:
        pass

    try:
        yield module
    finally:
        state.stem = str(module.TSTEM)
        for part, old_value in devmode_values:
            part.DEVMODE = old_value
        module.logInput = old_log_input
        module.DATAFOLDER = old_datafolder
        module.SAVEFOLDER = old_savefolder
        module.TSTEM = old_tstem
        module.RUNMODE = old_runmode
        if getattr(module, "ifv", None) is not None and old_ifv_spath is not None:
            module.ifv.SPATH = old_ifv_spath
        if getattr(module, "ifv", None) is not None:
            try:
                if had_ifv_meta:
                    module.ifv._new_das_meta = old_ifv_meta
                else:
                    delattr(module.ifv, "_new_das_meta")
            except Exception:
                pass
        if getattr(module, "ifp", None) is not None and old_ifp_spath is not None:
            module.ifp.SPATH = old_ifp_spath
        if getattr(module, "ifp", None) is not None:
            module.ifp.PXSIZE = old_ifp_pxsize
        if getattr(module, "cm", None) is not None:
            module.cm.PXSIZE = old_cm_pxsize
        if getattr(module, "ifp", None) is not None:
            try:
                if had_ifp_meta:
                    module.ifp._new_das_meta = old_ifp_meta
                else:
                    delattr(module.ifp, "_new_das_meta")
            except Exception:
                pass
        if getattr(module, "cvh", None) is not None:
            try:
                if had_cvh_meta:
                    module.cvh._new_das_meta = old_cvh_meta
                else:
                    delattr(module.cvh, "_new_das_meta")
            except Exception:
                pass
        if callable(old_navigate):
            module.navigate = old_navigate
        if callable(old_getfile):
            module.getFile = old_getfile
        try:
            delattr(module, "_new_das_meta")
        except Exception:
            pass
        for target, had_print, old_print in reversed(patched_print_modules):
            try:
                dct = getattr(target, "__dict__", None)
                if dct is None:
                    continue
                if had_print:
                    dct["print"] = old_print
                else:
                    dct.pop("print", None)
            except Exception:
                pass
        for plt_obj, old_show, old_close in reversed(patched_show_targets):
            try:
                if suppress_plot_windows:
                    try:
                        old_close("all")
                    except Exception:
                        pass
                plt_obj.show = old_show
            except Exception:
                pass
        builtins.input = old_input
        try:
            os.chdir(old_cwd)
        except Exception:
            pass


def _run_legacy_build_data(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="buildDataFrame",
        folder=state.build_folder,
        event_kind="df_mutating",
        reset_log=True,
        invoker=lambda module: module.buildDataFrame(9, 9, 9),
    )


def _run_tabular_ingest(state: SessionState) -> None:
    """Run the new CSV/path/glob ingest flow and install its triplet in state."""

    old_shape = state.shape()
    project_config = _load_project_config(state.data_folder)
    default_source_spec = str(project_config.get(TABULAR_IMPORT_SOURCE_CONFIG_KEY, "")).strip()
    if not default_source_spec:
        default_source_spec = str(state.build_folder / "*.csv")

    def _browse_with_legacy_navigator():
        try:
            with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as legacy:
                return legacy.getFile(str(state.build_folder), extension=".csv")
        except io.UserAbortError:
            raise
        except Exception as exc:
            io.iprint(f"Legacy CSV navigator failed: {exc}")
            return []

    def _split_with_legacy(frame: pd.DataFrame, title: str):
        with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as legacy:
            return legacy.splitDF(frame, title)

    try:
        module = load_tabular_ingest()
        result = module.run_interactive(
            state.build_folder,
            input_fn=io.iget,
            print_fn=io.iprint,
            default_source_spec=default_source_spec,
            browse_fn=_browse_with_legacy_navigator,
            legacy_split_fn=_split_with_legacy,
        )
    except io.UserAbortError:
        raise
    except Exception as exc:
        io.iprint(f"Tabular ingest failed: {exc}")
        trace = traceback.format_exc().rstrip()
        if trace:
            for line in trace.splitlines():
                io.dprint(line)
        return

    if result is None:
        return

    if result.source_spec:
        _save_project_config_updates(
            state.data_folder,
            {TABULAR_IMPORT_SOURCE_CONFIG_KEY: result.source_spec},
        )

    df, obs, dfxy = align_triplet(result.df, result.obs, result.dfxy)
    if df.empty:
        io.iprint("Tabular ingest produced no rows.")
        return
    state.df = df
    state.obs = normalize_primary_labels(obs.astype(str))
    state.dfxy = dfxy
    state.logdf = make_logdf()
    source_paths = list(result.source_paths)
    state.logdf = log_action(
        state.logdf,
        module="data_extraction.tabular_ingest",
        function="run_interactive",
        action_label="tabular_ingest",
        params=_build_controller_action_params(
            state,
            outcome="triplet_loaded",
            extra={
                "source_count": result.source_count,
                "source_paths": source_paths[:20],
                "source_paths_truncated": len(source_paths) > 20,
                "merge_strategy": result.merge_strategy,
                "coordinate_convention": result.coordinate_convention,
            },
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="df_mutating",
    )
    io.iprint(
        "Tabular ingest loaded data: "
        + str(state.shape())
        + f" | sources={result.source_count} | merge={result.merge_strategy}"
    )
    _print_current_data_summary(state)
    _save_tabular_ingest_triplet_if_requested(state)
    spine.mark_triplet_dirty(state)


def _save_tabular_ingest_triplet_if_requested(state: SessionState) -> None:
    answer = io.iget(
        "save assembled triplet? (y/n) [y]: ",
        default="y",
        prompt_meta={
            "options": [
                {"value": "y", "label": "Save", "description": "Write df, obs, and dfxy CSVs to the project folder."},
                {"value": "n", "label": "Do not save", "description": "Keep the assembled triplet in this session only."},
            ]
        },
    ).strip().lower()
    if answer not in {"", "y", "yes"}:
        io.iprint("Assembled triplet remains in the current session and was not saved.")
        return

    suggested = _next_tabular_ingest_stem(state.data_folder)
    while True:
        stem = io.iget(f"output stem [{suggested}]: ", default=suggested).strip()
        if stem == "":
            stem = suggested
        if Path(stem).name != stem or stem in {".", ".."}:
            io.iprint("Output stem must be a filename only, without a folder path.")
            continue
        if _stem_triplet_exists(state.data_folder, stem):
            overwrite = io.iget(
                f"triplet '{stem}' already exists; overwrite? (y/n) [n]: ",
                default="n",
                prompt_meta={
                    "options": [
                        {"value": "y", "label": "Overwrite", "description": "Replace this existing triplet."},
                        {"value": "n", "label": "Choose another stem", "description": "Keep the existing triplet unchanged."},
                    ]
                },
            ).strip().lower()
            if overwrite not in {"y", "yes"}:
                suggested = _next_tabular_ingest_stem(state.data_folder)
                continue
        state.stem = stem
        paths = save_triplet(state.data_folder, state.stem, state.df, state.obs, state.dfxy)
        _remember_current_stem(state, state.stem, last_action="tabular_ingest_save")
        io.iprint(f"Saved assembled triplet: {state.stem}")
        io.iprint(f"Saved df: {paths['df_path']}")
        return


def _next_tabular_ingest_stem(folder: Path) -> str:
    base = "ingest_" + datetime.now().strftime("%y-%m-%d")
    for number in range(1, 10000):
        candidate = base + "_" + str(number).zfill(2)
        if not _stem_triplet_exists(folder, candidate):
            return candidate
    raise RuntimeError("Could not find an unused tabular ingest stem.")


def _pick_prepared_triplet_member(state: SessionState) -> Optional[Path]:
    """Use the legacy file picker only for selection; controller loads the triplet."""
    folder = state.data_folder
    while True:
        with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as legacy:
            selected = legacy.navigate(str(folder), text="select dataframe to load", sbt=True)
        if selected in (None, "", "done"):
            return None
        if isinstance(selected, list):
            io.iprint("Please select one _df.csv, _obs.csv, or _dfxy.csv file.")
            continue
        path = Path(str(selected)).expanduser()
        if path.is_dir():
            folder = path.resolve()
            continue
        if _stem_from_triplet_member(path) == "":
            io.iprint("Please select one _df.csv, _obs.csv, or _dfxy.csv file.")
            folder = path.parent.resolve()
            continue
        return path.resolve()


def _load_triplet_into_state(
    state: SessionState,
    folder: Path,
    stem: str,
    *,
    action_function: str,
    action_label: str,
    summary_label: str,
    remember_as_current: bool = True,
) -> bool:
    """Controller-owned prepared-triplet load used by every top-level load action."""
    folder = Path(folder).expanduser().resolve()
    stem = str(stem).strip()
    if stem == "":
        io.iprint("No triplet stem selected.")
        return False

    old_shape = state.shape()
    try:
        df, obs, dfxy = load_triplet(folder, stem)
    except Exception as exc:
        io.iprint(f"Prepared triplet load failed: {exc}")
        return False
    if df.empty or obs.empty or dfxy.empty:
        io.iprint("Prepared triplet has no aligned rows; current data was left unchanged.")
        return False

    if folder != state.data_folder:
        _adopt_project_context(state, data_folder=folder, build_folder=folder)
    state.df, state.obs, state.dfxy = df, obs, dfxy
    state.stem = stem
    state.logdf = make_logdf()
    if remember_as_current:
        _remember_current_stem(state, stem, last_action=action_function)
    state.logdf = log_action(
        state.logdf,
        module="controler",
        function=action_function,
        action_label=action_label,
        params={"stem": stem, "folder": _normalize_path_text(folder)},
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="param_only",
        advance_state=False,
    )
    _print_loaded_target_summary(summary_label, folder / stem)
    _print_current_data_summary(state, folder=folder)
    spine.mark_triplet_dirty(state)
    return True


def _run_legacy_rna_import(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="RAT.main",
        folder=state.data_folder,
        event_kind="df_mutating",
        reset_log=True,
        invoker=lambda module: module.RAT.main(state.df, state.obs, state.dfxy),
    )


def _run_legacy_data_editing(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="loadingMenu",
        folder=state.data_folder,
        event_kind="df_mutating",
        invoker=lambda module: module.loadingMenu(state.df, state.obs, state.dfxy),
    )


def _run_legacy_processing(state: SessionState, **answers):
    return _run_legacy_call(
        state, action_label="ifp.main", folder=state.data_folder,
        event_kind="df_mutating",
        invoker=lambda module: module.ifp.main(state.df, state.obs, state.dfxy, **answers))


def _run_legacy_visualization(state: SessionState, **answers):
    return _run_legacy_call(
        state, action_label="ifv.main", folder=state.data_folder,
        event_kind="param_only", advance_state=False,
        invoker=lambda module: module.ifv.main(state.df, state.obs, state.dfxy, **answers))


def _run_legacy_svm(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="sv.main",
        folder=state.data_folder,
        event_kind="obs_only",
        invoker=lambda module: module.sv.main(state.df, state.obs, state.dfxy),
    )


def _run_legacy_old_tool(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="cm.main",
        folder=state.data_folder,
        event_kind="df_mutating",
        invoker=lambda module: module.cm.main(state.df, state.obs, state.dfxy),
    )


def startup_viewer_thresholds(state: SessionState, values=None, bundle=None):
    """Save cutoff numbers through the shared DAS CSV owner, without relabelling cells."""
    import json
    values=recipe.ask('values',values,lambda:json.loads(io.iget('Thresholds JSON {marker: {slide_scene: cutoff}}: ')))
    bundle=recipe.ask('bundle','' if bundle is None else bundle)
    if recipe.collecting():return state
    from viewer.thresholds import save_thresholds
    result=save_thresholds(state.data_folder,values,bundle=bundle or None)
    owner=recipe.current_step()
    if owner is not None:owner.outputs.append(result['path']);owner.scope['viewer_thresholds']=values
    io.iprint('Study thresholds:',result['path'],'| updated:',result['updated'])
    return result


def startup_cell_review(state: SessionState, settings=None, bundle=None):
    """Prepare the existing viewer's review app without editing live scientific data."""
    import json
    settings=recipe.ask('settings',settings,lambda:json.loads(io.iget('Cell review settings JSON: ')))
    bundle=recipe.ask('bundle','' if bundle is None else bundle)
    if recipe.collecting():return state
    from viewer.cell_review import prepare
    result=prepare(state.data_folder,settings,bundle=bundle or None)
    owner=recipe.current_step()
    if owner is not None:
        owner.outputs.extend([result['settings_path'],result['html']])
        owner.scope['viewer_cell_review_settings']=result['settings']
    invalidate_project_config(state.data_folder)
    io.iprint('Cell review settings:',result['settings_path'],'| app:',result['html'])
    return result


def startup_viewer(state: SessionState, scenes=None, markers=None, dataset=None,
                   output_folder=None, preview_only=None):
    """Recipe entry for saved-triplet generation; leave the legacy live-data menu alone."""
    from support.shared_utils import flexMenu
    scenes = recipe.ask('scenes', scenes, lambda: flexMenu('Exact slide_scene (empty uses project config)', input_fn=io.iget))
    markers = recipe.ask('markers', markers, lambda: flexMenu('Viewer marker (empty uses project config)', input_fn=io.iget))
    dataset = recipe.ask('dataset', dataset, 'Stable viewer dataset identity (empty uses project config): ')
    output_folder = recipe.ask('output_folder', output_folder, 'Fresh viewer output folder: ')
    preview_only = recipe.ask('preview_only', preview_only, 'Resolve inputs only? (y): ')
    if recipe.collecting():
        return state
    if preview_only not in ('y', 'n'):
        raise recipe.RecipeError('preview_only must be y or n')
    from support.project_config import select_project_path
    from viewer.project import project_inputs, build_project
    out = select_project_path(output_folder, 'viewer output', base_dir=state.data_folder)
    kwargs = dict(scenes=scenes, markers=markers, dataset=dataset, out=out)
    if preview_only == 'y':
        inputs = project_inputs(state.data_folder, **kwargs)
        summary = {'scenes': {s: len(v['labels']) for s, v in inputs['sources'].items()},
                   'measurements': inputs['measurements'], 'output': str(inputs['out'])}
        owner = recipe.current_step()
        if owner is not None:
            owner.scope['viewer_inputs'] = summary
        io.iprint('Viewer inputs resolved (no image pixels read):', summary)
        return summary
    result = build_project(state.data_folder, **kwargs, config_changed=invalidate_project_config)
    products = [Path(result['out']) / name for name in ('index.html', 'project_build_report.json')]
    if not all(path.is_file() for path in products):
        raise recipe.RecipeError('Viewer returned without its HTML and build report')
    owner = recipe.current_step()
    if owner is not None:
        owner.outputs.extend(str(path) for path in products)
    io.iprint('Viewer written:', products[0])
    return result


def _run_legacy_html(state: SessionState) -> None:
    _run_legacy_call(
        state,
        action_label="cvh.main",
        folder=state.data_folder,
        event_kind="param_only",
        advance_state=False,
        # Use the legacy htmlViewer wrapper so every harness gets the same
        # mailbox-backed ROI save path instead of bypassing it via cvh.main.
        invoker=lambda module: module.htmlViewer(state.df, state.obs, state.dfxy),
    )


def _run_legacy_call(
    state: SessionState,
    *,
    action_label: str,
    folder: Path,
    event_kind: str,
    invoker: Callable[[object], tuple],
    advance_state: Optional[bool] = None,
    reset_log: bool = False,
) -> Optional[dict]:
    old_shape = state.shape()
    old_cols = [list(state.df.columns), list(state.obs.columns), list(state.dfxy.columns)]
    legacy_meta: dict = {}
    effective_folder = Path(folder).resolve()
    try:
        with legacy_ifa5_context(state, suppress_plot_windows=state.suppress_plot_windows) as module:
            io.dprint(f"Starting legacy action: {action_label} | folder={effective_folder}")
            result = invoker(module)
            io.dprint(f"Legacy action returned: {action_label}")
            legacy_meta = dict(getattr(module, "_new_das_meta", {}) or {})
            if action_label == "ifv.main" and getattr(module, "ifv", None) is not None:
                runtime_folder = str(getattr(module.ifv, "SPATH", "") or "").strip()
                if runtime_folder:
                    legacy_meta["ifv_runtime_figure_folder"] = str(
                        _resolve_figure_folder_input(runtime_folder, state.data_folder)
                    )
        df, obs, dfxy = _extract_triplet_result(result)
    except (io.UserAbortError, recipe.MissingAnswer):
        raise
    except Exception as exc:
        _report_legacy_error(action_label, exc)
        if io.is_headless():
            raise
        owner = recipe.current_step()
        if owner is not None:
            owner.status, owner.error = "failed", f"{type(exc).__name__}: {exc}"
        return

    df, obs, dfxy = align_triplet(df, obs, dfxy)
    obs = normalize_primary_labels(obs.astype(str))
    new_cols = [list(df.columns), list(obs.columns), list(dfxy.columns)]
    for frame_name, old_list, new_list in zip(["df", "obs", "dfxy"], old_cols, new_cols):
        if len(old_list) == 0:
            continue
        added = [str(col) for col in new_list if col not in old_list]
        removed = [str(col) for col in old_list if col not in new_list]
        if added or removed:
            io.iprint(f"{frame_name} columns changed: +{len(added)} / -{len(removed)}")
            if added:
                io.iprint("added: " + ", ".join(added[:12]) + (" ..." if len(added) > 12 else ""))
            if removed:
                io.iprint("removed: " + ", ".join(removed[:12]) + (" ..." if len(removed) > 12 else ""))
    state.df = df
    state.obs = obs
    state.dfxy = dfxy
    if state.stem == "":
        state.stem = TSTEM

    if legacy_meta.get("ifv_segmentation_root"):
        invalidate_project_config(state.data_folder)
        state.segmentation_root = Path(legacy_meta["ifv_segmentation_root"]).resolve()
    runtime_figure_folder_text = str(legacy_meta.get("ifv_runtime_figure_folder") or "").strip()
    if runtime_figure_folder_text:
        runtime_figure_folder = Path(runtime_figure_folder_text).expanduser().resolve()
        if runtime_figure_folder != state.figure_folder:
            _adopt_project_context(
                state,
                data_folder=state.data_folder,
                build_folder=state.build_folder,
                figure_folder=runtime_figure_folder,
            )
    if action_label == "ifp.main":
        active_project_folder_text = str(legacy_meta.get("ifp_active_project_folder") or "").strip()
        active_figure_folder_text = str(legacy_meta.get("ifp_active_figure_folder") or "").strip()
        if active_project_folder_text:
            _adopt_project_context(
                state,
                data_folder=Path(active_project_folder_text).expanduser().resolve(),
                build_folder=Path(active_project_folder_text).expanduser().resolve(),
                figure_folder=Path(active_figure_folder_text).expanduser().resolve() if active_figure_folder_text else None,
            )
        elif active_figure_folder_text:
            _adopt_project_context(
                state,
                data_folder=state.data_folder,
                build_folder=state.build_folder,
                figure_folder=Path(active_figure_folder_text).expanduser().resolve(),
            )
    elif action_label == "cvh.main":
        viewer_seg_root_text = str(legacy_meta.get("segmentation_root") or "").strip()
        if viewer_seg_root_text:
            _adopt_project_context(
                state,
                data_folder=state.data_folder,
                build_folder=state.build_folder,
                figure_folder=state.figure_folder,
                segmentation_root=Path(viewer_seg_root_text).expanduser().resolve(),
            )

    if reset_log:
        state.logdf = make_logdf()

    extra_params = {
        "effective_folder": effective_folder,
        "last_selected_path": legacy_meta.get("last_selected_path"),
        "last_selected_dir": legacy_meta.get("last_selected_dir"),
    }
    if action_label == "ifp.main":
        extra_params.update(
            {
                "replay_path": legacy_meta.get("ifp_replay_path"),
                "replay_mode": legacy_meta.get("ifp_replay_mode"),
                "save_prefixes": legacy_meta.get("ifp_save_prefixes"),
                "save_categories": legacy_meta.get("ifp_save_categories"),
                "save_count": legacy_meta.get("ifp_save_count"),
                "active_project_folder": legacy_meta.get("ifp_active_project_folder"),
                "active_figure_folder": legacy_meta.get("ifp_active_figure_folder"),
                "subset_contexts": legacy_meta.get("ifp_subset_contexts"),
                "subset_context_count": len(list(legacy_meta.get("ifp_subset_contexts") or [])),
                "ml_evaluation_paths": legacy_meta.get("ifp_ml_evaluation_paths"),
                "ml_evaluation_count": legacy_meta.get("ifp_ml_evaluation_count"),
            }
        )
    elif action_label == "ifv.main":
        figure_paths = list(legacy_meta.get("ifv_saved_paths") or [])
        figure_folders = list(legacy_meta.get("ifv_save_folders") or [])
        repeat_values = list(legacy_meta.get("ifv_repeat_values") or [])
        extra_params.update(
            {
                "replay_path": legacy_meta.get("ifv_replay_path"),
                "replay_mode": legacy_meta.get("ifv_replay_mode"),
                "replay_title": legacy_meta.get("ifv_replay_title"),
                "figure_count": legacy_meta.get("ifv_saved_path_count"),
                "figure_save_root": legacy_meta.get("ifv_save_root"),
                "runtime_figure_folder": legacy_meta.get("ifv_runtime_figure_folder"),
                "last_figure_path": legacy_meta.get("ifv_last_save_path"),
                "figure_folder_count": len(figure_folders),
                "figure_folders": figure_folders if len(figure_folders) <= 20 else figure_folders[:20],
                "figure_folders_truncated": len(figure_folders) > 20,
                "figure_paths_truncated": len(figure_paths) > 20,
                "repeat_root": legacy_meta.get("ifv_repeat_root"),
                "repeat_column": legacy_meta.get("ifv_repeat_column"),
                "repeat_key_filters": legacy_meta.get("ifv_repeat_key_filters"),
                "repeat_value_count": len(repeat_values),
            }
        )
        if len(figure_paths) <= 20:
            extra_params["figure_paths"] = figure_paths
        if len(repeat_values) <= 20:
            extra_params["repeat_values"] = repeat_values
    elif action_label == "cvh.main":
        extra_params.update(
            {
                "viewer_mode": legacy_meta.get("cvh_mode"),
                "viewer_out_root": legacy_meta.get("cvh_out_root"),
                "viewer_selection_view_count": legacy_meta.get("cvh_selection_view_count"),
            }
        )

    state.logdf = log_action(
        state.logdf,
        module="legacy_IFanalysisPackage5",
        function=action_label,
        action_label=action_label,
        params=_build_controller_action_params(
            state,
            outcome="triplet_loaded",
            data_folder=effective_folder,
            extra=extra_params,
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind=event_kind,
        advance_state=advance_state,
    )
    if action_label in {"ifv.main", "ifp.main"}:
        replay_ref = legacy_meta.get("ifv_replay_path")
        state_code_ref = state.state_code()
        for item in list(legacy_meta.get("ifv_saved_rows") or []):
            artifact_path_text = str(item.get("artifact_path") or "").strip()
            if artifact_path_text == "":
                continue
            artifact_path = Path(artifact_path_text).resolve()
            if not artifact_path.is_file():
                continue
            summary_path = None
            try:
                summary_path = write_figure_summary_companion(
                    artifact_path,
                    summary_text=str(item.get("summary_text") or "").strip(),
                    how_made_text=str(item.get("how_made_text") or "").strip(),
                    orientation_text=str(item.get("orientation_text") or "").strip(),
                    facts=item.get("facts") if isinstance(item.get("facts"), dict) else None,
                )
            except Exception as exc:
                io.dprint(f"Figure summary companion write failed: {exc}")
            owner = recipe.current_step()
            if owner is not None:
                owner.outputs.append(str(artifact_path))
                if summary_path is not None:
                    owner.outputs.append(str(summary_path))
            _write_artifact_stub(
                artifact_path.parent,
                artifact_kind="figure",
                source_module="legacy_IFvisualization2",
                source_function="saveF",
                action_label=action_label,
                stem=state.stem,
                state_code_ref=state_code_ref,
                artifact_path=artifact_path,
                replay_ref=replay_ref,
                extra={
                    "artifact_group": "figure",
                    "folder_token": item.get("folder_token"),
                    "title_token": item.get("title_token"),
                    "plot_type": item.get("plot_type"),
                    "summary_path": str(summary_path) if summary_path is not None else None,
                },
                summary_text=str(item.get("summary_text") or f"Figure saved: {artifact_path.name}"),
            )
    _print_obs_action_summary(legacy_meta)
    _print_current_data_summary(state, folder=effective_folder)
    if event_kind in {"df_mutating", "obs_only"}:
        spine.mark_triplet_dirty(state)
    return legacy_meta


def _report_legacy_error(action_label: str, exc: Exception) -> None:
    io.iprint(f"Legacy {action_label} failed: {exc}")
    trace = traceback.format_exc().rstrip()
    if trace:
        for line in trace.splitlines():
            io.dprint(line)


def _extract_triplet_result(result) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if isinstance(result, tuple) and len(result) >= 3:
        return result[0].copy(), result[1].copy(), result[2].copy()
    raise ValueError("Legacy function did not return a triplet.")


def _stem_from_triplet_member(path_like: object) -> str:
    text = str(path_like or "").strip()
    if text == "":
        return ""
    name = Path(text).name
    for suffix in TRIPLET_FILES.values():
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return ""


def set_data_folder(state: SessionState) -> None:
    data_folder = _prompt_project_root(state.data_folder, "project output folder")
    _adopt_project_context(state, data_folder=data_folder, build_folder=data_folder)
    state.stem = _preferred_stem_for_folder(state.data_folder)
    _record_project_use(state, last_action="set_data_folder")
    io.iprint(f"Project root set to: {state.data_folder}")


def set_figure_folder(state: SessionState) -> None:
    figure_folder = _prompt_figure_folder(state.figure_folder, state.data_folder)
    _adopt_project_context(state, data_folder=state.data_folder, build_folder=state.build_folder, figure_folder=figure_folder)
    _record_project_use(state, last_action="set_figure_folder")
    io.iprint(f"Figure folder set to: {state.figure_folder}")


def set_current_stem(state: SessionState) -> None:
    updated = checkChange(state.stem, "current stem", input_fn=io.iget)
    state.stem = updated.strip() or state.stem
    _remember_current_stem(state, last_action="set_current_stem")
    io.iprint(f"Current stem set to: {state.stem}")


def preload_current_stem(state: SessionState) -> None:
    stem = state.stem.strip()
    if not stem:
        io.iprint("No current stem set.")
        return
    _load_triplet_into_state(
        state,
        state.data_folder,
        stem,
        action_function="preload_current_stem",
        action_label="preload_current_stem",
        summary_label="Loaded current stem",
    )


def load_by_stem(state: SessionState) -> None:
    stem = io.iget("stem to load: ").strip()
    if not stem:
        io.iprint("No stem given.")
        return
    _load_triplet_into_state(
        state,
        state.data_folder,
        stem,
        action_function="load_by_stem",
        action_label="load_triplet",
        summary_label="Loaded triplet",
    )


def load_latest(state: SessionState) -> None:
    latest = find_latest_stem(state.data_folder)
    if latest is None:
        io.iprint("No saved triplet found in folder.")
        return
    io.iprint(f"Latest stem: {latest}")
    _load_triplet_into_state(
        state,
        state.data_folder,
        latest,
        remember_as_current=False,
        action_function="load_latest",
        action_label="load_latest_triplet",
        summary_label="Loaded latest triplet",
    )

def import_explicit_paths(state: SessionState) -> None:
    df_path = io.iget("path to df csv: ").strip()
    obs_path = io.iget("path to obs csv: ").strip()
    dfxy_path = io.iget("path to dfxy csv: ").strip()
    stem = io.iget("stem label for this session [imported]: ", default="imported").strip() or "imported"

    old_shape = state.shape()
    df = pd.read_csv(df_path, index_col=0)
    obs = pd.read_csv(obs_path, index_col=0).astype(str)
    dfxy = pd.read_csv(dfxy_path, index_col=0)
    df, obs, dfxy = align_triplet(df, obs, dfxy)
    obs = normalize_primary_labels(obs)

    state.df = df
    state.obs = obs
    state.dfxy = dfxy
    state.stem = stem
    state.logdf = make_logdf()
    state.logdf = log_action(
        state.logdf,
        module="controler",
        function="import_explicit_paths",
        action_label="import_triplet_paths",
        params={"stem": stem, "df_path": df_path, "obs_path": obs_path, "dfxy_path": dfxy_path},
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="df_mutating",
    )
    io.iprint(f"Loaded explicit triplet paths: df={_normalize_path_text(df_path)} | obs={_normalize_path_text(obs_path)} | dfxy={_normalize_path_text(dfxy_path)}")
    _print_current_data_summary(state)
    spine.mark_triplet_dirty(state)


def auto_clean_full(state: SessionState) -> None:
    """
    Aggressive row/column NA filtering (IFA5-like semantics).
    """
    if not state.has_data():
        io.iprint("No data loaded.")
        return

    old_shape = state.shape()
    try:
        max_missing = float(io.iget("max missing percent per row [20]: ", default="20"))
    except Exception:
        max_missing = 20.0

    row_missing = state.df.isna().mean(axis=1) * 100.0
    keep_rows = row_missing <= max_missing
    df = state.df.loc[keep_rows, :].copy()
    obs = state.obs.loc[keep_rows, :].copy()
    dfxy = state.dfxy.loc[keep_rows, :].copy()

    col_missing = df.isna().mean(axis=0) * 100.0
    keep_cols = col_missing <= max_missing
    df = df.loc[:, keep_cols].copy()

    state.df, state.obs, state.dfxy = align_triplet(df, obs, dfxy)
    state.logdf = log_action(
        state.logdf,
        module="controler",
        function="auto_clean_full",
        action_label="auto_clean_full",
        params={"max_missing_percent": max_missing},
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="df_mutating",
    )
    io.iprint(f"Auto clean complete: {old_shape} -> {state.shape()} | state={state.state_code()}")


def save_current(state: SessionState) -> None:
    if not state.has_data():
        io.iprint("No data to save.")
        return
    save_mode = "explicit"
    while True:
        filename = io.iget("filename: ").strip()
        if len(filename) >= 2:
            break
        latest = find_latest_stem(state.data_folder)
        if latest is None:
            io.iprint("No prior triplet to overwrite; enter a filename.")
            continue
        io.iprint(f"overwriting {latest}_df.csv {latest}")
        overwrite = io.iget("overwrite most recent save? (y)").strip().lower()
        if overwrite not in {"", "y", "yes"}:
            continue
        filename = latest
        save_mode = "overwrite_latest"
        break

    save_prefix = Path(filename).expanduser()
    if not save_prefix.is_absolute():
        save_prefix = state.data_folder / save_prefix
    save_folder = save_prefix.parent.resolve()
    save_stem = save_prefix.name.strip()
    if save_stem in {"", ".", ".."}:
        io.iprint("Invalid save filename.")
        return

    old_shape = state.shape()
    try:
        paths = save_triplet(save_folder, save_stem, state.df, state.obs, state.dfxy)
    except Exception as exc:
        io.iprint(f"Triplet save failed: {exc}")
        return

    state.logdf = log_action(
        state.logdf,
        module="controler",
        function="save_current",
        action_label="save",
        params=_build_controller_action_params(
            state,
            outcome="save_completed",
            data_folder=save_folder,
            extra={
                "save_prefix": save_prefix,
                "save_df_path": paths["df_path"],
                "save_obs_path": paths["obs_path"],
                "save_dfxy_path": paths["dfxy_path"],
                "save_mode": save_mode,
            },
        ),
        in_shape=old_shape,
        out_shape=state.shape(),
        event_kind="param_only",
        advance_state=False,
    )
    _write_artifact_stub(
        save_folder,
        artifact_kind="triplet_bundle",
        source_module="controler",
        source_function="save_current",
        action_label="save",
        stem=save_stem,
        state_code_ref=state.state_code(),
        artifact_prefix=save_folder / save_stem,
        extra={
            "artifact_group": "triplet_bundle",
            "df_path": paths["df_path"],
            "obs_path": paths["obs_path"],
            "dfxy_path": paths["dfxy_path"],
            "save_mode": save_mode,
        },
        summary_text=f"Save-time triplet bundle stub for stem {save_stem}; interpretation deferred.",
    )
    _print_loaded_target_summary("Saved triplet", save_folder / save_stem)
    _print_current_data_summary(state, folder=save_folder)


def print_summary(state: SessionState) -> None:
    codes = state.state_codes()
    io.iprint("Session Summary")
    io.iprint(f"project root: {state.project_root}")
    io.iprint(f"folder: {state.data_folder}")
    io.iprint(f"figure folder: {state.figure_folder}")
    io.iprint(f"segmentation folder: {state.segmentation_root or '[unset]'}")
    io.iprint(f"stem: {state.stem}")
    io.iprint(f"shape: {state.shape()}")
    io.iprint(f"obs shape: {_shape_of(state.obs)}")
    io.iprint(f"dfxy shape: {_shape_of(state.dfxy)}")
    io.iprint(f"log steps: {state.logdf.shape[0]}")
    io.iprint(f"state_code(full): {codes['state_code']}")
    io.iprint(f"state_code(df): {codes['df_state_code']}")
    io.iprint(f"state_code(df+obs): {codes['obs_state_code']}")


def preview_figure_path(state: SessionState) -> None:
    if not state.has_data():
        io.iprint("No data loaded.")
        return
    plot_type = io.iget("plot type [UMAP]: ", default="UMAP").strip().upper() or "UMAP"
    human_name = io.iget("human-readable figure name [preview]: ", default="preview").strip() or "preview"
    params_text = io.iget("params key=value,key=value (optional): ", default="").strip()
    include_obs = io.iget("include obs-only history in state tag? (y/N): ", default="n").strip().lower() == "y"
    params = _parse_simple_params(params_text)
    fig_path = make_figure_path(
        state,
        plot_type=plot_type,
        human_name=human_name,
        params=params,
        include_obs_history=include_obs,
    )
    io.iprint(f"Figure path: {fig_path}")


def bootstrap_legacy_ops(state: SessionState) -> None:
    """
    Kept for compatibility; not routed in default runtime.
    """
    io.iprint("Phase-3 bootstrap is de-routed from the default runtime.")
    state.logdf = log_action(
        state.logdf,
        module="controler",
        function="bootstrap_legacy_ops",
        action_label="bootstrap_legacy_ops",
        params={},
        in_shape=state.shape(),
        out_shape=state.shape(),
        event_kind="param_only",
        advance_state=False,
    )


def make_figure_path(
    state: SessionState,
    *,
    plot_type: str,
    human_name: str,
    params: Optional[dict] = None,
    folder: str = "",
    include_obs_history: bool = False,
) -> str:
    """
    Build deterministic figure path using state_code + param_code.
    """
    params = params or {}
    state_code = state.obs_state_code() if include_obs_history else state.df_state_code()
    param_code = build_param_code(params)
    figure_id = build_figure_id(plot_type, state_code, param_code)
    return saveF(
        root=state.figure_folder,
        folder=folder,
        filename=human_name,
        state_tag=figure_id,
        typ="png",
    )


def load_triplet(folder: Path, stem: str, *, normalize_labels=True,
                 strict_alignment=False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load exactly the df/obs/dfxy members for a saved stem.
    """
    df_path = folder / f"{stem}{TRIPLET_FILES['df']}"
    obs_path = folder / f"{stem}{TRIPLET_FILES['obs']}"
    dfxy_path = folder / f"{stem}{TRIPLET_FILES['dfxy']}"
    io.reset_progress(6, f"Loading triplet | {df_path.name}")
    try:
        io.tick_progress(f"Loading triplet | {df_path.name}")
        df = pd.read_csv(df_path, index_col=0)
        io.tick_progress(f"Loading triplet | {df_path.name}")
        io.tick_progress(f"Loading triplet | {obs_path.name}")
        obs = pd.read_csv(obs_path, index_col=0)
        if normalize_labels:
            obs = obs.astype(str)
        io.tick_progress(f"Loading triplet | {obs_path.name}")
        io.tick_progress(f"Loading triplet | {dfxy_path.name}")
        dfxy = pd.read_csv(dfxy_path, index_col=0)
        io.tick_progress(f"Loading triplet | {dfxy_path.name}")
        if strict_alignment and (not all(t.index.is_unique for t in (df,obs,dfxy))
                or not df.index.equals(obs.index) or not df.index.equals(dfxy.index)):
            raise ValueError('Triplet export requires unique, identically ordered df/obs/dfxy indices')
        df, obs, dfxy = align_triplet(df, obs, dfxy)
        if normalize_labels:
            obs = normalize_primary_labels(obs)
        return df, obs, dfxy
    finally:
        io.clear_progress()


def save_triplet(
    folder: Path,
    stem: str,
    df: pd.DataFrame,
    obs: pd.DataFrame,
    dfxy: pd.DataFrame,
) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    df_path = folder / f"{stem}{TRIPLET_FILES['df']}"
    obs_path = folder / f"{stem}{TRIPLET_FILES['obs']}"
    dfxy_path = folder / f"{stem}{TRIPLET_FILES['dfxy']}"
    df.to_csv(df_path)
    obs.to_csv(obs_path)
    dfxy.to_csv(dfxy_path)
    return {
        "df_path": df_path,
        "obs_path": obs_path,
        "dfxy_path": dfxy_path,
    }


def find_latest_stem(folder: Path) -> Optional[str]:
    try:
        df_files = sorted(folder.glob("*_df.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    except (PermissionError, OSError, FileNotFoundError) as exc:
        io.dprint(f"Could not inspect latest stem in {folder}: {exc}")
        return None
    if not df_files:
        return None
    return df_files[0].name[: -len("_df.csv")]


def align_triplet(df: pd.DataFrame, obs: pd.DataFrame, dfxy: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Enforce shared index across the triplet using intersection order.
    """
    common = df.index.intersection(obs.index).intersection(dfxy.index)
    df = df.loc[common, :].copy()
    obs = obs.loc[common, :].copy()
    dfxy = dfxy.loc[common, :].copy()
    return df, obs, dfxy


def _shape_of(df: pd.DataFrame) -> Tuple[int, int]:
    return int(df.shape[0]), int(df.shape[1])


def _parse_simple_params(text: str) -> dict:
    out: dict[str, str] = {}
    if not text:
        return out
    for pair in text.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            out[pair] = "1"
            continue
        k, v = pair.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _import_module_from_path(
    path: str | Path,
    *,
    module_name: Optional[str] = None,
):
    path = Path(path).resolve()
    name = module_name or path.stem

    parent_path = str(path.parent)
    inserted_path = False
    if parent_path not in sys.path:
        sys.path.insert(0, parent_path)
        inserted_path = True

    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        # Dataclasses and similar decorators resolve their defining module via
        # sys.modules while the file is executing.
        previous_module = sys.modules.get(name)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            if previous_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module
            raise
        return module
    finally:
        if inserted_path:
            try:
                sys.path.remove(parent_path)
            except ValueError:
                pass


if __name__ == "__main__":
    main()
