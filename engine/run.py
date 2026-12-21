"""Single-process engine supervisor.

``python -m engine`` bootstraps the zero-container database, then runs the whole
prediction engine from one process:

  - the ingestion worker loop (scan -> forecast training -> retention) in the
    main thread, on the same scan/backoff cadence as ``ingestion.worker --loop``;
  - the FastAPI REST layer as a uvicorn server in a daemon thread;
  - the Streamlit GUI as a supervised subprocess (Streamlit manages its own
    server and cannot run in-process).

Ctrl+C / SIGTERM stop the worker, the API, and the GUI cleanly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import storage.models as models

if TYPE_CHECKING:
    from common.config import Settings
    from ops.watchdog import StageOutcome

from common.logging import get_logger
from common.urls import redact_url

log = get_logger(__name__)

#: Seconds shutdown waits for the write queue to drain before giving up. The
#: queue is the last thing to stop, so this bounds how long Ctrl+C can take when
#: a submitted write is itself stuck.
WRITE_QUEUE_DRAIN_TIMEOUT_SECONDS = 15.0

#: Absolute cap on the graceful shutdown epilogue. A second signal or this
#: deadline force-exits after killing the UI process group, so a wedged close,
#: API join, or queue drain can never leave ports 8000/8501 bound.
SHUTDOWN_HARD_TIMEOUT_SECONDS = 30.0


def _bootstrap() -> None:
    """Idempotent zero-container bootstrap: migrations + schema + reference rows."""
    from common.config import get_settings
    from storage.database import Base, SessionLocal, engine, run_migrations
    from storage.seed import seed_reference_data

    settings = get_settings()
    Path(settings.archive_local_dir).mkdir(parents=True, exist_ok=True)
    # Migrations first — create_all is only a safety net for anything the models
    # define that the chain does not (it cannot add columns to existing tables,
    # and it never stamps alembic_version). Shared with the worker and local
    # bootstrap via storage.database.run_migrations, so every boot path applies
    # the same chain (e.g. 0020's score_drift_runs before the first probe).
    run_migrations()
    Base.metadata.create_all(bind=engine)
    seed_reference_data()
    with SessionLocal() as session:
        session.commit()
    log.info(
        "engine_bootstrapped",
        database_url=settings.database_url,
        archive_dir=settings.archive_local_dir,
    )


def _wait_for_api(server, stop: threading.Event, timeout_seconds: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while not server.started and time.monotonic() < deadline and not stop.is_set():
        time.sleep(0.1)
    return server.started


def _ui_process_group_id(pid: int) -> int | None:
    """POSIX process-group id for the UI leader; None where groups don't exist.

    Windows has no ``os.getpgid``/``os.killpg`` (calling them crashed the
    engine at UI spawn, before the first scan). There the UI tree is managed
    by pid instead (see ``_descendant_pids``), so callers treat ``None`` as
    "signal the tree rooted at the leader pid".
    """
    getpgid = getattr(os, "getpgid", None)
    if getpgid is None:
        return None
    try:
        return int(getpgid(pid))
    except OSError:
        return None


def _descendant_pids(root_pid: int) -> list[int]:
    """All descendant pids of ``root_pid``, deepest branches first.

    Walks the ppid graph instead of asking the leader for its children, so
    workers orphaned by a dead Streamlit leader are still found: on Windows
    an orphan keeps its dead parent's pid as its ppid.
    """
    try:
        import psutil
    except ImportError:
        return []
    children: dict[int, list[int]] = {}
    try:
        for proc in psutil.process_iter(["pid", "ppid"]):
            info = proc.info
            if info.get("pid") is not None and info.get("ppid") is not None:
                children.setdefault(int(info["ppid"]), []).append(int(info["pid"]))
    except Exception:  # noqa: BLE001 - tree discovery is best-effort.
        return []
    ordered: list[int] = []
    stack = list(children.get(root_pid, []))
    while stack:
        pid = stack.pop()
        ordered.append(pid)
        stack.extend(children.get(pid, []))
    return ordered


def _signal_process_tree(root_pid: int, *, kill: bool) -> None:
    """Terminate (or kill) every descendant of ``root_pid``, then the root."""
    try:
        import psutil
    except ImportError:
        psutil = None
    for pid in [*_descendant_pids(root_pid), root_pid]:
        try:
            if psutil is not None:
                proc = psutil.Process(pid)
                if kill:
                    proc.kill()
                else:
                    proc.terminate()
            elif pid == root_pid:
                os.kill(pid, signal.SIGTERM)
        except Exception:  # noqa: BLE001 - already gone is fine.
            continue


def _process_group_alive(pgid: int) -> bool:
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return False
    try:
        killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_ui_group(ui: subprocess.Popen[bytes] | None, pgid: int | None) -> None:
    """Best-effort kill of the UI group/tree and leader, safe from any thread."""
    killpg = getattr(os, "killpg", None)
    if pgid is not None and killpg is not None:
        try:
            killpg(pgid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except ProcessLookupError:
            pass
        except OSError as exc:  # noqa: BLE001 - force-exit must continue.
            log.warning("engine_ui_group_kill_failed", pgid=pgid, error=str(exc))
    elif ui is not None:
        _signal_process_tree(ui.pid, kill=True)
    if ui is not None:
        try:
            if ui.poll() is None:
                ui.kill()
        except Exception as exc:  # noqa: BLE001 - force-exit must continue.
            log.warning("engine_ui_leader_kill_failed", error=str(exc))


def _terminate_ui(ui: subprocess.Popen[bytes], pgid: int | None) -> None:
    """Stop the GUI's process group/tree, even if its leader already exited.

    Streamlit runs in its own session (``start_new_session=True``). Gating the
    group signal on ``ui.poll() is None`` missed the case where the launcher
    process had exited while a worker it spawned still held the UI port — the
    leftover listener then blocked the next ``./start-engine.sh`` launch.
    """
    killpg = getattr(os, "killpg", None)
    if pgid is None or killpg is None:
        # No process groups (Windows): terminate the tree, give it a grace
        # period, then force-kill whatever still holds the UI port.
        _signal_process_tree(ui.pid, kill=False)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            ui.poll()  # reap the leader so tree liveness reflects its children
            if ui.poll() is not None and not _descendant_pids(ui.pid):
                return
            time.sleep(0.1)
        _kill_ui_group(ui, pgid)
        try:
            ui.wait(timeout=1)
        except subprocess.TimeoutExpired:
            log.warning("engine_ui_still_running", pid=ui.pid)
        return
    for sig, timeout in (
        (signal.SIGTERM, 10.0),
        (getattr(signal, "SIGKILL", signal.SIGTERM), 5.0),
    ):
        try:
            killpg(pgid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ui.poll()  # reap the leader so group liveness reflects its children
            if not _process_group_alive(pgid):
                return
            time.sleep(0.1)
    # Last resort: make sure neither the group nor a re-parented leader survives.
    _kill_ui_group(ui, pgid)
    try:
        ui.wait(timeout=1)
    except subprocess.TimeoutExpired:
        log.warning("engine_ui_still_running", pid=ui.pid)


def _port_in_use(host: str, port: int) -> bool:
    """True when a socket on ``(host, port)`` is already bound by another process.

    Cheap pre-bind check so the engine fails fast at boot with a clear message
    instead of silently continuing past ``address already in use`` and wedging
    the loop against a second writer.
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        try:
            sock.bind((host, port))
        except OSError:
            return True
        return False


def _run_watchdog_phase(
    *,
    stage: str,
    component: str,
    timeout_seconds: float,
    fn: Callable[[], dict[str, object]],
    skip_alert_cycles: int = 20,
    skip_alert_max_alerts: int = 5,
    skip_alert_max_minutes: float = 720.0,
    session: Any = None,
    stop: threading.Event | None = None,
) -> StageOutcome | None:
    """Run a blocking engine phase under the shared watchdog timeout.

    Mirrors the retention-stage guard: the phase runs synchronously in the
    engine's main thread, so if it stops making progress it would freeze the
    whole loop — no further scans and no operational watchdog.
    ``run_stage_with_timeout`` runs it in a daemon thread with a wall-clock
    deadline. Returns the ``StageOutcome``:

    - a fresh timeout records a red health alarm for ``component`` and the loop
      continues;
    - a skip (a previous wedged run of the same phase still in flight) records
      nothing by itself, but after ``skip_alert_cycles`` consecutive skips it
      re-records a red alarm so a long wedge doesn't go silent for its whole
      duration. That re-alerting is capped per wedge episode by
      ``skip_alert_max_alerts`` re-alert rows and ``skip_alert_max_minutes``
      from the episode's first skip — past either, further re-alerts are muted
      (``engine_stage_watchdog_skip_muted``) until the phase recovers;
    - a completed run clears the stage's episode state (fresh wedge = fresh
      caps).

    When ``stop`` is provided (the engine's shutdown event), the watchdog
    join runs in a daemon thread and shutdown no longer waits out the full
    watchdog timeout (M6): if ``stop`` fires mid-phase, the phase is
    abandoned in the background and ``None`` is returned. ``fn`` exceptions
    still propagate to the caller when ``stop`` is not set.

    ``session`` is injectable for tests: when provided the alarm row is added
    to it (and flushed) instead of opening a throwaway ``SessionLocal``, so an
    integration driver can assert the red row landed.
    """
    from ops.watchdog import (
        note_phase_skip,
        reset_phase_skip,
        run_stage_with_timeout,
    )
    from storage.repository import record_health

    if stop is not None and stop.is_set():
        # Shutting down: don't start new phase work at all.
        log.info("engine_phase_skipped_on_shutdown", stage=stage)
        return None

    if stop is None:
        outcome = run_stage_with_timeout(fn, timeout_seconds=timeout_seconds, stage=stage)
    else:
        # Stop-aware join: run the watchdog-guarded phase in a daemon thread
        # so SIGINT/SIGTERM during a long phase returns promptly instead of
        # blocking for the full timeout. The abandoned daemon thread keeps
        # running to its own timeout and can never block process exit.
        holder: dict[str, Any] = {}

        def _target() -> None:
            try:
                holder["outcome"] = run_stage_with_timeout(
                    fn, timeout_seconds=timeout_seconds, stage=stage
                )
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread.
                holder["error"] = exc

        thread = threading.Thread(target=_target, name=f"engine-phase-{stage}", daemon=True)
        thread.start()
        # Poll at 10ms granularity: prompt shutdown response without adding
        # meaningful latency to normally-completing phases (the in-flight
        # registry in ops.watchdog still observes the real watchdog timeout).
        while thread.is_alive():
            if stop.wait(0.01):
                log.info("engine_phase_abandoned_on_shutdown", stage=stage)
                return None
        error = holder.get("error")
        if error is not None:
            if isinstance(error, BaseException):
                raise error
            raise RuntimeError(str(error))
        outcome_raw = holder.get("outcome")
        if outcome_raw is None:  # defensive: thread died without recording a result
            return None
        outcome = cast("StageOutcome", outcome_raw)

    def _record(message: str) -> None:
        if session is not None:
            record_health(session, component=component, state="red", message=message)
            session.flush()
        else:
            from storage.database import SessionLocal

            try:
                with SessionLocal() as alarm_session:
                    record_health(alarm_session, component=component, state="red", message=message)
                    alarm_session.commit()
            except Exception as exc:  # noqa: BLE001 - an alarm must never kill the loop.
                log.debug("stage_watchdog_alarm_failed", stage=stage, error=str(exc))

    if outcome.timed_out:
        reset_phase_skip(stage)
        message = (
            f"{stage} stage exceeded {timeout_seconds:.0f}s watchdog timeout; "
            "pass abandoned, engine loop continuing"
        )
        log.error("engine_stage_watchdog_timeout", stage=stage, timeout_seconds=timeout_seconds)
        _record(message)
        # Queue ntfy push for phase watchdog timeout (cooldown-gated via notified_at)
        from sqlalchemy import select

        from storage.models import Alert as ModelsAlert

        # Route the ntfy Alert row through the write queue (R3 P0-3): the
        # old code opened a separate SessionLocal transaction here and
        # fabricated asset_id 1 when no asset existed, which violates the
        # Alert FK and reintroduces the lock contention the write queue
        # removes. No Alert row is created when no asset exists yet.
        from storage.repository import queued_write
        from storage.write_queue import WriteQueueNotRunning

        def _create_wedge_alert(write_session):
            first_asset_id = write_session.scalar(select(models.Asset.id).limit(1))
            if first_asset_id is None:
                return None
            alert = ModelsAlert(
                asset_id=int(first_asset_id),
                alert_type="phase_wedge_timeout",
                threshold_version="watchdog-v1",
                state="open",
                message=message,
                created_at=datetime.now(UTC),
            )
            write_session.add(alert)
            write_session.flush()
            return alert.id

        try:
            queued_write(_create_wedge_alert)
        except WriteQueueNotRunning:
            # No write queue (tests, CLIs): use the injected session when
            # one was provided, exactly like _record above. Never open a
            # throwaway SessionLocal here - that was the separate write
            # transaction this fix removes, and in tests it would target
            # the production database file.
            if session is not None:
                try:
                    _create_wedge_alert(session)
                    session.flush()
                except Exception as exc:
                    log.warning(
                        "phase_wedge_timeout_ntfy_alert_failed",
                        stage=stage,
                        error=redact_url(str(exc)),
                        exc_info=True,
                    )
            else:
                log.warning(
                    "phase_wedge_timeout_ntfy_alert_skipped",
                    stage=stage,
                    reason="no write queue and no injected session",
                )
        except Exception as exc:
            log.warning(
                "phase_wedge_timeout_ntfy_alert_failed",
                stage=stage,
                error=redact_url(str(exc)),
                exc_info=True,
            )
        return outcome

    if not outcome.skipped:
        # Completed run. ``result`` may legitimately be None when the phase
        # fn returned None — that is a successful completion, not a wedge
        # (defect L2): only a still-in-flight prior run counts as a skip.
        reset_phase_skip(stage)
        return outcome

    # outcome.skipped — the original timeout already alarmed. Re-alert only once
    # the phase has been stuck for skip_alert_cycles consecutive skips, so a
    # long wedge keeps surfacing instead of going dark — but stop re-alerting
    # once the wedge episode has produced skip_alert_max_alerts re-alert rows
    # or run for skip_alert_max_minutes, so a phase wedged for many cycles
    # doesn't page forever.
    verdict = note_phase_skip(
        stage,
        skip_alert_cycles,
        max_alerts=skip_alert_max_alerts,
        max_duration_seconds=skip_alert_max_minutes * 60.0,
    )
    if verdict == "alert":
        message = (
            f"{stage} stage still wedged after {skip_alert_cycles} consecutive "
            "skipped iterations (watchdog timeout; pass abandoned, engine loop "
            "continuing)"
        )
        log.error(
            "engine_stage_watchdog_skip_realert",
            stage=stage,
            consecutive_skips=skip_alert_cycles,
        )
        _record(message)
    elif verdict.startswith("muted"):
        log.warning(
            "engine_stage_watchdog_skip_muted",
            stage=stage,
            reason=verdict,
            cap_alerts=skip_alert_max_alerts,
            cap_minutes=skip_alert_max_minutes,
        )
    return outcome


def run_engine_phases(
    *,
    settings: Settings,
    iteration: int,
    stop: threading.Event,
    last_nc_run_monotonic: float,
    system_state: Any = None,
    alarm_session: Any = None,
    forecast_fn: Callable[[], dict[str, object]] | None = None,
    retention_fn: Callable[[], dict[str, object]] | None = None,
    parity_fn: Callable[[], dict[str, object]] | None = None,
    nightcrawler_fn: Callable[[], dict[str, object]] | None = None,
    data_lake_fn: Callable[[], dict[str, object]] | None = None,
    score_drift_fn: Callable[[], dict[str, object]] | None = None,
) -> tuple[bool, float]:
    """Run the post-scan engine phases for one loop iteration.

    This is the phase wiring that ``main()`` drives each iteration — forecast
    training, retention compaction, parity, night crawler, the data-lake pass,
    and the score-distribution drift probe — each guarded by the watchdog
    timeout. Every phase callable is injectable (defaults to the real pipeline)
    and alarm rows can be written to an injected ``alarm_session`` instead of
    the live DB, so tests can drive the wiring end-to-end with blocking stubs.
    Returns ``(phase_error, last_nc_run_monotonic)``. ``phase_error`` is True
    when any phase (except the informational parity/score-drift pair) failed or
    was abandoned by the watchdog; ``last_nc_run_monotonic`` advances only on a
    completed night-crawler pass.
    """
    from engine.state import engine_state
    from forecast.engine import maybe_run_forecast
    from ops.parity import maybe_run_parity
    from ops.retention import maybe_run_retention
    from ops.score_drift import maybe_run_score_drift

    state = system_state or engine_state
    forecast_fn = forecast_fn or maybe_run_forecast
    retention_fn = retention_fn or maybe_run_retention
    parity_fn = parity_fn or maybe_run_parity
    score_drift_fn = score_drift_fn or maybe_run_score_drift

    if nightcrawler_fn is None:

        def _nightcrawl_default() -> dict[str, object]:
            from crawlers.pipeline import run_nightcrawler_pipeline
            from storage.database import SessionLocal

            with SessionLocal() as session:
                result = run_nightcrawler_pipeline(session, stop=stop)
                session.commit()
                return result

        nightcrawler_fn = _nightcrawl_default
    if data_lake_fn is None:

        def _data_lake_default() -> dict[str, object]:
            from data_lake.manager import run_data_lake_pass
            from storage.database import SessionLocal

            with SessionLocal() as session:
                result = run_data_lake_pass(session, stop=stop)
                session.commit()
                return result

        data_lake_fn = _data_lake_default

    phase_error = False

    # ── Forecast training ────────────────────────────────────────────────────
    try:
        state.mark_forecasting()
        forecast = _run_watchdog_phase(
            stage="forecast",
            component="forecast",
            timeout_seconds=settings.forecast_timeout_seconds,
            skip_alert_cycles=settings.skip_alert_cycles,
            skip_alert_max_alerts=settings.skip_alert_max_alerts,
            skip_alert_max_minutes=settings.skip_alert_max_minutes,
            fn=forecast_fn,
            session=alarm_session,
            stop=stop,
        )
        if forecast is None:  # shutdown requested mid-phase (M6)
            return True, last_nc_run_monotonic
        if forecast.timed_out:
            state.mark_error("forecast: watchdog timeout")
            phase_error = True
        elif forecast.skipped:
            log.info("engine_phase_skipped_still_wedged", stage="forecast")
        elif forecast.result and forecast.result.get("status") != "skipped":
            log.info("engine_forecast_training_complete", result=forecast.result)
    except Exception as exc:  # noqa: BLE001 - forecast failure must not kill the engine
        log.exception("engine_forecast_failed", iteration=iteration, error=redact_url(str(exc)))
        state.mark_error(f"forecast: {redact_url(str(exc))}")
        phase_error = True

    # ── Retention compaction + pruning ───────────────────────────────────────
    try:
        state.mark_retention()
        retention = _run_watchdog_phase(
            stage="retention",
            component="lake",
            timeout_seconds=settings.retention_timeout_seconds,
            skip_alert_cycles=settings.skip_alert_cycles,
            skip_alert_max_alerts=settings.skip_alert_max_alerts,
            skip_alert_max_minutes=settings.skip_alert_max_minutes,
            fn=retention_fn,
            session=alarm_session,
            stop=stop,
        )
        if retention is None:  # shutdown requested mid-phase (M6)
            return True, last_nc_run_monotonic
        if retention.timed_out:
            state.mark_error("retention: watchdog timeout")
            phase_error = True
        elif retention.skipped:
            log.info("engine_phase_skipped_still_wedged", stage="retention")
        elif retention.result and not retention.result.get("skipped"):
            log.info("engine_retention_complete", result=retention.result)
    except Exception as exc:  # noqa: BLE001 - retention failure must not kill the engine
        log.exception("engine_retention_failed", iteration=iteration, error=str(exc))
        state.mark_error(f"retention: {exc}")
        phase_error = True

    # ── Lake-vs-SQL parity CI ────────────────────────────────────────────────
    try:
        parity = _run_watchdog_phase(
            stage="parity",
            component="parity",
            timeout_seconds=settings.parity_timeout_seconds,
            skip_alert_cycles=settings.skip_alert_cycles,
            skip_alert_max_alerts=settings.skip_alert_max_alerts,
            skip_alert_max_minutes=settings.skip_alert_max_minutes,
            fn=parity_fn,
            session=alarm_session,
            stop=stop,
        )
        if parity is None:  # shutdown requested mid-phase (M6)
            return True, last_nc_run_monotonic
        if parity.skipped:
            log.info("engine_phase_skipped_still_wedged", stage="parity")
        elif parity.result and not parity.result.get("skipped"):
            log.info("engine_parity_complete", result=parity.result)
    except Exception as exc:  # noqa: BLE001 - parity failure must not kill the engine
        log.exception("engine_parity_failed", iteration=iteration, error=str(exc))

    # ── Night Crawler pass (interval-gated) ─────────────────────────────────
    try:
        if settings.nightcrawler_enabled and not stop.is_set():
            nc_interval_sec = settings.nightcrawler_interval_minutes * 60
            now_mono = time.monotonic()
            # ``0.0`` is the "never run" sentinel. ``monotonic()`` is host uptime,
            # so comparing uptime against a zero start would silently skip the
            # first crawler pass on any host or container that booted less than
            # one interval ago (fresh CI runners boot in well under 30 minutes).
            if (
                last_nc_run_monotonic <= 0.0
                or (now_mono - last_nc_run_monotonic) >= nc_interval_sec
            ):
                nc_result = _run_watchdog_phase(
                    stage="nightcrawler",
                    component="nightcrawler",
                    timeout_seconds=settings.nightcrawler_timeout_seconds,
                    skip_alert_cycles=settings.skip_alert_cycles,
                    skip_alert_max_alerts=settings.skip_alert_max_alerts,
                    skip_alert_max_minutes=settings.skip_alert_max_minutes,
                    fn=nightcrawler_fn,
                    session=alarm_session,
                    stop=stop,
                )
                if nc_result is None:  # shutdown requested mid-phase (M6)
                    return True, last_nc_run_monotonic
                if nc_result.timed_out:
                    state.mark_error("nightcrawler: watchdog timeout")
                    phase_error = True
                elif nc_result.skipped:
                    log.info("engine_phase_skipped_still_wedged", stage="nightcrawler")
                else:
                    last_nc_run_monotonic = now_mono
                    log.info(
                        "engine_nightcrawler_complete",
                        iteration=iteration,
                        result=nc_result.result,
                    )
    except Exception as exc:  # noqa: BLE001
        log.exception("engine_nightcrawler_failed", iteration=iteration, error=redact_url(str(exc)))
        state.mark_error(f"nightcrawler: {redact_url(str(exc))}")
        phase_error = True

    # ── Data lake pass ───────────────────────────────────────────────────────
    try:
        if settings.data_lake_enabled:
            dl_result = _run_watchdog_phase(
                stage="data_lake",
                component="data_lake",
                timeout_seconds=settings.data_lake_timeout_seconds,
                skip_alert_cycles=settings.skip_alert_cycles,
                skip_alert_max_alerts=settings.skip_alert_max_alerts,
                skip_alert_max_minutes=settings.skip_alert_max_minutes,
                fn=data_lake_fn,
                session=alarm_session,
                stop=stop,
            )
            if dl_result is None:  # shutdown requested mid-phase (M6)
                return True, last_nc_run_monotonic
            if dl_result.timed_out:
                state.mark_error("data_lake: watchdog timeout")
                phase_error = True
            elif dl_result.skipped:
                log.info("engine_phase_skipped_still_wedged", stage="data_lake")
            else:
                log.info(
                    "engine_data_lake_complete",
                    iteration=iteration,
                    result=dl_result.result,
                )
    except Exception as exc:  # noqa: BLE001 - data lake failure must not kill the engine
        log.exception("engine_data_lake_failed", iteration=iteration, error=redact_url(str(exc)))
        state.mark_error(f"data_lake: {redact_url(str(exc))}")
        phase_error = True

    # ── Score-distribution drift probe (informational, like parity) ──────────
    try:
        if settings.score_drift_enabled:
            drift = _run_watchdog_phase(
                stage="score_drift",
                component="score_drift",
                timeout_seconds=settings.score_drift_timeout_seconds,
                skip_alert_cycles=settings.skip_alert_cycles,
                skip_alert_max_alerts=settings.skip_alert_max_alerts,
                skip_alert_max_minutes=settings.skip_alert_max_minutes,
                fn=score_drift_fn,
                session=alarm_session,
                stop=stop,
            )
            if drift is None:  # shutdown requested mid-phase (M6)
                return True, last_nc_run_monotonic
            if drift.skipped:
                log.info("engine_phase_skipped_still_wedged", stage="score_drift")
            elif drift.result and not drift.result.get("skipped"):
                log.info("engine_score_drift_complete", result=drift.result)
    except Exception as exc:  # noqa: BLE001 - drift failure must not kill the engine
        log.exception("engine_score_drift_failed", iteration=iteration, error=str(exc))

    return phase_error, last_nc_run_monotonic


def _record_scan_failure(
    exc: Exception,
    *,
    iteration: int,
    engine_state: Any,
    watchdog_state: Any,
) -> None:
    """Log and record one failed scan without leaking credentials from its URL."""
    from ops.watchdog import on_scan_failure

    safe_error = redact_url(str(exc))
    log.exception("engine_scan_failed", iteration=iteration, error=safe_error)
    engine_state.mark_error(safe_error)
    on_scan_failure(watchdog_state)


def main() -> None:
    from common.config import ensure_api_token, get_settings
    from common.network import validate_network_exposure
    from storage.database import acquire_sqlite_writer_lock

    # Provision ENGINE_API_TOKEN on first run, before settings are cached.
    ensure_api_token(Path(__file__).resolve().parents[1] / ".env")
    settings = get_settings()
    validate_network_exposure(settings)

    # Single-writer guard: fail fast at boot if another engine process already
    # owns the SQLite file, rather than contending for SQLite's single write
    # lock and wedging the loop on "database is locked".
    _db_lock: int | None = None
    try:
        _db_lock = acquire_sqlite_writer_lock(settings)
    except RuntimeError as exc:  # noqa: BLE001
        log.critical("engine_sqlite_writer_conflict", error=str(exc))
        print(str(exc))
        raise SystemExit(1) from None

    _bootstrap()

    # --- Write serialization queue -------------------------------------------
    # One dedicated writer thread owns all serialized DB write transactions, so
    # the worker loop, the REST API thread, and background probes never contend
    # for SQLite's single write lock (the "database is locked" wedge the
    # watchdog used to paper over with restarts). Readers keep using their own
    # sessions — WAL mode allows concurrent readers alongside the writer.
    from storage.write_queue import start_write_queue, stop_write_queue

    start_write_queue()

    stop = threading.Event()
    # Assigned after the API/UI start; the handler reads the current values so a
    # second signal can kill the UI group even if the graceful epilogue is stuck.
    ui: subprocess.Popen[bytes] | None = None
    ui_pgid: int | None = None
    # Staged shutdown tracing + one absolute deadline armed by the first signal.
    shutdown_step = "main_loop"
    step_started = time.monotonic()
    shutdown_complete = threading.Event()

    def _force_shutdown() -> None:
        log.error(
            "engine_shutdown_hard_timeout",
            step=shutdown_step,
            timeout_seconds=SHUTDOWN_HARD_TIMEOUT_SECONDS,
        )
        _kill_ui_group(ui, ui_pgid)
        os._exit(130)

    def _shutdown_watchdog() -> None:
        # Wait for the first stop signal, then give the graceful epilogue the
        # same 30s cap the old per-signal Timer provided. Creating that Timer
        # inside a signal handler allocated a new thread from signal context,
        # which can deadlock the interpreter; this thread is created once here.
        stop.wait()
        if shutdown_complete.wait(SHUTDOWN_HARD_TIMEOUT_SECONDS):
            return
        _force_shutdown()

    def _handle_stop(signum: int, _frame: object) -> None:
        if stop.is_set():
            # Second signal: the graceful path is already running and something
            # in it is wedged. Never require SIGKILL from the operator.
            log.warning("engine_force_exit_second_signal", signal=signum)
            _kill_ui_group(ui, ui_pgid)
            os._exit(130)
        log.info("engine_shutdown_signal", signal=signum)
        stop.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)
    # Windows: Ctrl+Break is the console event that can target this process
    # group alone (Ctrl+C broadcasts to every process sharing the console,
    # and Popen.send_signal rejects SIGINT), so route SIGBREAK through the
    # same graceful stop.
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signal.signal(sigbreak, _handle_stop)

    # One watchdog for the process lifetime, not one Timer per signal. It exits
    # as soon as the graceful epilogue sets shutdown_complete.
    threading.Thread(
        target=_shutdown_watchdog,
        name="engine-shutdown-watchdog",
        daemon=True,
    ).start()

    # --- REST API in a daemon thread -----------------------------------------
    # Fail fast if the API port is already owned by another process: silently
    # continuing is what originally let a second engine keep running, contending
    # for the DB write lock and wedging the loop.
    if _port_in_use(settings.api_host, settings.api_port):
        log.critical(
            "engine_api_port_in_use",
            host=settings.api_host,
            port=settings.api_port,
        )
        print(
            f"\nERROR: port {settings.api_port} is already in use — another "
            "engine (or a stale server) is likely running against the same DB. "
            "Refusing to start to avoid wedging the loop with a second writer.\n"
        )
        raise SystemExit(1) from None

    import uvicorn

    api_server = uvicorn.Server(
        uvicorn.Config(
            "api.main:app",
            host=settings.api_host,
            port=settings.api_port,
            log_level="info",
        )
    )
    api_thread = threading.Thread(target=api_server.run, name="engine-api", daemon=True)
    api_thread.start()
    if not _wait_for_api(api_server, stop):
        log.warning("engine_api_not_started", port=settings.api_port)
        raise SystemExit(
            f"API server failed to bind port {settings.api_port} "
            "(another engine may already be running on it)."
        ) from None

    # --- Streamlit GUI as a supervised subprocess -----------------------------
    ui_path = Path(__file__).resolve().parents[1] / "ui" / "app.py"
    ui = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ui_path),
            "--server.port",
            str(settings.ui_port),
            "--server.address",
            settings.ui_host,
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        env={**os.environ, "API_BASE_URL": settings.api_base_url},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # Own process group: Streamlit spawns children, and terminating only the
        # parent left them holding the UI port after the engine exited.
        start_new_session=True,
    )
    ui_pgid = _ui_process_group_id(ui.pid)

    print(
        "\nSerpent Circle engine is up.\n"
        f"  API : http://localhost:{settings.api_port}/health\n"
        f"  GUI : http://localhost:{settings.ui_port}\n"
        "  Ctrl+C to stop.\n"
    )

    # --- Ingestion worker loop in the main thread -----------------------------
    from engine.state import engine_state
    from ingestion.service import backoff_sleep_seconds
    from ingestion.source_clients import ensure_background_probe
    from ingestion.worker import run_once
    from ops.watchdog import (
        WatchdogState,
        on_scan_success,
        run_watchdog,
    )
    from storage.database import SessionLocal

    engine_state.started_at = time.monotonic()
    engine_state.scan_interval_seconds = settings.scan_interval_seconds
    ensure_background_probe()
    iteration = 0
    _last_nc_run_monotonic: float = 0.0  # monotonic timestamp of last NC run
    _watchdog_state = WatchdogState()
    try:
        while not stop.is_set():
            iteration += 1
            try:
                engine_state.mark_scanning(
                    iteration=iteration, message=f"Scan iteration {iteration}"
                )
                # Passing the shutdown event lets SIGINT/SIGTERM cut a scan
                # short at a stage boundary instead of waiting out a full pass.
                result = run_once(stop=stop)
                engine_state.mark_scan_result(result)
                log.info("engine_scan_complete", iteration=iteration, result=result)
            except Exception as exc:  # noqa: BLE001 - individual scan failure must not kill the engine
                _record_scan_failure(
                    exc,
                    iteration=iteration,
                    engine_state=engine_state,
                    watchdog_state=_watchdog_state,
                )
            else:
                on_scan_success(_watchdog_state)

            # ── Watchdog: WAL checkpoint, VACUUM, disk, failure tracking ──
            # Runs every iteration regardless of scan outcome.
            try:
                with SessionLocal() as wd_session:
                    wd_result = run_watchdog(wd_session, _watchdog_state)
                    wd_session.commit()
                    if wd_result.get("degraded"):
                        log.warning("watchdog_degraded", result=wd_result)
            except Exception as exc:  # noqa: BLE001
                log.debug("watchdog_failed", error=str(exc))
            # ── Post-scan engine phases (each watchdog-guarded) ───────────────
            phase_error, _last_nc_run_monotonic = run_engine_phases(
                settings=settings,
                iteration=iteration,
                stop=stop,
                last_nc_run_monotonic=_last_nc_run_monotonic,
            )
            if not phase_error:
                engine_state.mark_completed()
            stop.wait(backoff_sleep_seconds(iteration, settings.scan_interval_seconds))
    finally:
        log.info("engine_shutting_down")
        shutdown_step = "ui"
        step_started = time.monotonic()

        def _next_step(step: str) -> None:
            nonlocal shutdown_step, step_started
            log.info(
                "engine_shutdown_step",
                step=shutdown_step,
                elapsed_ms=round((time.monotonic() - step_started) * 1000, 1),
            )
            shutdown_step = step
            step_started = time.monotonic()

        # Always signal the captured group, not just a live leader: a Streamlit
        # worker can outlive the launcher and keep the UI port bound. Do this
        # first so a later stuck close cannot keep port 8501 alive.
        if ui is not None:
            _terminate_ui(ui, ui_pgid)
        _next_step("nightcrawler_close")
        # Clean up Night Crawler HTTP clients
        try:
            from crawlers.orchestrator import close_nightcrawler_orchestrator

            close_nightcrawler_orchestrator()
        except Exception:
            pass
        _next_step("llm_close")
        # Clean up LLM HTTP client
        try:
            from llm.engine import llm_engine

            llm_engine.close()
        except Exception:
            pass
        _next_step("api_stop")
        api_server.should_exit = True
        api_thread.join(timeout=10)
        _next_step("write_queue_drain")
        # Drain the write queue: every submitted write commits before exit, so
        # shutdown loses no point-in-time evidence.
        try:
            # Bounded drain: a wedged writer thread must not keep the process up
            # forever; stop() returns False when the timeout expires.
            if not stop_write_queue(timeout=WRITE_QUEUE_DRAIN_TIMEOUT_SECONDS):
                log.warning(
                    "engine_write_queue_drain_timeout",
                    timeout_seconds=WRITE_QUEUE_DRAIN_TIMEOUT_SECONDS,
                )
        except Exception:  # noqa: BLE001 - never fail shutdown on queue drain.
            log.exception("engine_write_queue_stop_failed")
        _next_step("done")
        log.info("engine_stopped")
        # Releases the startup watchdog instead of cancelling a per-signal Timer.
        shutdown_complete.set()


if __name__ == "__main__":
    main()
