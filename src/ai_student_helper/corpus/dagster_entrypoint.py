import os
import sys

from ai_student_helper.config import Settings, get_settings
from ai_student_helper.logging import configure_logging
from ai_student_helper.metrics import start_metrics_server


def _prepare_metrics(settings: Settings, service: str) -> None:
    configure_logging(service, settings.log_level)
    multiprocess_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiprocess_dir:
        os.makedirs(multiprocess_dir, exist_ok=True)
    start_metrics_server(settings.dagster_metrics_port, settings.metrics_host)


def run_webserver_with_metrics() -> None:
    """Запустить dagster-webserver с HTTP-эндпоинтом /metrics."""

    settings = get_settings()
    _prepare_metrics(settings, "dagster-webserver")
    sys.argv = ["dagster-webserver", *sys.argv[1:]]
    from dagster_webserver.cli import main

    main()


def run_daemon_with_metrics() -> None:
    """Запустить dagster-daemon с HTTP-эндпоинтом /metrics."""

    settings = get_settings()
    _prepare_metrics(settings, "dagster-daemon")
    sys.argv = ["dagster-daemon", *sys.argv[1:]]
    from dagster._daemon.cli import main

    main()
