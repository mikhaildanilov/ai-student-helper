from dagster import Definitions, ScheduleDefinition

from ai_student_helper.corpus.jobs import corpus_build_job

corpus_build_schedule = ScheduleDefinition(
    name="corpus_build_schedule",
    job=corpus_build_job,
    cron_schedule="0 * * * *",
)

defs = Definitions(
    jobs=[corpus_build_job],
    schedules=[corpus_build_schedule],
)


def main() -> None:
    """Точка входа Dagster-контура."""

    raise SystemExit("Запустите Dagster CLI с модулем ai_student_helper.corpus.definitions")
