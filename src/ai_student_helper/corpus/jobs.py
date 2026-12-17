import asyncio

from dagster import OpExecutionContext, job, op

from ai_student_helper.config import get_settings
from ai_student_helper.corpus.assets import CorpusBuildResult, run_corpus_build_from_settings


@op(name="build_corpus_snapshot")
def build_corpus_snapshot(context: OpExecutionContext) -> dict[str, object]:
    """Запустить сборку, валидацию и публикацию снимка корпуса."""

    result: CorpusBuildResult = asyncio.run(
        run_corpus_build_from_settings(
            get_settings(),
            dagster_run_id=context.run_id,
        )
    )
    metadata = {
        "corpus_snapshot_id": (
            str(result.corpus_snapshot_id) if result.corpus_snapshot_id else None
        ),
        "status": result.status,
        "published": result.published,
        "no_changes": result.no_changes,
    }
    context.add_output_metadata(metadata)
    return metadata


@job(name="corpus_build")
def corpus_build_job() -> None:
    """Последовательный job сборки снимка корпуса."""

    build_corpus_snapshot()
