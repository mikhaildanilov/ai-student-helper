import asyncio

from dagster import Definitions, asset

from ai_student_helper.config import get_settings
from ai_student_helper.corpus.assets import CorpusBuildResult, run_corpus_build_from_settings


@asset(name="corpus_build")
def corpus_build_asset(context) -> None:
    """Запустить сборку, валидацию и публикацию корпуса."""

    result: CorpusBuildResult = asyncio.run(
        run_corpus_build_from_settings(
            get_settings(),
            dagster_run_id=context.run_id,
        )
    )
    context.add_output_metadata(
        {
            "corpus_version_id": (
                str(result.corpus_version_id) if result.corpus_version_id else None
            ),
            "status": result.status,
            "published": result.published,
            "no_changes": result.no_changes,
        }
    )


defs = Definitions(assets=[corpus_build_asset])


def main() -> None:
    """Точка входа Dagster-контура."""

    raise SystemExit("Запустите Dagster CLI с модулем ai_student_helper.corpus.definitions")
