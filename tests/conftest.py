from pathlib import Path

import pytest

from verigraph.config import Settings
from verigraph.services import Services


@pytest.fixture(scope="session")
def services(tmp_path_factory: pytest.TempPathFactory):
    root = Path(__file__).parents[1]
    temp = tmp_path_factory.mktemp("verigraph")
    settings = Settings(
        data_dir=temp / "data",
        database_path=temp / "test.db",
        documents_dir=root / "data" / "documents",
    )
    instance = Services(settings)
    instance.ingestion.ingest_directory(settings.documents_dir)
    yield instance
    instance.close()
