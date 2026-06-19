"""Unit tests for the dataset loader service."""

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.services.dataset_loader_service import DatasetLoaderService


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures" / "data"


@pytest.fixture
def loader_settings(fixtures_dir: Path) -> Settings:
    return Settings(
        dataset_dir=fixtures_dir,
        claims_filename="claims.csv",
        sample_claims_filename="sample_claims.csv",
        output_filename="output.csv",
        user_history_filename="user_history.csv",
        evidence_requirements_filename="evidence_requirements.csv",
    )


@pytest.fixture
def loader(loader_settings: Settings) -> DatasetLoaderService:
    return DatasetLoaderService(settings=loader_settings)


def test_load_claims(loader: DatasetLoaderService, fixtures_dir: Path):
    result = loader.load_claims()

    assert result.found is True
    assert result.loaded is True
    assert result.path is not None
    assert result.path.resolve() == (fixtures_dir / "claims.csv").resolve()
    assert result.count == 2
    assert result.records[0].user_id == "CLM-001"
    assert result.records[0].image_paths == ["damage_001.jpg", "damage_002.jpg"]
    assert result.records[0].claim_object == "car"


def test_load_sample_claims(loader: DatasetLoaderService):
    result = loader.load_sample_claims()

    assert result.loaded is True
    assert result.count == 2
    assert result.records[0].claim_status == "supported"
    assert result.records[0].severity == "medium"
    assert result.records[0].image_paths == ["sample_001.jpg"]


def test_load_output(loader: DatasetLoaderService):
    result = loader.load_output()

    assert result.loaded is True
    assert result.count == 2


def test_load_user_history(loader: DatasetLoaderService, fixtures_dir: Path):
    result = loader.load_user_history()

    assert result.found is True
    assert result.loaded is True
    assert result.path is not None
    assert result.path.resolve() == (fixtures_dir / "user_history.csv").resolve()
    assert result.count == 2
    assert result.records[0].user_id == "USR-001"
    assert result.records[0].past_claim_count == 3
    assert result.records[0].history_flags == "none"


def test_load_evidence_requirements(loader: DatasetLoaderService, fixtures_dir: Path):
    result = loader.load_evidence_requirements()

    assert result.found is True
    assert result.loaded is True
    assert result.path is not None
    assert result.path.resolve() == (fixtures_dir / "evidence_requirements.csv").resolve()
    assert result.count == 5
    assert result.records[0].requirement_id == "REQ_CAR_BODY"
    assert result.records[0].claim_object == "car"
    assert result.records[0].applies_to == "body panel dent or scratch"


def test_load_all(loader: DatasetLoaderService):
    bundle = loader.load_all()

    assert bundle.required_found is True
    assert bundle.claims.count == 2
    assert bundle.sample_claims.count == 2
    assert bundle.output.count == 2
    assert bundle.user_history.count == 2
    assert bundle.evidence_requirements.count == 5


def test_missing_file_raises(tmp_path: Path):
    settings = Settings(
        dataset_dir=tmp_path,
        claims_filename="missing.csv",
    )
    service = DatasetLoaderService(settings=settings)

    with pytest.raises(FileNotFoundError, match="not found"):
        service.load_all()


def test_missing_user_history_raises(tmp_path: Path):
    """load_all raises when user_history.csv is absent."""
    (tmp_path / "claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-001,img.jpg,Claim,car\n"
    )
    (tmp_path / "sample_claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object,evidence_standard_met,"
        "evidence_standard_met_reason,risk_flags,issue_type,object_part,"
        "claim_status,claim_status_justification,supporting_image_ids,"
        "valid_image,severity\n"
        "USR-001,img.jpg,Claim,car,true,,none,,bumper,supported,,img.jpg,true,low\n"
    )
    (tmp_path / "output.csv").write_text(
        "user_id,evidence_standard_met,evidence_standard_met_reason,"
        "risk_flags,issue_type,object_part,claim_status,"
        "claim_status_justification,supporting_image_ids,valid_image,severity\n"
        "USR-001,,,,,,,,,,\n"
    )
    (tmp_path / "evidence_requirements.csv").write_text(
        "requirement_id,claim_object,applies_to,minimum_image_evidence\n"
        "REQ_CAR,car,body,visible panel\n"
    )
    # user_history.csv intentionally omitted

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)

    with pytest.raises(FileNotFoundError, match="user_history"):
        service.load_all()


def test_missing_evidence_requirements_raises(tmp_path: Path):
    """load_all raises when evidence_requirements.csv is absent."""
    (tmp_path / "claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-001,img.jpg,Claim,car\n"
    )
    (tmp_path / "sample_claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object,evidence_standard_met,"
        "evidence_standard_met_reason,risk_flags,issue_type,object_part,"
        "claim_status,claim_status_justification,supporting_image_ids,"
        "valid_image,severity\n"
        "USR-001,img.jpg,Claim,car,true,,none,,bumper,supported,,img.jpg,true,low\n"
    )
    (tmp_path / "output.csv").write_text(
        "user_id,evidence_standard_met,evidence_standard_met_reason,"
        "risk_flags,issue_type,object_part,claim_status,"
        "claim_status_justification,supporting_image_ids,valid_image,severity\n"
        "USR-001,,,,,,,,,,\n"
    )
    (tmp_path / "user_history.csv").write_text(
        "user_id,past_claim_count,accept_claim,manual_review_claim,"
        "rejected_claim,last_90_days_claim_count,history_flags,history_summary\n"
        "USR-001,0,0,0,0,0,none,New user\n"
    )
    # evidence_requirements.csv intentionally omitted

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)

    with pytest.raises(FileNotFoundError, match="evidence_requirements"):
        service.load_all()


def test_empty_file_returns_no_records(tmp_path: Path):
    empty_file = tmp_path / "claims.csv"
    empty_file.write_text("user_id,image_paths,user_claim,claim_object\n")

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)
    result = service.load_claims()

    assert result.found is True
    assert result.loaded is True
    assert result.records == []


def test_invalid_rows_are_skipped(tmp_path: Path):
    csv_path = tmp_path / "claims.csv"
    csv_path.write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-OK,photo.jpg;photo2.jpg,Valid claim,car\n"
        "USR-BAD,,,\n"
    )

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)
    result = service.load_claims()

    assert result.loaded is True
    assert result.count == 1
    assert result.skipped_rows == 1
    assert result.records[0].user_id == "USR-OK"


def test_custom_filenames_via_settings(tmp_path: Path):
    custom_name = "custom_claims.csv"
    (tmp_path / custom_name).write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-CUSTOM,img.jpg,Custom claim,car\n"
    )

    settings = Settings(dataset_dir=tmp_path, claims_filename=custom_name)
    service = DatasetLoaderService(settings=settings)
    result = service.load_claims()

    assert result.loaded is True
    assert result.records[0].user_id == "USR-CUSTOM"


def test_semicolon_delimited_images(tmp_path: Path):
    csv_path = tmp_path / "claims.csv"
    csv_path.write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-001,img_a.jpg;img_b.jpg;img_c.jpg,Multiple images,car\n"
    )

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)
    result = service.load_claims()

    assert result.loaded is True
    assert result.records[0].image_paths == [
        "img_a.jpg",
        "img_b.jpg",
        "img_c.jpg",
    ]


def test_all_five_required_files_present(tmp_path: Path):
    """load_all succeeds when all five files exist."""
    (tmp_path / "claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object\n"
        "USR-001,img.jpg,Claim,car\n"
    )
    (tmp_path / "sample_claims.csv").write_text(
        "user_id,image_paths,user_claim,claim_object,evidence_standard_met,"
        "evidence_standard_met_reason,risk_flags,issue_type,object_part,"
        "claim_status,claim_status_justification,supporting_image_ids,"
        "valid_image,severity\n"
        "USR-001,img.jpg,Claim,car,true,,none,,bumper,supported,,img.jpg,true,low\n"
    )
    (tmp_path / "output.csv").write_text(
        "user_id,evidence_standard_met,evidence_standard_met_reason,"
        "risk_flags,issue_type,object_part,claim_status,"
        "claim_status_justification,supporting_image_ids,valid_image,severity\n"
        "USR-001,,,,,,,,,,\n"
    )
    (tmp_path / "user_history.csv").write_text(
        "user_id,past_claim_count,accept_claim,manual_review_claim,"
        "rejected_claim,last_90_days_claim_count,history_flags,history_summary\n"
        "USR-001,3,2,0,1,1,none,Low-risk user\n"
    )
    (tmp_path / "evidence_requirements.csv").write_text(
        "requirement_id,claim_object,applies_to,minimum_image_evidence\n"
        "REQ_CAR,car,body,visible panel\n"
    )

    settings = Settings(dataset_dir=tmp_path)
    service = DatasetLoaderService(settings=settings)
    bundle = service.load_all()

    assert bundle.required_found is True
    assert bundle.claims.count == 1
    assert bundle.sample_claims.count == 1
    assert bundle.output.count == 1
    assert bundle.user_history.count == 1
    assert bundle.evidence_requirements.count == 1
