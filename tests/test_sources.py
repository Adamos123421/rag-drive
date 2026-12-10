import json

import pytest

from rag_drive.sources import LocalFolderSource, _load_key

KEY = {"type": "service_account", "client_email": "x@y.iam.gserviceaccount.com"}


def test_key_from_env_json_wins_over_the_file(tmp_path):
    key_file = tmp_path / "key.json"
    key_file.write_text(json.dumps({**KEY, "client_email": "file@y"}))

    assert _load_key(key_file, json.dumps(KEY))["client_email"] == KEY["client_email"]


def test_key_from_file(tmp_path):
    key_file = tmp_path / "key.json"
    key_file.write_text(json.dumps(KEY))

    assert _load_key(key_file, None) == KEY


def test_invalid_json_error_does_not_leak_the_value(tmp_path):
    with pytest.raises(ValueError) as error:
        _load_key(tmp_path / "missing.json", '{"private_key": "SECRET-VALUE"')
    assert "SECRET-VALUE" not in str(error.value)


def test_missing_key_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="GOOGLE_SERVICE_ACCOUNT_JSON"):
        _load_key(tmp_path / "missing.json", None)


def test_non_service_account_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match="service_account"):
        _load_key(tmp_path / "missing.json", json.dumps({"type": "authorized_user"}))


def test_local_source_lists_pdfs_with_a_content_checksum(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"one")
    (tmp_path / "B.PDF").write_bytes(b"two")
    (tmp_path / "notes.txt").write_text("ignored")
    source = LocalFolderSource(tmp_path)

    files = {f.name: f for f in source.list_pdfs()}
    assert set(files) == {"a.pdf", "B.PDF"}
    assert source.download(files["a.pdf"].file_id) == b"one"
    (tmp_path / "a.pdf").write_bytes(b"changed")
    assert {f.name: f for f in source.list_pdfs()}["a.pdf"].checksum != files["a.pdf"].checksum
