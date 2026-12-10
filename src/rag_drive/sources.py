"""Where PDFs come from: a Google Drive folder, or a local folder for development."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .config import Settings, secret


@dataclass(frozen=True)
class RemoteFile:
    file_id: str
    name: str
    checksum: str  # changes whenever the file content changes
    modified_time: str
    link: str | None = None


class PdfSource(Protocol):
    def list_pdfs(self) -> list[RemoteFile]: ...

    def download(self, file_id: str) -> bytes: ...


class DriveSource:
    """PDFs in one Google Drive folder, read with a service account.

    Share the folder with the service account's e-mail address (Viewer is enough).
    """

    SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
    FIELDS = "nextPageToken, files(id, name, md5Checksum, modifiedTime, webViewLink)"

    def __init__(
        self, folder_id: str, credentials_file: Path, credentials_json: str | None = None
    ):
        if not folder_id:
            raise ValueError("DRIVE_FOLDER_ID is empty: set it to the ID of the Drive folder to watch.")
        info = _load_key(credentials_file, credentials_json)
        # Imported here so the local source works without Google libraries configured.
        from google.oauth2 import service_account
        from googleapiclient.discovery import build

        creds = service_account.Credentials.from_service_account_info(info, scopes=self.SCOPES)
        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.folder_id = folder_id

    def list_pdfs(self) -> list[RemoteFile]:
        query = (
            f"'{self.folder_id}' in parents "
            "and mimeType = 'application/pdf' and trashed = false"
        )
        files: list[RemoteFile] = []
        page_token = None
        while True:
            response = (
                self._service.files()
                .list(
                    q=query,
                    fields=self.FIELDS,
                    pageSize=100,
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute()
            )
            for f in response.get("files", []):
                files.append(
                    RemoteFile(
                        file_id=f["id"],
                        name=f["name"],
                        checksum=f.get("md5Checksum") or f["modifiedTime"],
                        modified_time=f["modifiedTime"],
                        link=f.get("webViewLink"),
                    )
                )
            page_token = response.get("nextPageToken")
            if not page_token:
                return files

    def download(self, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload

        request = self._service.files().get_media(fileId=file_id, supportsAllDrives=True)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()


class LocalFolderSource:
    """PDFs in a local folder. Same behaviour as Drive, handy for development and demos."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def list_pdfs(self) -> list[RemoteFile]:
        files = []
        for path in sorted(self.folder.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue
            stat = path.stat()
            files.append(
                RemoteFile(
                    file_id=f"local:{path.name}",
                    name=path.name,
                    checksum=hashlib.md5(path.read_bytes()).hexdigest(),
                    modified_time=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                )
            )
        return files

    def download(self, file_id: str) -> bytes:
        return (self.folder / file_id.removeprefix("local:")).read_bytes()


def _load_key(credentials_file: Path, credentials_json: str | None) -> dict:
    """Service account key from GOOGLE_SERVICE_ACCOUNT_JSON, else from the key file."""
    if credentials_json:
        try:
            info = json.loads(credentials_json)
        except json.JSONDecodeError:
            # Never echo the value: it contains a private key.
            raise ValueError(
                "GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON. Put the whole key on one line, "
                "inside single quotes."
            ) from None
    elif Path(credentials_file).is_file():
        info = json.loads(Path(credentials_file).read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(
            f"No service account key: set GOOGLE_SERVICE_ACCOUNT_JSON or put the key file at "
            f"{credentials_file}. See README.md, section 'Google Drive setup'."
        )
    if not isinstance(info, dict) or info.get("type") != "service_account":
        raise ValueError("The Google key is not a service account key (\"type\" must be \"service_account\").")
    return info


def make_source(settings: Settings) -> PdfSource:
    if settings.source == "local":
        return LocalFolderSource(settings.local_inbox)
    return DriveSource(
        settings.drive_folder_id,
        settings.google_credentials_file,
        secret(settings.google_service_account_json),
    )
