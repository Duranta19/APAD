"""Google Drive access via a service account.

The googleapiclient service object wraps httplib2, which is not thread-safe,
so a fresh client is built per call (cheap: discovery is static, no network).
Credentials are loaded once and cached.
"""

import io
import json
import os
from functools import lru_cache
from typing import Any

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

SCOPES = ["https://www.googleapis.com/auth/drive"]

# Service account credentials are read from the environment (the whole JSON
# key as a single var), never from a file on disk.
SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")
DRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID", "")

# Service accounts have no Drive storage quota, so they cannot own uploaded
# files in a My Drive folder. Set this to a Workspace user's email (with
# domain-wide delegation enabled for the service account) to upload as that
# user, or upload into a Shared Drive instead.
IMPERSONATE_SUBJECT = os.getenv("GOOGLE_IMPERSONATE_SUBJECT", "")

FILE_FIELDS = "id, name, mimeType, size, createdTime, modifiedTime, webViewLink"

GOOGLE_NATIVE_PREFIX = "application/vnd.google-apps."


@lru_cache(maxsize=1)
def _credentials() -> service_account.Credentials:
    if not SERVICE_ACCOUNT_JSON:
        raise RuntimeError(
            "GOOGLE_SERVICE_ACCOUNT_JSON is not set; add the service account "
            "key JSON to your .env file."
        )
    info = json.loads(SERVICE_ACCOUNT_JSON)
    credentials = service_account.Credentials.from_service_account_info(
        info, scopes=SCOPES
    )
    if IMPERSONATE_SUBJECT:
        credentials = credentials.with_subject(IMPERSONATE_SUBJECT)
    return credentials


def _drive_client() -> Any:
    return build("drive", "v3", credentials=_credentials(), cache_discovery=False)


def list_files(
    folder_id: str | None = None,
    page_size: int = 50,
    page_token: str | None = None,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """List non-trashed files, optionally scoped to a folder and mime type.

    Returns the raw Drive API response: {"files": [...], "nextPageToken": ...}.
    """
    folder = folder_id or DRIVE_FOLDER_ID
    query = ["trashed = false"]
    if folder:
        query.append(f"'{folder}' in parents")
    if mime_type:
        query.append(f"mimeType = '{mime_type}'")

    return (
        _drive_client()
        .files()
        .list(
            q=" and ".join(query),
            pageSize=page_size,
            pageToken=page_token,
            fields=f"nextPageToken, files({FILE_FIELDS})",
            orderBy="modifiedTime desc",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )


def upload_file(
    content: bytes,
    filename: str,
    mime_type: str = "application/pdf",
    folder_id: str | None = None,
) -> dict[str, Any]:
    """Upload a file to Drive, into the given folder (or GDRIVE_FOLDER_ID).

    Returns the created file's metadata.
    """
    folder = folder_id or DRIVE_FOLDER_ID
    metadata: dict[str, Any] = {"name": filename}
    if folder:
        metadata["parents"] = [folder]

    media = MediaIoBaseUpload(io.BytesIO(content), mimetype=mime_type, resumable=True)
    return (
        _drive_client()
        .files()
        .create(
            body=metadata,
            media_body=media,
            fields=FILE_FIELDS,
            supportsAllDrives=True,
        )
        .execute()
    )


def get_file_metadata(file_id: str) -> dict[str, Any]:
    return (
        _drive_client()
        .files()
        .get(fileId=file_id, fields=FILE_FIELDS, supportsAllDrives=True)
        .execute()
    )


def download_file(file_id: str) -> tuple[bytes, dict[str, Any]]:
    """Download a binary file's content. Returns (content, metadata).

    Google-native files (Docs, Sheets, ...) have no binary content and must be
    exported instead; they are rejected here since the app only handles PDFs.
    """
    metadata = get_file_metadata(file_id)
    if metadata.get("mimeType", "").startswith(GOOGLE_NATIVE_PREFIX):
        raise ValueError(
            f"File '{metadata.get('name')}' is a Google-native document "
            f"({metadata['mimeType']}) and cannot be downloaded directly."
        )

    request = _drive_client().files().get_media(fileId=file_id, supportsAllDrives=True)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buffer.getvalue(), metadata
