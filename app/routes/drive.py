from fastapi import APIRouter, HTTPException, Query, Response, UploadFile
from googleapiclient.errors import HttpError
from pydantic import BaseModel, ConfigDict, Field

from app.services import drive

router = APIRouter(prefix="/drive", tags=["drive"])


class DriveFile(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: str
    name: str
    mime_type: str = Field(alias="mimeType")
    size: int | None = Field(default=None, alias="size")
    created_time: str | None = Field(default=None, alias="createdTime")
    modified_time: str | None = Field(default=None, alias="modifiedTime")
    web_view_link: str | None = Field(default=None, alias="webViewLink")


class DriveFileList(BaseModel):
    files: list[DriveFile]
    next_page_token: str | None = None


def _raise_for_drive_error(error: HttpError) -> None:
    first = error.error_details[0] if error.error_details else {}
    message = first.get("message", "") if isinstance(first, dict) else str(first)
    if error.status_code == 404:
        raise HTTPException(status_code=404, detail="File or folder not found in Google Drive")
    if error.status_code == 403:
        raise HTTPException(
            status_code=403,
            detail=message or "Service account does not have access to this file or folder",
        )
    raise HTTPException(status_code=502, detail=f"Google Drive API error: {message or error.reason}")


@router.get("/files", response_model=DriveFileList)
def list_files(
    folder_id: str | None = Query(default=None, description="Drive folder to list; defaults to GDRIVE_FOLDER_ID"),
    page_size: int = Query(default=50, ge=1, le=1000),
    page_token: str | None = Query(default=None, description="Token from a previous page"),
    mime_type: str | None = Query(default=None, examples=["application/pdf"]),
) -> DriveFileList:
    try:
        result = drive.list_files(
            folder_id=folder_id,
            page_size=page_size,
            page_token=page_token,
            mime_type=mime_type,
        )
    except HttpError as error:
        _raise_for_drive_error(error)
    return DriveFileList(
        files=[DriveFile.model_validate(f) for f in result.get("files", [])],
        next_page_token=result.get("nextPageToken"),
    )


@router.post("/files", response_model=DriveFile, status_code=201)
def upload_file(
    file: UploadFile,
    folder_id: str | None = Query(default=None, description="Destination folder; defaults to GDRIVE_FOLDER_ID"),
) -> DriveFile:
    filename = file.filename or "upload.pdf"
    is_pdf = file.content_type == "application/pdf" or filename.lower().endswith(".pdf")
    if not is_pdf:
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are accepted (content type must be application/pdf)",
        )

    content = file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        metadata = drive.upload_file(
            content=content,
            filename=filename,
            mime_type="application/pdf",
            folder_id=folder_id,
        )
    except HttpError as error:
        _raise_for_drive_error(error)
    return DriveFile.model_validate(metadata)


@router.get("/files/{file_id}", response_model=DriveFile)
def get_file(file_id: str) -> DriveFile:
    try:
        metadata = drive.get_file_metadata(file_id)
    except HttpError as error:
        _raise_for_drive_error(error)
    return DriveFile.model_validate(metadata)


@router.get("/files/{file_id}/download")
def download_file(file_id: str) -> Response:
    try:
        content, metadata = drive.download_file(file_id)
    except HttpError as error:
        _raise_for_drive_error(error)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return Response(
        content=content,
        media_type=metadata.get("mimeType", "application/octet-stream"),
        headers={"Content-Disposition": f'attachment; filename="{metadata.get("name", file_id)}"'},
    )
