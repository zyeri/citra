from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.requests import Request

from app.schemas.identify import IdentifyResponse
from app.services import pipeline

router = APIRouter()


@router.post("", response_model=IdentifyResponse)
async def identify_card(
    request: Request,
    file: UploadFile = File(..., description="Card image (JPEG/PNG/WebP, max 10MB)"),
    top_k: int = Form(default=5, ge=1, le=20),
    debug: bool = Form(default=False),
) -> IdentifyResponse:
    state = request.app.state.app_state
    max_bytes = state.settings.max_upload_size_mb * 1024 * 1024
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
        raise HTTPException(status_code=415, detail="Unsupported image type")

    image_bytes = await file.read(max_bytes + 1)
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {state.settings.max_upload_size_mb}MB limit",
        )

    try:
        return await pipeline.identify(image_bytes, top_k=top_k, debug=debug, state=state)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
