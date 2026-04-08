from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from backend.app.services.image_service import get_content_type, resolve_image_path


router = APIRouter()


@router.get("/{resource_type}/{item_id}")
def get_asset(resource_type: str, item_id: str):
    try:
        image_path = resolve_image_path(resource_type, item_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    if not image_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image asset was not found.",
        )

    return FileResponse(image_path, media_type=get_content_type(image_path))

