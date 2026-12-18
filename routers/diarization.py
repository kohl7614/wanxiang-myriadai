import asyncio
import logging

from fastapi import UploadFile, File, APIRouter, HTTPException
from routers._audio_helpers import save_and_convert, cleanup
from services.diarization_service import diarization_service

logger = logging.getLogger("router.diarization")
router = APIRouter(prefix="/diarization", tags=["说话人分割"])


@router.post("/analyze")
async def analyze_speakers(file: UploadFile = File(...)):
    save_path = await save_and_convert(file, "diarize")
    try:
        segments = await asyncio.to_thread(diarization_service.diarize, save_path)
        return {
            "code": 200,
            "message": "说话人分割成功",
            "data": {"segments": segments},
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("说话人分割失败 %s", e)
        raise HTTPException(500, "说话人分割服务内部错误，请稍后重试")
    finally:
        cleanup(save_path)
