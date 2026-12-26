from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.io_images import load_image_base64, load_pages_base64
from app.pipeline import DigitizationPipeline, SnippetPipeline
from app.schemas import DigitizeRequest, SnippetRequest

app = FastAPI(title="translator_ocr", version="0.1.0")
snippet_pipe = SnippetPipeline()
digitize_pipe = DigitizationPipeline()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "translator_ocr"}


@app.post("/snippet")
def run_snippet(body: SnippetRequest) -> dict:
    try:
        page = load_image_base64(body.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать image: {exc}") from exc
    result = snippet_pipe.run(page, language=body.options.language)
    return result.model_dump()


@app.post("/digitize")
def run_digitize(body: DigitizeRequest) -> dict:
    if body.input_type != "document":
        raise HTTPException(status_code=400, detail="Поддерживается input_type=document")
    try:
        pages = load_pages_base64(body.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать pages: {exc}") from exc
    doc = digitize_pipe.run(pages, source_lang=body.options.source_lang)
    return digitize_pipe.to_api_response(doc, request_id=str(uuid4()))