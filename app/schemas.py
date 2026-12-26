from pydantic import BaseModel, Field


class SnippetOptions(BaseModel):
    language: str = Field(
        default="auto",
        description="ru | en | auto — auto выбирает модель по содержимому страницы",
    )


class SnippetRequest(BaseModel):
    image: str = Field(..., description="Base64 PNG/JPEG")
    options: SnippetOptions = Field(default_factory=SnippetOptions)


class DigitizeOptions(BaseModel):
    source_lang: str = Field(default="auto", description="ru | en | auto (по страницам)")
    target_lang: str = "en"
    output: list[str] = Field(default_factory=lambda: ["latex", "json"])
    translate: bool = False


class DigitizeRequest(BaseModel):
    input_type: str = "document"
    pages: list[str] = Field(..., min_length=1)
    options: DigitizeOptions = Field(default_factory=DigitizeOptions)