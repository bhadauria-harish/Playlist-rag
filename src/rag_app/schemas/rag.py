from typing import Literal
from pydantic import BaseModel, Field


class StrategyChoice(BaseModel):
    strategy: Literal[
        "rag_fusion",
        "decomposition",
        "step_back",
        "hyde",
        "direct",
        "out_of_scope",
        "unsafe",
    ] = Field(
        description=(
            "rag_fusion: comparison or option-based questions. "
            "decomposition: complex multi-part questions. "
            "step_back: troubleshooting and debugging questions. "
            "hyde: conceptual or FAQ-style questions. "
            "direct: simple factual questions."
        )
    )


class CompressedChunk(BaseModel):
    doc_index: int = Field(description="1-based index of the source document.")
    compressed_content: str = Field(
        description=(
            "Cleaned factual content relevant to the question, with spoken filler, "
            "noise, and duplicate information across chunks removed. "
            "Leave empty if the chunk is pure noise or completely redundant."
        )
    )


class CompressedContext(BaseModel):
    chunks: list[CompressedChunk]