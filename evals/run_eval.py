import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)

from rag_app.core.config import (
    EMBEDDING_MODEL,
    ENV_FILE,
    JUDGE_MODEL,
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE,
)

from rag_app.rag.pipeline import run_rag

load_dotenv(ENV_FILE, override=True)


def load_goldens(file_path: Path = RETRIEVER_GOLDENS_FILE) -> list[dict]:
    if not file_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data if isinstance(data, list) else data.get("goldens", [])


def build_samples(goldens: list[dict]) -> tuple[list[SingleTurnSample], bool]:
    samples: list[SingleTurnSample] = []
    has_reference = True

    for item in goldens:
        question = item.get("question") or item.get("user_input")
        if not question:
            continue

        reference = item.get("ground_truth") or item.get("reference")
        if not reference:
            has_reference = False

        result = run_rag(question)
        contexts = [doc.page_content for doc in result["compressed_documents"]]

        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=contexts,
                response=result["answer"],
                reference=reference,
            )
        )

    return samples, has_reference


def main() -> None:
    goldens = load_goldens("retriever_goldens.json")
    print(f"Loaded {len(goldens)} golden questions. Running RAG pipeline...")

    samples, has_reference = build_samples(goldens)
    dataset = EvaluationDataset(samples=samples)

    judge_llm = LangchainLLMWrapper(ChatGroq(model=JUDGE_MODEL, temperature=0))
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    )

    metrics = [
        Faithfulness(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm, embeddings=judge_embeddings),
    ]
    if has_reference:
        metrics.extend([
            ContextPrecision(llm=judge_llm),
            ContextRecall(llm=judge_llm),
        ])
    else:
        metrics.append(LLMContextPrecisionWithoutReference(llm=judge_llm))

    scores = evaluate(dataset=dataset, metrics=metrics)
    df = scores.to_pandas()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(REPORTS_DIR) / f"ragas_eval_{timestamp}.csv"
    df.to_csv(report_path, index=False)

    print("\nEvaluation Summary:")
    print(df.mean(numeric_only=True).to_string())
    print(f"\nSaved detailed report to: {report_path}")


if __name__ == "__main__":
    main()