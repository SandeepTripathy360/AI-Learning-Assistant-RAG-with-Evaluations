"""Generate answers grounded in documents returned by the retriever."""

import os
from typing import Iterable

from dotenv import load_dotenv
from google import genai


DEFAULT_MODEL = "gemini-2.5-flash"


class Generator:
    """Use Gemini to answer questions from retrieved document context."""

    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        load_dotenv()

        if client is None:
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "GOOGLE_API_KEY is missing. Add it to the project .env file."
                )
            client = genai.Client(api_key=api_key)

        self.client = client
        self.model = model

    def generate(self, question: str, context: Iterable) -> str:
        """Answer ``question`` using retrieved LangChain Documents or strings."""
        context_parts = []
        for item in context:
            content = getattr(item, "page_content", item)
            content = str(content).strip()
            if content:
                context_parts.append(content)

        if not context_parts:
            return "I couldn't find relevant information in the retrieved context."

        numbered_context = "\n\n".join(
            f"[Source {index}]\n{content}"
            for index, content in enumerate(context_parts, start=1)
        )
        prompt = f"""You are a careful question-answering assistant. Answer the question
using only facts supported by the retrieved context.

Instructions:
- Before answering, check every context chunk for facts that help answer the
  question; relevant details may be spread across chunks.
- Answer thoroughly: identify every distinct part of the question and cover each one, and include all the relevant points the context provides for answering it.
- Answer the exact question directly and cover each part it asks, in order.
  For questions asking why, explain the reasons; for comparisons, describe
  both sides; include important steps or examples when the context provides them.
- Include the main supporting details needed to make the answer useful, rather than
  stopping after a brief definition. Do not refuse if the context supports a useful
  partial answer.
- Do not add facts, examples, causes, or relationships that the context does not
  establish. Keep similarly named topics distinct, especially a benchmark and its
  later versions.
- Preserve important qualifiers, numbers, and uncertainty. For questions using
  words such as "always", say when the context does not establish a universal claim.
- Treat feedback and other signals as indicators only when the context supports
  that interpretation; do not present them as proof.
- If a requested detail is not supported, answer the supported parts first and
  mention the limitation briefly only when it matters. Do not comment that the
  context is truncated or discuss the evaluation data.
- Keep the answer concise and relevant when the contex has less details. If context has details-cover every part as required by the question. Avoid a preamble and unrelated details.

Question:
{question}

Retrieved context:
{numbered_context}
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        answer = response.text
        if not answer:
            raise RuntimeError("Gemini returned an empty answer.")
        return answer.strip()


def generate_answer(
    question: str,
    retrieved_docs: Iterable,
    model: str = DEFAULT_MODEL,
) -> str:
    """Convenience function for generating an answer from retrieved documents."""
    return Generator(model=model).generate(question, retrieved_docs)
