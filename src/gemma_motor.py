from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class GemmaDecoder:
    """Decodificador semântico via LM Studio/OpenAI-compatible."""

    def __init__(self, model: str = "gemma-4-e4b-it") -> None:
        self.model = model
        self.client = OpenAI(
            base_url=os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            api_key=os.getenv("LM_STUDIO_API_KEY", "lm-studio"),
            timeout=20.0,
        )

    @staticmethod
    def _compress_signs(raw_signs: list[str]) -> list[str]:
        cleaned: list[str] = []
        for sign in raw_signs:
            normalized = sign.strip().upper()
            if not normalized:
                continue
            if not cleaned or cleaned[-1] != normalized:
                cleaned.append(normalized)
        return cleaned

    def decode_sequence(self, raw_signs: list[str]) -> str:
        signs = self._compress_signs(raw_signs)
        if not signs:
            return ""

        system_prompt = (
            "Você é um tradutor especializado em Libras para português brasileiro. "
            "Recebe uma sequência de sinais em ordem temporal e deve gerar UMA frase curta, natural e gramatical. "
            "Regras: 1) não repetir palavras desnecessariamente, 2) ajustar flexão verbal e pronomes, "
            "3) não explicar o raciocínio, 4) responder somente com a frase final."
        )
        user_prompt = (
            f"Sinais detectados: {signs}\n"
            "Converta para frase natural em PT-BR. "
            "Exemplo: ['EU', 'ESTUDAR'] -> 'Eu estou estudando'.\n"
            "Frase:"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            return f"Erro ao decodificar sequência com LM Studio: {exc}"
