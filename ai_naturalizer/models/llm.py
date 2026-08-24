"""
LLM backend: CPU-friendly llama.cpp wrapper for GGUF quantized models.
"""

from __future__ import annotations

from pathlib import Path

import config as cfg


class LlamaCppLLM:
    """
    Thin wrapper around llama_cpp.Llama.

    Usage:
        llm = LlamaCppLLM(model_path="data/models/model.gguf")
        result = llm.generate("Rewrite the following text…")
    """

    def __init__(
        self,
        model_path: str | None = None,
        n_ctx: int | None = None,
        n_gpu_layers: int | None = None,
        verbose: bool | None = None,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise ImportError(
                "llama-cpp-python is required: pip install llama-cpp-python"
            ) from e

        self.model_path = str(model_path or cfg.MODEL_PATH)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"GGUF model not found at: {self.model_path}\n"
                "Download a model and set MODEL_PATH in config.py.\n"
                "Example: TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf\n"
                "         Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
            )

        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=n_ctx if n_ctx is not None else cfg.LLM_N_CTX,
            n_gpu_layers=n_gpu_layers if n_gpu_layers is not None else cfg.LLM_N_GPU_LAYERS,
            verbose=verbose if verbose is not None else cfg.LLM_VERBOSE,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        """
        Run inference and return only the newly generated text
        (the echoed prompt is stripped automatically).
        """
        output = self._llm(
            prompt,
            max_tokens=max_tokens or cfg.MAX_NEW_TOKENS,
            temperature=temperature if temperature is not None else cfg.TEMPERATURE,
            top_p=top_p if top_p is not None else cfg.TOP_P,
            repeat_penalty=repeat_penalty if repeat_penalty is not None else cfg.REPEAT_PENALTY,
            echo=False,  # do not include the prompt in the output
            stop=["</s>", "<|system|>", "<|user|>", "<|assistant|>", "Human:", "User:"],
        )
        text: str = output["choices"][0]["text"]
        return text.strip()


def get_llm(
    model_path: str | None = None,
    **kwargs,
) -> LlamaCppLLM:
    """Factory function — returns a configured LlamaCppLLM instance."""
    return LlamaCppLLM(model_path=model_path, **kwargs)
