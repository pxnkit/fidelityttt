from __future__ import annotations


class QLoRAProposalAdapter:
    """Optional GPU adapter loaded only when explicitly requested."""

    def __init__(self, base_model: str, load_in_4bit: bool = True):
        self.base_model = base_model
        self.load_in_4bit = load_in_4bit

    def availability(self) -> tuple[bool, str]:
        try:
            import peft  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return (
                False,
                "Install fidelityttt[gpu] to enable the QLoRA proposal adapter",
            )
        return True, "QLoRA dependencies are available"

    def train(self, *_: object, **__: object) -> None:
        available, reason = self.availability()
        if not available:
            raise RuntimeError(reason)
        raise NotImplementedError(
            "GPU training is an extension point. The CPU benchmark never calls this method."
        )

