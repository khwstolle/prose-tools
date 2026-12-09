__version__: str

class TokenPrediction:
    token: str
    label: str
    class_id: int

class Formatter:
    def __init__(self, model: str | None = None) -> None: ...
    def format_text(
        self,
        text: str,
        file_type: str | None = None,
        algorithm: str | None = None,
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        length_penalty_weight: float = 0.05,
    ) -> str: ...
    def format_file(
        self,
        path: str,
        file_type: str | None = None,
        write: bool = False,
        algorithm: str | None = None,
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        length_penalty_weight: float = 0.05,
    ) -> str: ...
    def predict_tokens(self, text: str) -> list[TokenPrediction]: ...
    @property
    def architecture(self) -> str: ...
    @property
    def id2label(self) -> dict[int, str]: ...

def format_text(
    text: str,
    model: str | None = None,
    file_type: str | None = None,
    algorithm: str | None = None,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    length_penalty_weight: float = 0.05,
) -> str: ...
def predict_tokens(text: str, model: str | None = None) -> list[TokenPrediction]: ...
def resolve_model_dir(model: str | None = None) -> str: ...
def serve(
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    mcp: bool = False,
) -> None: ...
def run_cli(args: list[str] | None = None) -> int: ...
