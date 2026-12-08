from pydantic import BaseModel, ConfigDict


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProgressOut(BaseModel):
    current_row: int = 0
    total_rows: int | None = None
    percent: float | None = None
    elapsed_s: float = 0.0
