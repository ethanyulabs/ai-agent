class GatewayError(Exception):
    def __init__(
        self, status: int, code: str, message: str, *,
        run_id: str | None = None, trace_id: str | None = None, headers: dict[str, str] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = dict(headers or {})
        if run_id and trace_id:
            self.headers.update({"X-Run-Id": run_id, "X-Trace-Id": trace_id})
