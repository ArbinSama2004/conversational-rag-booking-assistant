class AppError(Exception):
    """An expected failure that is returned to the client with `status_code`."""

    status_code: int = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class UnsupportedFileTypeError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class UnreadableDocumentError(AppError):
    status_code = 422


class ServiceUnavailableError(AppError):
    status_code = 503
