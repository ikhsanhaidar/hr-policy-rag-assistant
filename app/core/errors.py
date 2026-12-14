"""Shared error types for unavailable external dependencies."""


class DependencyUnavailableError(RuntimeError):
    """Raised when an external dependency cannot serve the request."""

    public_message = "Layanan pendukung sedang tidak tersedia."
