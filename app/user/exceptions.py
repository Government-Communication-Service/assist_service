from app.exceptions.app_error import AppError


class UserNotFoundError(AppError):
    """Triggered when the user in the path has no row in the database."""

    status_code = 404
    detail = "User not found"
    expected = True
