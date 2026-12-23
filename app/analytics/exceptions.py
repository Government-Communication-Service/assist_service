from app.exceptions.app_error import AppError


class InvalidCursorError(AppError):
    """Triggered when a cursor can't be decrypted or belongs to another entity."""

    status_code = 400
    detail = "Invalid cursor"
    expected = True


class CursorAndSinceError(AppError):
    """Triggered when a request sends both `cursor` and `since`."""

    status_code = 400
    detail = "Send either cursor or since, not both"
    expected = True


class AnalyticsNotConfiguredError(AppError):
    """Triggered when the analytics secret key isn't set."""

    status_code = 503
    detail = "Analytics export is not configured"
