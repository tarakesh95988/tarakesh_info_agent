from datetime import datetime


def register(registry, deps) -> None:
    @registry.tool
    def get_current_datetime() -> str:
        """Get the current local date, time and weekday."""
        now = datetime.now().astimezone()
        return now.strftime("%A, %d %B %Y, %H:%M:%S %Z (UTC%z)")
