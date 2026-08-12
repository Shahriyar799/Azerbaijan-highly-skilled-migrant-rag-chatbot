from collections import defaultdict
from datetime import datetime, timedelta, timezone


class RateLimiter:

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
    ):

        self.max_requests = max_requests

        self.window = timedelta(
            seconds=window_seconds,
        )

        self.storage = defaultdict(list)

    def allow(
        self,
        client_ip: str,
    ) -> bool:

        now = datetime.now(
            timezone.utc,
        )

        requests = self.storage[
            client_ip
        ]

        # Remove expired timestamps
        requests[:] = [

            t

            for t in requests

            if now - t < self.window

        ]

        if len(requests) >= self.max_requests:

            return False

        requests.append(now)

        return True