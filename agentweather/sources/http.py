import time
import requests


def get_json(url, params=None, retries=3, timeout=30):
    """GET with retries/backoff. Error text never includes the query string (it may hold API keys)."""
    base = url.split("?")[0]
    last = "unknown"
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
            else:
                r.raise_for_status()
                return r.json()
        except requests.HTTPError as e:
            raise RuntimeError(f"HTTP error {e.response.status_code} from {base}") from None
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(2 ** i)
    raise RuntimeError(f"Request to {base} failed after {retries} tries: {last}")
