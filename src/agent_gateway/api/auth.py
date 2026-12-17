from hashlib import sha256
from hmac import compare_digest


def authenticate(header: str, tokens: tuple[str, ...]) -> str | None:
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    candidate = token.encode()
    matches = [compare_digest(candidate, accepted.encode()) for accepted in tokens]
    return sha256(candidate).hexdigest() if any(matches) else None
