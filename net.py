"""Tiny message layer on top of TCP: a 4-byte big-endian length header + JSON."""
import json, struct, time

MAX_MESSAGE_SIZE = 10 * 1024 * 1024        # 10 MB payload limit
DEFAULT_TIMEOUT = 2.0                       # default total receive deadline, in seconds
_HEADER = struct.Struct("!I")

class ProtocolError(ValueError):
    """Raised when a message is malformed, invalid JSON, or too large."""

def _encode_message(obj):
    try:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return text.encode("utf-8")
    except UnicodeEncodeError:
        # Python allows lone surrogates in str, but UTF-8 does not. JSON escapes
        # them safely so they can be rejected by the receiver's validation.
        try:
            return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ProtocolError("cannot serialize message") from exc
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ProtocolError("cannot serialize message") from exc

def encode_message(obj):
    return _encode_message(obj)

def send_msg(sock, obj):
    data = _encode_message(obj)
    if len(data) > MAX_MESSAGE_SIZE:
        raise ProtocolError(f"message too large: {len(data)} bytes (max {MAX_MESSAGE_SIZE})")
    sock.sendall(_HEADER.pack(len(data)) + data)   # sendall = the "loop until everything is sent" from the course

def _apply_deadline(sock, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("timed out while receiving message")
    settimeout = getattr(sock, "settimeout", None)
    if callable(settimeout):
        settimeout(remaining)

def recv_exact(sock, n, timeout=None, deadline=None):
    if deadline is None and timeout is not None:
        deadline = time.monotonic() + timeout
    buf = bytearray()
    while len(buf) < n:                                  # recv may return less than asked: loop (course, 4.3.h)
        if deadline is not None:
            _apply_deadline(sock, deadline)
        try:
            part = sock.recv(n - len(buf))
        except TimeoutError as exc:
            if deadline is not None:
                raise TimeoutError("timed out while receiving message") from exc
            raise
        if not part:
            raise ConnectionError("connection closed")
        buf.extend(part)
    return bytes(buf)

def recv_msg(sock, timeout=None, deadline=None):
    if deadline is None and timeout is None:
        gettimeout = getattr(sock, "gettimeout", None)
        if callable(gettimeout):
            existing = gettimeout()
            if existing is not None and existing > 0:
                timeout = existing
    if deadline is None and timeout is not None:
        deadline = time.monotonic() + timeout
    (size,) = _HEADER.unpack(recv_exact(sock, 4, deadline=deadline))
    if size > MAX_MESSAGE_SIZE:
        raise ProtocolError(f"message too large: {size} bytes (max {MAX_MESSAGE_SIZE})")
    raw = recv_exact(sock, size, deadline=deadline)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProtocolError("invalid JSON message") from exc
