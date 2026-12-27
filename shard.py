"""A shard = a small TCP server that owns a slice of the corpus and searches it."""
import heapq, math, os, re, socket, traceback
from collections import Counter
from net import DEFAULT_TIMEOUT, MAX_MESSAGE_SIZE, encode_message, send_msg, recv_msg, ProtocolError

MAX_CHUNKS = 10_000_000
MAX_PAGE = 10_000_000
MAX_LOAD_ID = 128
SEARCH_CHUNK_MARKER = "__search_chunks__"
SEARCH_ERROR_MARKER = "__search_error__"

def tokens(text):
    return re.findall(r"\w+", text.lower())

def doc_freq(chunks):
    """In how many chunks does each word appear? Computed globally so scores are comparable across shards."""
    df = Counter()
    for _, _, text in chunks:
        df.update(set(tokens(text)))
    return df

def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)

def _is_valid_text(value):
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False

def _validate_n(n):
    if not _is_int(n) or n < 0 or n > MAX_CHUNKS:
        raise ProtocolError(f"load n must be an integer between 0 and {MAX_CHUNKS}")

def _validate_load_id(load_id):
    if not _is_valid_text(load_id) or not load_id or len(load_id) > MAX_LOAD_ID:
        raise ProtocolError("invalid load id")

def _validate_chunk(chunk):
    if not isinstance(chunk, (list, tuple)) or len(chunk) != 3:
        raise ProtocolError("each chunk must be [file, page, text]")
    file, page, text = chunk
    if not _is_valid_text(file) or not _is_int(page) or not (1 <= page <= MAX_PAGE) or not _is_valid_text(text):
        raise ProtocolError("chunk fields must be (valid text, positive page, valid text)")

def _validate_chunk_list(chunks):
    if not isinstance(chunks, list):
        raise ProtocolError("load chunks must be a list")
    for chunk in chunks:
        _validate_chunk(chunk)

def _validate_df(df, n):
    if not isinstance(df, dict):
        raise ProtocolError("load df must be an object")
    for word, count in df.items():
        if not _is_valid_text(word) or not _is_int(count) or count <= 0 or count > n:
            raise ProtocolError("df entries must map valid text to positive integers <= n")

def _validate_load(chunks, df, n):
    _validate_n(n)
    _validate_chunk_list(chunks)
    if len(chunks) > n:
        raise ProtocolError("load n cannot be smaller than the number of chunks")
    _validate_df(df, n)

def _parse_request(msg):
    if not isinstance(msg, (list, tuple)) or not msg:
        raise ProtocolError("message must be a non-empty list")
    cmd, *args = msg
    if not _is_valid_text(cmd):
        raise ProtocolError("command must be valid text")
    if cmd == "load":
        if len(args) != 3:
            raise ProtocolError("load expects 3 arguments")
        _validate_load(*args)
    elif cmd == "load_begin":
        if len(args) != 2:
            raise ProtocolError("load_begin expects 2 arguments")
        load_id, n = args
        _validate_load_id(load_id)
        _validate_n(n)
    elif cmd == "load_chunks":
        if len(args) != 2:
            raise ProtocolError("load_chunks expects 2 arguments")
        load_id, chunks = args
        _validate_load_id(load_id)
        _validate_chunk_list(chunks)
    elif cmd == "load_df":
        if len(args) != 2:
            raise ProtocolError("load_df expects 2 arguments")
        load_id, df = args
        _validate_load_id(load_id)
        _validate_df(df, MAX_CHUNKS)
    elif cmd in ("load_commit", "load_abort"):
        if len(args) != 1:
            raise ProtocolError(f"{cmd} expects 1 argument")
        _validate_load_id(args[0])
    elif cmd == "search":
        if len(args) != 2:
            raise ProtocolError("search expects 2 arguments")
        query, k = args
        if not _is_valid_text(query):
            raise ProtocolError("search query must be valid text")
        if not _is_int(k) or k <= 0 or k > MAX_CHUNKS:
            raise ProtocolError(f"search k must be an integer between 1 and {MAX_CHUNKS}")
    else:
        raise ProtocolError(f"unknown command: {cmd!r}")
    return cmd, args

def _prepare_chunk(f, p, t):
    words = tokens(t)
    return (f, p, t, Counter(words), math.sqrt(len(words)) or 1)

class Index:
    """TF-IDF index over (file, page, text) chunks."""
    def __init__(self, chunks, df, n):
        if not _is_int(n) or n < 0 or n > MAX_CHUNKS:
            raise ValueError(f"n must be an integer between 0 and {MAX_CHUNKS}")
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}
        self.chunks = [_prepare_chunk(f, p, t) for f, p, t in chunks]

    @classmethod
    def from_prepared(cls, prepared_chunks, df, n):
        if not _is_int(n) or n < 0 or n > MAX_CHUNKS:
            raise ValueError(f"n must be an integer between 0 and {MAX_CHUNKS}")
        idx = cls.__new__(cls)
        idx.idf = {w: math.log(1 + n / c) for w, c in df.items()}
        idx.chunks = prepared_chunks
        return idx

    def search(self, query, k=5):
        q = sorted(w for w in set(tokens(query)) if w in self.idf)
        scored = []
        for f, p, t, tf, norm in self.chunks:
            s = sum((1 + math.log(tf[w])) * self.idf[w] for w in q if w in tf)
            if s:
                scored.append((s / norm, f, p, t))
        return heapq.nlargest(k, scored)

def _search_reply_frames(hits):
    item_sizes = [len(encode_message(hit)) for hit in hits]
    plain_size = 2 + sum(item_sizes) + max(0, len(item_sizes) - 1)
    if plain_size <= MAX_MESSAGE_SIZE and len(encode_message(hits)) <= MAX_MESSAGE_SIZE:
        return [hits]
    header_size = len(encode_message((SEARCH_CHUNK_MARKER, MAX_CHUNKS, MAX_CHUNKS, [])))
    batches, current, estimated = [], [], header_size
    for hit, size in zip(hits, item_sizes):
        addition = size + (1 if current else 0)
        if current and estimated + addition > MAX_MESSAGE_SIZE:
            batches.append(current)
            current, estimated = [hit], header_size + size
        else:
            current.append(hit)
            estimated += addition
    if current:
        batches.append(current)
    frames = []
    total = len(batches)
    for part, batch in enumerate(batches):
        frame = (SEARCH_CHUNK_MARKER, part, total, batch)
        if len(encode_message(frame)) > MAX_MESSAGE_SIZE:
            return [(SEARCH_ERROR_MARKER, "search result hit exceeds maximum message size")]
        frames.append(frame)
    return frames

def serve(port, timeout=DEFAULT_TIMEOUT, ready_conn=None):
    index = None
    staging = None
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))            # local only
        srv.listen(5)
        if ready_conn is not None:
            ready_conn.send("ready")
            ready_conn.close()
            ready_conn = None
        while True:
            conn, _ = srv.accept()
            with conn:
                try:
                    conn.settimeout(timeout)
                    cmd, args = _parse_request(recv_msg(conn, timeout=timeout))
                    if cmd == "load":
                        index = Index(*args)     # args = (chunks, df, n)
                        staging = None
                        reply = "ok"
                    elif cmd == "load_begin":
                        load_id, n = args
                        staging = {"id": load_id, "n": n, "prepared": [], "df": {}}
                        reply = "ok"
                    elif cmd == "load_chunks":
                        load_id, chunks = args
                        if staging is None or staging["id"] != load_id:
                            raise ProtocolError("no matching staged load")
                        if len(staging["prepared"]) + len(chunks) > staging["n"]:
                            raise ProtocolError("staged chunks exceed declared n")
                        prepared = [_prepare_chunk(f, p, t) for f, p, t in chunks]
                        staging["prepared"].extend(prepared)
                        reply = "ok"
                    elif cmd == "load_df":
                        load_id, entries = args
                        if staging is None or staging["id"] != load_id:
                            raise ProtocolError("no matching staged load")
                        for word, count in entries.items():
                            if count > staging["n"]:
                                raise ProtocolError("df count exceeds declared n")
                            if word in staging["df"]:
                                raise ProtocolError("duplicate staged df entry")
                        staging["df"].update(entries)
                        reply = "ok"
                    elif cmd == "load_commit":
                        load_id, = args
                        if staging is None or staging["id"] != load_id:
                            raise ProtocolError("no matching staged load")
                        new_index = Index.from_prepared(staging["prepared"], staging["df"], staging["n"])
                        index = new_index
                        staging = None
                        reply = "ok"
                    elif cmd == "load_abort":
                        load_id, = args
                        if staging is not None and staging["id"] == load_id:
                            staging = None
                        reply = "ok"
                    elif cmd == "search":
                        hits = index.search(*args) if index else []
                        replies = _search_reply_frames(hits)
                    else:
                        raise ProtocolError(f"unknown command: {cmd!r}")
                    if cmd != "search":
                        replies = [reply]
                    for reply_part in replies:
                        conn.settimeout(timeout)
                        send_msg(conn, reply_part)
                except (ProtocolError, OSError, EOFError):   # a bad/leaving/timed-out client must not kill the shard
                    pass
                except Exception:
                    traceback.print_exc()
    finally:
        srv.close()
        if ready_conn is not None:
            try:
                ready_conn.close()
            except OSError:
                pass
