"""The master: starts shards, spreads the corpus, scatters queries, gathers and merges answers."""
import json, multiprocessing as mp, queue, secrets, socket, threading, time, traceback
from net import MAX_MESSAGE_SIZE, encode_message, send_msg, recv_msg, ProtocolError
from shard import serve, doc_freq, MAX_CHUNKS, SEARCH_CHUNK_MARKER, SEARCH_ERROR_MARKER

class _ScatterContext:
    def __init__(self, deadline):
        self.deadline = deadline
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.sockets = set()

_scatter_local = threading.local()

def _validate_search_args(query, k):
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    try:
        query.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("query must contain valid UTF-8 text") from exc
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0 or k > MAX_CHUNKS:
        raise ValueError(f"k must be an integer between 1 and {MAX_CHUNKS}")
    try:
        size = len(encode_message(("search", query, k)))
    except ProtocolError as exc:
        raise ValueError("search request cannot be encoded") from exc
    if size > MAX_MESSAGE_SIZE:
        raise ValueError("search query is too large")

class Cluster:
    def __init__(self, n_shards, base_port=5000, timeout=2.0):
        self.ports = [base_port + i for i in range(n_shards)]
        self.timeout = timeout
        self.parts, self.df, self.n = [], {}, 0
        self._has_index = False
        self._usable = True
        self._lock = threading.RLock()
        self.procs = []
        try:
            for port in self.ports:
                self.procs.append(self._start(port))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _proc_alive(proc):
        try:
            return proc.is_alive()
        except ValueError:
            return False

    @staticmethod
    def _stop_and_close(proc):
        if Cluster._proc_alive(proc):
            proc.terminate()
        try:
            proc.join()
        except (ValueError, AssertionError):
            return
        try:
            proc.close()
        except ValueError:
            pass

    def _close_process_safely(self, proc):
        try:
            self._stop_and_close(proc)
            if self._proc_alive(proc):
                return False
            try:
                proc.is_alive()
            except ValueError:
                return True
            except BaseException:
                return False
            try:
                proc.close()
            except (ValueError, AssertionError):
                pass
            except BaseException:
                return False
            try:
                proc.is_alive()
            except ValueError:
                return True
            except BaseException:
                return False
            return not self._proc_alive(proc)
        except BaseException:
            return False

    def _start(self, port):
        recv_conn, send_conn = mp.Pipe(duplex=False)
        proc = mp.Process(target=serve, args=(port, self.timeout, send_conn), daemon=True)
        try:
            proc.start()
            send_conn.close()
        except BaseException:
            try:
                recv_conn.close()
            except OSError:
                pass
            try:
                send_conn.close()
            except OSError:
                pass
            self._stop_and_close(proc)
            try:
                proc.close()
            except ValueError:
                pass
            raise
        ready = False
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                if recv_conn.poll(min(0.05, remaining)):
                    try:
                        ready = recv_conn.recv() == "ready"
                    except (EOFError, OSError):
                        ready = False
                    break
                if not proc.is_alive():
                    if recv_conn.poll(0):
                        try:
                            ready = recv_conn.recv() == "ready"
                        except (EOFError, OSError):
                            ready = False
                    break
            recv_conn.close()
            if ready and proc.is_alive():
                return proc
        except BaseException as exc:
            try:
                recv_conn.close()
            except OSError:
                pass
            self._stop_and_close(proc)
            if isinstance(exc, Exception):
                raise RuntimeError(f"shard on port {port} did not start") from exc
            raise
        self._stop_and_close(proc)
        raise RuntimeError(f"shard on port {port} did not start")

    def _call(self, port, msg):
        ctx = getattr(_scatter_local, "context", None)
        deadline = ctx.deadline if ctx is not None else time.monotonic() + self.timeout

        def remaining(stage):
            if ctx is not None and ctx.cancel.is_set():
                raise ConnectionError("scattered call cancelled")
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timed out {stage}")
            return left

        left = remaining("before connecting")
        with socket.create_connection(("127.0.0.1", port), timeout=min(self.timeout, left)) as s:
            if ctx is not None:
                with ctx.lock:
                    if ctx.cancel.is_set():
                        raise ConnectionError("scattered call cancelled")
                    ctx.sockets.add(s)
            try:
                s.settimeout(remaining("before sending message"))
                send_msg(s, msg)
                reply = recv_msg(s, timeout=remaining("before receiving reply"))
                if not (isinstance(reply, (list, tuple)) and len(reply) == 4
                        and reply[0] == SEARCH_CHUNK_MARKER):
                    return reply
                part, total, batch = reply[1], reply[2], reply[3]
                if (not isinstance(part, int) or isinstance(part, bool)
                        or not isinstance(total, int) or isinstance(total, bool)
                        or part != 0 or total < 1 or total > MAX_CHUNKS
                        or not isinstance(batch, list)):
                    raise ProtocolError("invalid chunked search reply")
                hits = list(batch)
                for expected in range(1, total):
                    frame = recv_msg(s, timeout=remaining("before receiving reply"))
                    if not (isinstance(frame, (list, tuple)) and len(frame) == 4
                            and frame[0] == SEARCH_CHUNK_MARKER
                            and isinstance(frame[1], int) and not isinstance(frame[1], bool)
                            and isinstance(frame[2], int) and not isinstance(frame[2], bool)
                            and frame[1] == expected and frame[2] == total
                            and isinstance(frame[3], list)):
                        raise ProtocolError("invalid chunked search reply")
                    hits.extend(frame[3])
                return hits
            finally:
                if ctx is not None:
                    with ctx.lock:
                        ctx.sockets.discard(s)

    @staticmethod
    def _cancel_scatter(ctx):
        ctx.cancel.set()
        with ctx.lock:
            sockets = list(ctx.sockets)
        for s in sockets:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _scatter_pairs(self, pairs):
        out = queue.Queue()
        ctx = _ScatterContext(time.monotonic() + self.timeout)
        def ask(port, msg):
            _scatter_local.context = ctx
            result = None
            try:
                result = self._call(port, msg)
            except (OSError, EOFError, ProtocolError):
                result = None
            except Exception:
                traceback.print_exc()
                result = None
            finally:
                _scatter_local.context = None
                out.put((port, result))
        pairs = list(pairs)
        threads = [(port, threading.Thread(target=ask, args=(port, msg))) for port, msg in pairs]
        started = []
        start_failed = False
        try:
            for port, t in threads:
                try:
                    t.start()
                except Exception:
                    traceback.print_exc()
                    start_failed = True
                    break
                started.append((port, t))
            if start_failed:
                self._cancel_scatter(ctx)
            deadline = ctx.deadline + 0.25
            for _, t in started:
                t.join(max(0.0, deadline - time.monotonic()))
            if any(t.is_alive() for _, t in started):
                self._cancel_scatter(ctx)
                for _, t in started:
                    if t.is_alive():
                        t.join()
            replies = {port: None for port, _ in threads}
            while True:
                try:
                    port, result = out.get_nowait()
                except queue.Empty:
                    break
                replies[port] = result
            return replies
        except BaseException:
            try:
                self._cancel_scatter(ctx)
            except BaseException:
                pass
            for _, t in threads:
                try:
                    if t.is_alive():
                        t.join()
                except BaseException:
                    pass
            raise

    def _scatter(self, msgs):
        """One thread per shard (waiting on sockets = I/O, so threads are enough). None = shard failed."""
        return self._scatter_pairs(zip(self.ports, msgs))

    def _chunk_batches(self, load_id, chunks):
        make_msg = lambda batch: ("load_chunks", load_id, batch)
        base_size = len(encode_message(make_msg([])))
        batches, current, estimated = [], [], base_size
        for chunk in chunks:
            item_size = len(json.dumps(chunk, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
            addition = item_size + (1 if current else 0)
            if current and estimated + addition > MAX_MESSAGE_SIZE:
                batches.append(current)
                current, estimated = [chunk], base_size + item_size
            else:
                current.append(chunk)
                estimated += addition
        if current:
            batches.append(current)
        for batch in batches:
            if len(encode_message(make_msg(batch))) > MAX_MESSAGE_SIZE:
                raise ProtocolError("individual chunk exceeds maximum message size")
        return batches

    def _df_batches(self, load_id, df):
        make_msg = lambda batch: ("load_df", load_id, batch)
        base_size = len(encode_message(make_msg({})))
        batches, current, estimated = [], {}, base_size
        for word, count in df.items():
            entry_size = len(json.dumps({word: count}, ensure_ascii=True, separators=(",", ":")).encode("ascii")) - 2
            addition = entry_size + (1 if current else 0)
            if current and estimated + addition > MAX_MESSAGE_SIZE:
                batches.append(current)
                current, estimated = {word: count}, base_size + entry_size
            else:
                current[word] = count
                estimated += addition
        if current:
            batches.append(current)
        for batch in batches:
            if len(encode_message(make_msg(batch))) > MAX_MESSAGE_SIZE:
                raise ProtocolError("individual df entry exceeds maximum message size")
        return batches

    def _send_to_indices(self, indices, message_for):
        pairs = [(self.ports[i], message_for(i)) for i in indices]
        if not pairs:
            return []
        replies = self._scatter_pairs(pairs)
        return [i for i in indices if replies.get(self.ports[i]) != "ok"]

    def _abort_load(self, load_id, indices):
        pairs = [(self.ports[i], ("load_abort", load_id)) for i in indices]
        if pairs:
            self._scatter_pairs(pairs)

    def _load_selected(self, indices, parts, df, n):
        indices = list(indices)
        load_id = secrets.token_hex(16)
        chunk_batches = {i: self._chunk_batches(load_id, parts[i]) for i in indices}
        df_batches = self._df_batches(load_id, df)
        begun = False
        try:
            begun = True
            failed = self._send_to_indices(indices, lambda i: ("load_begin", load_id, n))
            if failed:
                self._abort_load(load_id, indices)
                return [self.ports[i] for i in failed]
            max_batches = max((len(b) for b in chunk_batches.values()), default=0)
            for pos in range(max_batches):
                active = [i for i in indices if pos < len(chunk_batches[i])]
                failed = self._send_to_indices(
                    active, lambda i, p=pos: ("load_chunks", load_id, chunk_batches[i][p])
                )
                if failed:
                    self._abort_load(load_id, indices)
                    return [self.ports[i] for i in failed]
            for batch in df_batches:
                failed = self._send_to_indices(indices, lambda i, b=batch: ("load_df", load_id, b))
                if failed:
                    self._abort_load(load_id, indices)
                    return [self.ports[i] for i in failed]
            failed = self._send_to_indices(indices, lambda i: ("load_commit", load_id))
            if failed:
                self._abort_load(load_id, indices)
                return [self.ports[i] for i in failed]
            return []
        except BaseException:
            if begun:
                try:
                    self._abort_load(load_id, indices)
                except BaseException:
                    pass
            raise

    def _try_restore(self, indices, parts, df, n):
        try:
            failed = self._load_selected(indices, parts, df, n)
        except BaseException as exc:
            return False, [], exc
        return not failed, failed, None

    def _recover_load_interruption(self, indices, old_parts, old_df, old_n, old_has_index, old_usable):
        recovered = False
        if old_usable and old_has_index:
            recovered, _, _ = self._try_restore(indices, old_parts, old_df, old_n)
        self._usable = False
        self.parts = old_parts
        self.df = old_df
        self.n = old_n
        self._has_index = old_has_index
        self._usable = bool(recovered and old_usable and old_has_index)

    def load(self, chunks):
        with self._lock:
            new_parts = [chunks[i::len(self.ports)] for i in range(len(self.ports))]
            new_df, new_n = doc_freq(chunks), len(chunks)
            indices = list(range(len(self.ports)))
            old_parts, old_df, old_n = self.parts, self.df, self.n
            old_has_index, old_usable = self._has_index, self._usable
            failed_ports = []
            failure = None
            try:
                failed_ports = self._load_selected(indices, new_parts, new_df, new_n)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
            except BaseException:
                try:
                    self._recover_load_interruption(
                        indices, old_parts, old_df, old_n, old_has_index, old_usable
                    )
                except BaseException:
                    self._usable = False
                raise
            if failed_ports or failure is not None:
                failed_text = failure if failure is not None else ", ".join(map(str, failed_ports))
                if old_usable and old_has_index:
                    rollback_ok, rollback_failed, rollback_error = self._try_restore(
                        indices, old_parts, old_df, old_n
                    )
                    if not rollback_ok:
                        self._usable = False
                        if isinstance(rollback_error, BaseException) and not isinstance(rollback_error, Exception):
                            raise rollback_error
                        if rollback_error is not None:
                            rollback_text = f"{type(rollback_error).__name__}: {rollback_error}"
                        else:
                            rollback_text = ", ".join(map(str, rollback_failed))
                        raise RuntimeError(
                            f"failed to load ({failed_text}); rollback failed ({rollback_text}); cluster is unusable"
                        )
                    raise RuntimeError(f"failed to load ({failed_text}); restored previous index")
                self._usable = False
                raise RuntimeError(f"failed to load ({failed_text}); cluster is unusable")
            try:
                self._usable = False
                self.parts = new_parts
                self.df = new_df
                self.n = new_n
                self._has_index = True
                self._usable = True
            except BaseException:
                try:
                    self._recover_load_interruption(
                        indices, old_parts, old_df, old_n, old_has_index, old_usable
                    )
                except BaseException:
                    self._usable = False
                raise

    def search(self, query, k=5):
        _validate_search_args(query, k)
        with self._lock:
            if not self._usable:
                raise RuntimeError("cluster is unusable after a failed load; reload or recreate it")
            replies = self._scatter([("search", query, k)] * len(self.ports))
            errors = [
                (p, r[1]) for p, r in replies.items()
                if isinstance(r, (list, tuple)) and len(r) == 2 and r[0] == SEARCH_ERROR_MARKER
            ]
            if errors:
                detail = "; ".join(f"port {p}: {msg}" for p, msg in errors)
                raise RuntimeError(f"search failed: {detail}")
            hits = [tuple(h) for r in replies.values() if r for h in r]
            dead = [p for p, r in replies.items() if r is None]
            return sorted(hits, reverse=True)[:k], dead            # global top-k is inside the union of shard top-k

    def kill(self, i):
        with self._lock:
            proc = self.procs[i]
            if self._proc_alive(proc):
                proc.terminate()
            try:
                proc.join()
            except (ValueError, AssertionError):
                pass

    def revive(self):
        with self._lock:
            if not self._usable:
                raise RuntimeError("cluster is unusable after a failed load; reload or recreate it")
            failures = []
            for i, proc in enumerate(self.procs):
                if not self._proc_alive(proc):
                    port = self.ports[i]
                    old_proc = proc
                    new_proc = None
                    try:
                        try:
                            new_proc = self._start(port)
                        except Exception as exc:
                            failures.append((port, exc))
                            continue
                        self.procs[i] = new_proc
                        try:
                            failed = self._load_selected([i], self.parts, self.df, self.n)
                            if failed:
                                raise RuntimeError(f"failed to reload shard on port {port}")
                        except Exception as exc:
                            if self._close_process_safely(new_proc):
                                self.procs[i] = old_proc
                            else:
                                self._usable = False
                            failures.append((port, exc))
                            continue
                        self._stop_and_close(old_proc)
                    except BaseException:
                        try:
                            if new_proc is not None:
                                if self._close_process_safely(new_proc):
                                    self.procs[i] = old_proc
                                else:
                                    self._usable = False
                        except BaseException:
                            self._usable = False
                        raise
            if failures:
                summary = "; ".join(f"port {p}: {type(e).__name__}: {e}" for p, e in failures)
                raise RuntimeError(f"failed to reload shard(s): {summary}") from failures[0][1]

    def close(self):
        with self._lock:
            for proc in self.procs:
                try:
                    alive = proc.is_alive()
                except ValueError:
                    continue
                if alive:
                    proc.terminate()
                try:
                    proc.join()
                except (ValueError, AssertionError):
                    pass
                try:
                    proc.close()
                except ValueError:
                    pass
