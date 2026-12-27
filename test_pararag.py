import contextlib, glob, io, json, multiprocessing as mp, os, random, socket, struct, subprocess, sys, tempfile, threading, time, unittest
from unittest import mock
from ingest import ingest
from make_corpus import make_corpus
from master import Cluster
from net import MAX_MESSAGE_SIZE, ProtocolError, recv_msg, send_msg
from shard import Index, doc_freq, serve

def fake_chunks(n=400):
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(150)]
    return [(f"f{i % 7}.pdf", i % 5 + 1, " ".join(rng.choices(vocab, k=60))) for i in range(n)]

def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def free_cluster_port(n):
    for _ in range(100):
        base = free_port()
        sockets = []
        try:
            for i in range(n):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("127.0.0.1", base + i))
                sockets.append(s)
            return base
        except OSError:
            pass
        finally:
            for s in sockets:
                s.close()
    raise RuntimeError("could not find free port block")

def failing_thread_class(real_thread, should_fail):
    class FailingThread:
        def __init__(self, target=None, args=(), **kwargs):
            self._fail = bool(should_fail(target, args))
            self._real = None if self._fail else real_thread(target=target, args=args, **kwargs)
        def start(self):
            if self._fail:
                time.sleep(0.1)
                raise RuntimeError("simulated thread start failure")
            self._real.start()
        def is_alive(self):
            return False if self._fail else self._real.is_alive()
        def join(self, timeout=None):
            if self._fail:
                return None
            return self._real.join(timeout)
    return FailingThread

QUERIES = ["w1 w2 w3", "w10 w99", "w42", "w7 w8 w9 w150"]

class _CaptureSocket:
    def __init__(self):
        self.buf = bytearray()
    def sendall(self, data):
        self.buf.extend(data)

class _ChunkedSocket:
    """Returns at most max_chunk bytes per recv() to exercise partial reads."""
    def __init__(self, data, max_chunk=1):
        self.data = data
        self.pos = 0
        self.max_chunk = max_chunk
    def recv(self, n):
        if self.pos >= len(self.data):
            return b""
        take = min(n, self.max_chunk)
        part = self.data[self.pos:self.pos + take]
        self.pos += take
        return part

class ProtocolTests(unittest.TestCase):
    def test_normal_message_roundtrip_and_header(self):
        msg = ["load", [["f.pdf", 1, "hello world"]], {"hello": 1, "world": 1}, 1]
        out = _CaptureSocket()
        send_msg(out, msg)
        raw = bytes(out.buf)
        size = struct.unpack("!I", raw[:4])[0]
        self.assertEqual(size, len(raw) - 4)
        self.assertEqual(json.loads(raw[4:].decode("utf-8")), msg)
        self.assertEqual(recv_msg(_ChunkedSocket(raw)), msg)

    def test_partial_reads_across_header_and_payload(self):
        msg = ("search", "w1 w2 " * 20, 5)
        out = _CaptureSocket()
        send_msg(out, msg)
        raw = bytes(out.buf)
        for max_chunk in (1, 2, 3, 7):
            sock = _ChunkedSocket(raw, max_chunk=max_chunk)
            self.assertEqual(recv_msg(sock), list(msg))
            self.assertEqual(sock.pos, len(raw))

    def test_invalid_json_raises_protocol_error(self):
        for payload in (b"{not json", b"\xff\xfe", b""):
            raw = struct.pack("!I", len(payload)) + payload
            with self.assertRaises(ProtocolError):
                recv_msg(_ChunkedSocket(raw, max_chunk=2))

    def test_oversized_message_send_rejected(self):
        with self.assertRaises(ProtocolError):
            send_msg(_CaptureSocket(), "x" * (MAX_MESSAGE_SIZE + 1))

    def test_oversized_message_recv_rejected_before_payload(self):
        sock = _ChunkedSocket(struct.pack("!I", MAX_MESSAGE_SIZE + 1))
        with self.assertRaises(ProtocolError):
            recv_msg(sock)
        self.assertEqual(sock.pos, 4)

    def test_lone_surrogate_serializes_safely(self):
        msg = ["search", "\ud800", 1]
        out = _CaptureSocket()
        send_msg(out, msg)
        self.assertEqual(recv_msg(_ChunkedSocket(bytes(out.buf))), msg)

    def test_serialization_error_raises_protocol_error(self):
        with self.assertRaises(ProtocolError):
            send_msg(_CaptureSocket(), {"not_json": {1, 2}})

    def test_total_deadline_applies_to_trickled_message(self):
        payload = json.dumps(["search", "w1", 1], separators=(",", ":")).encode("utf-8")
        raw = struct.pack("!I", len(payload)) + payload
        a, b = socket.socketpair()
        self.addCleanup(b.close)
        self.addCleanup(a.close)
        stop = threading.Event()
        def trickle():
            try:
                for i in range(len(raw)):
                    if stop.wait(0.05):
                        return
                    b.sendall(raw[i:i + 1])
            except OSError:
                pass
        threading.Thread(target=trickle, daemon=True).start()
        start = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                recv_msg(a, timeout=0.2)
            self.assertLess(time.monotonic() - start, 0.8)
        finally:
            stop.set()

class DeterminismTests(unittest.TestCase):
    def test_search_ranking_is_stable_across_hash_seeds(self):
        script = (
            "import json\n"
            "from shard import Index, doc_freq\n"
            "chunks = [\n"
            "    ('a.pdf', 1, 'alpha beta gamma delta epsilon zeta eta theta'),\n"
            "    ('b.pdf', 1, 'alpha beta alpha beta alpha beta'),\n"
            "    ('c.pdf', 1, 'gamma delta epsilon zeta eta theta'),\n"
            "]\n"
            "df = doc_freq(chunks)\n"
            "idx = Index(chunks, df, len(chunks))\n"
            "print(json.dumps(idx.search('alpha beta gamma delta epsilon zeta eta theta', 3)))\n"
        )
        root = os.path.dirname(os.path.abspath(__file__))
        outputs = []
        for seed in ("1", "2", "3", "4"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = seed
            outputs.append(subprocess.check_output(
                [sys.executable, "-c", script], cwd=root, env=env, text=True
            ))
        self.assertEqual(len(set(outputs)), 1)

class ShardTimeoutTests(unittest.TestCase):
    TIMEOUT = 0.2
    def setUp(self):
        self.port = free_port()
        self.proc = mp.Process(target=serve, args=(self.port, self.TIMEOUT), daemon=True)
        self.proc.start()
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                    return
                except OSError:
                    if not self.proc.is_alive():
                        self.fail("shard exited during startup")
                    time.sleep(0.02)
            self.fail("shard did not start")
        except Exception:
            self.proc.terminate(); self.proc.join()
            raise
    def tearDown(self):
        self.proc.terminate(); self.proc.join()
    def _call(self, msg, timeout=1.5):
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as s:
            send_msg(s, msg)
            return recv_msg(s, timeout=timeout)
    def _assert_closes_quickly(self, sock):
        sock.settimeout(1.5)
        start = time.monotonic()
        self.assertEqual(sock.recv(1), b"")
        self.assertLess(time.monotonic() - start, 1.0)
    def test_idle_client_connection_times_out(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=1.0) as s:
            self._assert_closes_quickly(s)
        self.assertEqual(self._call(("load", [], {}, 0)), "ok")
    def test_partial_header_times_out(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=1.0) as s:
            s.sendall(b"\x00\x00")
            self._assert_closes_quickly(s)
        self.assertEqual(self._call(("load", [], {}, 0)), "ok")
    def test_partial_payload_times_out(self):
        payload = json.dumps(["search", "w1", 1], separators=(",", ":")).encode("utf-8")
        with socket.create_connection(("127.0.0.1", self.port), timeout=1.0) as s:
            s.sendall(struct.pack("!I", len(payload)) + payload[:4])
            self._assert_closes_quickly(s)
        self.assertEqual(self._call(("load", [], {}, 0)), "ok")

class ScatterTests(unittest.TestCase):
    def _cluster(self, ports, timeout=0.2):
        cluster = Cluster.__new__(Cluster)
        cluster.ports = ports
        cluster.timeout = timeout
        return cluster
    def test_worker_runtime_error_reports_unreachable(self):
        cluster = self._cluster([1, 2])
        def fake_call(port, msg):
            if port == 1:
                raise RuntimeError("boom")
            return []
        cluster._call = fake_call
        baseline = {t.ident for t in threading.enumerate()}
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            replies = cluster._scatter([("search", "q", 1)] * 2)
        self.assertEqual(replies, {1: None, 2: []})
        self.assertIn("RuntimeError", stderr.getvalue())
        lingering = [t for t in threading.enumerate() if t.ident not in baseline and t.is_alive()]
        self.assertEqual(lingering, [])
    def test_stalled_worker_does_not_block_scatter_or_linger(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(5)
        self.addCleanup(listener.close)
        port = listener.getsockname()[1]
        cluster = self._cluster([port], timeout=0.2)
        baseline = {t.ident for t in threading.enumerate()}
        start = time.monotonic()
        replies = cluster._scatter([("search", "q", 1)])
        elapsed = time.monotonic() - start
        self.assertEqual(replies, {port: None})
        self.assertLess(elapsed, 1.0)
        lingering = [t for t in threading.enumerate() if t.ident not in baseline and t.is_alive()]
        self.assertEqual(lingering, [])
    def test_partial_thread_start_failure_cleans_started_workers(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(5)
        self.addCleanup(listener.close)
        port = listener.getsockname()[1]
        other_port = free_port()
        cluster = self._cluster([port, other_port], timeout=0.2)
        baseline = {t.ident for t in threading.enumerate()}
        calls = [0]
        def should_fail(target, args):
            calls[0] += 1
            return calls[0] == 2
        failing_thread = failing_thread_class(threading.Thread, should_fail)
        start = time.monotonic()
        with mock.patch.object(threading, "Thread", failing_thread), contextlib.redirect_stderr(io.StringIO()):
            replies = cluster._scatter([("search", "q", 1)] * 2)
        elapsed = time.monotonic() - start
        self.assertEqual(replies, {port: None, other_port: None})
        self.assertLess(elapsed, 1.0)
        lingering = [t for t in threading.enumerate() if t.ident not in baseline and t.is_alive()]
        self.assertEqual(lingering, [])

class ClusterTests(unittest.TestCase):
    port = 5100
    def setUp(self):
        ClusterTests.port += 10
        self.chunks = fake_chunks()
        self.ref = Index(self.chunks, doc_freq(self.chunks), len(self.chunks))
        self.cluster = Cluster(4, base_port=ClusterTests.port, timeout=1.0)
        self.cluster.load(self.chunks)
    def tearDown(self):
        self.cluster.close()

    def test_distributed_equals_single_index(self):
        for q in QUERIES:
            hits, dead = self.cluster.search(q, 5)
            self.assertEqual(dead, [])
            self.assertEqual(hits, self.ref.search(q, 5))

    def test_dead_shard_degrades_without_crashing(self):
        self.cluster.kill(1)
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [self.cluster.ports[1]])
        self.assertTrue(hits)
        self.assertTrue(set(hits) <= set(self.ref.search("w1 w2 w3", 400)))

    def test_revive_restores_full_answers(self):
        self.cluster.kill(2)
        self.cluster.revive()
        for q in QUERIES:
            hits, dead = self.cluster.search(q, 5)
            self.assertEqual(dead, [])
            self.assertEqual(hits, self.ref.search(q, 5))

    def _raw_send(self, data, port=None):
        port = self.cluster.ports[0] if port is None else port
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as s:
            s.sendall(data)

    def test_shard_survives_invalid_command_and_arguments(self):
        port = self.cluster.ports[0]
        for msg in (("bogus",), ("search", "w1", 0), ("search", 5, 3),
                    ("load", "not-a-list", {}, 1), ("load", [], {}, "1"), (42,)):
            with socket.create_connection(("127.0.0.1", port), timeout=1.0) as s:
                send_msg(s, msg)
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))

    def test_shard_survives_invalid_json_and_oversized_messages(self):
        port = self.cluster.ports[0]
        payload = b"{not json"
        self._raw_send(struct.pack("!I", len(payload)) + payload, port)
        self._raw_send(struct.pack("!I", MAX_MESSAGE_SIZE + 1), port)
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))

    def test_shard_rejects_huge_n_and_survives(self):
        port = self.cluster.ports[0]
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as s:
            send_msg(s, ("load", [], {"w1": 1}, 10**400))
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))

    def test_shard_rejects_lone_surrogate_text_and_survives(self):
        port = self.cluster.ports[0]
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as s:
            send_msg(s, ("load", [["f.pdf", 1, "w1 w2 w3 \ud800"]], {"w1": 1, "w2": 1, "w3": 1}, 1))
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))

    def test_revive_handles_reload_failure(self):
        self.cluster.kill(0)
        original = self.cluster.parts[0]
        self.cluster.parts[0] = [("big.pdf", 1, "x" * (MAX_MESSAGE_SIZE + 1))]
        with self.assertRaises(RuntimeError):
            self.cluster.revive()
        self.assertFalse(self.cluster.procs[0].is_alive())
        self.cluster.parts[0] = original
        self.cluster.revive()
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))
    def test_interrupted_revive_stops_and_closes_replacement(self):
        self.cluster.kill(0)
        old_proc = self.cluster.procs[0]
        started = []
        original_start = self.cluster._start
        def tracking_start(port):
            proc = original_start(port)
            started.append(proc)
            return proc
        def interrupted_load_selected(indices, parts, df, n):
            raise KeyboardInterrupt()
        with mock.patch.object(self.cluster, "_start", side_effect=tracking_start), \
                mock.patch.object(self.cluster, "_load_selected", side_effect=interrupted_load_selected):
            with self.assertRaises(KeyboardInterrupt):
                self.cluster.revive()
        self.assertEqual(len(started), 1)
        with self.assertRaises(ValueError):
            started[0].is_alive()
        self.assertIs(self.cluster.procs[0], old_proc)
        self.assertFalse(self.cluster.procs[0].is_alive())
        self.assertTrue(self.cluster._usable)
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [self.cluster.ports[0]])
        self.assertTrue(set(hits) <= set(self.ref.search("w1 w2 w3", 400)))
        self.cluster.revive()
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))
    def test_interrupted_revive_marks_unusable_if_replacement_cannot_be_closed(self):
        self.cluster.kill(0)
        old_proc = self.cluster.procs[0]
        started = []
        original_start = self.cluster._start
        def tracking_start(port):
            proc = original_start(port)
            started.append(proc)
            return proc
        def interrupted_load_selected(indices, parts, df, n):
            raise KeyboardInterrupt()
        with mock.patch.object(self.cluster, "_start", side_effect=tracking_start), \
                mock.patch.object(self.cluster, "_load_selected", side_effect=interrupted_load_selected), \
                mock.patch.object(self.cluster, "_stop_and_close", side_effect=RuntimeError("cleanup failed")):
            with self.assertRaises(KeyboardInterrupt):
                self.cluster.revive()
        self.assertEqual(len(started), 1)
        self.assertTrue(self.cluster.procs[0] is started[0])
        self.assertIsNot(self.cluster.procs[0], old_proc)
        self.assertTrue(started[0].is_alive())
        self.assertFalse(self.cluster._usable)
        with self.assertRaises(RuntimeError):
            self.cluster.search("w1", 1)

    def test_invalid_search_arguments_raise_before_scatter(self):
        cases = [
            ("w1", 0), ("w1", -1), ("w1", 1.5), ("w1", "5"), ("w1", True),
            (123, 5), ("\ud800", 5),
        ]
        for query, k in cases:
            with self.subTest(query=query, k=k):
                with self.assertRaises(ValueError):
                    self.cluster.search(query, k)
        hits, dead = self.cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, self.ref.search("w1 w2 w3", 5))

class LifecycleTests(unittest.TestCase):
    def _bad_chunks(self):
        return [("small.pdf", 1, "w1 w2 w3"), ("x" * (MAX_MESSAGE_SIZE + 1), 1, "w2")]
    def test_failed_initial_load_makes_cluster_unusable(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=2.0)
        self.addCleanup(cluster.close)
        with self.assertRaises(RuntimeError):
            cluster.load(self._bad_chunks())
        with self.assertRaises(RuntimeError):
            cluster.search("w1", 1)
    def test_failed_second_load_restores_previous_index(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=2.0)
        self.addCleanup(cluster.close)
        chunks = fake_chunks(40)
        cluster.load(chunks)
        ref = Index(chunks, doc_freq(chunks), len(chunks))
        with self.assertRaises(RuntimeError):
            cluster.load(self._bad_chunks())
        hits, dead = cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, ref.search("w1 w2 w3", 5))
    def test_failed_second_load_marks_unusable_if_rollback_fails(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=2.0)
        self.addCleanup(cluster.close)
        cluster.load(fake_chunks(40))
        cluster.kill(1)
        with self.assertRaises(RuntimeError):
            cluster.load(fake_chunks(20))
        with self.assertRaises(RuntimeError):
            cluster.search("w1 w2 w3", 5)
    def test_interrupted_load_after_partial_commit_restores_previous_index(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=1.0)
        self.addCleanup(cluster.close)
        chunks = fake_chunks(40)
        cluster.load(chunks)
        ref = Index(chunks, doc_freq(chunks), len(chunks))
        new_chunks = [(f"new{i}.pdf", 1, "newword") for i in range(40)]
        original_scatter = cluster._scatter_pairs
        interrupted = [False]
        def interrupting_scatter(pairs):
            pairs = list(pairs)
            if not interrupted[0] and pairs and pairs[0][1][0] == "load_commit":
                interrupted[0] = True
                port, msg = pairs[0]
                self.assertEqual(cluster._call(port, msg), "ok")
                raise KeyboardInterrupt()
            return original_scatter(pairs)
        with mock.patch.object(cluster, "_scatter_pairs", side_effect=interrupting_scatter):
            with self.assertRaises(KeyboardInterrupt):
                cluster.load(new_chunks)
        self.assertTrue(cluster._usable)
        hits, dead = cluster.search("newword", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, [])
        hits, dead = cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, ref.search("w1 w2 w3", 5))
    def test_interrupted_load_marks_unusable_if_recovery_fails(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=1.0)
        self.addCleanup(cluster.close)
        chunks = fake_chunks(40)
        cluster.load(chunks)
        new_chunks = [(f"new{i}.pdf", 1, "newword") for i in range(40)]
        original_scatter = cluster._scatter_pairs
        interrupted = [False]
        def interrupting_scatter(pairs):
            pairs = list(pairs)
            if not interrupted[0] and pairs and pairs[0][1][0] == "load_commit":
                interrupted[0] = True
                port, msg = pairs[0]
                self.assertEqual(cluster._call(port, msg), "ok")
                cluster.kill(1)
                raise KeyboardInterrupt()
            return original_scatter(pairs)
        with mock.patch.object(cluster, "_scatter_pairs", side_effect=interrupting_scatter):
            with self.assertRaises(KeyboardInterrupt):
                cluster.load(new_chunks)
        self.assertFalse(cluster._usable)
        with self.assertRaises(RuntimeError):
            cluster.search("w1", 1)
    def test_interrupted_load_during_rollback_marks_unusable(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=1.0)
        self.addCleanup(cluster.close)
        chunks = fake_chunks(40)
        cluster.load(chunks)
        new_chunks = [(f"new{i}.pdf", 1, "newword") for i in range(40)]
        original_scatter = cluster._scatter_pairs
        phase = ["new"]
        def interrupting_scatter(pairs):
            pairs = list(pairs)
            if pairs and pairs[0][1][0] == "load_commit":
                if phase[0] == "new":
                    phase[0] = "rollback"
                    return {pairs[0][0]: "ok", pairs[1][0]: None}
                if phase[0] == "rollback":
                    phase[0] = "done"
                    port, msg = pairs[0]
                    self.assertEqual(cluster._call(port, msg), "ok")
                    raise KeyboardInterrupt()
            return original_scatter(pairs)
        with mock.patch.object(cluster, "_scatter_pairs", side_effect=interrupting_scatter):
            with self.assertRaises(KeyboardInterrupt):
                cluster.load(new_chunks)
        self.assertFalse(cluster._usable)
        with self.assertRaises(RuntimeError):
            cluster.search("w1", 1)
    def test_partial_thread_start_failure_rolls_back_load(self):
        cluster = Cluster(2, base_port=free_cluster_port(2), timeout=1.0)
        self.addCleanup(cluster.close)
        chunks = fake_chunks(40)
        cluster.load(chunks)
        ref = Index(chunks, doc_freq(chunks), len(chunks))
        new_chunks = [(f"new{i}.pdf", 1, "newword") for i in range(40)]
        commit_threads = [0]
        def should_fail(target, args):
            message = args[1] if len(args) > 1 else None
            if isinstance(message, (list, tuple)) and message and message[0] == "load_commit":
                commit_threads[0] += 1
                return commit_threads[0] == 2
            return False
        failing_thread = failing_thread_class(threading.Thread, should_fail)
        with mock.patch.object(threading, "Thread", failing_thread):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(RuntimeError) as ctx:
                    cluster.load(new_chunks)
        self.assertIn("restored previous index", str(ctx.exception))
        hits, dead = cluster.search("newword", 1)
        self.assertEqual(dead, [])
        self.assertEqual(hits, [])
        hits, dead = cluster.search("w1 w2 w3", 5)
        self.assertEqual(dead, [])
        self.assertEqual(hits, ref.search("w1 w2 w3", 5))
    def test_startup_fails_when_port_is_occupied(self):
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        self.addCleanup(blocker.close)
        port = blocker.getsockname()[1]
        with self.assertRaises(RuntimeError):
            Cluster(1, base_port=port, timeout=1.0)
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            pass
    def test_startup_interruption_terminates_and_closes_child(self):
        real_pipe = mp.Pipe
        real_process = mp.Process
        spawned = []
        class InterruptingRecv:
            def __init__(self, conn):
                self._conn = conn
            def poll(self, timeout=None):
                raise KeyboardInterrupt()
            def recv(self):
                return self._conn.recv()
            def close(self):
                self._conn.close()
        def interrupting_pipe(duplex=True):
            recv_conn, send_conn = real_pipe(duplex=duplex)
            return InterruptingRecv(recv_conn), send_conn
        def tracking_process(*args, **kwargs):
            proc = real_process(*args, **kwargs)
            spawned.append(proc)
            return proc
        port = free_port()
        baseline_pids = {p.pid for p in mp.active_children()}
        try:
            with mock.patch.object(mp, "Process", tracking_process), \
                    mock.patch.object(mp, "Pipe", interrupting_pipe):
                with self.assertRaises(KeyboardInterrupt):
                    Cluster(1, base_port=port, timeout=1.0)
            new_children = [p for p in mp.active_children() if p.pid not in baseline_pids]
            self.assertEqual(len(spawned), 1)
            self.assertEqual(new_children, [])
            with self.assertRaises(ValueError):
                spawned[0].is_alive()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", port))
        finally:
            for proc in spawned:
                try:
                    if proc.is_alive():
                        proc.terminate()
                    proc.join()
                except (ValueError, AssertionError):
                    pass
    def test_constructor_failure_cleans_up_started_processes(self):
        started = []
        original_start = Cluster._start
        def fake_start(cluster, port):
            if len(started) == 1:
                raise RuntimeError("start failed")
            proc = original_start(cluster, port)
            started.append(proc)
            return proc
        base = free_cluster_port(2)
        with mock.patch.object(Cluster, "_start", fake_start):
            with self.assertRaises(RuntimeError):
                Cluster(2, base_port=base, timeout=1.0)
        self.assertEqual(len(started), 1)
        with self.assertRaises(ValueError):
            started[0].is_alive()
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", base), timeout=0.2).close()
    def test_repeated_create_close_frees_ports(self):
        port = free_port()
        for _ in range(2):
            cluster = Cluster(1, base_port=port, timeout=1.0)
            cluster.close()
            cluster.close()
            with self.assertRaises(ValueError):
                cluster.procs[0].is_alive()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", port))

class OversizedLoadTests(unittest.TestCase):
    def test_oversized_shard_load_raises(self):
        cluster = Cluster(1, base_port=free_port(), timeout=2.0)
        self.addCleanup(cluster.close)
        chunks = [("big.pdf", 1, "x" * (MAX_MESSAGE_SIZE + 1))]
        with self.assertRaises(RuntimeError):
            cluster.load(chunks)
        with self.assertRaises(RuntimeError):
            cluster.search("x", 1)
    def test_large_chunked_load_exceeding_single_message_limit(self):
        cluster = Cluster(1, base_port=free_port(), timeout=5.0)
        self.addCleanup(cluster.close)
        bulk_text = "x" * 700
        chunks = [("bulk.pdf", 1, bulk_text) for _ in range(16000)]
        chunks.append(("last.pdf", 1, "needle"))
        cluster.load(chunks)
        hits, dead = cluster.search("needle", 1)
        self.assertEqual(dead, [])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1], "last.pdf")
    def test_oversized_search_response_returns_hits_without_dead_shard(self):
        cluster = Cluster(1, base_port=free_port(), timeout=5.0)
        self.addCleanup(cluster.close)
        text = "needle " + ("x" * 6_000_000)
        chunks = [("a.pdf", 1, text), ("b.pdf", 2, text)]
        cluster.load(chunks)
        hits, dead = cluster.search("needle", 2)
        self.assertEqual(dead, [])
        self.assertEqual({h[1] for h in hits}, {"a.pdf", "b.pdf"})
        self.assertTrue(all(h[3] == text for h in hits))
        self.assertTrue(cluster.procs[0].is_alive())
        hits, dead = cluster.search("needle", 1)
        self.assertEqual(dead, [])
        self.assertEqual(len(hits), 1)

class IngestTests(unittest.TestCase):
    def test_parallel_equals_serial_and_finds_the_planted_fact(self):
        with tempfile.TemporaryDirectory() as d:
            make_corpus(d, n_docs=6, pages=3)
            paths = sorted(glob.glob(os.path.join(d, "*.pdf")))
            serial = ingest(paths, 1, "serial")
            self.assertEqual(serial, ingest(paths, 3, "processes"))
            idx = Index(serial, doc_freq(serial), len(serial))
            _, f, p, _ = idx.search("zorblax protocol leader", 1)[0]
            self.assertEqual((f, p), ("doc003.pdf", 3))

    def test_damaged_pdfs(self):
        with tempfile.TemporaryDirectory() as d:
            make_corpus(d, n_docs=4, pages=2)
            with open(os.path.join(d, "doc000.pdf"), "rb") as f:
                good = f.read()
            with open(os.path.join(d, "truncated.pdf"), "wb") as f:
                f.write(good[: int(len(good) * 0.8)])
            with open(os.path.join(d, "garbage.pdf"), "wb") as f:
                f.write(b"%PDF-1.7 not a real file")
            paths = sorted(glob.glob(os.path.join(d, "*.pdf")))
            for mode in ("serial", "processes"):
                files = {c[0] for c in ingest(paths, 2, mode)}
                self.assertIn("truncated.pdf", files)        # repaired by MuPDF
                self.assertNotIn("garbage.pdf", files)       # skipped, not fatal

if __name__ == "__main__":
    unittest.main()