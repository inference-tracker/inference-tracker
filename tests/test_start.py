"""python -m inference_tracker run: tracking without a line in the app, in every process the app starts."""

import http.server
import json
import gzip
import os
import subprocess
import sys
import textwrap
import threading

import pytest

import inference_tracker
from inference_tracker.__main__ import START, environment


@pytest.fixture
def server():
    """Stands in for the product and for a provider: /api/ingest keeps the batches, the rest answers like OpenAI."""
    records, outputs = [], []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            if self.path == "/api/ingest":
                records.extend(json.loads(body)["records"])
            elif self.path == "/api/outputs":
                outputs.append(json.loads(body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.records, httpd.outputs = records, outputs
    yield httpd
    httpd.shutdown()


def run(*command, env=None, cwd=None, dsn=None, **options):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("INFERENCE_TRACKER") and k != "PYTHONPATH"}
    clean.update(env or {})
    if dsn:
        clean["INFERENCE_TRACKER_DSN"] = dsn
    return subprocess.run(
        [sys.executable, "-m", "inference_tracker", "run", *command],
        env=clean, cwd=cwd, capture_output=True, text=True, timeout=30, **options,
    )  # fmt: skip


def dsn(server):
    return f"http://key@127.0.0.1:{server.server_port}"


RECORD = "import inference_tracker as t; t.record(t.Record.new('openai', 'gpt-6.1', request_id=%r))"


def test_the_command_is_tracked_and_keeps_its_arguments_and_exit_code(server, tmp_path):
    (tmp_path / "helper.py").write_text("NAME = 'helper'\n")
    (tmp_path / "app.py").write_text(
        textwrap.dedent("""
        import sys
        import helper
        import inference_tracker as t
        assert t._client.active() and t._attach.on()
        t.record(t.Record.new("openai", "gpt-6.1", request_id=helper.NAME))
        print(sys.argv[1:], sys.path[0])
        sys.exit(3)
        """)
    )
    done = run("python", str(tmp_path / "app.py"), "a b", "--flag", dsn=dsn(server))
    assert (done.returncode, done.stderr) == (3, "")
    assert done.stdout.strip() == f"['a b', '--flag'] {tmp_path}"
    assert [r["gen_ai.response.id"] for r in server.records] == ["helper"]


def test_without_a_string_nothing_is_on_and_nothing_is_said():
    done = run("python", "-c", "import inference_tracker as t; print(t._client.active(), t._attach.on())")
    assert (done.stdout.strip(), done.stderr, done.returncode) == ("False False", "", 0)


def test_the_apps_own_init_and_the_variables_still_work(server):
    code = "import inference_tracker as t; t.init('https://other@old.acme.test', environment='prod'); " + RECORD % "one"
    done = run("python", "-c", code, dsn=dsn(server))
    assert done.returncode == 0 and [r["gen_ai.response.id"] for r in server.records] == ["one"]


def test_processes_the_app_starts_are_tracked(server):
    code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {RECORD % 'child'!r}], check=True)"
    assert run("python", "-c", code, dsn=dsn(server)).returncode == 0
    assert [r["gen_ai.response.id"] for r in server.records] == ["child"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_forked_and_multiprocessing_children_send_their_own(server):
    code = textwrap.dedent(f"""
        import multiprocessing, os
        {RECORD % "parent"}
        def work(name):
            t.record(t.Record.new('openai', 'gpt-6.1', request_id=name))
        pid = os.fork()
        if pid == 0:
            work('forked')
            t.shutdown()
            os._exit(0)
        os.waitpid(pid, 0)
        child = multiprocessing.get_context('fork').Process(target=work, args=('pool',))
        child.start(); child.join()
        """)
    done = run("python", "-W", "ignore", "-c", code, dsn=dsn(server))
    assert done.returncode == 0, done.stderr
    assert sorted(r["gen_ai.response.id"] for r in server.records) == ["forked", "parent", "pool"]


def test_another_sitecustomize_still_runs(server, tmp_path):
    (tmp_path / "sitecustomize.py").write_text("import os; os.environ['THEIRS'] = 'ran'\n")
    code = "import os, sitecustomize; print(os.environ.get('THEIRS'), sitecustomize.__file__); " + RECORD % "one"
    done = run("python", "-c", code, dsn=dsn(server), env={"PYTHONPATH": str(tmp_path)})
    assert done.stdout.strip() == f"ran {tmp_path}/sitecustomize.py" and len(server.records) == 1


def test_a_start_that_breaks_never_stops_the_app(tmp_path):
    (tmp_path / "sitecustomize.py").write_text("raise RuntimeError('theirs')\n")
    done = run("python", "-c", "print('ran')", dsn="not a string", env={"PYTHONPATH": str(tmp_path)})
    assert (done.returncode, done.stdout.strip()) == (0, "ran") and "theirs" in done.stderr


def test_usage_and_an_unknown_command():
    assert run().returncode == 2
    unknown = run("no-such-command-here")
    assert unknown.returncode == 127 and "command not found" in unknown.stderr


def test_a_command_next_to_this_python_is_found_without_its_folder_on_the_path():
    assert run("pytest", "--version", env={"PATH": "/nowhere"}).returncode == 0


def test_the_start_folder_is_on_the_path_once():
    twice = environment(environment({"PYTHONPATH": "/app"}))
    assert twice["PYTHONPATH"].split(os.pathsep) == [START, "/app"]


def test_nothing_starts_a_thread_until_there_is_something_to_send():
    client = inference_tracker.Client("http://127.0.0.1:1/api/ingest", "k", "app")
    assert client._thread is None
    client._stop.set()
