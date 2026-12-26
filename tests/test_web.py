"""A run per request and its user, in the web frameworks themselves."""

import asyncio
import threading
import types

import pytest

import inference_tracker
from inference_tracker import Record, context, current, set_user
from inference_tracker._context import user_id_of


@pytest.fixture(autouse=True)
def active(monkeypatch):
    monkeypatch.setattr(inference_tracker._client, "active", lambda: True)


def seen(**extra):
    """What a call made here would be recorded with."""
    r = Record.new("openai", "gpt-6.1")
    return {"user": r.user_id, "customer": r.customer_id, "run": r.run_id, "feature": r.feature, **extra}


# --- FastAPI and Starlette ---------------------------------------------------------------------------


@pytest.fixture
def fastapi_client():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from starlette.authentication import AuthCredentials, AuthenticationBackend, SimpleUser
    from starlette.middleware.authentication import AuthenticationMiddleware
    from starlette.responses import StreamingResponse

    class Users(AuthenticationBackend):
        async def authenticate(self, conn):
            name = conn.headers.get("x-user")
            if name:
                user = SimpleUser(name)
                user.id = f"id-{name}"
                return AuthCredentials(["authenticated"]), user

    app = fastapi.FastAPI()
    after = []

    def signed_in(request: fastapi.Request):  # a sync dependency: FastAPI runs it on another thread
        set_user(request.headers["x-token"], customer_id="acme")

    @app.get("/plain")
    async def plain():
        return seen()

    @app.get("/token", dependencies=[fastapi.Depends(signed_in)])
    @context(feature="review-contract")
    def token():  # a sync route too
        return seen(again=current().run_id)

    @app.get("/state")
    async def state(request: fastapi.Request):
        request.state.user = types.SimpleNamespace(id=7)
        with context(run_id="mine"):
            return seen()

    @app.get("/stream", dependencies=[fastapi.Depends(signed_in)])
    async def stream(tasks: fastapi.BackgroundTasks):
        tasks.add_task(lambda: after.append(seen()))

        async def lines():
            for _ in range(2):
                await asyncio.sleep(0)
                yield f"{current().user_id} {current().run_id}\n"

        return StreamingResponse(lines(), background=tasks)

    app.add_middleware(AuthenticationMiddleware, backend=Users())
    app.add_middleware(inference_tracker.asgi.Middleware)
    client = TestClient(app)
    client.after = after
    return client


def test_fastapi_gives_each_request_a_run_and_its_user(fastapi_client):
    one = fastapi_client.get("/plain", headers={"x-user": "dana"}).json()
    two = fastapi_client.get("/plain").json()
    assert one["user"] == "id-dana" and two["user"] is None
    assert one["run"] and two["run"] and one["run"] != two["run"]
    assert one["feature"] is None


def test_fastapi_a_user_found_on_another_thread(fastapi_client):
    got = fastapi_client.get("/token", headers={"x-token": "u1"}).json()
    assert (got["user"], got["customer"], got["feature"]) == ("u1", "acme", "review-contract")
    assert got["run"] == got["again"]


def test_fastapi_the_apps_own_run_id_wins(fastapi_client):
    got = fastapi_client.get("/state").json()
    assert (got["user"], got["run"]) == ("7", "mine")


def test_fastapi_streams_and_background_tasks(fastapi_client):
    lines = fastapi_client.get("/stream", headers={"x-token": "u1"}).text.splitlines()
    assert len(set(lines)) == 1 and lines[0].startswith("u1 ")
    assert [a["user"] for a in fastapi_client.after] == ["u1"]
    assert fastapi_client.after[0]["run"] == lines[0].split()[1]


def test_asgi_a_user_function_and_one_that_breaks():
    pytest.importorskip("starlette")
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def show(request):
        return JSONResponse(seen())

    def client(user):
        app = Starlette(routes=[Route("/", show)])
        app.add_middleware(inference_tracker.asgi.Middleware, user=user)
        return TestClient(app)

    assert client(lambda request: request.headers["x-id"]).get("/", headers={"x-id": "u5"}).json()["user"] == "u5"
    broken = client(lambda request: request.headers["x-id"]).get("/")
    assert broken.status_code == 200 and broken.json()["user"] is None


# --- Flask --------------------------------------------------------------------------------------------


def test_flask():
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__)
    app.secret_key = "test"
    closed = []

    @app.before_request
    def sign_in():
        flask.g.user = {"id": flask.request.headers.get("x-user")}

    @app.get("/")
    @context(feature="review-contract")
    def show():
        return seen()

    @app.get("/told")
    def told():
        set_user("u9")
        return seen()

    @app.get("/stream")
    def stream():
        def lines():
            try:
                yield f"{current().user_id} {current().run_id}\n"
                yield f"{current().user_id} {current().run_id}\n"
            finally:
                closed.append(True)

        return flask.stream_with_context(lines())

    assert inference_tracker.flask.track(app) is app
    client = app.test_client()
    got = client.get("/", headers={"x-user": "u1"}).json
    assert (got["user"], got["feature"]) == ("u1", "review-contract") and got["run"]
    assert client.get("/").json["user"] is None
    assert client.get("/told").json["user"] == "u9"
    lines = client.get("/stream", headers={"x-user": "u1"}).text.splitlines()
    assert len(set(lines)) == 1 and lines[0].startswith("u1 ") and len(lines[0]) > 10
    assert closed == [True]
    assert current() == inference_tracker.Context()  # nothing is left behind on the thread


def test_flask_a_user_function():
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__)
    app.add_url_rule("/", view_func=lambda: seen())
    inference_tracker.flask.track(app, user=lambda: flask.request.headers.get("x-id"))
    assert app.test_client().get("/", headers={"x-id": "u5"}).json["user"] == "u5"


# --- Django -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def django_app():
    django = pytest.importorskip("django")
    from django.conf import settings

    if not settings.configured:
        settings.configure(ROOT_URLCONF=__name__, ALLOWED_HOSTS=["*"], SECRET_KEY="test", DATABASES={})
        django.setup()
    return django


def django_request(user):
    from django.test import RequestFactory

    request = RequestFactory().get("/")
    request.user = user
    return request


def test_django_views_streams_and_visitors(django_app):
    from django.http import FileResponse, JsonResponse, StreamingHttpResponse

    handle = inference_tracker.django.middleware(lambda request: JsonResponse(seen()))
    dana = types.SimpleNamespace(is_authenticated=True, pk=12)
    visitor = types.SimpleNamespace(is_authenticated=False, pk=None)
    import json

    got = json.loads(handle(django_request(dana)).content)
    assert got["user"] == "12" and got["run"]
    assert json.loads(handle(django_request(visitor)).content)["user"] is None

    def lines(request):
        def make():
            yield f"{current().user_id} {current().run_id}"
            yield f"{current().user_id} {current().run_id}"

        return StreamingHttpResponse(make())

    pieces = list(inference_tracker.django.middleware(lines)(django_request(dana)))
    assert len(set(pieces)) == 1 and pieces[0].startswith(b"12 ") and len(pieces[0]) > 10

    with open(__file__, "rb") as f:
        sent = inference_tracker.django.middleware(lambda request: FileResponse(f))(django_request(dana))
        assert sent.file_to_stream is f


def test_django_async_views(django_app):
    from asgiref.sync import iscoroutinefunction
    from django.http import JsonResponse, StreamingHttpResponse

    async def view(request):
        return JsonResponse(seen())

    async def stream(request):
        async def make():
            yield f"{current().user_id} {current().run_id}"
            await asyncio.sleep(0)
            yield f"{current().user_id} {current().run_id}"

        return StreamingHttpResponse(make())

    dana = types.SimpleNamespace(is_authenticated=True, pk=12)
    handle = inference_tracker.django.middleware(view)
    assert iscoroutinefunction(handle)

    async def main():
        await handle(django_request(dana))
        answer = await inference_tracker.django.middleware(stream)(django_request(dana))
        return [piece async for piece in answer]

    pieces = asyncio.run(main())
    assert len(set(pieces)) == 1 and pieces[0].startswith(b"12 ")


# --- what a request does and doesn't fill in -----------------------------------------------------------


def in_request(**options):
    from inference_tracker._context import Request, _request

    class Block:
        def __enter__(self):
            self.request = Request(**options)
            self.token = _request.set(self.request)
            return self.request

        def __exit__(self, *error):
            _request.reset(self.token)

    return Block()


def test_a_call_inside_another_and_a_webhooks_finish_get_no_run_of_the_requests():
    with in_request(feature="edit") as request:
        assert Record.new("fal", "m").run_id == request.run_id
        with context(parent_provider="fal", parent_request_id="req-9"):
            assert Record.new("openai", "m").run_id is None
        assert Record.new("fal", None, phase="finish", request_id="req-1").run_id is None


def test_a_block_that_names_another_user_does_not_get_this_ones_customer():
    with in_request():
        set_user("u1", customer_id="acme")
        assert (current().user_id, current().customer_id) == ("u1", "acme")
        with context(user_id="u2"):
            assert (current().user_id, current().customer_id) == ("u2", None)
        set_user(None)
        assert (current().user_id, current().customer_id) == (None, None)


def test_set_user_outside_a_request_does_nothing():
    set_user("u1")
    assert current().user_id is None


def test_a_user_found_late_on_another_thread_is_the_requests():
    with in_request():
        import contextvars

        thread = threading.Thread(target=contextvars.copy_context().run, args=(lambda: set_user("u1"),))
        thread.start()
        thread.join()
        assert current().user_id == "u1"


def test_ids_from_what_sign_in_gives():
    class Unauthenticated:
        is_authenticated = False
        id = 3

    assert [user_id_of(v) for v in ("u1", 5, {"sub": "auth0|1"}, {"email": "a@acme.test"}, None, True, Unauthenticated())] == [
        "u1", "5", "auth0|1", None, None, None, None,
    ]  # fmt: skip


# --- context() above a function --------------------------------------------------------------------------


def test_context_above_functions_of_every_kind():
    @context(feature="f")
    def plain():
        return current().feature

    @context(feature="f")
    async def waits():
        await asyncio.sleep(0)
        return current().feature

    @context(feature="f")
    def steps():
        got = yield current().feature
        yield got, current().feature
        return "end"

    @context(feature="f")
    async def steps_async():
        yield current().feature
        await asyncio.sleep(0)
        yield current().feature

    async def main():
        got = []
        async for value in steps_async():
            got.append((value, current().feature))
        return await waits(), got

    assert plain() == "f" and plain.__name__ == "plain"
    assert asyncio.run(main()) == ("f", [("f", None), ("f", None)])
    source = steps()
    assert next(source) == "f" and current().feature is None
    assert source.send("x") == ("x", "f")
    with pytest.raises(StopIteration) as end:
        next(source)
    assert end.value.value == "end"


def test_context_above_a_function_run_twice_at_once():
    @context(feature="f")
    async def waits(name):
        with context(user_id=name):
            await asyncio.sleep(0.01)
            return current().user_id, current().feature

    async def main():
        return await asyncio.gather(waits("a"), waits("b"))

    assert asyncio.run(main()) == [("a", "f"), ("b", "f")]
