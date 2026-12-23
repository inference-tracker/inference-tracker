import asyncio
import enum
import uuid

import inference_tracker
from inference_tracker import Record, context, current


def test_empty_by_default():
    assert current() == inference_tracker.Context()


def test_nested_context_keeps_outer_values_and_resets():
    with context(user_id="u1", task_id="t1"):
        with context(parent_provider="fal", parent_request_id="req-9"):
            assert current() == inference_tracker.Context("u1", "t1", "fal", "req-9")
            with context(parent_request_id="req-10"):
                assert current() == inference_tracker.Context("u1", "t1", "fal", "req-10")
        with context(task_id="t2"):
            assert current().task_id == "t2"
            assert current().user_id == "u1"
        assert current() == inference_tracker.Context("u1", "t1")
    assert current() == inference_tracker.Context()


def test_values_become_short_strings():
    with context(user_id=12345, task_id="  "):
        assert current().user_id == "12345"
        assert current().task_id is None
    with context(user_id="x" * 1000, parent_request_id=" req-1 "):
        assert current().user_id == "x" * 256
        assert current().parent_request_id == "req-1"


def test_concurrent_requests_keep_their_own_context():
    # Like a fal app serving 3 requests at once on one machine.
    async def request(uid):
        with context(user_id=uid):
            await asyncio.sleep(0.01)
            first = current().user_id
            await asyncio.sleep(0.01)
            # asyncio.to_thread copies the context into the thread
            in_thread = await asyncio.to_thread(lambda: current().user_id)
            return first, in_thread

    async def main():
        return await asyncio.gather(*(request(f"u{i}") for i in range(3)))

    assert asyncio.run(main()) == [("u0", "u0"), ("u1", "u1"), ("u2", "u2")]


def test_a_call_made_inside_another_names_it_as_parent():
    # One of our fal apps, serving fal's request req-9, calls a model of its own.
    with context(parent_provider="fal", parent_request_id="req-9"):
        inner = Record.new("gcp.vertex_ai", "veo-3.1-fast", request_id="op-1")
    assert (inner.parent_provider, inner.parent_request_id) == ("fal", "req-9")
    assert inner.user_id is None  # the server finds the user by walking up to the parent


def test_an_inner_block_names_the_call_and_keeps_who_it_is_for():
    with context(user_id="u1", call_name="edit"):
        with context(call_name="prompt-suggestions") as inner:
            assert (inner.user_id, inner.call_name) == ("u1", "prompt-suggestions")
        assert current().call_name == "edit"
    assert current().call_name is None


def test_task_id_is_the_old_name_of_run_id():
    with context(task_id="t1") as old:
        assert (old.run_id, old.task_id) == ("t1", "t1")
        with context(run_id="r2", task_id="t2") as both:
            assert both.run_id == "r2"
        with context(run_id=" ", task_id="t3") as blank:
            assert blank.run_id == "t3"


def test_properties_add_up_and_the_outer_ones_come_back():
    with context(feature="review-contract", properties={"contract_type": "NDA", "pages": 12}):
        with context(properties={"contract_type": "MSA", "urgent": True}) as inner:
            assert inner.properties == {"contract_type": "MSA", "pages": 12, "urgent": True}
            assert inner.feature == "review-contract"
        assert current().properties == {"contract_type": "NDA", "pages": 12}
    assert current().properties == {} and current().feature is None


def test_properties_keep_simple_values_and_never_raise():
    class Kind(str, enum.Enum):
        NDA = "nda"

    class Bad:
        def __str__(self):
            raise ValueError("no")

    some_id = uuid.uuid4()
    given = {
        "kind": Kind.NDA, "id": some_id, "big": 2**60, "score": 0.5, "off": False, "long": "x" * 1000, 7: "seven",
        "none": None, "blank": " ", "nan": float("nan"), "list": [1], "object": {"a": 1}, "bad": Bad(), "": "no name",
    }  # fmt: skip
    with context(properties=given) as ctx:
        assert ctx.properties == {
            "kind": "nda", "id": str(some_id), "big": str(2**60), "score": 0.5, "off": False,
            "long": "x" * 256, "7": "seven",
        }  # fmt: skip
    with context(user_id="u1", properties="not a dict") as ctx:  # type: ignore[arg-type]
        assert ctx.user_id == "u1" and ctx.properties == {}
    with context(properties={f"p{i}": i for i in range(80)}) as ctx:
        assert len(ctx.properties) == 50
    hash(ctx)
