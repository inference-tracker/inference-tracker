"""The track-ai-calls skill stays in step with the library: every provider module is in its providers list,
and the version it installs is this release's."""

import pathlib
import re

import inference_tracker

SKILL = pathlib.Path(__file__).parent.parent / "skills" / "track-ai-calls"
PROVIDERS = ("anthropic", "eachlabs", "fal", "google", "litellm", "modal", "openai", "pruna", "runpod")
FRAMEWORKS = ("asgi", "django", "flask")  # who a request is for: named in adding-tracking.md


def test_every_provider_module_is_in_the_list():
    text = (SKILL / "references" / "providers.md").read_text().lower()
    modules = {
        n for n in inference_tracker.__all__ if n.islower() and hasattr(getattr(inference_tracker, n), "__file__")
    }
    assert modules == {*PROVIDERS, *FRAMEWORKS}, "a module was added or removed: update this list and the skill"
    for name in PROVIDERS:
        assert f"inference_tracker.{name}" in text or name in text, name
    adding = (SKILL / "references" / "adding-tracking.md").read_text()
    for name in FRAMEWORKS:
        assert f"inference_tracker.{name}" in adding, name


def test_the_skill_installs_this_release():
    major, minor = inference_tracker.__version__.split(".")[:2]
    want = f"inference-tracker>={major}.{minor},<{int(major) + 1}"
    for path in (SKILL / "SKILL.md", SKILL / "references" / "adding-tracking.md"):
        specs = set(re.findall(r"inference-tracker>=[0-9.]+,<[0-9]+", path.read_text()))
        assert specs == {want}, f"{path.name}: {specs}, want {want}"
