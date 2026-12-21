"""Which tests run in which environment.

There is no environment with every model's libraries: each model is tested in its own
(``.venvs/<plugin>``, its image's exact lock) and the shared code in ``.venvs/_shared``
(requirements/base.txt), both built by ``deployment/images/model_env.sh``, which sets
``TEST_PLUGIN`` to the plugin folder (unset in the shared env). A test belongs to a model when

- its file is ``test_mlNN_*.py`` (unit) or ``test_golden_mlNN_*.py`` (golden), or
- its function is ``test_mlNN_*``, or
- it carries ``@pytest.mark.plugin("mlNN")`` (also through ``pytest.param(..., marks=...)``),

and runs only in that model's env: in any other it is not collected (files) or skipped (tests).
Everything else is shared code and runs in every env, so it is checked against each model's
library versions too. A shared test that needs a library only some models have uses
``pytest.importorskip`` at module level.
"""
import os
import re

TEST_PLUGIN = os.environ.get("TEST_PLUGIN", "")
_CODE = re.compile(r"^test_(?:golden_)?(ml\d+)_")


def plugin_code(name: str) -> str:
    """"ml9_cereals_infestation_sequence_classifier" or "ml9-cereals-…" -> "ml9"."""
    return re.split(r"[_-]", name, maxsplit=1)[0]


def current_code() -> str:
    """Code of the env's model ("ml9"), or "" in the shared env."""
    return plugin_code(TEST_PLUGIN) if TEST_PLUGIN else ""


def owner_of(name: str) -> str:
    """Model code a test file or function name belongs to ("" if shared)."""
    match = _CODE.match(name)
    return match.group(1) if match else ""


def skip_reason(code: str) -> str:
    """Why a test of model ``code`` does not run here."""
    return (f"{code}: se ejecuta en su propio entorno "
            f"(deployment/images/model_env.sh <plugin de {code}> --test)")
