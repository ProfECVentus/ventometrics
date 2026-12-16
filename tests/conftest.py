"""Hypothesis profiles: "dev" (default, quick) and "thorough" (many examples, for CI before a release).

Use: HYPOTHESIS_PROFILE=thorough uv run pytest
"""

import os

from hypothesis import settings

settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile("thorough", max_examples=1000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
