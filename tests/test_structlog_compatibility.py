"""Exercise actual structured logging under the supported dependency versions."""
import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize("format_type", ["rich", "json", "standard"])
def test_logging_configuration(format_type):
    code = (
        "import logging; "
        "from voicegenhub.utils.logger import configure_logging, get_logger; "
        "logging.getLogger().handlers.clear(); "
        f"configure_logging(format_type={format_type!r}); "
        "get_logger('compatibility').info('compat_probe', version=24)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    output = result.stdout + result.stderr
    assert "compat_probe" in output
    if format_type == "json":
        records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
        assert any(r.get("event") == "compat_probe" and r.get("version") == 24 for r in records)
