"""Exercise the actual logger configuration against both supported majors."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("format_type", ["rich", "json", "standard"])
def test_logging_configuration(format_type):
    code = (
        "from voicegenhub.utils.logger import configure_logging, get_logger; "
        f"configure_logging(format_type={format_type!r}); "
        "get_logger('compatibility').info('structlog compatibility', version=24)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "structlog compatibility" in result.stdout + result.stderr
    if format_type == "json":
        lines = (result.stdout + result.stderr).splitlines()
        assert any('"version": 24' in line and '"event": "structlog compatibility"' in line for line in lines)
