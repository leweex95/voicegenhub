"""Exercise structured logging processors without depending on terminal rendering."""
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("format_type", ["rich", "json", "standard"])
def test_logging_configuration(format_type):
    code = textwrap.dedent(
        """
        import json
        import logging
        from voicegenhub.utils.logger import configure_logging, get_logger

        configure_logging(format_type=FORMAT)
        records = []
        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.msg)

        logger = logging.getLogger("structlog_compatibility_probe")
        logger.handlers[:] = [Capture()]
        logger.propagate = False
        logger.setLevel(logging.INFO)
        get_logger("structlog_compatibility_probe").info("compat_probe", version=24)
        assert len(records) == 1, records
        payload = records[0]
        if isinstance(payload, str):
            payload = json.loads(payload)
        assert payload["event"] == "compat_probe", payload
        assert payload["version"] == 24, payload
        """
    ).replace("FORMAT", repr(format_type))
    subprocess.run([sys.executable, "-c", code], check=True)
