"""Fixtures for independent client/server processes and minimal device Actions."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from disproof_rua.settings import Settings
from devices import ActionsDouble


@pytest.fixture
def case():
    return {'benchmark': 'private-test-source', 'task': 'private-task-id', 'seed': 7,
            'split': 'development', 'embodiment': 'private-robot-name', 'instruction': 'fixture instruction'}


@pytest.fixture
def adapter():
    return ActionsDouble()


@pytest.fixture
def settings():
    return Settings(codex_path=Path('/test/codex'), adapter_path=Path(__file__).with_name('devices.py'), private_paths=(Path('/test/device-data'),),
                    model='test', base_url='https://example.invalid/v1', api_key='test-secret', save_trace=True)


def python_program(socket, output, source, *, timeout=20):
    """An actual interpreter process, with the same public Python package as the Actor."""
    return subprocess.run([sys.executable, '-c', source], cwd=output, text=True, capture_output=True,
                          env={**os.environ, 'DISPROOF_RUA_SOCKET': str(socket),
                               'PYTHONPATH': str(output / 'lib'), 'PYTHONDONTWRITEBYTECODE': '1'}, timeout=timeout)
