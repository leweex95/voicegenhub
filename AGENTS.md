# VoiceGenHub agent guidance

## Repository map

- `src/voicegenhub/providers/` contains provider implementations named after the actual TTS provider (`edge.py`, `chatterbox.py`, `qwen.py`, etc.) plus the provider base/factory.
- `src/voicegenhub/runners/` may contain provider-specific remote runner templates. These templates describe model inference only; they must not implement generic cloud/job lifecycle behavior.
- `src/voicegenhub/core/` contains the public engine and voice selection.
- `src/voicegenhub/cli.py` contains the command-line interface.
- `tests/` mirrors source behavior. Keep focused tests next to the feature they validate.

## Architectural boundaries

- Kaggle is an execution backend, not a TTS provider. Do not create provider modules such as `kaggle.py` or `chatterbox_kaggle.py`.
- Generic remote execution belongs in `kaggle-gpu-connector`: deployment, kernel selection, polling, queue timeout/retry, cancellation, logs, and output download.
- Provider code may adapt a request to a backend and may own a provider-specific runner template, but it must call the connector's public API instead of invoking Kaggle CLI commands directly.
- Keep optional dependencies lazy. Importing a provider module must not import Torch, Chatterbox, Kaggle, or other heavy optional packages.
- Preserve the public provider/backend preset behavior unless the task explicitly changes it.

## Cost-efficient agent workflow

1. Read this file and the relevant README section before editing.
2. Use targeted searches and read only the files needed for the task. Do not recursively read `.venv/`, `.git/`, caches, build outputs, or generated artifacts.
3. Prefer small, scoped changes and focused tests over broad refactors.
4. Parallelize independent read-only exploration, but do not run multiple agents against the same files.
5. Do not repeat paid, slow, or stateful external operations unless validation requires it. Unit tests and mocks are the default; real GPU/network runs require explicit authorization.
6. Record real external validation separately from mocked/unit validation. Never claim an external path succeeded from unit tests alone.
7. Before committing, inspect `git status`, review the diff, run focused tests, and ensure no secrets or generated audio are staged.

## Testing and validation

- Use the project virtual environment: `.\.venv\Scripts\python -m pytest -q <focused test path>`.
- Provider changes: run `tests/test_chatterbox_kaggle.py` or the corresponding provider test file.
- CLI changes: run `tests/test_cli.py` and `tests/cli/test_cli.py`.
- Connector changes belong in the `kaggle-gpu-connector` repository and must be validated there before VoiceGenHub depends on them.
- Run `git -c core.whitespace=cr-at-eol diff --check` before committing because this repository contains CRLF files.

## Release hygiene

- `pyproject.toml` and `src/voicegenhub/__init__.py` must contain the same version.
- Update user-facing documentation when provider/backend behavior changes.
- Do not tag, publish, merge, or push a release unless the user explicitly requests it.

## Security

- Never print or commit Kaggle credentials, API keys, tokens, or local configuration files.
- Treat user text sent to remote execution as data, not executable code.
