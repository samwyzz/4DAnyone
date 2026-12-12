---
name: extend-4done
description: Recipes with exact paths for extending 4done (the 4DAnyone fork). Use when adding a CLI option, a pipeline stage, a UI control, a CPU test, or when running checks and committing.
---

# Extending 4done

Read docs/ARCHITECTURE.md first. Run from the repo root with the project venv python (`.venv/Scripts/python.exe`).

## 1. Add a CLI option

1. Add the parameter and docstring line to the function in `inference.py` (or `reconstruct.py`); Fire builds the flag from the signature.
2. If it changes results, thread it through `fdanyone/run_request.py` so saved runs reproduce.
3. Test that `--help` shows it: extend `tests/test_characterization.py::CommandLineTests`.

## 2. Add a CPU test

1. Put it in `tests/` (stdlib `unittest`); keep `os.environ["CUDA_VISIBLE_DEVICES"] = ""` above all imports (TEST-01).
2. Use `scratch_dir()` for files (repo-local `.test-tmp/`, cleaned at module end).
3. Run `.venv/Scripts/python.exe -I -m unittest discover -s tests`.

## 3. Add a UI control

Edit `fdanyone/space/` only (ARCH-01); jobs go through `space/jobs.py`. Check by running the Space on a free GPU, never in agent checks.

## 4. Add a GPU entry point

Wrap the call that loads a model in `with gpu_lease("<job>", unit):` (`fdanyone/orchestrator.py`; `unit` is a string naming the inputs and output, it makes the idempotency key) and add `<job>` to `VRAM_MB`, `CLOUD_CMD` and `EXPECTED_S` (VRAM in MB; measure it once and note it in decision 0003). Test the call site in `tests/test_orchestrator.py::CallSiteTests` with the fake `place()`.

## 5. Commit

`git add <your paths>`; the hook runs the docs check, LF check and the tests. Update docs/STATUS.md.
