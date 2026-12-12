# 0007 The Space's inference worker is started by hyperfuel-media's run_engine, not an own Popen

- Status: active
- Date: 2026-12-12
- Decided by: Hyperfuel decisions 0009 (media layer) and 0022 (lifetime binding), coordinator order 2026-12-12 to move this consumer onto `hyperfuel-media` v0.1.1 after a characterization test (`tests/test_jobs.py`, committed first, passing on the old code).

## Context

`fdanyone/space/jobs.py::JobManager._run` started `python -m fdanyone.space.worker request.json` with `subprocess.Popen(...,
start_new_session=True)`, polled `status.json` every 0.3 s, redirected the worker's output to `inference.log` and, on cancel or
failure, ended the process with `stop_process_group`. On Windows that function is `process.kill()` on the direct child only:
a grandchild (an engine or model worker the inference process started) survived a cancel, a closed Space or a crashed parent. The
census (Hyperfuel INTENT) lists this as one of three duplicate subprocess runners. The layer starts the worker bound to the caller
(Job Object with KILL_ON_JOB_CLOSE; a guard process and process group elsewhere) and verifies exit and result.

## Options considered

1. **`run_engine` with a manifest for `fdanyone.space.worker` and the worker speaking the contract (chosen).** The worker reads
   `job.json` (`params` = the former request payload), prints a `progress` line per status change and a final `result` line; the
   parent keeps its `status.json` poll thread for the monitor, writes every log and progress line to `inference.log`, and passes
   `job.cancel_event` as the layer's cancel. No `placer`: the GPU lease is taken inside the inference process by `gpu_lease`
   (decisions 0001 to 0004), exactly once; a placer here would be a second lease for the same VRAM.
2. `shim_argv` around the unchanged worker (no worker edit). Rejected: the shim cannot tell success from failure better than the
   exit code and cannot carry the worker's `summary`; the worker is first-party and one function.
3. Leave `jobs.py` and only fix `stop_process_group` for Windows with a Job Object here. Rejected: it re-implements the layer's
   proven code (a fourth copy); the point of the layer is to retire it.
4. Move `pipeline.py:123,166` and `space/body.py:101` in the same change. Not done here: `pipeline.py` runs its workers with
   `subprocess.run` inside the already-leased inference process (capture, request-file contract) and `body.py` is a CPU preview
   worker; each is a separate step with its own characterization. They stay and are reported.

## Decision

- `JobManager._run`: build an `EngineManifest(name="inference", python=sys.executable, module="fdanyone.space.worker",
  vram_mb=orchestrator.vram_mb("inference"), cwd=REPOSITORY)` and call `run_engine(manifest, job.token-as-UUID, payload,
  job.directory, on_event=<log writer and status reader>, cancel=job.cancel_event)`. The Job's directory is the work dir (`job.json`
  and `out/` appear beside `request.json`, `status.json` and `inference.log`, which keep their meaning for the UI and for recovery).
- `fdanyone/space/worker.py`: reads `job.json`, defaults `OMP_NUM_THREADS=8` itself (it used to come from the parent's environment),
  prints `progress` lines and a `result` line (ok with the summary, or not ok with the message) next to `status.json`.
- Dropped on purpose: `PYTHONPATH=<repo>` (the worker is `-m` with `cwd` = the repo, which is already first on `sys.path`) and
  `environ.pop("PYTHONHOME")` (the parent is a venv interpreter and would break first). `stop_process_group` stays: `body.py` uses it.
- `requirements.txt`: hyperfuel-media v0.1.1 and its transitive layer hyperfuel-ledger v0.2.0 by tag (decision 0014); lock recompiled
  with the command of decision 0005, existing lock as preferences.
- `.python-version` 3.11 committed.

## Failure modes and handling

- Worker crash or non-zero exit: the layer raises `EngineError`; the message is built from `status.json` exactly as before
  ("Inference exited with code N. See the run log." plus " Last stage: ..."; the worker's own error message when `error` is set).
- Cancel, closed Space, parent death: the whole tree dies (new: grandchildren too on Windows); a cancelled run is `cancelled`, not `failed`.
- Invalid result after exit 0: `read_result` still decides completion (unchanged).
- Output of the worker's stderr (tracebacks, tqdm): merged into the log as before (the layer reads stdout and stderr together).
- A worker killed while writing `status.json`: the atomic replace in `write_status` is unchanged.
- Not proven here: a real GPU inference through the new path (CPU stand-in workers only; the worker file is exercised by a test that
  fakes `inference.inference`).

## Proof

`tests/test_jobs.py`: the nine characterization tests pass unchanged except the one helper that tells the runner which worker to
start, plus new tests: the tree dies with a cancel including a grandchild, the real worker module runs against a faked
`inference.inference` and emits progress and result lines, a worker failure carries its message.

## Revisit when

`pipeline.py` and `body.py` workers move too, or the inference lease moves from the worker to the parent (then a `placer` is right).
