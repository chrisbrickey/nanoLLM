# Development

This file includes instructions and tips for working on the nanoLLM codebase. For setup and usage, see [README.md](README.md).

## Test Suite

```
uv run pytest

# unit tests only for quick sanity check
uv run pytest tests/unit/
```

## Jupyter Notebooks
Existing notebooks document code development and previous experiments.

Open Jupyter in your default browser at `http://localhost:8888`:
```
uv run jupyter lab

# alternative interface
uv run jupyter notebook
```

I added a git filter to clean the notebooks prior to committing (e.g., removes outputs and execution counts).
Activate the notebook git filters to strip unnecessary information from notebooks before committing:
```
# strip outputs and execution counts
uv run nbstripout --install

# verify the filters are configured
git config --get filter.nbstripout.clean
```

## Checkpoint Diffs
A custom CLI tool enables detailed comparison of any two training checkpoints to understand parameter changes. 
The tool selects the two most recent checkpoints by default, but you can pass arguments `--before` and `--after` to compare any two checkpoints.

```
# compare the two most recent checkpoints automatically
uv run nanollm-compare

# compare specific bundles
uv run nanollm-compare --before checkpoints/bundle_A/ --after checkpoints/bundle_B/
```

### Optional Flags

| Flag | Description | Default                |
|------|-------------|------------------------|
| `--before` | Path to the "before" checkpoint bundle | penultimate checkpoint |
| `--after` | Path to the "after" checkpoint bundle | most recent checkpoint |
| `--threshold` | Minimum absolute difference to count a parameter as changed | `1e-8`                 |

## Benign JAX Warnings

### intrinsics log warning

Training runs log a warning for `cpp_gen_intrinsics.cc`. This issue is relatively harmless and I chose to neither address nor suppress the warning.

The message comes from JAX's C++ layer, which writes straight to stderr and bypasses Python logging. 
No logging or warnings filter in this codebase intercepts this warning. 
Resolving the issue would require setting `JAX_PLATFORMS` or `TF_CPP_MIN_LOG_LEVEL` env variables before JAX is imported. 
That would couple the import order to a single line of output. For now, I've determined that this would be more problematic than the log noise.

If you dislike this noise in the logs, you can silence it in your own shell without changing the codebase:
```
export TF_CPP_MIN_LOG_LEVEL=2
```

### os.fork warning from notebooks

Some notebook cells execute a CLI script through shell magic (e.g., `!uv run nanollm-resume`)
to demonstrate how the extracted functionality aligns with the original, experimental code in the notebooks.
This triggers the following warning: 
`os.fork() is incompatible with multithreaded code, and JAX is multithreaded, so this will likely lead to a deadlock. pid, fd = os.forkpty()`

Regardless of the warning, the script should run to completion and save a valid checkpoint.
 
The deadlock that the warning describes happens when a forked child keeps running Python and touches JAX state.
But when applying shell magic to run the scripts from the notebooks, the forked child immediately execs `uv`, which replaces the process image.
So no JAX threads or locks survive into live Python code.

## Environment / PATH Tips

Dependency issues can often be corrected by running the following:
```
# Delete the old venv
rm -rf .venv

# Recreate it with the correct paths
uv sync
```
