# Releasing UniRaster

Releases are built from the `src/` layout and published from GitHub Actions with PyPI Trusted Publishing. No PyPI token is stored in the repository.

## One-time PyPI setup

1. Create the `uniraster` project on PyPI, or reserve it with an initial manually uploaded release.
2. In the project's **Publishing** settings, add a trusted publisher for `unilabsim/uniraster`, workflow `.github/workflows/release.yml`, and environment `pypi`.
3. Create a `pypi` environment in the GitHub repository settings and add reviewers if releases require approval.

## Local preflight

Use the same commands as CI and resolve every failure before tagging:

```bash
git submodule update --init --recursive
uv sync --frozen
uv run --frozen pytest
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy src/uniraster
uv run --frozen pyright
uv build
uv run --frozen twine check dist/*
```

The release publishes four artifacts: the sdist, a pure-Python `py3-none-any` fallback wheel with bundled native sources, a precompiled Linux x86_64 CUDA wheel (`py3-none-manylinux_2_28_x86_64` with SASS for `sm_80`–`sm_120` plus PTX, built in `.github/scripts/build_cuda_wheel.sh`), and a precompiled macOS universal2 Metal wheel (built and GPU-tested in `.github/scripts/build_macos_wheel.sh`). Verify that the pure wheel contains `uniraster/_csrc/splitspace_kernels.cu`, `splitspace_kernels.h`, the Metal sources, and `uniraster/_version.py`, and that the platform wheels include `uniraster/_bin/libuniraster_cuda.so` or `libuniraster_metal.dylib` respectively.

## Publish

1. Update `project.version` in `pyproject.toml` and the development fallback in `src/uniraster/_version.py`.
2. Run `uv lock` and commit the resulting `uv.lock` together with the version change.
3. Run the local preflight from a clean checkout.
4. Wait for the CI workflow to pass on the commit to be released.
5. Create and push a `vX.Y.Z` tag matching `project.version`. The release workflow verifies the tag and CI status, builds and smoke-tests the sdist, pure-Python fallback wheel, precompiled Linux CUDA wheel, and precompiled macOS Metal wheel, publishes all four through PyPI Trusted Publishing (`pypi` environment), and creates the GitHub Release. Pushing the tag again will not overwrite an existing PyPI version (`skip-existing: true`).
6. Verify `uvx --from uniraster uniraster info` in a clean environment after the upload completes.

For an emergency manual upload from a trusted machine, run `uv build` followed by `uv publish`. Prefer the release workflow so the uploaded artifacts are reproducible and audited.
