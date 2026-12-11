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
uv build
uv run --frozen twine check dist/*
```

Confirm that the wheel contains `uniraster/_csrc/splitspace_kernels.cu`, `splitspace_kernels.h`, the Metal sources, and `uniraster/_version.py`. The default wheel remains a source-distribution-style pure Python wheel with native sources; no CUDA or Metal binary is compiled unless explicitly requested.

## Publish

1. Update `project.version` in `pyproject.toml` and the development fallback in `src/uniraster/_version.py`.
2. Run `uv lock` and commit the resulting `uv.lock` together with the version change.
3. Run the local preflight from a clean checkout.
4. Create and push a `vX.Y.Z` tag, then publish the matching GitHub Release.
5. The release workflow builds fresh artifacts, checks their metadata, and publishes them through PyPI Trusted Publishing.
6. Verify `uvx --from uniraster uniraster info` in a clean environment after the upload completes.

For an emergency manual upload from a trusted machine, run `uv build` followed by `uv publish`. Prefer the release workflow so the uploaded artifacts are reproducible and audited.
