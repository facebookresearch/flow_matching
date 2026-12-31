# Release Instructions

Releases are published to PyPI by `.github/workflows/publish-pypi.yaml` using PyPI Trusted Publishing (OIDC). The workflow does not use a PyPI API token.

## One-time setup (repository and PyPI admins)

1. In GitHub **Settings > Environments**, create the `pypi` environment before the first release (GitHub creates a missing environment without protection rules when a job first uses it). Add required reviewers, enable **Prevent self-review**, disable **Allow administrators to bypass configured protection rules**, and limit **Deployment branches and tags** to the tag pattern `v*`.
2. In GitHub **Settings > Rules**, add a tag ruleset for `v*` that restricts creation, update, and deletion to the release managers. Protecting `main` with required status checks and review rules is also recommended.
3. In the PyPI settings of `flow-matching` (**Publishing**), register a GitHub Trusted Publisher with owner `facebookresearch`, repository `flow_matching`, workflow `publish-pypi.yaml`, and environment `pypi`. Remove any unused PyPI API tokens afterward.

## For each final release

1. On `main`, bump `__version__` in `flow_matching/__init__.py` to a canonical final PEP 440 version (for example `"2.0.0"`) and move the release notes from `## [Unreleased]` to a dated `## [<version>]` heading in `CHANGELOG.md`.
2. Create and publish a GitHub Release on a commit of `main` whose tag is `v<__version__>` (for example `v2.0.0`).
   - **Do not check "Set as a pre-release" on a final release.** The workflow ignores drafts and pre-releases (`draft == false && prerelease == false`). If "Set as a pre-release" was checked by mistake, nothing publishes and unchecking it later does not trigger the workflow (GitHub emits `released`, not `published`); delete and re-create the GitHub Release, or publish through another approved route.
   - Pre-release or dev tags (such as `v2.0.0rc1`) are never published to production PyPI by this workflow.
3. The `build-and-verify` job (without OIDC) verifies that the commit is an ancestor of `origin/main` and that the tag, `__version__`, and `CHANGELOG.md` heading match; builds the sdist and wheel using `.github/release-constraints.txt`; runs `twine check --strict dist/*` and isolated `python -I` smoke tests on both wheel and sdist; and uploads the verified `pypi-dist` artifact (`retention-days: 7`).
4. A required reviewer for the `pypi` environment approves the `publish-pypi` job within **7 days** (before the `pypi-dist` artifact expires). Once approved, `publish-pypi` uploads the verified distributions to PyPI via OIDC Trusted Publishing with PEP 740 attestations.
5. Do not run `twine upload` by hand for a version being released through GitHub Releases: PyPI files cannot be overwritten, so a manual upload causes the workflow to fail for that version.
