# Release Checklist

This checklist prepares version `0.1.0`. Completing preparation work does
not create a tag or GitHub Release.

## Blocking decisions

- [x] Select and add the MIT License
- [ ] Complete continuous road-video validation using a user-supplied MP4,
      or explicitly classify version 0.1.0 as a prerelease
- [ ] Review model and dataset redistribution restrictions
- [ ] Review `docs/releases/v0.1.0.md`
- [ ] Confirm the release commit contains no private or generated artifacts

## Repository validation

- [ ] `main` is clean and synchronized with `origin/main`
- [ ] Full Pytest suite passes
- [ ] Ruff passes for `src`, `tests`, and `scripts`
- [ ] Package preflight job passes
- [ ] Docker build and smoke job passes
- [ ] Package version equals `0.1.0`
- [ ] Package metadata declares SPDX license expression `MIT`
- [ ] Built distributions include the `LICENSE` file
- [ ] Package `__version__` equals `0.1.0`
- [ ] Changelog release content remains under `## [Unreleased]`
- [ ] Release workflow is triggered only by version tags
- [ ] Release workflow verifies that the tag points to the checked-out commit
- [ ] Release workflow validates package metadata and built artifacts

## Changelog finalization

Immediately before creating the release tag:

1. Add a new empty `## [Unreleased]` section.
2. Convert the prepared section to
   `## [0.1.0] - YYYY-MM-DD`.
3. Remove the pending changelog-finalization item.
4. Run the full test, lint, and package-preflight validation again.

Do not insert the final release date before the release decision is made.

## Tag preparation

Run these commands only after every blocking decision is resolved and the
changelog is finalized:

```powershell
git switch main
git pull --ff-only origin main
git status -sb

git tag -a v0.1.0 -m "Edge Traffic Vision v0.1.0"
git push origin v0.1.0
```

The `Release Package` workflow will:

1. Check out complete Git history and tags.
2. Verify that `v0.1.0` points to the checked-out commit.
3. Verify that the tag matches package and source versions.
4. Build the source distribution and wheel.
5. Validate both distributions with Twine.
6. Verify package name, version, MIT metadata, and license contents.
7. Reject bundled model and video artifacts.
8. Install the wheel in a clean virtual environment.
9. Verify the installed package version.
10. Upload the distributions as a workflow artifact.

## GitHub Release creation

After the tag workflow passes, obtain the package artifact and create the
GitHub Release manually:

```powershell
gh run list `
    --repo NafizNoyon/edge-traffic-vision `
    --workflow release.yml `
    --limit 5

gh run download <RUN_ID> `
    --repo NafizNoyon/edge-traffic-vision `
    --name edge-traffic-vision-v0.1.0 `
    --dir release-dist

gh release create v0.1.0 `
    --repo NafizNoyon/edge-traffic-vision `
    --title "Edge Traffic Vision v0.1.0" `
    --notes-file docs/releases/v0.1.0.md `
    release-dist/*
```

Add `--prerelease` to `gh release create` when continuous road-video
validation remains incomplete.

## Post-release verification

- [ ] GitHub Release points to the intended tag
- [ ] Source archive is available
- [ ] Wheel and source distribution are attached
- [ ] Release notes show the known limitations
- [ ] No model or dataset artifact was accidentally published
