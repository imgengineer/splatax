## Summary

Briefly describe what this pull request changes and why.

Closes #(issue)

## Verification

Describe the checks and environments used to test this change (CPU, CUDA GPU model, `SPLATAX_BACKEND`).

## Checklist

- [ ] Changes follow repository conventions (`ruff check src tests examples` and `ruff format --check src tests examples`).
- [ ] New Python files include the required `SPDX-FileCopyrightText` and `SPDX-License-Identifier: Apache-2.0` headers.
- [ ] Unit tests cover the new or changed behavior (including cross-backend parity when operators change).
- [ ] Public API exports (`__all__`), docstrings, and bilingual Sphinx docs (`docs/source/`, `docs/source_en/`) are updated if applicable.
- [ ] Both `CHANGELOG.md` and `CHANGELOG_EN.md` are updated under `## [Unreleased]` for user-visible changes.
- [ ] All introduced code is compatible with the Apache-2.0 license.
