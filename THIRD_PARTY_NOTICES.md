# Third-party notices

## Code in this repository

| Path | What | Version | License |
|---|---|---|---|
| `third_party/catch2/` | Catch2, amalgamated header and source (test framework) | 3.7.1 | Boost Software License 1.0 (`SPDX: BSL-1.0`); the notice is at the top of both files |
| `third_party/sqlite/` | SQLite amalgamation | 3.47.2 | Public domain (the authors' dedication is at the top of `sqlite3.c`) |

Nothing else in the repository is copied from another project.

## Libraries the build links, not included here

| Library | Version | License | How it is used |
|---|---|---|---|
| Open CASCADE Technology (OCCT) | 8.0.1 | LGPL-2.1 with the Open CASCADE exception | linked dynamically by the kernel |
| Qt 6 (`qt6-main`) | 6.11.2 | LGPL-3.0 (open-source edition) | linked dynamically by the user interface |
| oneTBB | not pinned (2023.0.0 in the checked build) | Apache-2.0 | a dependency of OCCT |

They come from conda-forge (`environment.yml`). A binary package made with the `dist` target contains their DLLs, and whoever distributes such a package has to meet those licenses.

## Python packages the scripts and tests import, not included here

numpy (BSD-3-Clause), SciPy (BSD-3-Clause), scikit-learn (BSD-3-Clause), PyTorch (BSD-3-Clause), OR-Tools (Apache-2.0). The two video scripts (`scripts/tour_video.py`, `scripts/tour_view_diff.py`) also import Pillow (MIT-CMU) and OpenCV (Apache-2.0).

## Standards and data

- The rule packs under `packs/` carry numbers with a `sources` tag each. Where a tag names a clause of a standard, only the clause number and the value are written; no text of a standard is reproduced.
- NIST MBE PMI STEP files are downloaded by `scripts/fetch_nist_step.ps1` for a conformance test and are not part of the repository.
