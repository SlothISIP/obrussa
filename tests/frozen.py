"""Tests that read frozen data kept outside the repository (docs/data.md) are skipped where that data is absent.

A fresh clone has none of the folders under build/ that hold the frozen cells and the outputs of the long runs. A
test that reads one of them is marked with needs("<folder>") and is reported as skipped there, the way the kernel
tests skip a case whose corpus is missing. Where the folder exists nothing changes: the test runs, and a file that
is missing inside the folder still fails it. With OBRUSSA_REQUIRE_CORPUS set (the kernel tests' switch) nothing is
skipped: a missing folder fails the test, as it did before the marks."""
import os
import unittest

BUILD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")


def required():
    """The kernel tests' env_on("OBRUSSA_REQUIRE_CORPUS"): set, not empty, and not starting with 0."""
    v = os.environ.get("OBRUSSA_REQUIRE_CORPUS", "")
    return bool(v) and v[0] != "0"


def needs(*folders):
    """Decorator for a test, or a test class, that reads build/<folder> for every folder named."""
    missing = [] if required() else ["build/" + f for f in folders if not os.path.isdir(os.path.join(BUILD, f))]
    return unittest.skipIf(missing, "frozen data not in this checkout: %s (docs/data.md)" % ", ".join(missing))
