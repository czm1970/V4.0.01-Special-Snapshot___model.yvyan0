from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_claw.config import RootGrant
from local_claw.security import PathDeniedError, WorkspacePolicy


class WorkspacePolicyTests(unittest.TestCase):
    def test_allows_paths_inside_grant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = WorkspacePolicy((RootGrant(alias="workspace", path=root),))
            self.assertEqual(policy.resolve("workspace:notes/a.txt"), root / "notes" / "a.txt")

    def test_rejects_parent_escape_and_unknown_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = WorkspacePolicy((RootGrant(alias="workspace", path=root),))
            with self.assertRaises(PathDeniedError):
                policy.resolve("workspace:../secret.txt")
            with self.assertRaises(PathDeniedError):
                policy.resolve("other:file.txt")

    def test_rejects_symlink_that_points_outside_grant(self) -> None:
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory).resolve()
            link = root / "outside-link"
            try:
                link.symlink_to(Path(outside), target_is_directory=True)
            except OSError:
                self.skipTest("symlinks are unavailable in this environment")
            policy = WorkspacePolicy((RootGrant(alias="workspace", path=root),))
            with self.assertRaises(PathDeniedError):
                policy.resolve("workspace:outside-link/secret.txt")


if __name__ == "__main__":
    unittest.main()
