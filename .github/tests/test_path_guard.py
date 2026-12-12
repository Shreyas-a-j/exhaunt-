"""Exercise the actual workflow guard with fixed author, branch and path inputs."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
OWNERS = json.loads((ROOT / ".github/owners.json").read_text())
WORKFLOW = (ROOT / ".github/workflows/ci.yml").read_text()
BODY = WORKFLOW.split("          python3 - <<'PY'\n", 1)[1].split("          PY\n", 1)[0]
GUARD = compile("\n".join(line[10:] for line in BODY.splitlines()), "ci-path-guard", "exec")


class PathGuardTests(unittest.TestCase):
    def check_guard(self, owner, branch, files, allowed):
        author = OWNERS[owner]["github"] if owner in OWNERS else owner

        def git_output(args, **kwargs):
            if args[1] == "show":
                self.assertEqual(args, ["git", "show", "base-sha:.github/owners.json"])
                return json.dumps(OWNERS)
            self.assertEqual(args, ["git", "diff", "--name-only", "base-sha...HEAD"])
            return "\n".join(files)

        with patch.dict(os.environ, {"AUTHOR": author, "BASE": "base-sha",
                                     "HEAD_REF": branch}, clear=True), \
                patch("subprocess.check_output", side_effect=git_output), \
                redirect_stdout(StringIO()) as output:
            if allowed:
                exec(GUARD, {})
                self.assertIn(f"OK: {len(files)} files", output.getvalue())
            else:
                with self.assertRaises(SystemExit) as rejected:
                    exec(GUARD, {})
                reason = "Outside your ownership" if owner in OWNERS else "not listed"
                self.assertIn(reason, str(rejected.exception))

    def test_integrator_keeps_a_paths(self):
        self.check_guard("A", "a/topic", [".github/workflows/ci.yml"], True)

    def test_integrator_can_submit_d_paths_on_d_branch(self):
        self.check_guard("A", "d/validate-fixes", ["starforge/validate/metrics.py",
                                                "tests/vet/test_flags.py"], True)

    def test_delegated_d_branch_cannot_touch_a_paths(self):
        self.check_guard("A", "d/topic", [".github/workflows/ci.yml"], False)

    def test_delegated_d_branch_cannot_touch_b_paths(self):
        self.check_guard("A", "d/topic", ["starforge/data/loader.py"], False)

    def test_delegated_d_branch_cannot_touch_c_paths(self):
        self.check_guard("A", "d/topic", ["starforge/pair/joint.py"], False)

    def test_a_branch_cannot_touch_d_paths(self):
        self.check_guard("A", "a/topic", ["starforge/vet/flags.py"], False)

    def test_delegation_requires_exact_d_prefix(self):
        self.check_guard("A", "d-other/topic", ["starforge/vet/flags.py"], False)

    def test_integrator_can_submit_b_paths(self):
        self.check_guard("A", "b/topic", ["dashboard/app.py"], True)

    def test_integrator_can_submit_c_paths(self):
        self.check_guard("A", "c/topic", ["starforge/pair/joint.py"], True)

    def test_b_delegation_cannot_touch_c_paths(self):
        self.check_guard("A", "b/topic", ["starforge/pair/joint.py"], False)

    def test_c_delegation_cannot_touch_b_paths(self):
        self.check_guard("A", "c/topic", ["dashboard/app.py"], False)

    def test_d_keeps_d_paths(self):
        self.check_guard("D", "d/topic", ["tests/validate/test_accuracy.py"], True)

    def test_d_cannot_touch_a_paths(self):
        self.check_guard("D", "d/topic", ["starforge/contracts.py"], False)

    def test_c_cannot_borrow_a_d_branch(self):
        self.check_guard("C", "d/topic", ["starforge/validate/metrics.py"], False)

    def test_b_keeps_b_paths(self):
        self.check_guard("B", "b/topic", ["dashboard/app.py"], True)

    def test_unknown_author_cannot_borrow_a_d_branch(self):
        self.check_guard("unknown", "d/topic", ["starforge/validate/metrics.py"], False)


if __name__ == "__main__":
    unittest.main()
